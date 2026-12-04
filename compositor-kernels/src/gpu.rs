//! The primitives' GPU halves, and the entry points of the folds and line reductions that
//! instantiate them; a map's is in its operation's module, from `map_entry!`. rust-gpu needs a
//! `#[spirv]` function for each entry and cannot generate them generically.
//! Every plane is an R32Float texture; invocations past an output's edge return, since an
//! image store outside the texture is discarded only under robust image access.

use spirv_std::arch::workgroup_memory_barrier_with_group_sync;
use spirv_std::glam::{IVec2, UVec3, Vec4};
use spirv_std::{Image, spirv};

use crate::{Fold, FoldParams, LineParams, LineReduce, Map, MapPlaces, Placement};

pub(crate) type Input = Image!(2D, type = f32, sampled);
pub(crate) type Output = Image!(2D, format = r32f, sampled = false);

fn texel(image: &Input, at: IVec2) -> f32 {
    let texel: Vec4 = image.fetch(at);
    texel.x
}

/// The sample of a plane placed by `place` at the output's texel `at`, and whether the plane
/// covers it: zero where it does not. A fetch outside a texture is defined only under robust
/// image access, so it is never made.
fn placed(image: &Input, at: IVec2, place: &Placement) -> (f32, bool) {
    if place.covers(at.x, at.y) {
        (texel(image, at - IVec2::new(place.x, place.y)), true)
    } else {
        (0.0, false)
    }
}

/// A map of one input to one output, one invocation per texel.
pub(crate) fn map_1_1<M: Map<1, 1>>(
    id: UVec3,
    places: &MapPlaces<1>,
    op: M,
    a: &Input,
    output: &Output,
) {
    if id.x >= places.width || id.y >= places.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let (a, _) = placed(a, at, &places.places[0]);
    let [v] = op.apply([a]);
    // SAFETY: `at` is inside the output, which covers the places' size, and the output is
    // bound as R32Float, the format this image type declares.
    unsafe { output.write(at, v) };
}

/// A map of two inputs to one output, one invocation per texel.
pub(crate) fn map_2_1<M: Map<2, 1>>(
    id: UVec3,
    places: &MapPlaces<2>,
    op: M,
    (a, b): (&Input, &Input),
    output: &Output,
) {
    if id.x >= places.width || id.y >= places.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let (a, _) = placed(a, at, &places.places[0]);
    let (b, _) = placed(b, at, &places.places[1]);
    let [v] = op.apply([a, b]);
    // SAFETY: as for `map_1_1`.
    unsafe { output.write(at, v) };
}

/// A map of three inputs to three outputs, one invocation per texel.
pub(crate) fn map_3_3<M: Map<3, 3>>(
    id: UVec3,
    places: &MapPlaces<3>,
    op: M,
    (a, b, c): (&Input, &Input, &Input),
    (x, y, z): (&Output, &Output, &Output),
) {
    if id.x >= places.width || id.y >= places.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let (a, _) = placed(a, at, &places.places[0]);
    let (b, _) = placed(b, at, &places.places[1]);
    let (c, _) = placed(c, at, &places.places[2]);
    let [u, v, w] = op.apply([a, b, c]);
    // SAFETY: as for `map_1_1`, for each output.
    unsafe {
        x.write(at, u);
        y.write(at, v);
        z.write(at, w);
    }
}

type Planes<'a> = (&'a Input, &'a Input, &'a Input, &'a Input);
type Outputs<'a> = (&'a Output, &'a Output, &'a Output, &'a Output);

/// Four planes' samples at the output's texel `at`, placed by `place`, and whether they cover
/// it.
fn placed_4(planes: Planes, at: IVec2, place: &Placement) -> ([f32; 4], bool) {
    let (a, inside) = placed(planes.0, at, place);
    let (b, _) = placed(planes.1, at, place);
    let (c, _) = placed(planes.2, at, place);
    let (d, _) = placed(planes.3, at, place);
    ([a, b, c, d], inside)
}

/// The stack at the output's texel `at` after a layer of four planes: the stack below where
/// the layer is not.
fn folded_4<F: Fold<4, 4>>(
    at: IVec2,
    params: &FoldParams<F>,
    below: Planes,
    layer: Planes,
) -> [f32; 4] {
    let (below, _) = placed_4(below, at, &params.below);
    let (layer, inside) = placed_4(layer, at, &params.layer);
    if inside {
        params.op.step(below, layer)
    } else {
        below
    }
}

/// Writes four samples to four planes at `at`.
///
/// # Safety
///
/// `at` is inside each output, and each is bound as R32Float.
unsafe fn write_4(outputs: Outputs, at: IVec2, v: [f32; 4]) {
    // SAFETY: as the caller ensures.
    unsafe {
        outputs.0.write(at, v[0]);
        outputs.1.write(at, v[1]);
        outputs.2.write(at, v[2]);
        outputs.3.write(at, v[3]);
    }
}

/// One layer of four planes onto the stack below it, one invocation per texel.
fn fold_4_step<F: Fold<4, 4>>(
    id: UVec3,
    params: &FoldParams<F>,
    below: Planes,
    layer: Planes,
    outputs: Outputs,
) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let stack = folded_4(at, params, below, layer);
    // SAFETY: `at` is inside the outputs, which cover the params' size, and each is bound
    // as R32Float.
    unsafe { write_4(outputs, at, stack) };
}

/// The last layer of four planes onto the stack below it, finished against the base.
fn fold_4_last<F: Fold<4, 4>>(
    id: UVec3,
    params: &FoldParams<F>,
    base: Planes,
    below: Planes,
    layer: Planes,
    outputs: Outputs,
) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let stack = folded_4(at, params, below, layer);
    let (base, _) = placed_4(base, at, &params.base);
    // SAFETY: as for `fold_4_step`.
    unsafe { write_4(outputs, at, params.op.finish(base, stack)) };
}

/// The texel `position` along line `line` of a plane, the line a row for `axis` 0 and a column
/// otherwise.
fn along(axis: u32, line: i32, position: i32) -> IVec2 {
    if axis == 0 {
        IVec2::new(position, line)
    } else {
        IVec2::new(line, position)
    }
}

/// Where a pass reads along its lines: the axis, the input's length along it and the windows'
/// shift, read out of the parameters once rather than from the storage buffer at every sample.
#[derive(Clone, Copy)]
struct Reach {
    axis: u32,
    len: i32,
    shift: i32,
}

impl Reach {
    fn of<L: LineReduce>(params: &LineParams<L>) -> Reach {
        Reach {
            axis: params.axis,
            len: params.len as i32,
            shift: params.op.shift() as i32,
        }
    }
}

/// The input along a line as the windows read it: sample `i - shift`, zero beyond the input's
/// ends.
fn padded(input: &Input, reach: Reach, line: i32, i: i32) -> f32 {
    let position = i - reach.shift;
    if position < 0 || position >= reach.len {
        0.0
    } else {
        texel(input, along(reach.axis, line, position))
    }
}

/// One pass of a line reduction, each output its own window: output `o`'s is `padded[o ..= o +
/// 2 t]`, reduced in f32 in order.
fn line_direct<L: LineReduce>(id: UVec3, params: &LineParams<L>, input: &Input, output: &Output) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let at = IVec2::new(id.x as i32, id.y as i32);
    let (o, line) = if params.axis == 0 {
        (at.x, at.y)
    } else {
        (at.y, at.x)
    };
    let op = &params.op;
    let reach = Reach::of(params);
    let t = op.t() as i32;
    let mut core = op.identity::<f32>();
    for k in 1..2 * t {
        core = op.combine(core, padded(input, reach, line, o + k));
    }
    let first = padded(input, reach, line, o);
    let last = padded(input, reach, line, o + 2 * t);
    // SAFETY: `at` is inside the output, which covers the params' size, and the output is
    // bound as R32Float.
    unsafe { output.write(at, op.finish(core, first, last)) };
}

/// One pass of a line reduction for wide windows, a workgroup per block of `l = 2 t - 1` padded
/// samples of each of [`crate::scan_lines`] adjacent lines: the core of the window starting at
/// offset `k` of block `j` is that block's suffix from `k` and block `j + 1`'s first `k`
/// samples. The workgroup takes the block in segments of [`crate::scan_segment`] offsets, the
/// whole block where the lines' blocks fit its memory together. In each segment a line's
/// invocations reduce runs of offsets in order, and each carries the totals of the line's
/// runs and segments before and after its own, so every core combines exactly its window's
/// samples, as a direct reduction would.
///
/// Dispatched as (blocks, groups of lines): block `j` writes outputs `j l - 1 .. (j + 1) l - 1`.
fn line_scan<L: LineReduce>(
    group: UVec3,
    local: UVec3,
    params: &LineParams<L>,
    input: &Input,
    output: &Output,
    block: &mut [f32; 2752],
    totals: &mut [f32; 512],
    segments: &mut [f32; 256],
) {
    // A copy out of the storage buffer, whose fields the loops would otherwise reread; it
    // slowed the direct pass, so only here.
    let params = *params;
    let params = &params;
    let op = &params.op;
    let reach = Reach::of(params);
    let threads = crate::SCAN_THREADS as i32;
    let t = op.t() as i32;
    let l = 2 * t - 1;
    let (extent, lines) = if params.axis == 0 {
        (params.width as i32, params.height as i32)
    } else {
        (params.height as i32, params.width as i32)
    };
    // The block holds a segment of the lines' samples interleaved, offset `k` of the group's
    // line `c` at `k across + c`, and invocation `i` reduces run `i / across` of line
    // `i % across`.
    let across = crate::scan_lines(op.t()) as i32;
    let span = crate::scan_segment(op.t()) as i32;
    let runs = threads / across;
    let i = local.x as i32;
    let c = i % across;
    let r = i / across;
    let line = group.x as i32 * across + c;
    let inside = line < lines;
    let start = group.y as i32 * l;
    let run = (span + runs - 1) / runs;
    let segmented = span < l;

    // Each segment's total after the first, from its end, then in its place the total of the
    // segments after it.
    let mut g = 1 + r;
    while g * span < l {
        let mut total = op.identity::<f32>();
        if inside {
            let mut k = (g * span + span).min(l) - 1;
            while k >= g * span {
                total = op.combine(total, padded(input, reach, line, start + k));
                k -= 1;
            }
        }
        segments[(g * across + c) as usize] = total;
        g += runs;
    }
    if segmented {
        workgroup_memory_barrier_with_group_sync();
    }
    if segmented && r == 0 {
        let mut after = op.identity::<f32>();
        let mut g = (l + span - 1) / span - 1;
        while g > 0 {
            let own = segments[(g * across + c) as usize];
            segments[(g * across + c) as usize] = after;
            after = op.combine(after, own);
            g -= 1;
        }
        segments[c as usize] = after;
    }
    // The total of block `j + 1`'s samples before the segment.
    let mut before = op.identity::<f32>();
    let mut from = 0;
    while from < l {
        let len = span.min(l - from);
        if from > 0 {
            // The previous segment's invocations are done with the block and the totals.
            workgroup_memory_barrier_with_group_sync();
        }
        let mut n = i;
        while n < across * len {
            let line = group.x as i32 * across + n % across;
            block[n as usize] = if line < lines {
                padded(input, reach, line, start + from + n / across)
            } else {
                op.identity::<f32>()
            };
            n += threads;
        }
        workgroup_memory_barrier_with_group_sync();
        let first = (r * run).min(len);
        let last = (first + run).min(len);
        let mut suffix = op.identity::<f32>();
        let mut k = last - 1;
        while k >= first {
            suffix = op.combine(suffix, block[(k * across + c) as usize]);
            k -= 1;
        }
        let mut prefix = op.identity::<f32>();
        if inside {
            for k in first..last {
                prefix = op.combine(prefix, padded(input, reach, line, start + l + from + k));
            }
        }
        totals[i as usize] = suffix;
        totals[(threads + i) as usize] = prefix;
        workgroup_memory_barrier_with_group_sync();
        // The suffix carried in is the total of the line's samples after this run, in later
        // runs and segments, and the prefix the total of those before it.
        let mut suffix = if segmented {
            segments[((from / span) * across + c) as usize]
        } else {
            op.identity::<f32>()
        };
        let mut m = threads - across + c;
        while m > i {
            suffix = op.combine(suffix, totals[m as usize]);
            m -= across;
        }
        let mut prefix = before;
        let mut m = c;
        while m < i {
            prefix = op.combine(prefix, totals[(threads + m) as usize]);
            m += across;
        }
        if from + span < l {
            before = prefix;
            while m < threads {
                before = op.combine(before, totals[(threads + m) as usize]);
                m += across;
            }
        }
        if inside {
            // The segment's suffixes over this run, in place.
            let mut k = last - 1;
            while k >= first {
                let at = (k * across + c) as usize;
                suffix = op.combine(suffix, block[at]);
                block[at] = suffix;
                k -= 1;
            }
            for k in first..last {
                // The window of output `o = start + from + k - 1` ends at `o + 2 t`, the next
                // block's sample that enters the prefix after it.
                let entering = padded(input, reach, line, start + l + from + k);
                let o = start + from + k - 1;
                if o >= 0 && o < extent {
                    let core = op.combine(block[(k * across + c) as usize], prefix);
                    let first = padded(input, reach, line, o);
                    // SAFETY: `o` is inside the output along the axis and `line` across it,
                    // and the output is R32Float.
                    unsafe {
                        output.write(
                            along(params.axis, line, o),
                            op.finish(core, first, entering),
                        )
                    };
                }
                prefix = op.combine(prefix, entering);
            }
        }
        from += span;
    }
}

#[spirv(compute(threads(16, 16)))] // WORKGROUP
pub fn merge_step(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] params: &FoldParams<crate::Merge>,
    #[spirv(descriptor_set = 0, binding = 1)] below_r: &Input,
    #[spirv(descriptor_set = 0, binding = 2)] below_g: &Input,
    #[spirv(descriptor_set = 0, binding = 3)] below_b: &Input,
    #[spirv(descriptor_set = 0, binding = 4)] below_a: &Input,
    #[spirv(descriptor_set = 0, binding = 5)] layer_r: &Input,
    #[spirv(descriptor_set = 0, binding = 6)] layer_g: &Input,
    #[spirv(descriptor_set = 0, binding = 7)] layer_b: &Input,
    #[spirv(descriptor_set = 0, binding = 8)] layer_a: &Input,
    #[spirv(descriptor_set = 0, binding = 9)] r: &Output,
    #[spirv(descriptor_set = 0, binding = 10)] g: &Output,
    #[spirv(descriptor_set = 0, binding = 11)] b: &Output,
    #[spirv(descriptor_set = 0, binding = 12)] a: &Output,
) {
    let below = (below_r, below_g, below_b, below_a);
    let layer = (layer_r, layer_g, layer_b, layer_a);
    fold_4_step(id, params, below, layer, (r, g, b, a));
}

#[spirv(compute(threads(16, 16)))] // WORKGROUP
pub fn merge_last(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] params: &FoldParams<crate::Merge>,
    #[spirv(descriptor_set = 0, binding = 1)] background_r: &Input,
    #[spirv(descriptor_set = 0, binding = 2)] background_g: &Input,
    #[spirv(descriptor_set = 0, binding = 3)] background_b: &Input,
    #[spirv(descriptor_set = 0, binding = 4)] background_a: &Input,
    #[spirv(descriptor_set = 0, binding = 5)] below_r: &Input,
    #[spirv(descriptor_set = 0, binding = 6)] below_g: &Input,
    #[spirv(descriptor_set = 0, binding = 7)] below_b: &Input,
    #[spirv(descriptor_set = 0, binding = 8)] below_a: &Input,
    #[spirv(descriptor_set = 0, binding = 9)] layer_r: &Input,
    #[spirv(descriptor_set = 0, binding = 10)] layer_g: &Input,
    #[spirv(descriptor_set = 0, binding = 11)] layer_b: &Input,
    #[spirv(descriptor_set = 0, binding = 12)] layer_a: &Input,
    #[spirv(descriptor_set = 0, binding = 13)] r: &Output,
    #[spirv(descriptor_set = 0, binding = 14)] g: &Output,
    #[spirv(descriptor_set = 0, binding = 15)] b: &Output,
    #[spirv(descriptor_set = 0, binding = 16)] a: &Output,
) {
    let background = (background_r, background_g, background_b, background_a);
    let below = (below_r, below_g, below_b, below_a);
    let layer = (layer_r, layer_g, layer_b, layer_a);
    fold_4_last(id, params, background, below, layer, (r, g, b, a));
}

#[spirv(compute(threads(16, 16)))] // WORKGROUP
pub fn blur_direct(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] params: &LineParams<crate::BoxSum>,
    #[spirv(descriptor_set = 0, binding = 1)] input: &Input,
    #[spirv(descriptor_set = 0, binding = 2)] output: &Output,
) {
    line_direct(id, params, input, output);
}

#[spirv(compute(threads(256)))] // SCAN_THREADS
pub fn blur_scan(
    #[spirv(workgroup_id)] group: UVec3,
    #[spirv(local_invocation_id)] local: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] params: &LineParams<crate::BoxSum>,
    #[spirv(descriptor_set = 0, binding = 1)] input: &Input,
    #[spirv(descriptor_set = 0, binding = 2)] output: &Output,
    #[spirv(workgroup)] block: &mut [f32; 2752], // SCAN_BLOCK
    #[spirv(workgroup)] totals: &mut [f32; 512], // 2 SCAN_THREADS
    #[spirv(workgroup)] segments: &mut [f32; 256], // SCAN_MIN_LINES²
) {
    line_scan(group, local, params, input, output, block, totals, segments);
}
