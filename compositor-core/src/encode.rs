//! Encoding images into files: OpenEXR through the `exr` crate.

use std::fmt;
use std::io::{self, Seek, Write};
use std::num::NonZero;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use ::exr::block::chunk::Chunk;
use ::exr::block::writer::{ChunksWriter, SortedBlocksWriter};
use ::exr::block::{BlockIndex, UncompressedBlock};
use ::exr::compression::Compression;
use ::exr::error::Error;
use ::exr::math::Vec2;
use ::exr::meta::attribute::{ChannelDescription, IntegerBounds, SampleType, Text};
use ::exr::meta::header::{Header, LayerAttributes};
use ::exr::meta::{BlockDescription, MetaData};
use ::exr::prelude::{LineOrder, SmallVec};
use half::f16;
use half::slice::HalfFloatSliceExt;

use crate::image::{Channel, Image, Plane, Window};
use crate::playback::ntsc_rate;

/// How [`encode_exr`] writes, in a few words, as a render's summary states it.
pub const EXR_ENCODING: &str = "half-float RGBA EXR, ZIP-compressed by scan line";

/// What was written beyond the image's own values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encoded {
    /// Finite values beyond half's range, written as infinities of their sign.
    pub beyond_half: u64,
}

/// Writes the image as a single-part scanline OpenEXR file: R, G, B and A as half floats,
/// compressed with ZIP a line at a time, its display and data windows kept, `framesPerSecond`
/// from `rate` and `software` naming OpenCompositor in the header. Rows are turned back to EXR's
/// y-down about the display window, whose top row becomes EXR's row 0. An image without pixels
/// is written as one transparent-black pixel at the display window's bottom-left, since EXR has
/// no empty data window.
///
/// Returns `Ok(None)` if `stop` returned true before the last line was taken, leaving `file`
/// incomplete. Lines are converted and compressed across the machine's cores, each thread asking
/// `stop` before taking one; a line whose compression panics fails the write.
pub fn encode_exr(
    image: &Image,
    rate: f64,
    file: impl Write + Seek,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Encoded>, EncodeError> {
    let display = image.display_window();
    let (data, planes) = if image.data_window().is_empty() {
        let pixel = Window {
            width: 1,
            height: 1,
            ..display
        };
        (pixel, None)
    } else {
        (image.data_window(), Some(image.planes()))
    };
    let headers = SmallVec::from_elem(header(display, data, rate)?, 1);
    let mut outcome = None;
    let written = ::exr::block::write(file, headers, true, |meta, chunks| {
        let compressed = compress(&meta, chunks, planes, stop);
        let finished = matches!(compressed, Ok(Some(_)));
        outcome = Some(compressed);
        // Anything short of every line leaves the file incomplete, which `exr` would report as
        // chunks not written.
        if finished {
            Ok(())
        } else {
            Err(Error::Aborted)
        }
    });
    match (outcome, written) {
        (Some(Ok(Some(beyond_half))), Ok(())) => Ok(Some(Encoded { beyond_half })),
        (Some(Ok(Some(_))), Err(error)) => Err(encode_error(error)),
        (Some(compressed), _) => compressed.map(|_| None),
        // The headers were refused before any line was compressed.
        (None, written) => Err(encode_error(written.expect_err("no lines, no file"))),
    }
}

fn header(display: Window, data: Window, rate: f64) -> Result<Header, EncodeError> {
    // EXR's row 0 is the display window's top row, `display.y + display.height - 1` in y up.
    let top = i64::from(display.y) + i64::from(display.height)
        - (i64::from(data.y) + i64::from(data.height));
    let top = i32::try_from(top).map_err(|_| {
        EncodeError::Encode(format!("the data window's top row, {top}, is out of range"))
    })?;
    let size = |window: Window| Vec2(window.width as usize, window.height as usize);
    // EXR lists channels in name order. Lossy compressions would quantise alpha linearly.
    let channels = [("A", true), ("B", false), ("G", false), ("R", false)]
        .map(|(name, linear)| ChannelDescription::new(name, SampleType::F16, linear));
    let attributes = LayerAttributes {
        layer_position: Vec2(data.x, top),
        frames_per_second: Some(frames_per_second(rate)),
        software_name: Some(Text::from("OpenCompositor")),
        ..LayerAttributes::default()
    };
    Ok(
        Header::new(Text::from(""), size(data), channels.into_iter().collect())
            .with_encoding(
                Compression::ZIP1,
                BlockDescription::ScanLines,
                LineOrder::Increasing,
            )
            .with_display_window(IntegerBounds::new((display.x, 0), size(display)))
            .with_attributes(attributes),
    )
}

/// The rate as EXR's `framesPerSecond`: an NTSC rate as its exact fraction, such as 24000/1001,
/// any other as the closest fraction with a denominator up to 1001, the smallest where several
/// are as close. USD authors NTSC rates as decimals, where editorial tools expect the fraction.
fn frames_per_second(rate: f64) -> (i32, u32) {
    let rate = ntsc_rate(rate);
    // A numerator beyond `i32` saturates: no rate a timeline plays at comes near it.
    let error = |&(numerator, denominator): &(i32, u32)| {
        (rate - f64::from(numerator) / f64::from(denominator)).abs()
    };
    (1..=1001)
        .map(|denominator| ((rate * f64::from(denominator)).round() as i32, denominator))
        .min_by(|a, b| error(a).total_cmp(&error(b)))
        .expect("a denominator")
}

/// Converts and compresses the data window's lines across the machine's cores, writing each in
/// EXR's order, and counts the finite values beyond half's range; `Ok(None)` if `stop` returned
/// true before the last line was taken. Without planes, every line is transparent black.
///
/// `exr` compresses on a rayon pool of its own for each file, where a panic aborts the process.
/// Here a line whose compression panics fails the write instead.
fn compress(
    meta: &MetaData,
    chunks: &mut impl ChunksWriter,
    planes: Option<&[Plane; 4]>,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<u64>, EncodeError> {
    let header = &meta.headers[0];
    let height = header.layer_size.height();
    let threads = std::thread::available_parallelism()
        .map_or(1, NonZero::get)
        .min(height);
    let next_line = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let (sender, lines) = mpsc::sync_channel(threads);
    let mut in_order = SortedBlocksWriter::new(meta, chunks);
    let mut beyond_half = 0;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (next_line, stopped, sender) = (&next_line, &stopped, sender.clone());
            scope.spawn(move || {
                let mut halves = Vec::new();
                loop {
                    if stop() {
                        stopped.store(true, Ordering::Relaxed);
                        break;
                    }
                    let line = next_line.fetch_add(1, Ordering::Relaxed);
                    if line >= height {
                        break;
                    }
                    let compressed = catch_unwind(AssertUnwindSafe(|| {
                        let (block, beyond_half) = convert(header, line, planes, &mut halves);
                        let chunk = block
                            .compress_to_chunk(&meta.headers)
                            .map_err(encode_error)?;
                        Ok::<_, EncodeError>((chunk, beyond_half))
                    }))
                    .unwrap_or_else(|_| {
                        Err(EncodeError::Encode("the compressor panicked".to_owned()))
                    });
                    let failed = compressed.is_err();
                    // The receiver is gone once the write has failed.
                    if sender.send((line, compressed)).is_err() || failed {
                        break;
                    }
                }
            });
        }
        drop(sender);
        for (line, compressed) in lines {
            let (chunk, beyond): (Chunk, u64) = compressed?;
            beyond_half += beyond;
            // A scanline file of one part has a chunk per line, numbered from the top.
            in_order
                .write_or_stash_chunk(line, line, chunk)
                .map_err(encode_error)?;
        }
        Ok::<_, EncodeError>(())
    })?;
    // The scope's end joined the threads.
    Ok((!stopped.into_inner()).then_some(beyond_half))
}

/// EXR's line `line` of the data window, counted from the top, as half floats in channel name
/// order, with how many of its finite values were beyond half's range. `halves` is scratch.
fn convert(
    header: &Header,
    line: usize,
    planes: Option<&[Plane; 4]>,
    halves: &mut Vec<f16>,
) -> (UncompressedBlock, u64) {
    let (width, height) = (header.layer_size.width(), header.layer_size.height());
    let mut data = Vec::with_capacity(width * header.channels.bytes_per_pixel);
    let mut beyond_half = 0;
    // Planes start at the bottom.
    let row = (height - 1 - line) * width;
    for channel in [Channel::A, Channel::B, Channel::G, Channel::R] {
        halves.clear();
        halves.resize(width, f16::ZERO);
        if let Some(planes) = planes {
            let values = &planes[channel as usize][row..row + width];
            halves.convert_from_f32_slice(values);
            beyond_half += (values.iter().zip(halves.iter()))
                .filter(|(value, half)| value.is_finite() && half.is_infinite())
                .count() as u64;
        }
        data.extend(halves.iter().flat_map(|half| half.to_ne_bytes()));
    }
    let block = UncompressedBlock {
        index: BlockIndex {
            layer: 0,
            pixel_position: Vec2(0, line),
            pixel_size: Vec2(width, 1),
            level: Vec2(0, 0),
        },
        data,
    };
    (block, beyond_half)
}

fn encode_error(error: Error) -> EncodeError {
    match error {
        Error::Io(error) => EncodeError::Io(error),
        other => EncodeError::Encode(other.to_string()),
    }
}

#[derive(Debug)]
pub enum EncodeError {
    Io(io::Error),
    /// The encoder's own message: the image cannot be written as the file describes it.
    Encode(String),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::Io(error) => error.fmt(f),
            EncodeError::Encode(message) => write!(f, "could not encode: {message}"),
        }
    }
}

impl std::error::Error for EncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EncodeError::Io(error) => Some(error),
            EncodeError::Encode(_) => None,
        }
    }
}

#[cfg(test)]
mod tests;
