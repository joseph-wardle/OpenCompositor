//! The evaluator's GPU half: evaluation's state on one device generation, and a request recorded
//! into one submission on it.
//!
//! The GPU table holds results as per-plane textures under the CPU table's keys. Decoded Readers
//! are the one result the two tables share: the CPU table keeps the decoded image and the GPU
//! table its upload, so a new device generation uploads again without decoding. A render reads
//! its results back.

use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use super::{
    EvalError, Evaluator, Recipe, ResultKey, Retained, distinct_bytes, needs, read_file, read_files,
};
use crate::image::{Channel, Image, ImageInfo, Plane, Window};
use crate::kernels::{Kernels, Planes};
use crate::nodes::{
    NodeKind, blur, exposure, grade, merge, pointwise, premult, saturation, unpremult,
};
use crate::viewer_cache::{GpuCopier, GpuCopy};

/// The most bytes of textures evaluation retains on one device. A default, sized for a GPU of
/// 6 GB beside the viewer's textures and the GUI's surfaces.
const RETAINED_TEXTURE_BYTES_CAP: u64 = 2 << 30;

/// How long waiting for the GPU to free memory sleeps between polls.
const IDLE_POLL: Duration = Duration::from_millis(1);

/// Evaluation's state on one device generation: the kernels' pipelines, the GPU table and the
/// count of submissions the GPU has completed. Dropping it drops the generation's GPU state, all
/// in this one place; nothing else holds the textures but the images it returned.
///
/// [`Evaluator::evaluate_on`] takes it by `&mut`, so retained GPU state cannot live anywhere
/// else.
#[derive(Debug)]
pub struct GpuEvaluation {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Kernels,
    copier: GpuCopier,
    retained: Vec<GpuRetained>,
    /// Planes released while something else held them, as the viewer holds the result it
    /// shows: reused once it lets go, rather than each edit making new ones.
    lent: Vec<GpuPlane>,
    cap: u64,
    /// Submissions made, and the number of the last the GPU has completed, which a callback on
    /// the queue advances.
    submitted: u64,
    completed: Arc<AtomicU64>,
    /// Set by the device's lost callback, or by a poll that found the device lost.
    lost: Arc<AtomicBool>,
    uploaded_bytes: u64,
    #[cfg(test)]
    shortage: tests::Shortage,
}

#[derive(Debug)]
struct GpuRetained {
    key: ResultKey,
    image: GpuImage,
}

impl GpuEvaluation {
    /// Evaluation's state on the device. `lost` is for the device's lost callback to set:
    /// wgpu keeps one callback a device, so its owner installs it. Without one, a loss is
    /// noticed only when a poll finds it.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, lost: Arc<AtomicBool>) -> GpuEvaluation {
        GpuEvaluation {
            device: device.clone(),
            queue: queue.clone(),
            kernels: Kernels::new(device),
            copier: GpuCopier::new(device),
            retained: Vec::new(),
            lent: Vec::new(),
            cap: RETAINED_TEXTURE_BYTES_CAP,
            submitted: 0,
            completed: Arc::new(AtomicU64::new(0)),
            lost,
            uploaded_bytes: 0,
            #[cfg(test)]
            shortage: tests::Shortage::default(),
        }
    }

    /// Whether the GPU has completed every submission evaluation made, checked without
    /// blocking: waiting would hold the device's lock against the GUI thread's present for the
    /// whole wait. Fails once the device is lost, whose work never completes.
    pub fn idle(&self) -> Result<bool, DeviceLost> {
        self.poll()?;
        Ok(self.completed.load(Ordering::Acquire) >= self.submitted)
    }

    /// Waits without blocking until the GPU has completed evaluation's submissions, so that the
    /// textures they used and nothing holds any longer are freed. False if `stop` returned true
    /// first.
    pub fn wait_until_idle(&self, stop: impl Fn() -> bool) -> Result<bool, DeviceLost> {
        while !self.idle()? {
            if stop() {
                return Ok(false);
            }
            std::thread::sleep(IDLE_POLL);
        }
        Ok(true)
    }

    /// Runs the callbacks of the device's completed work, its lost callback among them, without
    /// waiting for any. Fails if the device is lost.
    fn poll(&self) -> Result<(), DeviceLost> {
        if poll_device(&self.device).is_err() {
            self.lost.store(true, Ordering::Relaxed);
        }
        self.check_lost()
    }

    fn check_lost(&self) -> Result<(), DeviceLost> {
        if self.lost.load(Ordering::Relaxed) {
            return Err(DeviceLost);
        }
        Ok(())
    }

    /// The bytes of planes uploaded since this generation began.
    pub fn uploaded_bytes(&self) -> u64 {
        self.uploaded_bytes
    }

    /// Releases every retained result, as when the viewer wants nothing.
    pub fn release_all(&mut self) {
        self.retained.clear();
        self.lent.clear();
    }

    fn find(&self, key: &ResultKey) -> Option<GpuImage> {
        (self.retained.iter())
            .find(|retained| Arc::ptr_eq(&retained.key.0, &key.0))
            .map(|retained| retained.image.clone())
    }

    /// Releases every retained result the request does not contain, and returns the released
    /// planes nothing else holds, for the request's outputs and uploads. Planes still held
    /// elsewhere are lent until a later request finds them free.
    fn release_except(&mut self, keys: &[&ResultKey]) -> Planes {
        let mut freed = std::mem::take(&mut self.lent);
        for retained in std::mem::take(&mut self.retained) {
            if keys.iter().any(|key| Arc::ptr_eq(&key.0, &retained.key.0)) {
                self.retained.push(retained);
            } else {
                freed.extend(retained.image.planes.into_iter().flatten());
            }
        }
        let mut released = Planes::default();
        for plane in distinct(freed) {
            if Arc::strong_count(&plane.0) > 1 {
                self.lent.push(plane);
            } else {
                released.keep(plane.0);
            }
        }
        released
    }

    fn retained_bytes(&self) -> u64 {
        distinct_texture_bytes(
            (self.retained.iter()).flat_map(|retained| retained.image.planes.iter().flatten()),
        )
    }

    /// The kernels' pipelines on this device, for a node to record its dispatches with.
    pub(crate) fn kernels(&mut self) -> &mut Kernels {
        &mut self.kernels
    }

    /// A plane over `window`'s size whose contents the caller overwrites.
    pub(crate) fn plane(&self, released: &mut Planes, window: Window) -> GpuPlane {
        GpuPlane(released.take(&self.device, window))
    }

    /// Records the upload of a decoded image's planes, each distinct plane once, so that planes
    /// its channels share stay shared.
    fn upload(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        origin: &ResultKey,
        image: &Image,
        released: &mut Planes,
    ) -> Result<GpuImage, EvalError> {
        let (info, _) = image.clone().into_parts();
        let window = info.data_window;
        if window.is_empty() {
            return Ok(GpuImage::new(info, None));
        }
        self.check_side(origin, window)?;
        let mut uploaded: Vec<(&Plane, GpuPlane)> = Vec::new();
        for plane in image.planes() {
            if !uploaded
                .iter()
                .any(|(other, _)| Plane::ptr_eq(other, plane))
            {
                let texture = self.plane(released, window);
                self.copy_in(encoder, plane, &texture.0, window);
                uploaded.push((plane, texture));
            }
        }
        let planes = image.planes().each_ref().map(|plane| {
            let (_, texture) = (uploaded.iter())
                .find(|(other, _)| Plane::ptr_eq(other, plane))
                .expect("every plane uploaded");
            texture.clone()
        });
        Ok(GpuImage::new(info, Some(planes)))
    }

    /// Fails unless the device's textures can be as large as `window`, which `origin` would
    /// write.
    pub(crate) fn check_side(&self, origin: &ResultKey, window: Window) -> Result<(), EvalError> {
        let side = self.device.limits().max_texture_dimension_2d;
        if window.width.max(window.height) > side {
            return Err(EvalError::BeyondDevice {
                origin: origin.clone(),
                window,
                side,
            });
        }
        Ok(())
    }

    /// Records copying `plane`'s values into `texture` through buffers created mapped, never
    /// `Queue::write_texture`: that holds the queue's lock for pending writes while it allocates
    /// and copies, and every submit takes the lock, so the GUI thread's submits would wait
    /// behind an upload. Rows are padded to the copy alignment, and the plane goes in bands of
    /// rows small enough for the device's buffers.
    fn copy_in(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plane: &Plane,
        texture: &wgpu::Texture,
        window: Window,
    ) {
        let width = window.width as usize;
        let row_bytes = width * size_of::<f32>();
        let padded = padded_row_bytes(row_bytes);
        let band_rows = self.band_rows(padded, window.height);
        for (band, rows) in plane.chunks(band_rows * width).enumerate() {
            let height = rows.len() / width;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("upload"),
                size: (padded * height) as u64,
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            {
                // Mapping fails only when creating the buffer did, which the request's error
                // scope reports.
                let Ok(mut view) = buffer.slice(..).get_mapped_range_mut() else {
                    continue;
                };
                // Mapped memory may be write-combining, so it is only written, a row at a time
                // unless the rows need no padding.
                if padded == row_bytes {
                    view.copy_from_slice(bytes_of(rows));
                } else {
                    for (row, values) in rows.chunks_exact(width).enumerate() {
                        let start = row * padded;
                        view.slice(start..start + row_bytes)
                            .copy_from_slice(bytes_of(values));
                    }
                }
            }
            buffer.unmap();
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded as u32),
                        rows_per_image: None,
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: (band * band_rows) as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: window.width,
                    height: height as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.uploaded_bytes += (plane.len() * size_of::<f32>()) as u64;
    }

    /// Submits a request recorded on this generation, retains what its recording chose, and
    /// returns its image. Its completion is counted when the GPU reports it. Fails if wgpu
    /// rejected anything in the submission, which then runs none of it, or the device is lost,
    /// so that nothing is retained.
    pub fn submit(&mut self, recorded: Recorded) -> Result<GpuImage, EvalError> {
        let Recorded {
            origin,
            encoder,
            image,
            to_retain,
            validation,
        } = recorded;
        self.queue.submit([encoder.finish()]);
        self.submitted += 1;
        let (completed, number) = (Arc::clone(&self.completed), self.submitted);
        // Every submit polls the device, so this may run on the GUI thread inside its submit:
        // it must stay this small.
        self.queue.on_submitted_work_done(move || {
            completed.fetch_max(number, Ordering::Release);
        });
        let rejected = pollster::block_on(validation.pop());
        // A lost device drops the submission unrun, or fails its validation without a bug.
        if self.poll().is_err() {
            return Err(EvalError::GpuLost { origin });
        }
        if let Some(error) = rejected {
            return Err(EvalError::GpuValidation {
                origin,
                message: error.to_string(),
            });
        }
        self.retained.extend(to_retain);
        Ok(image)
    }

    /// Records into a recorded request the copy of its image for the viewer cache, halved
    /// `halvings` times, into a buffer to map once the GPU has completed the submission, so the
    /// copy adds no wait of its own. `Ok(None)` for an empty data window; fails if the GPU cannot
    /// hold the copy.
    pub(crate) fn record_copy_for_viewer(
        &self,
        recorded: &mut Recorded,
        halvings: u32,
    ) -> Result<Option<GpuCopy>, String> {
        let Some(planes) = &recorded.image.planes else {
            return Ok(None);
        };
        let planes = planes.each_ref().map(|plane| &*plane.0);
        let data = recorded.image.info.data_window;
        (self.copier).record(&self.device, &mut recorded.encoder, planes, data, halvings)
    }

    /// The keys of the retained results, for planning a request before this is at hand.
    pub fn retained_keys(&self) -> Vec<ResultKey> {
        (self.retained.iter())
            .map(|retained| retained.key.clone())
            .collect()
    }

    /// The image's values in full precision, read back once the GPU has computed them, each
    /// texture once so that channels sharing one share a plane; `None` if `stop` returned true
    /// first. `origin` is the key the image is the result of, which any failure names.
    ///
    /// Waits without blocking, as [`GpuEvaluation::wait_until_idle`] does. The copies are
    /// submitted after every earlier submission, so evaluation is idle once they are mapped.
    pub(crate) fn read_back(
        &self,
        origin: &ResultKey,
        image: &GpuImage,
        stop: impl Fn() -> bool,
    ) -> Option<Result<Image, EvalError>> {
        let info = image.info.clone();
        let window = info.data_window;
        let Some(planes) = &image.planes else {
            let empty = Plane::from(Vec::new());
            let planes = [(); 4].map(|()| empty.clone());
            let image = Image::new(info.display_window, window, planes, info.warnings);
            return Some(Ok(image));
        };
        if stop() {
            return None;
        }
        let lost = || EvalError::GpuLost {
            origin: origin.clone(),
        };
        if self.check_lost().is_err() {
            return Some(Err(lost()));
        }
        let textures = distinct(planes.iter().cloned());
        let width = window.width as usize;
        let row_bytes = width * size_of::<f32>();
        let padded = padded_row_bytes(row_bytes);
        // Popped in reverse.
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mut encoder = (self.device).create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("read back"),
        });
        let bands: Vec<Vec<wgpu::Buffer>> = (textures.iter())
            .map(|plane| self.copy_out(&mut encoder, plane.texture(), window))
            .collect();
        self.queue.submit([encoder.finish()]);
        let (mapped, maps) = std::sync::mpsc::channel();
        for buffer in bands.iter().flatten() {
            let mapped = mapped.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = mapped.send(result.is_ok());
            });
        }
        let short = pollster::block_on(out_of_memory.pop());
        let rejected = pollster::block_on(validation.pop());
        // A lost device fails its validation without a bug.
        if self.poll().is_err() {
            return Some(Err(lost()));
        }
        if short.is_some() {
            return Some(Err(EvalError::OutOfGpuMemory {
                origin: origin.clone(),
            }));
        }
        if let Some(error) = rejected {
            return Some(Err(EvalError::GpuValidation {
                origin: origin.clone(),
                message: error.to_string(),
            }));
        }
        let mut waiting = bands.iter().map(Vec::len).sum::<usize>();
        loop {
            while let Ok(done) = maps.try_recv() {
                if !done {
                    // Mapping a valid buffer fails only once the device is lost.
                    return Some(Err(lost()));
                }
                waiting -= 1;
            }
            if waiting == 0 {
                break;
            }
            if stop() {
                return None;
            }
            std::thread::sleep(IDLE_POLL);
            if self.poll().is_err() {
                return Some(Err(lost()));
            }
        }
        let len = width * window.height as usize;
        let mut values = Vec::with_capacity(textures.len());
        for buffers in &bands {
            let mut plane = Plane::zeroed(len, len);
            let mut rows = (plane.get_mut())
                .expect("a new plane is its own")
                .chunks_exact_mut(width);
            for buffer in buffers {
                let Ok(view) = buffer.get_mapped_range(..) else {
                    return Some(Err(lost()));
                };
                for (bytes, row) in view.chunks_exact(padded).zip(rows.by_ref()) {
                    let (texels, _) = bytes[..row_bytes].as_chunks::<4>();
                    for (value, texel) in row.iter_mut().zip(texels) {
                        *value = f32::from_ne_bytes(*texel);
                    }
                }
            }
            values.push(plane);
        }
        let planes = planes.each_ref().map(|plane| {
            let index = (textures.iter())
                .position(|texture| GpuPlane::ptr_eq(texture, plane))
                .expect("every texture read back");
            values[index].clone()
        });
        Some(Ok(Image::new(
            info.display_window,
            window,
            planes,
            info.warnings,
        )))
    }

    /// Records copying `texture`'s values over `window`'s size into buffers to map, the reverse
    /// of [`copy_in`](GpuEvaluation::copy_in): rows padded to the copy alignment, in bands of
    /// rows small enough for the device's buffers, from the bottom row up.
    fn copy_out(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        window: Window,
    ) -> Vec<wgpu::Buffer> {
        let padded = padded_row_bytes(window.width as usize * size_of::<f32>());
        let band_rows = self.band_rows(padded, window.height);
        (0..window.height as usize)
            .step_by(band_rows)
            .map(|first| {
                let height = band_rows.min(window.height as usize - first);
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("read back"),
                    size: (padded * height) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: first as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded as u32),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: window.width,
                        height: height as u32,
                        depth_or_array_layers: 1,
                    },
                );
                buffer
            })
            .collect()
    }

    /// How many rows of `padded` bytes go in one buffer the device can make, up to `height`.
    fn band_rows(&self, padded: usize, height: u32) -> usize {
        (self.device.limits().max_buffer_size / padded as u64).min(u64::from(height)) as usize
    }
}

/// Bytes per row of a plane in a buffer, padded as copies between buffers and textures require.
fn padded_row_bytes(row_bytes: usize) -> usize {
    row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize)
}

/// A plane's values as bytes, for copying into a mapped buffer.
fn bytes_of(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and every byte of it is a valid u8, whose alignment is 1, and
    // the bytes are borrowed for as long as the values are.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}

/// The planes, each once however many channels and images share it.
fn distinct(planes: impl IntoIterator<Item = GpuPlane>) -> Vec<GpuPlane> {
    let mut distinct: Vec<GpuPlane> = Vec::new();
    for plane in planes {
        if !distinct.iter().any(|other| GpuPlane::ptr_eq(other, &plane)) {
            distinct.push(plane);
        }
    }
    distinct
}

/// The bytes of the textures, each counted once however often it appears.
fn distinct_texture_bytes<'a>(planes: impl Iterator<Item = &'a GpuPlane>) -> u64 {
    let mut counted: Vec<&GpuPlane> = Vec::new();
    let mut bytes = 0;
    for plane in planes {
        if !counted.iter().any(|other| GpuPlane::ptr_eq(other, plane)) {
            counted.push(plane);
            let size = plane.0.size();
            bytes += u64::from(size.width) * u64::from(size.height) * size_of::<f32>() as u64;
        }
    }
    bytes
}

/// An image whose planes are textures on one device, from [`Evaluator::evaluate_on`]. Holding
/// one keeps its textures from being reused for later results.
#[derive(Clone, Debug)]
pub struct GpuImage {
    info: ImageInfo,
    /// In `Channel::ALL`'s order. `None` exactly when the data window is empty, which no texture
    /// can be.
    planes: Option<[GpuPlane; 4]>,
}

impl GpuImage {
    /// `planes` are in `Channel::ALL`'s order, each covering the data window, and `None` exactly
    /// when it is empty.
    pub(crate) fn new(info: ImageInfo, planes: Option<[GpuPlane; 4]>) -> GpuImage {
        assert_eq!(
            planes.is_none(),
            info.data_window.is_empty(),
            "planes exactly when the data window has pixels"
        );
        GpuImage { info, planes }
    }

    /// The image of an unconnected input, with no planes.
    pub(crate) fn empty() -> GpuImage {
        GpuImage {
            info: Image::empty().into_parts().0,
            planes: None,
        }
    }

    /// This image with other values over the same data window, in `Channel::ALL`'s order.
    pub(crate) fn with_planes(&self, planes: [GpuPlane; 4]) -> GpuImage {
        GpuImage::new(self.info.clone(), Some(planes))
    }

    /// Every channel's plane, in `Channel::ALL`'s order, or `None` if the data window is empty.
    pub(crate) fn planes(&self) -> Option<&[GpuPlane; 4]> {
        self.planes.as_ref()
    }

    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// The channel's R32Float texture over the data window, bottom row first, or `None` if the
    /// data window is empty. Channels that share values share a texture. The texture may be
    /// larger than the data window, which then covers its texels from the origin; the rest are
    /// undefined.
    pub fn texture(&self, channel: Channel) -> Option<&wgpu::Texture> {
        (self.planes.as_ref()).map(|planes| &*planes[channel as usize].0)
    }

    /// The planes' textures in `Channel::ALL`'s order, for the viewer to hold while it shows
    /// them; `None` if the data window is empty.
    pub(crate) fn textures(&self) -> Option<[Arc<wgpu::Texture>; 4]> {
        (self.planes.as_ref()).map(|planes| planes.each_ref().map(|plane| Arc::clone(&plane.0)))
    }
}

/// One texture of a result, shared by the channels, images and tables that hold it: one the
/// tables release is reused only once nothing else holds it.
#[derive(Clone, Debug)]
pub(crate) struct GpuPlane(Arc<wgpu::Texture>);

impl GpuPlane {
    pub(crate) fn texture(&self) -> &wgpu::Texture {
        &self.0
    }

    /// The texture itself, for a plane nothing else holds to go back to the free planes.
    pub(crate) fn into_texture(self) -> Arc<wgpu::Texture> {
        self.0
    }

    pub(crate) fn ptr_eq(a: &GpuPlane, b: &GpuPlane) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }
}

/// The device was lost: nothing more runs on it, and evaluation needs a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLost;

impl fmt::Display for DeviceLost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the GPU device was lost")
    }
}

impl std::error::Error for DeviceLost {}

/// Runs the callbacks of the device's completed work without waiting for any. Fails if the
/// device is lost.
pub(crate) fn poll_device(device: &wgpu::Device) -> Result<(), DeviceLost> {
    // wgpu 30 panics rather than returning an error when the driver reports the device lost
    // during a poll, because `WaitIdleError::Device` has no `PollError`. The panic is raised
    // after wgpu has released its locks and run the device's lost callback, so catching it
    // leaves wgpu usable and the loss already reported.
    match std::panic::catch_unwind(AssertUnwindSafe(|| device.poll(wgpu::PollType::Poll))) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(_)) | Err(_) => Err(DeviceLost),
    }
}

/// A request recorded on one generation and not yet submitted: [`GpuEvaluation::submit`]
/// submits it and retains its results, and dropping it submits and retains nothing. It is
/// submitted on the thread that recorded it: the validation scope that decides whether its
/// results are kept belongs to the thread.
#[derive(Debug)]
pub struct Recorded {
    origin: ResultKey,
    encoder: wgpu::CommandEncoder,
    image: GpuImage,
    to_retain: Vec<GpuRetained>,
    validation: wgpu::ErrorScopeGuard,
}

impl Recorded {
    pub fn image(&self) -> &GpuImage {
        &self.image
    }

    /// The request's encoder, for a test to record what wgpu rejects into its submission.
    #[cfg(test)]
    pub(crate) fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.encoder
    }
}

impl Evaluator {
    /// The image a key names, computed on the GPU of `gpu`, its failure, or `None` if `stop`
    /// returned true before it was done.
    ///
    /// The request is one submission: uploads of decoded Readers and every node's dispatches,
    /// submitted when the requested image has been recorded and returned without waiting for
    /// the GPU: whatever the queue runs after it sees its results. A request that stops or fails
    /// submits nothing and retains nothing on the GPU. Decoded Readers are retained in this
    /// evaluator's table, so that a new generation uploads them again without decoding.
    pub fn evaluate_on(
        &mut self,
        gpu: &mut GpuEvaluation,
        key: &ResultKey,
        stop: impl Fn() -> bool,
    ) -> Option<Result<GpuImage, EvalError>> {
        let recorded = self.record_on(gpu, key, stop)?;
        Some(recorded.and_then(|recorded| gpu.submit(recorded)))
    }

    /// Reads the files of the Readers a request on a GPU retaining `on_gpu` would upload, unless
    /// this evaluator retains them already, so that recording it decodes nothing. They are read
    /// together. `None` if `stop` returned true first. Fails as the first file that cannot be
    /// read.
    ///
    /// Like a request, it releases every retained result the key does not contain.
    pub fn read_for_gpu(
        &mut self,
        key: &ResultKey,
        on_gpu: &[ResultKey],
        stop: impl Fn() -> bool + Sync,
    ) -> Option<Result<(), EvalError>> {
        let steps = self.plan(key, on_gpu);
        let uploaded = |index: usize| {
            let key = &steps[index].key;
            on_gpu.iter().any(|held| Arc::ptr_eq(&held.0, &key.0))
        };
        let (needed, _) = needs(&steps, uploaded);
        drop(self.release_except(&steps));
        let readers: Vec<usize> = (0..steps.len())
            .filter(|&index| needed[index] && steps[index].retained.is_none() && !uploaded(index))
            .filter(|&index| matches!(*steps[index].key.0, Recipe::Reader { .. }))
            .collect();
        if !readers.is_empty() && stop() {
            return None;
        }
        for (&index, read) in readers.iter().zip(read_files(&steps, &readers, &stop)) {
            match read {
                Ok(Some(image)) => self.retain_read(&steps[index].key, &image),
                Ok(None) => return None,
                Err(error) => return Some(Err(error)),
            }
        }
        Some(Ok(()))
    }

    /// Records the image a key names on the GPU of `gpu`, as [`Evaluator::evaluate_on`] computes
    /// it, without submitting it.
    ///
    /// If the GPU has no memory for the request, this releases every retained GPU result but
    /// those the request reads and what they were computed from, Reader uploads excepted, waits
    /// without blocking for the GPU to free them, and records the request again, once. This is
    /// the one place that decides a request's evaluation does not fit.
    pub fn record_on(
        &mut self,
        gpu: &mut GpuEvaluation,
        key: &ResultKey,
        stop: impl Fn() -> bool,
    ) -> Option<Result<Recorded, EvalError>> {
        let lost = || EvalError::GpuLost {
            origin: key.clone(),
        };
        if gpu.check_lost().is_err() {
            return Some(Err(lost()));
        }
        match self.record_attempt(gpu, key, &stop)? {
            Err(EvalError::OutOfGpuMemory { .. }) => {}
            recorded => return Some(recorded),
        }
        match gpu.wait_until_idle(&stop) {
            Ok(true) => self.record_attempt(gpu, key, &stop),
            Ok(false) => None,
            Err(DeviceLost) => Some(Err(lost())),
        }
    }

    /// Records the request once, or fails, out of GPU memory, having released every retained
    /// GPU result but those the request reads and their ancestors other than Readers.
    ///
    /// An image the table does not retain is freed once its last reader is recorded, so that
    /// later nodes of the request write its planes rather than new ones.
    fn record_attempt(
        &mut self,
        gpu: &mut GpuEvaluation,
        key: &ResultKey,
        stop: impl Fn() -> bool,
    ) -> Option<Result<Recorded, EvalError>> {
        // Popped in reverse on every return. A creation that fails out of memory makes an
        // invalid object, and recording with it a validation error, which then means nothing.
        let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let gpu_keys = gpu.retained_keys();
        let steps = self.plan(key, &gpu_keys);
        let held: Vec<Option<GpuImage>> = steps.iter().map(|step| gpu.find(&step.key)).collect();
        let (needed, mut uses) = needs(&steps, |index| held[index].is_some());
        let keys: Vec<&ResultKey> = steps.iter().map(|step| &step.key).collect();
        // The CPU table keeps what the request contains, its decoded Readers; nothing it
        // releases serves a GPU request.
        drop(self.release_except(&steps));
        let mut released = gpu.release_except(&keys);
        let mut retained_bytes = gpu.retained_bytes();
        let read: Vec<usize> = (0..steps.len())
            .filter(|&index| needed[index] && held[index].is_some())
            .collect();
        let mut kept: Vec<bool> = held.iter().map(Option::is_some).collect();
        let mut to_retain = Vec::new();
        let mut images: Vec<Option<GpuImage>> = held;
        let mut encoder = (gpu.device).create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("evaluation"),
        });
        for (index, step) in steps.iter().enumerate() {
            if !needed[index] || images[index].is_some() {
                continue;
            }
            if stop() {
                return None;
            }
            let inputs: Vec<&GpuImage> = (step.inputs.iter())
                .map(|&input| images[input].as_ref().expect("inputs come first"))
                .collect();
            // As on the CPU: the first connected input, or the empty image.
            let empty = GpuImage::empty();
            let source = inputs.first().copied().unwrap_or(&empty);
            let operation = || match &*step.key.0 {
                Recipe::Reader { .. } => {
                    let decoded = match &step.retained {
                        Some(image) => image.clone(),
                        // Only what the CPU table could not retain is read here, in the GPU
                        // phase, and not stopped: recording stops between nodes.
                        None => (self.read_and_retain(&step.key, &|| false)?)
                            .expect("a read that is never stopped finishes"),
                    };
                    gpu.upload(&mut encoder, &step.key, &decoded, &mut released)
                }
                Recipe::Operation { kind, values, .. } => match kind {
                    NodeKind::Reader => unreachable!("a Reader's recipe is its file"),
                    NodeKind::TimeOffset | NodeKind::FrameHold | NodeKind::Writer => {
                        unreachable!("its key is its source's: it has no recipe")
                    }
                    NodeKind::Exposure => Ok(pointwise::record(
                        gpu,
                        &mut encoder,
                        source,
                        &exposure::maps(values),
                        &mut released,
                    )),
                    NodeKind::Saturation => Ok(pointwise::record(
                        gpu,
                        &mut encoder,
                        source,
                        &saturation::maps(values),
                        &mut released,
                    )),
                    NodeKind::Grade => {
                        let maps = grade::maps(values);
                        let linear = pointwise::record(
                            gpu,
                            &mut encoder,
                            source,
                            &maps.linear,
                            &mut released,
                        );
                        Ok(pointwise::record(
                            gpu,
                            &mut encoder,
                            &linear,
                            &maps.gamma,
                            &mut released,
                        ))
                    }
                    NodeKind::Premult => Ok(pointwise::record(
                        gpu,
                        &mut encoder,
                        source,
                        &premult::MAPS,
                        &mut released,
                    )),
                    NodeKind::Unpremult => Ok(pointwise::record(
                        gpu,
                        &mut encoder,
                        source,
                        &unpremult::MAPS,
                        &mut released,
                    )),
                    NodeKind::Merge => {
                        merge::record(gpu, &mut encoder, &step.key, &inputs, values, &mut released)
                    }
                    NodeKind::Blur => {
                        blur::record(gpu, &mut encoder, &step.key, source, values, &mut released)
                    }
                },
            };
            // As on the CPU, a panic fails the node instead of ending the worker; the request
            // submits nothing.
            let image = match std::panic::catch_unwind(AssertUnwindSafe(operation)) {
                Ok(Ok(image)) => image,
                Ok(Err(error)) => return Some(Err(error)),
                Err(_) => {
                    return Some(Err(EvalError::Panicked {
                        origin: step.key.clone(),
                    }));
                }
            };
            // The CPU table's rule: a result only with its inputs, under the cap.
            if step.inputs.iter().all(|&input| kept[input]) {
                let held: Vec<&GpuPlane> = (inputs.iter())
                    .flat_map(|input| input.planes.iter().flatten())
                    .collect();
                let own = (image.planes.iter().flatten())
                    .filter(|plane| !held.iter().any(|other| GpuPlane::ptr_eq(other, plane)));
                let added = distinct_texture_bytes(own);
                if retained_bytes + added <= gpu.cap {
                    retained_bytes += added;
                    to_retain.push(GpuRetained {
                        key: step.key.clone(),
                        image: image.clone(),
                    });
                    kept[index] = true;
                }
            }
            for &input in &step.inputs {
                uses[input] -= 1;
                if uses[input] == 0
                    && let Some(input) = images[input].take()
                {
                    // Planes the table or the node's own image holds stay held.
                    for plane in distinct(input.planes.into_iter().flatten()) {
                        if Arc::strong_count(&plane.0) == 1 {
                            released.keep(plane.0);
                        }
                    }
                }
            }
            images[index] = Some(image);
        }
        let image = images.pop().flatten().expect("the requested image");
        let short = pollster::block_on(out_of_memory.pop()).is_some();
        #[cfg(test)]
        let short = short | gpu.shortage.refuses(&released.made);
        if short {
            drop((encoder, image, images, to_retain, released));
            // Everything else, not just enough: the allocator returns memory to the driver only
            // when a whole block of it empties, so releasing a few results may free nothing.
            // What a kept result was computed from stays, or the retry's plan, finding it gone,
            // would compute the chain anew; a Reader's key stays in the CPU table, with its
            // decoded image.
            let mut keep: Vec<bool> = (0..steps.len())
                .map(|index| read.contains(&index))
                .collect();
            for index in (0..steps.len()).rev() {
                if keep[index] {
                    for &input in &steps[index].inputs {
                        keep[input] |= !matches!(*steps[input].key.0, Recipe::Reader { .. });
                    }
                }
            }
            let keep: Vec<&ResultKey> = (steps.iter().zip(&keep))
                .filter_map(|(step, &keep)| keep.then_some(&step.key))
                .collect();
            drop(gpu.release_except(&keep));
            return Some(Err(EvalError::OutOfGpuMemory {
                origin: key.clone(),
            }));
        }
        Some(Ok(Recorded {
            origin: key.clone(),
            encoder,
            image,
            to_retain,
            validation,
        }))
    }

    /// Reads a Reader's file and retains the decoded image in this evaluator's table, under its
    /// cap, for the GPU table's uploads to come from. `Ok(None)` if `stop` returned true first.
    fn read_and_retain(
        &mut self,
        key: &ResultKey,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Image>, EvalError> {
        let Some(image) = read_file(key, stop)? else {
            return Ok(None);
        };
        self.retain_read(key, &image);
        Ok(Some(image))
    }

    /// Retains a Reader's image read for the GPU table, under this evaluator's cap.
    fn retain_read(&mut self, key: &ResultKey, image: &Image) {
        let added = distinct_bytes(image.planes().iter());
        if self.retained_bytes() + added <= self.cap {
            self.retained.push(Retained {
                key: key.clone(),
                image: image.clone(),
            });
        }
    }
}

#[cfg(test)]
mod tests;
