//! Reading image files into [`Image`]s.

use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Seek};
use std::path::Path;

use crate::image::{Image, Window};

mod exr;
mod png;

/// The most pixels a file may declare. Allocating for a corrupt or hostile header's size would
/// abort the process, which no panic handler can catch, so readers check this before allocating.
///
/// 8192 × 8192 is the largest square that fits. At the limit an image holds 1 GiB as RGBA `f32`
/// on the host, and the viewer adds about 512 MiB each for its RGBA `f16` staging buffer and
/// texture: a stopgap that bounds one read, not a memory budget.
pub const MAX_PIXELS: u64 = 1 << 26;

/// Reads an EXR or PNG file, recognised by its signature rather than its name.
pub fn read_image(path: &Path) -> Result<Image, ReadError> {
    let read = read_image_until(path, &|| false)?;
    Ok(read.expect("a read that is never stopped finishes"))
}

/// Reads a file as [`read_image`] does, or `Ok(None)` if `stop` returned true first. An EXR's
/// decoder threads ask `stop` before taking each chunk of the file, so a read stops within a
/// chunk's reading and decompression; a PNG is read whole. Nothing partly read is kept.
pub(crate) fn read_image_until(
    path: &Path,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Image>, ReadError> {
    read_from(BufReader::new(File::open(path)?), stop)
}

pub(crate) fn read_from(
    mut file: impl BufRead + Seek + Send,
    stop: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Image>, ReadError> {
    let mut signature = [0; 8];
    if let Err(error) = file.read_exact(&mut signature) {
        return Err(match error.kind() {
            io::ErrorKind::UnexpectedEof => ReadError::UnknownFormat,
            _ => ReadError::Io(error),
        });
    }
    file.rewind()?;
    if signature.starts_with(&[0x76, 0x2f, 0x31, 0x01]) {
        exr::read(file, stop)
    } else if signature == *b"\x89PNG\r\n\x1a\n" {
        png::read(file).map(Some)
    } else {
        Err(ReadError::UnknownFormat)
    }
}

/// Refuses pixel storage over [`MAX_PIXELS`].
fn check_size(width: u64, height: u64) -> Result<(), ReadError> {
    match width.checked_mul(height) {
        Some(pixels) if pixels <= MAX_PIXELS => Ok(()),
        _ => Err(ReadError::TooLarge { width, height }),
    }
}

#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    UnknownFormat,
    TooLarge {
        width: u64,
        height: u64,
    },
    Refused(Refusal),
    /// The decoder's own message: the file is damaged or uses something it does not support.
    Decode(String),
}

impl From<io::Error> for ReadError {
    fn from(error: io::Error) -> ReadError {
        ReadError::Io(error)
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Io(error) => error.fmt(f),
            ReadError::UnknownFormat => f.write_str("not an EXR or PNG file"),
            ReadError::TooLarge { width, height } => write!(
                f,
                "declares {width} × {height} pixels, more than the limit of {MAX_PIXELS}"
            ),
            ReadError::Refused(refusal) => refusal.fmt(f),
            ReadError::Decode(message) => write!(f, "could not decode: {message}"),
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReadError::Io(error) => Some(error),
            _ => None,
        }
    }
}

/// A readable file whose contents would be shown wrongly as linear Rec.709 RGB, refused rather
/// than shown with a warning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    XyzPrimaries,
    PqTransfer,
    HlgTransfer,
    /// A PNG `cICP` transfer, by its H.273 number, that the reader has no curve for.
    Transfer(u8),
    LuminanceChroma,
    Deep,
    /// No part has channels named R, G and B. Every channel in the file, by part.
    NoRgb {
        channels: Vec<String>,
    },
    /// The part with R, G and B uses a compression we cannot decode, or any part uses one too
    /// new for `exr` to read the headers.
    Compression(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::XyzPrimaries => f.write_str("contains CIE XYZ, not RGB"),
            Refusal::PqTransfer => f.write_str("contains HDR video encoded with PQ"),
            Refusal::HlgTransfer => f.write_str("contains HDR video encoded with HLG"),
            Refusal::Transfer(transfer) => {
                write!(f, "uses cICP transfer {transfer}, which cannot be decoded")
            }
            Refusal::LuminanceChroma => f.write_str("contains luminance and chroma, not RGB"),
            Refusal::Deep => f.write_str("contains deep data"),
            Refusal::NoRgb { channels } => {
                write!(
                    f,
                    "has no R, G and B channels; contains {}",
                    channels.join(" ")
                )
            }
            Refusal::Compression(name) => write!(f, "uses {name} compression, not supported"),
        }
    }
}

/// A window from a decoder's position and size. A display window's size is not limited, as
/// nothing is stored for it, but its sides must fit a [`Window`].
fn window(x: i32, y: i32, width: usize, height: usize) -> Result<Window, ReadError> {
    match (u32::try_from(width), u32::try_from(height)) {
        (Ok(width), Ok(height)) => Ok(Window {
            x,
            y,
            width,
            height,
        }),
        _ => Err(ReadError::TooLarge {
            width: width as u64,
            height: height as u64,
        }),
    }
}

#[cfg(test)]
mod tests;
