use std::io::Cursor;

use super::*;
use crate::read::read_from;

fn window(x: i32, y: i32, width: u32, height: u32) -> Window {
    Window {
        x,
        y,
        width,
        height,
    }
}

/// An image whose every value differs, each channel's from the others'.
fn image(display: Window, data: Window) -> Image {
    let area = data.area() as usize;
    let planes = std::array::from_fn(|channel| {
        Plane::from(
            (0..area)
                .map(|index| channel as f32 + index as f32 / 8.0 - 1.0)
                .collect::<Vec<_>>(),
        )
    });
    Image::new(display, data, planes, Vec::new())
}

fn encode(image: &Image, rate: f64) -> (Vec<u8>, Encoded) {
    let mut bytes = Vec::new();
    let encoded = encode_exr(image, rate, Cursor::new(&mut bytes), &|| false)
        .expect("the image encodes")
        .expect("not stopped");
    (bytes, encoded)
}

fn decode(bytes: &[u8]) -> Image {
    read_from(Cursor::new(bytes), &|| false)
        .expect("the file reads")
        .expect("not stopped")
}

fn rounded_to_half(plane: &Plane) -> Vec<f32> {
    plane
        .iter()
        .map(|&value| f16::from_f32(value).to_f32())
        .collect()
}

#[test]
fn an_image_reads_back_rounded_to_half_with_its_windows() {
    // Overscan on the left and top, cropped on the right and bottom, with a negative origin.
    let display = window(0, 0, 5, 4);
    let data = window(-2, 1, 6, 5);
    let image = image(display, data);

    let (bytes, encoded) = encode(&image, 24.0);
    let read = decode(&bytes);

    assert_eq!(encoded.beyond_half, 0);
    assert_eq!(read.display_window(), display);
    assert_eq!(read.data_window(), data);
    for channel in Channel::ALL {
        assert_eq!(
            read.plane(channel)[..],
            rounded_to_half(image.plane(channel))[..],
            "{channel:?}"
        );
    }
}

#[test]
fn the_header_states_the_fixed_encoding_and_the_rate() {
    let image = image(window(0, 0, 4, 3), window(0, 0, 4, 3));

    let (bytes, _) = encode(&image, 23.976);
    let meta = MetaData::read_from_buffered(Cursor::new(&bytes), true).expect("headers read");

    let [header] = meta.headers.as_slice() else {
        panic!("one part")
    };
    assert_eq!(header.compression, Compression::ZIP1);
    assert_eq!(header.blocks, BlockDescription::ScanLines);
    assert_eq!(header.line_order, LineOrder::Increasing);
    let channels: Vec<_> = (header.channels.list.iter())
        .map(|channel| (channel.name.to_string(), channel.sample_type))
        .collect();
    assert_eq!(
        channels,
        ["A", "B", "G", "R"].map(|name| (name.to_owned(), SampleType::F16))
    );
    let attributes = &header.own_attributes;
    assert_eq!(attributes.frames_per_second, Some((24000, 1001)));
    assert_eq!(
        attributes.software_name.as_ref().map(Text::to_string),
        Some("OpenCompositor".to_owned())
    );
    assert_eq!(attributes.layer_name, None);
}

#[test]
fn rates_are_written_as_their_closest_fraction_and_ntsc_rates_exactly() {
    assert_eq!(frames_per_second(24.0), (24, 1));
    assert_eq!(frames_per_second(25.0), (25, 1));
    assert_eq!(frames_per_second(12.5), (25, 2));
    assert_eq!(frames_per_second(23.976), (24000, 1001));
    assert_eq!(frames_per_second(29.97), (30000, 1001));
    assert_eq!(frames_per_second(59.94), (60000, 1001));
    // A rate no fraction up to 1001 holds.
    assert_eq!(frames_per_second(std::f64::consts::PI), (355, 113));
}

#[test]
fn an_image_without_pixels_writes_one_transparent_pixel_at_the_display_bottom_left() {
    let display = window(3, 0, 4, 3);
    let image = Image::new(
        display,
        window(0, 0, 0, 0),
        [(); 4].map(|()| Plane::from(Vec::new())),
        Vec::new(),
    );

    let (bytes, _) = encode(&image, 24.0);
    let read = decode(&bytes);

    assert_eq!(read.display_window(), display);
    assert_eq!(read.data_window(), window(3, 0, 1, 1));
    for channel in Channel::ALL {
        assert_eq!(read.plane(channel)[..], [0.0], "{channel:?}");
    }
}

#[test]
fn an_empty_display_window_is_refused() {
    let empty = window(0, 0, 0, 0);
    let image = Image::new(
        empty,
        empty,
        [(); 4].map(|()| Plane::from(Vec::new())),
        Vec::new(),
    );

    let encoded = encode_exr(&image, 24.0, Cursor::new(Vec::new()), &|| false);

    assert!(
        matches!(&encoded, Err(EncodeError::Encode(_))),
        "{encoded:?}"
    );
}

#[test]
fn finite_values_beyond_half_are_counted_as_they_become_infinities() {
    let values = [
        65504.0,
        // Rounds down to half's largest.
        65519.0,
        65520.0,
        -1.0e6,
        // Already beyond any range, so not counted.
        f32::INFINITY,
        f32::NAN,
    ];
    let data = window(0, 0, values.len() as u32, 1);
    let planes = [values.to_vec(), vec![0.0; 6], vec![0.0; 6], vec![1.0; 6]].map(Plane::from);
    let image = Image::new(data, data, planes, Vec::new());

    let (bytes, encoded) = encode(&image, 24.0);
    let read = decode(&bytes);

    assert_eq!(encoded.beyond_half, 2);
    let red = read.plane(Channel::R);
    assert_eq!(
        red[..4],
        [65504.0, 65504.0, f32::INFINITY, f32::NEG_INFINITY]
    );
    assert!(red[5].is_nan());
}

#[test]
fn an_encode_asks_whether_to_stop_before_each_line_and_can_stop_part_way() {
    let lines = 64;
    let data = window(0, 0, 4, lines);
    let image = image(data, data);

    let asked = AtomicUsize::new(0);
    let never = || {
        asked.fetch_add(1, Ordering::Relaxed);
        false
    };
    let encoded = encode_exr(&image, 24.0, Cursor::new(Vec::new()), &never);
    assert!(matches!(encoded, Ok(Some(_))), "{encoded:?}");
    // Once per line, and once more by each thread that finds none left.
    assert!(asked.load(Ordering::Relaxed) > lines as usize);

    let asked = AtomicUsize::new(0);
    let part_way = || asked.fetch_add(1, Ordering::Relaxed) >= 8;
    let encoded = encode_exr(&image, 24.0, Cursor::new(Vec::new()), &part_way);
    assert!(matches!(encoded, Ok(None)), "{encoded:?}");
}
