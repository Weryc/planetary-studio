//! Image import/export. TIFF, PNG and JPEG go through the `image` crate; FITS is read in-house.

pub mod video;

use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, Rgb};
use ps_core::Image;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("decode error: {0}")]
    Decode(#[from] image::ImageError),
    #[error("malformed file: {0}")]
    Malformed(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

/// Extensions accepted by the open dialog.
pub const READ_EXTENSIONS: &[&str] = &["tif", "tiff", "png", "jpg", "jpeg", "fit", "fits", "fts"];

pub fn load(path: &Path) -> Result<Image, IoError> {
    let bytes = std::fs::read(path)?;
    if is_fits(path, &bytes) {
        return ps_core::fits::read(&bytes, ps_core::fits::Scaling::Normalise).map_err(IoError::Malformed);
    }
    let dynamic = image::load_from_memory(&bytes)?;
    Ok(from_dynamic(dynamic))
}

fn is_fits(path: &Path, bytes: &[u8]) -> bool {
    let ext = extension(path);
    matches!(ext.as_str(), "fit" | "fits" | "fts") || bytes.starts_with(b"SIMPLE  =")
}

fn from_dynamic(img: DynamicImage) -> Image {
    let color = img.color();
    let bit_depth = (color.bits_per_pixel() / color.channel_count() as u16) as u8;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let planes = match direct_planes(&img) {
        Some(planes) => planes,
        None if color.has_color() => planes_of(img.into_rgb32f().as_raw(), 3, |v| v),
        None => vec![img.to_luma32f().into_raw()],
    };
    // Un TIFF in virgola mobile può avere NaN (che avvelenerebbero ogni passo in frequenza) o
    // valori fuori da 0‥1 (alcuni programmi salvano 0‥65535): trattato come un FITS a 32 bit.
    // I formati interi sono già in 0‥1.
    let planes = if bit_depth == 32 { ps_core::fits::normalise_float_planes(planes) } else { planes };
    Image::new(w, h, planes, bit_depth)
}

/// I casi interi comuni (RGB e grigio a 8 e 16 bit) direttamente dai campioni e in parallelo,
/// con la conversione del crate `image` ((v / MAX).clamp(0, 1)): stesso risultato di
/// `into_rgb32f` / `to_luma32f`, che convertono e poi vanno separati in piani su un solo thread.
fn direct_planes(img: &DynamicImage) -> Option<Vec<Vec<f32>>> {
    let unit16 = |v: u16| (v as f32 / u16::MAX as f32).clamp(0.0, 1.0);
    let unit8 = |v: u8| (v as f32 / u8::MAX as f32).clamp(0.0, 1.0);
    match img {
        DynamicImage::ImageRgb16(b) => Some(planes_of(b.as_raw(), 3, unit16)),
        DynamicImage::ImageRgb8(b) => Some(planes_of(b.as_raw(), 3, unit8)),
        DynamicImage::ImageLuma16(b) => Some(planes_of(b.as_raw(), 1, unit16)),
        DynamicImage::ImageLuma8(b) => Some(planes_of(b.as_raw(), 1, unit8)),
        _ => None,
    }
}

/// I `channels` piani di campioni interleaved `raw`, ciascuno convertito con `unit`.
fn planes_of<T: Copy + Sync>(raw: &[T], channels: usize, unit: impl Fn(T) -> f32 + Sync) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let n = raw.len() / channels;
    (0..channels).map(|k| (0..n).into_par_iter().map(|i| unit(raw[i * channels + k])).collect()).collect()
}

/// Save according to the file extension. PNG and TIFF are written at 16 bit, JPEG at 8 bit.
pub fn save(path: &Path, img: &Image) -> Result<(), IoError> {
    let (w, h) = (img.width() as u32, img.height() as u32);
    let format = ImageFormat::from_path(path)?;
    let dynamic = match format {
        ImageFormat::Png | ImageFormat::Tiff => {
            let data = img.to_interleaved_u16();
            if img.is_mono() {
                DynamicImage::ImageLuma16(ImageBuffer::<Luma<u16>, _>::from_raw(w, h, data).unwrap())
            } else {
                DynamicImage::ImageRgb16(ImageBuffer::<Rgb<u16>, _>::from_raw(w, h, data).unwrap())
            }
        }
        ImageFormat::Jpeg => {
            let rgba = img.to_rgba8();
            DynamicImage::ImageRgba8(ImageBuffer::from_raw(w, h, rgba).unwrap()).into_rgb8().into()
        }
        other => return Err(IoError::Unsupported(format!("export to {other:?}"))),
    };
    // Written beside the target and renamed over it: a failure half-way (disk full, power cut)
    // leaves any existing file intact instead of a truncated one.
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let temp = path.with_file_name(format!(".{name}.part"));
    let written = dynamic.save_with_format(&temp, format).map_err(IoError::from).and_then(|()| std::fs::rename(&temp, path).map_err(IoError::from));
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

fn extension(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ps_io_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn png_and_tiff_round_trip_at_16_bit() {
        let img = Image::new(3, 2, vec![vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.1], vec![1.0; 6], vec![0.3; 6]], 16);
        for name in ["rt.png", "rt.tif"] {
            let path = temp(name);
            save(&path, &img).unwrap();
            let back = load(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!((back.width(), back.height(), back.source_bit_depth), (3, 2, 16));
            for (a, b) in img.channels().iter().flatten().zip(back.channels().iter().flatten()) {
                assert!((a - b).abs() < 1.0 / 65535.0, "{name}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn float_tiff_is_sanitised_like_fits() {
        // Un TIFF a 32 bit in virgola mobile con un NaN e valori 0‥65535.
        let data = vec![f32::NAN, 0.0, 0.0, 65535.0, 65535.0, 65535.0, 32767.5, 0.0, 65535.0, 0.0, 0.0, 0.0];
        let buffer = ImageBuffer::<Rgb<f32>, _>::from_raw(2, 2, data).unwrap();
        let path = temp("float.tif");
        DynamicImage::ImageRgb32F(buffer).save_with_format(&path, ImageFormat::Tiff).unwrap();
        let img = load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(img.source_bit_depth, 32);
        assert!(img.channels().iter().flatten().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert_eq!(img.channels()[0][0], 0.0);
        assert_eq!(img.channels()[0][1], 1.0);
        assert!((img.channels()[0][2] - 0.5).abs() < 1e-6);
    }
}

#[cfg(test)]
mod tests_conversione {
    use super::*;

    /// La conversione di prima, sempre attraverso il crate `image`.
    fn old_from_dynamic(img: DynamicImage) -> Image {
        let color = img.color();
        let bit_depth = (color.bits_per_pixel() / color.channel_count() as u16) as u8;
        let (w, h) = (img.width() as usize, img.height() as usize);
        if color.has_color() {
            let rgb = img.into_rgb32f();
            let mut planes: Vec<Vec<f32>> = (0..3).map(|_| Vec::with_capacity(w * h)).collect();
            for px in rgb.pixels() {
                for (plane, &v) in planes.iter_mut().zip(px.0.iter()) {
                    plane.push(v);
                }
            }
            Image::new(w, h, planes, bit_depth)
        } else {
            Image::new(w, h, vec![img.to_luma32f().into_raw()], bit_depth)
        }
    }

    #[test]
    fn direct_conversion_matches_image_crate() {
        let (w, h) = (37u32, 23u32);
        let n = (w * h) as usize;
        let s16: Vec<u16> = (0..3 * n).map(|i| (i * 2654435761usize % 65536) as u16).collect();
        let s8: Vec<u8> = s16.iter().map(|v| (v >> 8) as u8).collect();
        let cases = [
            DynamicImage::ImageRgb16(ImageBuffer::from_raw(w, h, s16.clone()).unwrap()),
            DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, s8.clone()).unwrap()),
            DynamicImage::ImageLuma16(ImageBuffer::from_raw(w, h, s16[..n].to_vec()).unwrap()),
            DynamicImage::ImageLuma8(ImageBuffer::from_raw(w, h, s8[..n].to_vec()).unwrap()),
            DynamicImage::ImageRgba16(ImageBuffer::from_raw(w, h, s16.iter().chain(&s16[..n]).copied().collect()).unwrap()),
            DynamicImage::ImageRgb32F(ImageBuffer::from_raw(w, h, s16.iter().map(|&v| v as f32 / 65535.0).collect()).unwrap()),
        ];
        for img in cases {
            let (new, old) = (from_dynamic(img.clone()), old_from_dynamic(img));
            assert_eq!((new.width(), new.height(), new.source_bit_depth), (old.width(), old.height(), old.source_bit_depth));
            assert_eq!(new.channels(), old.channels());
        }
    }
}
