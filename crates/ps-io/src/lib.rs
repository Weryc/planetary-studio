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
    let planes = if color.has_color() {
        let rgb = img.into_rgb32f();
        let mut planes: Vec<Vec<f32>> = (0..3).map(|_| Vec::with_capacity(w * h)).collect();
        for px in rgb.pixels() {
            for (plane, &v) in planes.iter_mut().zip(px.0.iter()) {
                plane.push(v);
            }
        }
        planes
    } else {
        vec![img.to_luma32f().into_raw()]
    };
    // Un TIFF in virgola mobile può avere NaN (che avvelenerebbero ogni passo in frequenza) o
    // valori fuori da 0‥1 (alcuni programmi salvano 0‥65535): trattato come un FITS a 32 bit.
    // I formati interi sono già in 0‥1.
    let planes = if bit_depth == 32 { ps_core::fits::normalise_float_planes(planes) } else { planes };
    Image::new(w, h, planes, bit_depth)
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
