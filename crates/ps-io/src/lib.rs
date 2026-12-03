//! Image import/export. TIFF, PNG and JPEG go through the `image` crate (float and tagged TIFF
//! through `tiff`); FITS is read and written in-house.

mod meta;
pub mod video;

pub use meta::{Metadata, SOFTWARE};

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
    if let Some(img) = float_grey_tiff(&bytes) {
        return Ok(img);
    }
    let dynamic = image::load_from_memory(&bytes)?;
    Ok(from_dynamic(dynamic))
}

fn is_fits(path: &Path, bytes: &[u8]) -> bool {
    let ext = extension(path);
    matches!(ext.as_str(), "fit" | "fits" | "fts") || bytes.starts_with(b"SIMPLE  =")
}

/// Un TIFF in scala di grigi in virgola mobile, che il crate `image` non sa leggere (quello a
/// colori sì). `None` per ogni altro file, o se la lettura non riesce: ci prova poi `image`, che
/// dà l'errore.
fn float_grey_tiff(bytes: &[u8]) -> Option<Image> {
    use tiff::decoder::{Decoder, DecodingResult, Limits};
    if !(bytes.starts_with(b"II") || bytes.starts_with(b"MM")) {
        return None;
    }
    let mut decoder = Decoder::new(std::io::Cursor::new(bytes)).ok()?;
    if !matches!(decoder.colortype().ok()?, tiff::ColorType::Gray(32 | 64)) {
        return None;
    }
    let (w, h) = decoder.dimensions().ok()?;
    // Un'intestazione assurda non deve far allocare senza limite.
    let mut limits = Limits::default();
    limits.decoding_buffer_size = 1 << 31;
    limits.intermediate_buffer_size = 1 << 31;
    let mut decoder = decoder.with_limits(limits);
    let plane: Vec<f32> = match decoder.read_image().ok()? {
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        _ => return None,
    };
    if plane.len() != w as usize * h as usize {
        return None;
    }
    Some(Image::new(w as usize, h as usize, ps_core::fits::normalise_float_planes(vec![plane]), 32))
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

/// Extensions written as FITS.
const FITS_EXTENSIONS: &[&str] = &["fit", "fits", "fts"];

/// Come scrivere un file, oltre a quel che dice la sua estensione.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SaveOptions {
    /// TIFF in virgola mobile a 32 bit invece che a 16 bit interi.
    pub float_tiff: bool,
    /// Da scrivere nel file (FITS, TIFF, PNG; il JPEG resta senza). `None`: niente.
    pub metadata: Option<Metadata>,
}

/// Save according to the file extension. PNG and TIFF are written at 16 bit, JPEG at 8 bit, FITS
/// at 32 bit floating point.
pub fn save(path: &Path, img: &Image) -> Result<(), IoError> {
    save_with(path, img, &SaveOptions::default())
}

/// [`save`] con il TIFF a 32 bit e i metadati, se richiesti.
pub fn save_with(path: &Path, img: &Image, options: &SaveOptions) -> Result<(), IoError> {
    let metadata = options.metadata.as_ref();
    if FITS_EXTENSIONS.contains(&extension(path).as_str()) {
        let cards = metadata.map(Metadata::fits_cards).unwrap_or_default();
        return replacing(path, |temp| Ok(std::fs::write(temp, ps_core::fits::write(img, &cards))?));
    }
    let (w, h) = (img.width() as u32, img.height() as u32);
    let format = ImageFormat::from_path(path)?;
    if format == ImageFormat::Tiff && (options.float_tiff || metadata.is_some()) {
        let tags = metadata.map(Metadata::tiff_tags).unwrap_or_default();
        return replacing(path, |temp| write_tiff(temp, img, options.float_tiff, &tags));
    }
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
    replacing(path, |temp| match metadata {
        Some(m) if format == ImageFormat::Png => {
            let mut png = std::io::Cursor::new(Vec::new());
            dynamic.write_to(&mut png, format)?;
            Ok(std::fs::write(temp, m.add_to_png(png.get_ref()))?)
        }
        _ => Ok(dynamic.save_with_format(temp, format)?),
    })
}

/// Un TIFF non compresso, a 16 bit interi o a 32 in virgola mobile, con i campi di testo `tags`.
fn write_tiff(path: &Path, img: &Image, float: bool, tags: &[(tiff::tags::Tag, String)]) -> Result<(), IoError> {
    use tiff::encoder::colortype::{ColorType, Gray16, Gray32Float, RGB16, RGB32Float};
    use tiff::encoder::{TiffEncoder, TiffValue};

    fn write<C: ColorType>(path: &Path, size: (u32, u32), data: &[C::Inner], tags: &[(tiff::tags::Tag, String)]) -> Result<(), IoError>
    where
        [C::Inner]: TiffValue,
    {
        use std::io::Write;
        let fail = |e: tiff::TiffError| match e {
            tiff::TiffError::IoError(e) => IoError::Io(e),
            other => IoError::Unsupported(format!("TIFF: {other}")),
        };
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut encoder = TiffEncoder::new(&mut file).map_err(fail)?;
        let mut image = encoder.new_image::<C>(size.0, size.1).map_err(fail)?;
        for (tag, value) in tags {
            image.encoder().write_tag(*tag, value.as_str()).map_err(fail)?;
        }
        image.write_data(data).map_err(fail)?;
        // Un errore nell'ultimo blocco (disco pieno) non deve andare perso alla chiusura.
        Ok(file.flush()?)
    }

    let size = (img.width() as u32, img.height() as u32);
    if !float {
        let data = img.to_interleaved_u16();
        return if img.is_mono() { write::<Gray16>(path, size, &data, tags) } else { write::<RGB16>(path, size, &data, tags) };
    }
    // Stesso campo 0‥1 degli altri formati.
    let unit = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let n = img.width() * img.height();
    let data: Vec<f32> = (0..n).flat_map(|i| img.channels().iter().map(move |c| unit(c[i]))).collect();
    if img.is_mono() { write::<Gray32Float>(path, size, &data, tags) } else { write::<RGB32Float>(path, size, &data, tags) }
}

/// Written beside the target and renamed over it: a failure half-way (disk full, power cut)
/// leaves any existing file intact instead of a truncated one.
fn replacing(path: &Path, write: impl FnOnce(&Path) -> Result<(), IoError>) -> Result<(), IoError> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let temp = path.with_file_name(format!(".{name}.part"));
    let written = write(&temp).and_then(|()| Ok(std::fs::rename(&temp, path)?));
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

#[cfg(test)]
mod tests_esportazione {
    use super::*;
    use ps_core::capture::{self, Body, Moment};

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ps_io_export_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// Campioni che a 16 bit non si potrebbero scrivere esattamente.
    fn picture(planes: usize) -> Image {
        let (w, h) = (31, 17);
        let channels = (0..planes).map(|c| (0..w * h).map(|i| (i * planes + c) as f32 / (w * h * planes) as f32 + 1.0e-7).collect()).collect();
        Image::new(w, h, channels, 16)
    }

    fn metadata() -> Metadata {
        Metadata {
            time: Some(Moment { year: 2026, month: 9, day: 19, hour: 22, minute: 15, second: 24.0 }),
            object: Some("Jupiter".into()),
            telescope: Some("Newton 150/750".into()),
            instrument: Some("ZWO ASI462MC".into()),
            filter: Some("RGB".into()),
            observer: Some("Niccolò".into()),
            focal_mm: Some(1875.0),
            aperture_mm: Some(150.0),
            pixel_um: Some(2.9),
            arcsec_per_px: Some(0.319),
        }
    }

    #[test]
    fn fits_and_float_tiff_keep_every_sample() {
        for planes in [1, 3] {
            let img = picture(planes);
            for (name, float_tiff) in [("exact.fits", false), ("exact.fit", false), ("exact.tif", true)] {
                for metadata in [None, Some(metadata())] {
                    let path = temp(&format!("{planes}-{}-{name}", metadata.is_some()));
                    save_with(&path, &img, &SaveOptions { float_tiff, metadata }).unwrap();
                    let back = load(&path).unwrap();
                    let _ = std::fs::remove_file(&path);
                    assert_eq!((back.width(), back.height(), back.source_bit_depth), (31, 17, 32), "{name}");
                    assert_eq!(back.channels(), img.channels(), "{name}");
                }
            }
        }
        // Anche `save`, senza opzioni, scrive il FITS.
        let path = temp("plain.fits");
        save(&path, &picture(1)).unwrap();
        assert_eq!(load(&path).unwrap().channels(), picture(1).channels());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sixteen_bit_pixels_do_not_depend_on_the_metadata() {
        for planes in [1, 3] {
            for name in ["m.tif", "m.png", "m.jpg"] {
                let (plain, tagged) = (temp(&format!("{planes}-plain-{name}")), temp(&format!("{planes}-tagged-{name}")));
                save(&plain, &picture(planes)).unwrap();
                save_with(&tagged, &picture(planes), &SaveOptions { float_tiff: false, metadata: Some(metadata()) }).unwrap();
                let (a, b) = (load(&plain).unwrap(), load(&tagged).unwrap());
                let _ = (std::fs::remove_file(&plain), std::fs::remove_file(&tagged));
                assert_eq!(a.source_bit_depth, b.source_bit_depth, "{name}");
                assert_eq!(a.channels(), b.channels(), "{name}");
            }
        }
    }

    #[test]
    fn fits_header_holds_the_metadata_and_is_read_back() {
        let path = temp("meta.fits");
        save_with(&path, &picture(3), &SaveOptions { float_tiff: false, metadata: Some(metadata()) }).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let header = String::from_utf8_lossy(&bytes[..2880]).into_owned();
        let value = |key: &str| {
            let card = header.as_bytes().chunks(80).map(|c| std::str::from_utf8(c).unwrap()).find(|c| c.starts_with(&format!("{key:<8}= ")));
            ps_core::fits::string_value(&card.unwrap_or_else(|| panic!("manca {key}"))[10..])
        };
        assert_eq!(value("DATE-OBS"), "2026-09-19T22:15:24");
        assert_eq!(value("TIMESYS"), "UTC");
        assert_eq!(value("OBJECT"), "Jupiter");
        assert_eq!(value("TELESCOP"), "Newton 150/750");
        assert_eq!(value("INSTRUME"), "ZWO ASI462MC");
        assert_eq!(value("FILTER"), "RGB");
        assert_eq!(value("OBSERVER"), "Niccolo");
        assert_eq!(value("FOCALLEN"), "1875.0");
        assert_eq!(value("APERTURE"), "150.0");
        assert_eq!(value("XPIXSZ"), "2.9");
        assert_eq!(value("SCALE"), "0.319");
        assert_eq!(value("SWCREATE"), SOFTWARE);
        assert_eq!(value("CREATOR"), SOFTWARE);
        // Riaprendo il file, l'app ritrova da sé i dati della ripresa.
        let info = capture::from_header(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(info.body, Some(Body::Jupiter));
        assert_eq!(info.time, metadata().time);
        assert_eq!(info.telescope.as_deref(), Some("Newton 150/750"));
        assert_eq!(info.camera.as_deref(), Some("ZWO ASI462MC"));
        assert_eq!(info.filter.as_deref(), Some("RGB"));
    }

    #[test]
    fn unknown_values_are_left_out() {
        let path = temp("empty.fits");
        save_with(&path, &picture(1), &SaveOptions { float_tiff: false, metadata: Some(Metadata::default()) }).unwrap();
        let header = String::from_utf8_lossy(&std::fs::read(&path).unwrap()[..2880]).into_owned();
        let _ = std::fs::remove_file(&path);
        assert!(header.contains("SWCREATE="));
        for key in ["DATE-OBS", "OBJECT", "TELESCOP", "FOCALLEN", "SCALE", "OBSERVER", "TIMESYS"] {
            assert!(!header.contains(key), "{key}");
        }
    }

    #[test]
    fn tiff_tags_hold_the_metadata() {
        use tiff::tags::Tag;
        for float_tiff in [false, true] {
            let path = temp(&format!("tags-{float_tiff}.tif"));
            save_with(&path, &picture(3), &SaveOptions { float_tiff, metadata: Some(metadata()) }).unwrap();
            let mut decoder = tiff::decoder::Decoder::new(std::fs::File::open(&path).map(std::io::BufReader::new).unwrap()).unwrap();
            let mut tag = |t| decoder.get_tag_ascii_string(t).unwrap();
            assert_eq!(tag(Tag::DateTime), "2026:09:19 22:15:24");
            assert_eq!(tag(Tag::Software), SOFTWARE);
            assert_eq!(tag(Tag::ImageDescription), "Jupiter, 2026-09-19 22:15:24 UT, Newton 150/750 + ZWO ASI462MC, filter RGB");
            assert_eq!(tag(Tag::Artist), "Niccolo");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn png_text_chunks_hold_the_metadata() {
        let path = temp("tags.png");
        save_with(&path, &picture(3), &SaveOptions { float_tiff: false, metadata: Some(metadata()) }).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        // Il decodificatore controlla anche i CRC dei blocchi aggiunti.
        assert!(load(&path).is_ok());
        let _ = std::fs::remove_file(&path);
        let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
        assert!(has(format!("tEXtSoftware\0{SOFTWARE}").as_bytes()));
        assert!(has(b"tEXtAuthor\0Niccol\xf2"), "testo in Latin-1");
        assert!(has(b"tEXtDescription\0Jupiter, 2026-09-19 22:15:24 UT"));
        assert!(has(b"tEXtCreation Time\x002026-09-19T22:15:24"));
    }
}
