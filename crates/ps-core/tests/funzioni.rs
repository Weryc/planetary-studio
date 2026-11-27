//! Test di correttezza delle funzioni del nucleo: invarianti degli algoritmi e casi limite
//! (bordi, immagini minuscole, file malformati) e regressioni dei bug corretti.

use ps_core::Image;
use ps_core::capture::Moment;
use ps_core::geometry::{self, Geometry};
use ps_core::wavelet::{self, ScaleMode, WaveletKernel, WaveletLayer, WaveletParams};

/// Piano deterministico con un po' di struttura e di rumore.
fn test_plane(w: usize, h: usize) -> Vec<f32> {
    let mut state: u32 = 12345;
    (0..w * h)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let disk = if (x - w as f32 / 2.0).hypot(y - h as f32 / 2.0) < w.min(h) as f32 / 3.0 { 0.6 } else { 0.05 };
            disk + 0.02 * ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5)
        })
        .collect()
}

// ---- date giuliane ----

#[test]
fn julian_round_trip() {
    let m = Moment { year: 2026, month: 8, day: 29, hour: 20, minute: 15, second: 30.0 };
    assert_eq!(Moment::from_julian(m.julian()), m);
}

#[test]
fn from_julian_carries_seconds_across_midnight() {
    // Un istante a meno di mezzo secondo dalla mezzanotte è la mezzanotte del giorno DOPO
    // (prima: 00:00 dello stesso giorno, un giorno indietro).
    let midnight = Moment { year: 2026, month: 3, day: 1, hour: 0, minute: 0, second: 0.0 };
    let just_before = Moment::from_julian(midnight.julian() - 0.2 / 86_400.0);
    assert_eq!(just_before, midnight);
    // E a fine anno.
    let new_year = Moment { year: 2027, month: 1, day: 1, hour: 0, minute: 0, second: 0.0 };
    assert_eq!(Moment::from_julian(new_year.julian() - 0.4 / 86_400.0), new_year);
}

#[test]
fn from_julian_carries_minutes() {
    let m = Moment { year: 2026, month: 8, day: 29, hour: 21, minute: 0, second: 0.0 };
    assert_eq!(Moment::from_julian(m.julian() - 0.3 / 86_400.0), m);
}

// ---- intestazioni e registri di acquisizione ----

#[test]
fn log_date_with_year_first_and_any_separator() {
    for date in ["2026-08-29", "2026.08.29", "2026/08/29"] {
        let info = ps_core::capture::from_log(&format!("Date={date}\nTime=20:15:30\n"));
        assert_eq!(info.time, Some(Moment { year: 2026, month: 8, day: 29, hour: 20, minute: 15, second: 30.0 }), "{date}");
    }
    // Giorno in testa resta giorno in testa.
    let info = ps_core::capture::from_log("Date=29.08.2026\n");
    assert_eq!(info.time.map(|t| (t.year, t.month, t.day)), Some((2026, 8, 29)));
}

#[test]
fn ser_header_time_ignores_datetime_kind_bits() {
    let dir = std::env::temp_dir().join(format!("ps_core_ser_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("capture.ser");
    let mut header = vec![0u8; 178];
    header[..14].copy_from_slice(b"LUCAM-RECORDER");
    // 2026-08-29 20:15:30 UT in tick .NET, con il `DateTimeKind::Utc` nei due bit alti.
    let unix: u64 = 1_788_034_530;
    let ticks = (unix + 62_135_596_800) * 10_000_000 | (1u64 << 62);
    header[170..178].copy_from_slice(&ticks.to_le_bytes());
    std::fs::write(&path, &header).unwrap();
    let info = ps_core::capture::from_header(&path).expect("a SER header");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(info.time, Some(Moment { year: 2026, month: 8, day: 29, hour: 20, minute: 15, second: 30.0 }));
}

// ---- FITS ----

fn fits_bytes(cards: &[&str], data: &[u8]) -> Vec<u8> {
    let mut header = String::new();
    for c in cards {
        header.push_str(&format!("{c:<80}"));
    }
    header.push_str(&format!("{:<80}", "END"));
    let mut bytes = header.into_bytes();
    bytes.resize(bytes.len().div_ceil(2880) * 2880, b' ');
    bytes.extend_from_slice(data);
    bytes.resize(bytes.len().div_ceil(2880) * 2880, 0);
    bytes
}

#[test]
fn fits_reads_16bit_unsigned_bottom_up() {
    // 2×2, BZERO 32768: il primo valore memorizzato è la riga in BASSO.
    let values: [u16; 4] = [0, 65535, 32768, 16384];
    let data: Vec<u8> = values.iter().flat_map(|&v| ((v as i32 - 32768) as i16).to_be_bytes()).collect();
    let bytes = fits_bytes(&["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    2", "NAXIS1  =                    2", "NAXIS2  =                    2", "BZERO   =                32768", "BSCALE  =                    1"], &data);
    let img = ps_core::fits::read(&bytes, ps_core::fits::Scaling::Normalise).unwrap();
    let p = &img.channels()[0];
    let expect = [32768.0 / 65535.0, 16384.0 / 65535.0, 0.0, 1.0];
    for (a, b) in p.iter().zip(expect) {
        assert!((a - b).abs() < 1e-6, "{p:?}");
    }
    assert_eq!(img.source_bit_depth, 16);
}

#[test]
fn fits_rejects_malformed_headers_without_panicking() {
    let base = ["SIMPLE  =                    T", "NAXIS   =                    2", "NAXIS1  =                    4", "NAXIS2  =                    4"];
    let read = |cards: &[&str]| ps_core::fits::read(&fits_bytes(cards, &[0u8; 64]), ps_core::fits::Scaling::Normalise);
    // BITPIX 0: campioni di 0 byte.
    assert!(read(&[&base[..], &["BITPIX  =                    0"]].concat()).is_err());
    // Larghezza zero.
    assert!(read(&["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    2", "NAXIS1  =                    0", "NAXIS2  =                    4"]).is_err());
    // Dimensioni che traboccano.
    assert!(read(&["SIMPLE  =                    T", "BITPIX  =                  -64", "NAXIS   =                    2", "NAXIS1  =  9223372036854775807", "NAXIS2  =  9223372036854775807"]).is_err());
    // Un carattere multibyte proprio sul confine della parola chiave.
    let mut bytes = fits_bytes(&[&base[..], &["BITPIX  =                    8"]].concat(), &[0u8; 16]);
    bytes[80 * 2 + 7] = 0xC3;
    bytes[80 * 2 + 8] = 0xA8;
    assert!(ps_core::fits::read(&bytes, ps_core::fits::Scaling::Normalise).is_err());
}

#[test]
fn float_planes_are_sanitised_and_stretched() {
    let planes = ps_core::fits::normalise_float_planes(vec![vec![f32::NAN, 0.0, 100.0, 50.0]]);
    assert_eq!(planes[0], vec![0.0, 0.0, 1.0, 0.5]);
    // Già in 0‥1: invariati.
    let planes = ps_core::fits::normalise_float_planes(vec![vec![0.25, 0.5], vec![0.0, 1.0], vec![0.75, 0.1]]);
    assert_eq!(planes, vec![vec![0.25, 0.5], vec![0.0, 1.0], vec![0.75, 0.1]]);
}

// ---- wavelet ----

fn neutral_params(scale_mode: ScaleMode, kernel: WaveletKernel) -> WaveletParams {
    WaveletParams { scale_mode, kernel, layers: vec![WaveletLayer::default(); 5], ..Default::default() }
}

#[test]
fn wavelet_neutral_recompose_is_identity() {
    let (w, h) = (64, 48);
    let plane = test_plane(w, h);
    for (mode, kernel) in [(ScaleMode::Free, WaveletKernel::B3Spline), (ScaleMode::Dyadic, WaveletKernel::B3Spline), (ScaleMode::Linear, WaveletKernel::Linear), (ScaleMode::Dyadic, WaveletKernel::Gaussian { sigma: 1.0 })] {
        let p = neutral_params(mode, kernel);
        let d = wavelet::decompose(&plane, w, h, &p, &|| false).unwrap();
        let out = wavelet::recompose(&d, &p);
        let worst = plane.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{mode:?} {kernel:?}: {worst}");
    }
}

#[test]
fn wavelet_handles_tiny_planes() {
    for (w, h) in [(1, 1), (1, 7), (7, 1), (3, 3)] {
        let plane = test_plane(w, h);
        let p = WaveletParams { layers: vec![WaveletLayer { gain: 1.0, denoise: 1.0, mult: 1.0 }; 4], edge_protection: 0.5, noise_adaptive: 1.0, ..Default::default() };
        let d = wavelet::decompose(&plane, w, h, &p, &|| false).unwrap();
        let out = wavelet::recompose(&d, &p);
        assert_eq!(out.len(), w * h);
        assert!(out.iter().all(|v| v.is_finite()), "{w}×{h}: {out:?}");
    }
}

#[test]
fn wavelet_noise_estimate_scales_with_noise() {
    let (w, h) = (128, 128);
    let noise = |amp: f32| {
        let mut s: u32 = 7;
        (0..w * h)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                0.5 + amp * ((s as f32 / u32::MAX as f32) - 0.5)
            })
            .collect::<Vec<f32>>()
    };
    let (a, b) = (wavelet::estimate_noise(&noise(0.01), w, h), wavelet::estimate_noise(&noise(0.04), w, h));
    // Rumore uniforme di ampiezza A: σ = A/√12.
    assert!((a - 0.01 / 12f32.sqrt()).abs() < 0.3 * a, "{a}");
    assert!((b / a - 4.0).abs() < 0.2, "{a} {b}");
}

// ---- geometria ----

fn geometries() -> Vec<Geometry> {
    let mut out = Vec::new();
    for q in 0..4 {
        for fh in [false, true] {
            for fv in [false, true] {
                for angle in [0.0, 7.5, -30.0] {
                    out.push(Geometry { quarter_turns: q, flip_horizontal: fh, flip_vertical: fv, angle });
                }
            }
        }
    }
    out
}

#[test]
fn geometry_unmap_inverts_map() {
    let (w, h) = (40, 25);
    for g in geometries() {
        for p in [[0.0, 0.0], [3.5, 20.25], [39.0, 1.0], [20.0, 12.5]] {
            let back = geometry::unmap_point(w, h, &g, geometry::map_point(w, h, &g, p));
            assert!((back[0] - p[0]).abs() < 1e-3 && (back[1] - p[1]).abs() < 1e-3, "{g:?} {p:?} → {back:?}");
        }
    }
}

#[test]
fn geometry_map_point_follows_apply() {
    // Un pixel acceso finisce dove dice `map_point` (solo le trasformazioni senza perdita).
    let (w, h) = (9, 5);
    for g in geometries().into_iter().filter(|g| g.angle == 0.0) {
        for (x, y) in [(0, 0), (8, 0), (2, 3), (8, 4)] {
            let mut plane = vec![0.0f32; w * h];
            plane[y * w + x] = 1.0;
            let out = geometry::apply(&Image::new(w, h, vec![plane], 16), &g);
            let found = out.channels()[0].iter().position(|&v| v == 1.0).unwrap();
            let p = geometry::map_point(w, h, &g, [x as f32 + 0.5, y as f32 + 0.5]);
            assert_eq!((found % out.width(), found / out.width()), (p[0] as usize, p[1] as usize), "{g:?} ({x}, {y})");
        }
    }
}

// ---- immagine ----

#[test]
fn mirror_extended_wraps_continuously() {
    let (w, h, pad) = (5, 4, 3);
    let plane: Vec<f32> = (0..w * h).map(|i| i as f32).collect();
    let img = Image::new(w, h, vec![plane.clone()], 16).mirror_extended(pad);
    let (ew, eh) = (img.width(), img.height());
    assert_eq!((ew, eh), (w + 2 * pad, h + 2 * pad));
    let e = &img.channels()[0];
    // L'originale in alto a sinistra.
    for y in 0..h {
        for x in 0..w {
            assert_eq!(e[y * ew + x], plane[y * w + x]);
        }
    }
    // Visto come periodico, l'ultima colonna confina con la prima: stesso valore.
    for y in 0..eh {
        assert_eq!(e[y * ew + ew - 1], e[y * ew]);
    }
    for x in 0..ew {
        assert_eq!(e[(eh - 1) * ew + x], e[x]);
    }
}

#[test]
fn downscaled_averages_blocks() {
    let plane: Vec<f32> = (0..5 * 3).map(|i| i as f32).collect();
    let small = Image::new(5, 3, vec![plane], 16).downscaled(2);
    assert_eq!((small.width(), small.height()), (2, 1));
    assert_eq!(small.channels()[0], vec![(0.0 + 1.0 + 5.0 + 6.0) / 4.0, (2.0 + 3.0 + 7.0 + 8.0) / 4.0]);
    // Fattore più grande dell'immagine: un pixel, la media di tutto.
    let one = Image::new(2, 2, vec![vec![0.0, 1.0, 2.0, 3.0]], 16).downscaled(8);
    assert_eq!(one.channels()[0], vec![1.5]);
}

#[test]
fn reflect_mirrors_without_repeating_the_edge() {
    use ps_core::conv::reflect;
    let got: Vec<usize> = (-4..8).map(|i| reflect(i, 4)).collect();
    assert_eq!(got, vec![2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]);
    assert_eq!(reflect(-5, 1), 0);
}

// ---- maschere e fusioni ----

#[test]
fn box_blur_keeps_constants_even_with_huge_radius() {
    for (w, h, r) in [(1, 1, 3), (3, 2, 10), (17, 9, 2)] {
        let out = ps_core::mask::gaussian_approx(&vec![0.7; w * h], w, h, r as f32);
        assert!(out.iter().all(|v| (v - 0.7).abs() < 1e-5), "{w}×{h} r{r}: {out:?}");
    }
}

#[test]
fn blend_modes_respect_the_mask() {
    use ps_core::blend::{BlendMode, composite};
    let base = Image::new(2, 1, vec![vec![0.2, 0.8], vec![0.4, 0.1], vec![0.6, 0.5]], 16);
    let layer = Image::new(2, 1, vec![vec![0.9, 0.3], vec![0.1, 0.7], vec![0.5, 0.2]], 16);
    for mode in BlendMode::ALL {
        let none = composite(&base, &layer, &[0.0, 0.0], mode);
        assert_eq!(none.channels(), base.channels(), "{mode:?} with an empty mask");
        let full = composite(&base, &layer, &[1.0, 1.0], mode);
        assert!(full.channels().iter().flatten().all(|v| (0.0..=1.0).contains(v)), "{mode:?}");
    }
    let full = composite(&base, &layer, &[1.0, 1.0], BlendMode::Normal);
    assert!(full.channels().iter().flatten().zip(layer.channels().iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-6));
}
