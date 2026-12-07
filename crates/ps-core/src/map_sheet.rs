//! La mappa cilindrica di una derotazione pronta da salvare: centrata sul meridiano centrale
//! all'istante di riferimento, longitudini crescenti verso sinistra (come scorrono sul disco),
//! con a richiesta la griglia di 30° in longitudine e latitudine, le longitudini scritte sotto,
//! la linea del meridiano centrale e in testa l'istante e il meridiano centrale (Giove: i
//! Sistemi II, quello della griglia, I e III; Saturno: III; Marte).
//!
//! Il verso del nord non si conosce (le riprese possono essere capovolte): le latitudini sono
//! scritte senza segno. Le riprese specchiate vengono raddrizzate (longitudini sempre crescenti
//! verso sinistra).

use crate::capture::{Body, Moment};
use crate::derotation::auto::map_system;
use crate::ephemeris::{self, System};
use crate::globe::PlanetMap;
use crate::image::Image;
use crate::overlay;
use crate::tr;

/// Che cosa mettere sul foglio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SheetOptions {
    /// Griglia, scritte e meridiano centrale (altrimenti la mappa nuda).
    pub grid: bool,
    /// Le longitudini mai viste riempite con la media della loro latitudine (altrimenti nere).
    pub fill_unseen: bool,
}

impl Default for SheetOptions {
    fn default() -> Self {
        SheetOptions { grid: true, fill_unseen: false }
    }
}

/// Passo della griglia, gradi.
const STEP: f64 = 30.0;
/// La mappa si fida del tutto da questa frazione della copertura massima in su.
const RIM: f32 = 0.15;

/// La mappa di `body` come foglio (vedi il modulo).
pub fn sheet(map: &PlanetMap, body: Body, opts: &SheetOptions) -> Image {
    let (w, h) = (map.width, map.height);
    // The map, fading out where it was seen only at the limb (there the light, divided out,
    // leaves a bright rim).
    let top_cover = map.coverage.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    let mut planes: Vec<Vec<f32>> = map
        .channels
        .iter()
        .enumerate()
        .map(|(c, plane)| {
            let level = map.shading.level(c);
            (0..w * h)
                .map(|i| {
                    let t = (map.coverage[i] / (RIM * top_cover)).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    let fill = if opts.fill_unseen { map.zonal[c][i / w] } else { 0.0 };
                    (t * plane[i] + (1.0 - t) * fill) * level
                })
                .collect()
        })
        .collect();
    if map.mirrored {
        for p in &mut planes {
            p.chunks_mut(w).for_each(|row| row.reverse());
        }
    }
    if !opts.grid {
        return Image::new(w, h, planes, 16);
    }
    // White for the lines and the text: the brightest of the map.
    let ink = planes.iter().flatten().copied().fold(0.0f32, f32::max).max(1e-3);
    let k = (w / 700).max(1);
    let line = (w / 1500).max(1);
    let th = overlay::text_height(k) as isize;
    let pad = 4 * k as isize;
    let left = overlay::text_width("60°", k) as isize + 2 * pad;
    let top = 2 * th + 3 * pad;
    let bottom = th + 2 * pad;
    let (sw, sh) = (w + 2 * left as usize, h + (top + bottom) as usize);
    let mut out: Vec<Vec<f32>> = vec![vec![0.0; sw * sh]; planes.len()];
    for (o, p) in out.iter_mut().zip(&planes) {
        for j in 0..h {
            let at = (j + top as usize) * sw + left as usize;
            o[at..at + w].copy_from_slice(&p[j * w..(j + 1) * w]);
        }
    }
    let mut blend = |x: isize, y: isize, a: f32| {
        if x >= 0 && y >= 0 && (x as usize) < sw && (y as usize) < sh {
            let i = y as usize * sw + x as usize;
            for o in out.iter_mut() {
                o[i] += (ink - o[i]) * a;
            }
        }
    };
    // Column of the map (in the sheet) where α is, α from the central meridian in degrees,
    // growing to the right.
    let column = |alpha: f64| left as f64 + (alpha + 180.0) / 360.0 * w as f64 - 0.5;
    let row = |lat: f64| top as f64 + (0.5 - lat / 180.0) * h as f64 - 0.5;
    let cm = map.central_longitude;
    // Meridians: every 30° of longitude (lon = CM − α), or of α without the time.
    let meridians: Vec<(f64, String)> = match cm {
        Some(cm) => (0..12)
            .map(|n| n as f64 * STEP)
            .map(|lon| ((cm - lon + 180.0).rem_euclid(360.0) - 180.0, format!("{lon:.0}°")))
            .collect(),
        None => (-5..=6).map(|n| n as f64 * STEP).map(|a| (a, if a == 0.0 { "0°".to_string() } else { format!("{:+.0}°", -a) })).collect(),
    };
    for (alpha, _) in &meridians {
        let x = column(*alpha).round() as isize;
        if x <= left || x >= left + w as isize - 1 {
            continue;
        }
        for y in top..top + h as isize {
            for d in 0..line as isize {
                blend(x + d, y, 0.35);
            }
        }
    }
    for lat in [-60.0, -30.0, 0.0, 30.0, 60.0] {
        let y = row(lat).round() as isize;
        for x in left..left + w as isize {
            for d in 0..line as isize {
                blend(x, y + d, if lat == 0.0 { 0.45 } else { 0.35 });
            }
        }
    }
    // The central meridian, dashed.
    let x = column(0.0).round() as isize;
    let dash = 6 * k as isize;
    for y in top..top + h as isize {
        if (y - top) / dash % 2 == 0 {
            for d in 0..line as isize + 1 {
                blend(x + d, y, 0.85);
            }
        }
    }
    // Writing: longitudes under the map, latitudes on the left, the header on top.
    let text = |out: &mut Vec<Vec<f32>>, s: &str, x: isize, y: isize| overlay::draw_text_planes(out, sw, sh, s, x, y, k, ink, 0.0);
    for (alpha, label) in &meridians {
        let x = column(*alpha);
        let half = overlay::text_width(label, k) as f64 / 2.0;
        if x - half < left as f64 || x + half > (left as usize + w) as f64 {
            continue;
        }
        text(&mut out, label, (x - half).round() as isize, top + h as isize + pad);
    }
    for lat in [-60.0f64, -30.0, 0.0, 30.0, 60.0] {
        let label = format!("{:.0}°", lat.abs());
        let x = left - pad - overlay::text_width(&label, k) as isize;
        text(&mut out, &label, x, row(lat).round() as isize - th / 2);
    }
    let (first, second) = header(map.moment, cm, body);
    text(&mut out, &first, left, pad);
    text(&mut out, &second, left, 2 * pad + th);
    Image::new(sw, sh, out, 16)
}

/// The two lines on top: the instant, and the central meridian (in the grid's system first).
fn header(moment: Option<Moment>, cm: Option<f64>, body: Body) -> (String, String) {
    let cm_word = tr!("MC", "CM");
    let Some(m) = moment else {
        return (tr!("ORA NON NOTA", "TIME NOT KNOWN"), tr!("{cm_word} AL CENTRO", "{cm_word} AT THE CENTRE"));
    };
    let first = crate::animation::format_moment(&m);
    let name = |s: System| match s {
        System::I => "I",
        System::II => "II",
        System::III => "III",
    };
    let main = map_system(body);
    let mut second = match cm {
        Some(cm) if body == Body::Mars => format!("{cm_word} {cm:.1}°"),
        Some(cm) => format!("{cm_word} ({}) {cm:.1}°", name(main)),
        None => format!("{cm_word} -"),
    };
    if body == Body::Jupiter {
        for s in [System::I, System::III] {
            if let Some(v) = ephemeris::central_meridian(body, s, &m) {
                second += &format!("   {} {v:.1}°", name(s));
            }
        }
    }
    (first, second)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::globe::Shading;

    fn map(mirrored: bool, moment: Option<Moment>) -> PlanetMap {
        let (w, h): (usize, usize) = (720, 360);
        // A bright stripe 40° to the right of the central meridian (α = +40°).
        let column = ((40.0 + 180.0) / 360.0 * w as f64) as usize;
        let plane: Vec<f32> = (0..w * h).map(|i| if (i % w).abs_diff(column) < 3 { 0.9 } else { 0.3 }).collect();
        let central_longitude = moment.and_then(|m| ephemeris::central_meridian(Body::Jupiter, System::II, &m));
        PlanetMap {
            width: w,
            height: h,
            channels: vec![plane],
            coverage: vec![1.0; w * h],
            zonal: vec![vec![0.3; h]],
            shading: Shading { profile: vec![vec![1.0; 8]], slope: vec![[0.0, 0.0]] },
            oblateness: 0.935,
            tilt_deg: 0.0,
            period_hours: 9.925,
            central_longitude,
            moment,
            mirrored,
        }
    }

    #[test]
    fn plain_and_gridded_sheets() {
        let when = Moment { year: 2023, month: 11, day: 2, hour: 17, minute: 58, second: 38.0 };
        let plain = sheet(&map(false, Some(when)), Body::Jupiter, &SheetOptions { grid: false, fill_unseen: true });
        assert_eq!((plain.width(), plain.height()), (720, 360));
        let bright = |img: &Image, y: usize| (0..img.width()).filter(|&x| img.channels()[0][y * img.width() + x] > 0.8).collect::<Vec<_>>();
        // The stripe stays right of the centre; mirrored captures come out straightened.
        assert!(bright(&plain, 100).iter().all(|&x| x > 360));
        let flipped = sheet(&map(true, Some(when)), Body::Jupiter, &SheetOptions { grid: false, fill_unseen: true });
        assert!(bright(&flipped, 100).iter().all(|&x| x < 360));
        // With the grid: margins, lines brighter than the background, the header written.
        let sheet = sheet(&map(false, Some(when)), Body::Jupiter, &SheetOptions::default());
        assert!(sheet.width() > 720 && sheet.height() > 360);
        let p = &sheet.channels()[0];
        assert!(p.iter().take(sheet.width() * 10).any(|v| *v > 0.85), "header text");
        let (first, second) = header(Some(when), Some(100.0), Body::Jupiter);
        assert!(first.starts_with("2023-11-02 17:58"));
        assert!(second.contains("(II) 100.0°") && second.contains(" I ") && second.contains(" III "), "{second}");
        assert_eq!(header(None, None, Body::Saturn).0, tr!("ORA NON NOTA", "TIME NOT KNOWN"));
        assert!(!header(Some(when), Some(10.0), Body::Mars).1.contains('('));
    }
}
