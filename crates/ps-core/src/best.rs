//! «Qual è lo stack migliore?»: più stack della stessa sera ordinati per nitidezza.
//!
//! Per Giove, Saturno e Marte la misura è quella con cui la derotazione pesa le riprese
//! ([`crate::derotation::auto::sharpness`]): l'energia del dettaglio fine sul globo, con la
//! luce del pianeta tolta (così l'esposizione non conta), meno quella che lo stesso filtro dà
//! sul cielo (il rumore). Per gli altri soggetti (Luna, Sole, o un disco che non si trova) la
//! stessa banda di dettaglio è divisa per la luminosità locale e se ne toglie quella attesa dal
//! rumore misurato sull'immagine. Il gruppo usa una sola misura: se anche un solo stack non ha
//! il globo, tutti si confrontano con quella generale.
//!
//! Niente I/O: chi chiama legge i file e passa le immagini una alla volta (così ne resta in
//! memoria una sola).

use crate::capture::{Body, Moment};
use crate::globe;
use crate::image::Image;
use std::sync::OnceLock;

/// Le misure di uno stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    /// Quella della derotazione (Giove, Saturno, Marte con il disco trovato)…
    pub globe: Option<f32>,
    /// …e il raggio del globo, px.
    pub radius: Option<f32>,
    /// Quella che vale per ogni soggetto.
    pub general: f32,
    pub mono: bool,
}

/// Misura uno stack. `body` è il soggetto del gruppo (dai nomi o dai pixel), `when` l'ora
/// della ripresa se nota (serve all'inclinazione degli anelli di Saturno).
pub fn measure(img: &Image, body: Option<Body>, when: Option<Moment>) -> Measured {
    let found = body.and_then(|b| crate::derotation::auto::sharpness(img, b, when)).filter(|(s, _)| s.is_finite() && *s > 0.0);
    Measured { globe: found.map(|f| f.0), radius: found.map(|f| f.1), general: general_sharpness(img), mono: img.is_mono() }
}

/// Perché uno stack resta fuori dal confronto.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Apart {
    /// Il pianeta ha un'altra grandezza (un'altra Barlow, un'altra sera): il dettaglio fine
    /// non è lo stesso.
    Scale,
    /// Monocromatico in un gruppo a colori.
    Mono,
    /// A colori in un gruppo monocromatico.
    Colour,
}

impl Apart {
    pub fn reason(self) -> String {
        match self {
            Apart::Scale => crate::tr!("Il pianeta ha un'altra grandezza: non si confronta con gli altri", "The planet is another size: not compared with the others"),
            Apart::Mono => crate::tr!("Monocromatico fra stack a colori: non si confronta", "Monochrome among colour stacks: not compared"),
            Apart::Colour => crate::tr!("A colori fra stack monocromatici: non si confronta", "Colour among monochrome stacks: not compared"),
        }
    }
}

/// Il giudizio su uno stack del gruppo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// Da 0 a 1 rispetto al più nitido del gruppo (che vale 1): 0,9 = il 90 % del suo
    /// dettaglio sopra il rumore.
    Score(f32),
    Apart(Apart),
}

impl Verdict {
    pub fn score(self) -> Option<f32> {
        match self {
            Verdict::Score(s) => Some(s),
            Verdict::Apart(_) => None,
        }
    }
}

/// Quanto può cambiare il raggio misurato del globo restando la stessa scala: il lembo di uno
/// stack più morbido si misura qualche per cento diverso; un'altra Barlow cambia del 20 % e più.
pub const SCALE_TOLERANCE: f32 = 0.15;

/// Il giudizio su ogni stack: si confrontano quelli del tipo più comune (mono o a colori) e,
/// quando il globo è misurato, della grandezza più comune (entro [`SCALE_TOLERANCE`]).
pub fn rank(measured: &[Measured]) -> Vec<Verdict> {
    let monos = measured.iter().filter(|m| m.mono).count();
    let mono_group = monos * 2 > measured.len();
    let mut verdicts: Vec<Option<Verdict>> = measured
        .iter()
        .map(|m| match (m.mono, mono_group) {
            (true, false) => Some(Verdict::Apart(Apart::Mono)),
            (false, true) => Some(Verdict::Apart(Apart::Colour)),
            _ => None,
        })
        .collect();
    let mut radii: Vec<f32> = measured.iter().zip(&verdicts).filter(|(_, v)| v.is_none()).filter_map(|(m, _)| m.radius).collect();
    if radii.len() >= 2 {
        radii.sort_by(f32::total_cmp);
        let median = radii[radii.len() / 2];
        for (m, v) in measured.iter().zip(verdicts.iter_mut()) {
            if v.is_none() && m.radius.is_some_and(|r| (r / median - 1.0).abs() > SCALE_TOLERANCE) {
                *v = Some(Verdict::Apart(Apart::Scale));
            }
        }
    }
    let kept: Vec<usize> = (0..measured.len()).filter(|&i| verdicts[i].is_none()).collect();
    // One measure for the whole group: the globe's only if every stack has it.
    let on_globe = !kept.is_empty() && kept.iter().all(|&i| measured[i].globe.is_some());
    let raw = |i: usize| {
        let s = if on_globe { measured[i].globe.unwrap_or(0.0) } else { measured[i].general };
        if s.is_finite() { s.max(0.0) } else { 0.0 }
    };
    let top = kept.iter().map(|&i| raw(i)).fold(0.0f32, f32::max);
    for &i in &kept {
        verdicts[i] = Some(Verdict::Score(if top > 0.0 { (raw(i) / top).clamp(0.0, 1.0) } else { 0.0 }));
    }
    verdicts.into_iter().map(|v| v.expect("every stack judged")).collect()
}

/// Gli indici dal più nitido al meno nitido, poi quelli fuori dal confronto (a parità,
/// l'ordine dato).
pub fn order(verdicts: &[Verdict]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..verdicts.len()).collect();
    let key = |i: usize| verdicts[i].score().unwrap_or(-1.0);
    idx.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    idx
}

/// The band of fine detail used by the derotation's measure: difference of two Gaussians.
const FINE: f32 = 0.8;
const WIDE: f32 = 2.5;

fn band(plane: &[f32], w: usize, h: usize) -> Vec<f32> {
    let a = globe::blur(plane, w, h, FINE);
    let b = globe::blur(plane, w, h, WIDE);
    a.iter().zip(&b).map(|(x, y)| x - y).collect()
}

/// σ of the band for unit white noise (measured once on a synthetic field).
fn band_noise_factor() -> f32 {
    static FACTOR: OnceLock<f32> = OnceLock::new();
    *FACTOR.get_or_init(|| {
        const SIDE: usize = 192;
        let noise = crate::wavelet::white_noise(SIDE * SIDE);
        let b = band(&noise, SIDE, SIDE);
        // Away from the edges, where the blur reflects.
        let inner: Vec<f32> = (0..SIDE * SIDE).filter(|i| (16..SIDE - 16).contains(&(i % SIDE)) && (16..SIDE - 16).contains(&(i / SIDE))).map(|i| b[i]).collect();
        (inner.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / inner.len() as f64).sqrt() as f32
    })
}

/// Fine detail above the noise for any subject: the band of the luminance divided by the local
/// brightness (above the sky), on the lit part of the image, minus what the noise measured on
/// the image would give there.
pub fn general_sharpness(img: &Image) -> f32 {
    let (w, h) = (img.width(), img.height());
    if w < 16 || h < 16 {
        return 0.0;
    }
    let lum = globe::luminance(img);
    let stride = ((w * h) / 200_000).max(1);
    let sky = crate::stats::kth_strided(&lum, stride, (w * h / stride) / 20);
    let lifted: Vec<f32> = lum.iter().map(|v| (v - sky).max(0.0)).collect();
    let level = globe::blur(&lifted, w, h, 8.0);
    let bright = crate::stats::kth_strided(&level, stride, (w * h / stride) * 99 / 100);
    if bright <= 1e-6 {
        return 0.0;
    }
    let sigma = crate::wavelet::estimate_noise(&lum, w, h) * band_noise_factor();
    let b = band(&lum, w, h);
    let (mut signal, mut noise, mut n) = (0.0f64, 0.0f64, 0usize);
    let margin = 8;
    for y in margin..h - margin {
        for x in margin..w - margin {
            let i = y * w + x;
            // The lit subject, clear of its dark edge (whose step is not detail).
            if level[i] > 0.4 * bright {
                let l = level[i] as f64;
                signal += (b[i] as f64 / l).powi(2);
                noise += (sigma as f64 / l).powi(2);
                n += 1;
            }
        }
    }
    if n == 0 {
        return 0.0;
    }
    ((signal - noise) / n as f64).max(1e-12).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A banded planet on a dark sky, blurred by `blur` px, with white noise `noise` and
    /// brightness `gain`.
    fn planet(blur: f32, noise: f32, gain: f32, seed: u64) -> Image {
        let side = 240;
        let sharp: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32 - 120.0, (i / side) as f32 - 120.0);
                let r = x.hypot(y) / 80.0;
                if r < 1.0 { (0.5 + 0.12 * (y * 0.45).sin() + 0.06 * (x * 0.9 + y * 0.3).sin()) * (1.0 - r * r).sqrt().max(0.2) } else { 0.02 }
            })
            .collect();
        let soft = if blur > 0.0 { globe::blur(&sharp, side, side, blur) } else { sharp };
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let plane: Vec<f32> = soft.iter().map(|v| (v * gain + noise * 3.46 * rand()).max(0.0)).collect();
        Image::new(side, side, vec![plane.clone(), plane.iter().map(|v| v * 0.9).collect(), plane.iter().map(|v| v * 0.8).collect()], 16)
    }

    fn ranked(images: &[Image], body: Option<Body>) -> Vec<usize> {
        let measured: Vec<Measured> = images.iter().map(|i| measure(i, body, None)).collect();
        order(&rank(&measured))
    }

    #[test]
    fn sharper_stacks_come_first() {
        let images = [planet(2.0, 0.004, 1.0, 1), planet(0.0, 0.004, 1.0, 2), planet(1.0, 0.004, 1.0, 3)];
        assert_eq!(ranked(&images, None), vec![1, 2, 0]);
        assert_eq!(ranked(&images, Some(Body::Jupiter)), vec![1, 2, 0]);
        // Jupiter's measure is the derotation's, on the globe.
        assert!(images.iter().all(|i| measure(i, Some(Body::Jupiter), None).globe.is_some()));
    }

    #[test]
    fn brightness_does_not_count() {
        // The sharper stack, exposed at half the brightness, still wins.
        let images = [planet(1.5, 0.003, 1.0, 1), planet(0.5, 0.0015, 0.5, 2)];
        assert_eq!(ranked(&images, None), vec![1, 0]);
        assert_eq!(ranked(&images, Some(Body::Jupiter)), vec![1, 0]);
    }

    #[test]
    fn noise_is_not_taken_for_detail() {
        // The same blur: the noisier stack must not come out sharper.
        let images = [planet(1.2, 0.02, 1.0, 1), planet(1.2, 0.002, 1.0, 2)];
        let measured: Vec<Measured> = images.iter().map(|i| measure(i, None, None)).collect();
        let s: Vec<f32> = rank(&measured).iter().map(|v| v.score().unwrap()).collect();
        assert!(s[0] <= s[1] * 1.1, "noise counted as detail: {s:?}");
    }

    #[test]
    fn scores_are_relative_to_the_best() {
        let m = |g: Option<f32>, general: f32| Measured { globe: g, radius: g.map(|_| 100.0), general, mono: false };
        let scores = |v: &[Measured]| rank(v).iter().map(|v| v.score().unwrap()).collect::<Vec<f32>>();
        assert_eq!(scores(&[m(Some(2.0), 9.0), m(Some(1.0), 1.0)]), vec![1.0, 0.5]);
        // One stack without the globe: the general measure for everyone.
        assert_eq!(scores(&[m(Some(2.0), 4.0), m(None, 8.0)]), vec![0.5, 1.0]);
        assert_eq!(scores(&[m(None, 0.0)]), vec![0.0]);
        assert!(rank(&[]).is_empty());
        let v = [0.2, 1.0, 0.7].map(Verdict::Score);
        assert_eq!(order(&v), vec![1, 2, 0]);
    }

    #[test]
    fn other_scales_and_colours_stay_apart() {
        let m = |s: f32, radius: f32, mono: bool| Measured { globe: Some(s), radius: Some(radius), general: s, mono };
        // A smaller planet with much more fine detail per pixel, and a mono stack among colour ones.
        let group = [m(1.0, 130.0, false), m(8.0, 97.0, false), m(0.8, 131.0, false), m(5.0, 130.0, true)];
        let v = rank(&group);
        assert_eq!(v, vec![Verdict::Score(1.0), Verdict::Apart(Apart::Scale), Verdict::Score(0.8), Verdict::Apart(Apart::Mono)]);
        assert_eq!(order(&v), vec![0, 2, 1, 3]);
        assert!(!Apart::Scale.reason().is_empty());
    }
}
