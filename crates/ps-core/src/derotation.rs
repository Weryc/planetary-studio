//! Derotazione di Giove, Saturno e Marte: più riprese della stessa sera, fatte a qualche minuto
//! l'una dall'altra, portate allo stesso istante e sommate.
//!
//! Il motore è [`auto`]: misura il lembo di ogni ripresa, ne separa la luce dal dettaglio,
//! trova la rotazione (dalle ore o dalle immagini) e somma sul globo. Lo usano la finestra
//! Derotazione, Mono → RGB derotato e l'animazione ([`crate::animation`]). Qui restano i dati
//! comuni: periodi di rotazione, inclinazione, istanti, il disco iniziale dall'analisi, e i
//! campionatori condivisi.

use crate::analysis::{Analysis, ImageKind};
use crate::capture::{Body, Moment};
use crate::image::Image;

/// Jupiter's System I (equatorial region), hours: 9h 50m 30s.
pub const JUPITER_SYSTEM_I_HOURS: f64 = 9.0 + 50.0 / 60.0 + 30.0 / 3600.0;
/// Jupiter's System II (the rest of the globe), hours: 9h 55m 40.6s.
pub const JUPITER_SYSTEM_II_HOURS: f64 = 9.0 + 55.0 / 60.0 + 40.6 / 3600.0;
/// Saturn (System III), hours: 10h 33m 38s.
pub const SATURN_HOURS: f64 = 10.0 + 33.0 / 60.0 + 38.0 / 3600.0;

/// Mars (sidereal day), hours: 24h 37m 22.66s.
pub const MARS_HOURS: f64 = 24.0 + 37.0 / 60.0 + 22.66 / 3600.0;

/// Which of Jupiter's rotation systems to follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum JupiterSystem {
    /// The equatorial zone, a few minutes faster.
    I,
    /// Belts and the Great Red Spot: most of the globe.
    #[default]
    II,
}

/// Rotation period in hours of a planet that can be derotated (Jupiter, Saturn, Mars).
pub fn rotation_period(body: Body, system: JupiterSystem) -> Option<f64> {
    match (body, system) {
        (Body::Jupiter, JupiterSystem::I) => Some(JUPITER_SYSTEM_I_HOURS),
        (Body::Jupiter, JupiterSystem::II) => Some(JUPITER_SYSTEM_II_HOURS),
        (Body::Saturn, _) => Some(SATURN_HOURS),
        (Body::Mars, _) => Some(MARS_HOURS),
        _ => None,
    }
}

/// The planet's tilt towards the Earth at `when` (sub-Earth latitude B), degrees: positive
/// when the north pole is turned towards us.
pub fn tilt(body: Body, when: &Moment) -> f64 {
    match body {
        Body::Jupiter => crate::moons::jupiter_tilt(when),
        Body::Saturn => crate::identify::saturn_ring_tilt(when).unwrap_or(0.0),
        _ => crate::ephemeris::sub_earth_latitude(body, when).unwrap_or(0.0),
    }
}

/// Hours from `b` to `a` (positive when `a` comes later).
pub fn hours_between(a: &Moment, b: &Moment) -> f64 {
    (a.julian() - b.julian()) * 24.0
}

/// The weighted mean of some moments.
pub fn mean_moment(times: &[(Moment, f32)]) -> Option<Moment> {
    let total: f64 = times.iter().map(|(_, w)| *w as f64).sum();
    if times.is_empty() || total <= 0.0 {
        return None;
    }
    // Relative to the first, so the Julian dates' large integer part doesn't eat the precision.
    let base = times[0].0.julian();
    let offset: f64 = times.iter().map(|(t, w)| (t.julian() - base) * *w as f64).sum::<f64>() / total;
    Some(Moment::from_julian(base + offset))
}

pub use crate::globe::Globe;

/// The globe as the analysis found it: Saturn's from its rings (whose direction is the
/// equator's), another planet's disk with the equator along its bands (horizontal when they
/// are not clear). `None` without a whole disk.
pub fn find_globe(img: &Image, analysis: &Analysis) -> Option<Globe> {
    if analysis.kind == ImageKind::Saturn {
        let e = crate::mask::saturn_globe(img)?;
        return Some(Globe { cx: e.cx, cy: e.cy, radius: e.rx, angle: fold_angle(e.angle) });
    }
    let d = analysis.disk?;
    let angle = analysis.bands.as_ref().map_or(0.0, |b| fold_angle(b.angle));
    Some(Globe { cx: d.cx, cy: d.cy, radius: d.radius, angle })
}

/// A direction (a line has two) folded into (−90°, 90°].
fn fold_angle(a: f32) -> f32 {
    let pi = std::f32::consts::PI;
    let a = a.rem_euclid(pi);
    if a > pi / 2.0 { a - pi } else { a }
}

/// How the planet turns and is seen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Rotation period, hours.
    pub period_hours: f64,
    /// Period of the equatorial zone when it differs (Jupiter's System I), hours; only the
    /// automatic derotation ([`auto`]) uses it.
    pub equator_period_hours: Option<f64>,
    /// Sub-Earth latitude B, degrees.
    pub tilt_deg: f64,
    /// Polar radius / equatorial radius ([`crate::moons::flattening`]).
    pub oblateness: f64,
    /// The image is mirrored (a diagonal or a Newtonian's odd number of reflections): the
    /// surface seems to turn the other way.
    pub mirrored: bool,
}

pub mod auto;

pub(crate) fn smoothstep(t: f64) -> f32 {
    let t = t.clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

/// Weighted mean of channel `c` of the samples, after dropping those further than `clip`
/// standard deviations from it.
pub(crate) fn combine(samples: &[([f32; 3], f32)], c: usize, clip: Option<f32>) -> f32 {
    let mean = |keep: &dyn Fn(f32) -> bool| {
        let (mut sw, mut sv) = (0.0f64, 0.0f64);
        for (v, w) in samples.iter().filter(|(v, _)| keep(v[c])) {
            sw += *w as f64;
            sv += (*w * v[c]) as f64;
        }
        (sw > 0.0).then(|| (sv / sw) as f32)
    };
    let Some(m) = mean(&|_| true) else { return 0.0 };
    let Some(k) = clip.filter(|_| samples.len() >= 3) else { return m };
    // Weighted standard deviation; the median is the centre, which an outlier doesn't drag.
    let mut values: Vec<f32> = samples.iter().map(|(v, _)| v[c]).collect();
    values.sort_by(f32::total_cmp);
    let centre = values[values.len() / 2];
    let (mut sw, mut ss) = (0.0f64, 0.0f64);
    for (v, w) in samples {
        sw += *w as f64;
        ss += (*w as f64) * ((v[c] - m) as f64).powi(2);
    }
    let sigma = ((ss / sw.max(1e-12)).sqrt() as f32).max(1e-5);
    mean(&|v| (v - centre).abs() <= k * sigma).unwrap_or(m)
}

/// Catmull–Rom sample of a plane at (x, y), pixel centres at +0.5, edges clamped; held within
/// the four nearest pixels so sharp edges don't ring.
pub(crate) fn catmull_rom(plane: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x - 0.5, y - 0.5);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let (x0, y0) = (x0 as isize, y0 as isize);
    let at = |x: isize, y: isize| plane[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    let weights = |t: f32| {
        let (t2, t3) = (t * t, t * t * t);
        [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
    };
    let (wx, wy) = (weights(tx), weights(ty));
    let mut v = 0.0;
    for (j, wyj) in wy.iter().enumerate() {
        let mut r = 0.0;
        for (i, wxi) in wx.iter().enumerate() {
            r += wxi * at(x0 - 1 + i as isize, y0 - 1 + j as isize);
        }
        v += wyj * r;
    }
    let near = [at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1)];
    let (lo, hi) = near.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    v.clamp(lo, hi)
}
