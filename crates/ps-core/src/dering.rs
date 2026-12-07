//! Deringing: lifts the dark ring that diffraction or miscollimation leaves along a sharp edge —
//! just inside a planet's limb, in the sky around it, beside a crater's rim or shadow on the
//! Moon — and that sharpening makes plain.
//!
//! The user paints over the ring with the brush, and the painted area is what is corrected:
//! nothing is searched for or added outside it (telling the ring from belts, spots and the
//! limb's own curve by itself proved unreliable).
//!
//! Under the area, at each pixel, looking across the ring (the direction of the edge that made
//! it):
//! - the brightest point on each side within the ring's width (the *shoulders*: the bright rind
//!   on the edge, the disk further in);
//! - the **bridge**, the straight line between the two shoulders: the ring rises to it, so it
//!   ends up between its two sides — up towards the disk when the disk is brighter than the rind
//!   (the limb darkening), never above both (no bright rim); beside a step (the halo in the sky
//!   by the limb, a shadow by a rim) only up to the darker side;
//! - only where it is a valley: both shoulders must stand clearly above the pixel (out of the
//!   noise, and by a fair part of the lift). The sky beside the limb, the foot of an edge, a
//!   plain slope have a side that doesn't rise, and stay; a band wider than the ring's width has
//!   no shoulder within reach, and stays;
//! - the ring's **wall**, brighter than the rind but still under the bridge to the disk, rises to
//!   the bridge too when the rind is a real peak (the edge falls right after it).
//!
//! The bridge is computed on a copy smoothed along the ring, so the noise's own dips are not
//! lifted and the grain stays. Each colour channel gets its own bridge, where the luminance
//! says there is a valley.
//!
//! [`weight`] is a separate, automatic area along sharp edges: where deconvolution's
//! anti-ringing holds its estimate within the observed image's range.

use crate::Image;
use crate::color::{ColorMode, working_planes};
use crate::mask::{self, Ellipse, Stroke, foreground, main_body};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeringParams {
    /// 0 = off, 1 = the ring fully lifted.
    pub strength: f32,
    /// Where the user painted over the ring.
    pub strokes: Vec<Stroke>,
    /// The ring's width (px); 0 = measured under the brush.
    pub width: f32,
    /// Width of the halos (px) of deconvolution's anti-ringing area ([`weight`]).
    pub radius: u32,
    /// How sharp an edge must be to enter that area: its local range as a fraction of the
    /// subject's brightness.
    pub edges: f32,
    /// Where that area lies (on Saturn, the globe or the rings).
    pub region: DeringRegion,
}

/// Where deconvolution's anti-ringing area lies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeringRegion {
    /// Every sharp edge of the image (on a whole planet, a band along the limb).
    #[default]
    Subject,
    /// Saturn's globe (with the rings crossing it) and its limb.
    Globe,
    /// Saturn's rings outside the globe.
    Rings,
}

/// Everything the anti-ringing area depends on, to cache it.
#[derive(Clone, Debug, PartialEq)]
pub struct AreaKey {
    radius: u32,
    edges: f32,
    region: DeringRegion,
}

impl Default for DeringParams {
    fn default() -> Self {
        Self { strength: 1.0, strokes: Vec::new(), width: 0.0, radius: 4, edges: 0.1, region: DeringRegion::Subject }
    }
}

impl DeringParams {
    /// Anti-ringing halo width from the blur σ (px): the bands of a sharpened edge lie within a
    /// few σ of it.
    pub fn for_blur(sigma: f32) -> Self {
        Self { radius: (2.5 * sigma + 2.0).round().clamp(2.0, 12.0) as u32, ..Default::default() }
    }

    /// Nothing to do: off, or nothing painted.
    pub fn is_neutral(&self) -> bool {
        self.strength <= 0.0 || self.strokes.iter().all(|s| s.erase)
    }

    pub fn area_key(&self) -> AreaKey {
        AreaKey { radius: self.radius, edges: self.edges, region: self.region }
    }
}

/// Where the ring is lifted (0‥1) on `image`: where the user painted.
pub fn area(p: &DeringParams, image: &Image) -> Vec<f32> {
    painted(&p.strokes, image.width(), image.height())
}

/// Where the user painted over the ring (0‥1), at `w` × `h`.
pub fn painted(strokes: &[Stroke], w: usize, h: usize) -> Vec<f32> {
    let mut area = vec![0.0f32; w * h];
    for stroke in strokes {
        mask::paint(&mut area, w, h, stroke);
    }
    area
}

/// The ring found under the painted area.
#[derive(Clone, Debug)]
pub struct Ring {
    /// Per channel of the image, how much each pixel is lifted at full strength (≥ 0; zero
    /// away from the ring).
    pub lift: Vec<Vec<f32>>,
    /// The same on the luminance: what "Mostra quanto viene schiarito" shows.
    pub map: Vec<f32>,
    /// How far (px) the shoulders are looked for on each side: about the ring's width.
    pub reach: usize,
}

/// Smoothing (σ, px) along the band of the copy the ring is filled on: the noise's own dips
/// are not lifted, and the ring, running along the band, keeps its depth.
const SMOOTH: f32 = 1.5;
/// The widest ring (px).
const MAX_REACH: usize = 24;

/// Finds and measures the ring under `area` (the painted coverage, 0‥1, at the image's size)
/// in `img`. `width` (px, 0 = from the brush) is the ring's width: how far its shoulders are
/// looked for. `None` when nothing is painted.
pub fn find_ring(img: &Image, area: &[f32], width: f32) -> Option<Ring> {
    let (w, h) = (img.width(), img.height());
    if area.len() != w * h {
        return None;
    }
    // The painted band's width: twice its area over its outline's length.
    let (mut inside, mut outline) = (0usize, 0usize);
    let mut bbox = (w, h, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if area[i] <= 1e-3 {
                continue;
            }
            bbox = (bbox.0.min(x), bbox.1.min(y), bbox.2.max(x + 1), bbox.3.max(y + 1));
            if area[i] >= 0.5 {
                inside += 1;
                let edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h || [i - 1, i + 1, i - w, i + w].iter().any(|&j| area[j] < 0.5);
                outline += edge as usize;
            }
        }
    }
    if inside == 0 {
        return None;
    }
    let band = 2.0 * inside as f32 / outline.max(1) as f32;
    // The ring is about as wide as the stroke painted over it, a little narrower.
    let reach = if width > 0.0 { width.round() } else { (0.75 * band).round() }.clamp(2.0, MAX_REACH as f32) as usize;
    // Work on the painted part only, with room for the shoulders and the smoothing.
    let margin = 2 * reach + 8;
    let (x0, y0) = (bbox.0.saturating_sub(margin), bbox.1.saturating_sub(margin));
    let (x1, y1) = ((bbox.2 + margin).min(w), (bbox.3 + margin).min(h));
    let (cw, ch) = (x1 - x0, y1 - y0);
    let crop = |plane: &[f32]| -> Vec<f32> { (y0..y1).flat_map(|y| plane[y * w + x0..y * w + x1].iter().copied()).collect() };
    let a = crop(area);
    let lum = crop(&working_planes(img, ColorMode::Luminance).swap_remove(0));
    let across = across_band(&a, &lum, cw, ch, band);
    let smooth = along_blur(&lum, cw, ch, &across, SMOOTH);
    // The noise left in the smoothed copy: what the smoothing takes away under the brush
    // (robust spread), reduced as the smoothing reduces it.
    let noise = {
        let mut d: Vec<f32> = (0..cw * ch).filter(|&i| a[i] >= 0.5).map(|i| (lum[i] - smooth[i]).abs()).collect();
        let mid = d.len() / 2;
        let mad = if d.is_empty() { 0.0 } else { *d.select_nth_unstable_by(mid, f32::total_cmp).1 };
        (1.4826 * mad * 0.45).max(1e-5)
    };
    let found = bridge(&smooth, cw, ch, &across, reach, noise);
    // Each channel lifted by its own bridge, where the luminance says the case holds.
    let lift_from = |b: &[Bridge]| -> Vec<f32> { b.iter().zip(&found).map(|(c, l)| (c.valley.0 * l.valley.1).max(c.wall.0 * l.wall.1)).collect() };
    // Lifted across the ring's whole width, also where it runs a little outside the stroke,
    // with a soft edge along the stroke's ends.
    let ring = blur(&reach_across(&a, cw, ch, &across, reach / 2 + 1), cw, ch, 0.7);
    // Back to the image's size.
    let place = |part: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        for (y, row) in part.chunks(cw).enumerate() {
            out[(y0 + y) * w + x0..(y0 + y) * w + x1].copy_from_slice(row);
        }
        out
    };
    // Smoothed a little along the ring, so it rises evenly.
    let lift_of = |lift: &[f32]| place(&along_blur(&(0..cw * ch).map(|i| lift[i] * ring[i]).collect::<Vec<_>>(), cw, ch, &across, 1.0));
    let map = lift_of(&lift_from(&found));
    let lift = if img.channels().len() == 1 {
        vec![map.clone()]
    } else {
        img.channels().par_iter().map(|c| lift_of(&lift_from(&bridge(&along_blur(&crop(c), cw, ch, &across, SMOOTH), cw, ch, &across, reach, noise)))).collect()
    };
    Some(Ring { lift, map, reach })
}

/// What [`bridge`] finds at a pixel: how much to lift it in each of the two cases, and how much
/// each case holds (0‥1).
#[derive(Clone, Copy, Default)]
struct Bridge {
    /// A valley: both shoulders stand above the pixel.
    valley: (f32, f32),
    /// The ring's wall: the pixel lies under the bridge, its darker shoulder is a peak (the
    /// rind, with the edge falling right after it) and the other side brighter (the disk).
    wall: (f32, f32),
}

/// At each pixel of `plane`, looking `r` px each way along `across`, the brightest point on
/// each side (the shoulders) and the bridge between them; how much the pixel is to be lifted and
/// how sure that is (see [`Bridge`]), with `noise` the noise left in `plane`.
fn bridge(plane: &[f32], w: usize, h: usize, across: &[[f32; 2]], r: usize, noise: f32) -> Vec<Bridge> {
    let smoothstep = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let [dx, dy] = across[i];
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let v = plane[i];
            let side = |sign: f32| -> Vec<f32> { (1..=r).map_while(|t| bilinear(plane, w, h, x + sign * t as f32 * dx, y + sign * t as f32 * dy)).collect() };
            let (left, right) = (side(-1.0), side(1.0));
            // The brightest point on a side: (distance, value), and how much the side falls
            // again beyond it (a peak).
            let shoulder = |s: &[f32]| -> Option<(f32, f32, f32)> {
                let k = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b]))?;
                let beyond = s[k + 1..].iter().copied().fold(s[k], f32::min);
                Some(((k + 1) as f32, s[k], s[k] - beyond))
            };
            let (Some((tl, vl, drop_l)), Some((tr, vr, drop_r))) = (shoulder(&left), shoulder(&right)) else { return Bridge::default() };
            let (low, high, low_drop) = if vl <= vr { (vl, vr, drop_l) } else { (vr, vl, drop_r) };
            let chord = vl + tl / (tl + tr) * (vr - vl);
            // A valley. Beside a step (the halo in the sky by the limb, a shadow by a crater's
            // rim) the brighter shoulder stands far above the valley's depth under the darker
            // one: there the valley rises only to the darker side, or the step's foot would
            // glow. Elsewhere up to the bridge: higher would leave a bright band where the disk
            // keeps brightening further in (the limb darkening).
            let step = (high - low) / (low - v).max(1e-6);
            let valley_lift = (low + smoothstep((3.0 - step) / 1.5) * (chord - low) - v).max(0.0);
            let rise = low - v;
            let valley = if valley_lift > 0.0 { smoothstep((rise - noise) / (2.0 * noise)) * smoothstep((rise / valley_lift - 0.1) / 0.25) } else { 0.0 };
            // The ring's wall, brighter than the rind but still under the bridge to the disk:
            // up to the bridge, when the rind is a real peak (the edge falls well after it). The
            // foot of an edge, the sky beside it, a plain slope have no such peak on their dark
            // side.
            let wall_lift = (chord - v).max(0.0);
            let wall = if wall_lift > 0.0 && high > v { smoothstep((low_drop - 2.0 * noise) / (2.0 * noise)) * smoothstep((low_drop / wall_lift - 1.0) / 1.0) } else { 0.0 };
            Bridge { valley: (valley_lift, valley), wall: (wall_lift, wall) }
        })
        .collect()
}

/// Gaussian smoothing (σ px) of `plane` along the band (across `across`).
fn along_blur(plane: &[f32], w: usize, h: usize, across: &[[f32; 2]], sigma: f32) -> Vec<f32> {
    let reach = (3.0 * sigma).ceil() as i32;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let [dx, dy] = across[i];
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let (mut sum, mut total) = (0.0f32, 0.0f32);
            for s in -reach..=reach {
                // Bilinear, so the line along a curved band stays on it.
                if let Some(v) = bilinear(plane, w, h, x + 0.5 - s as f32 * dy, y + 0.5 + s as f32 * dx) {
                    let g = (-(s * s) as f32 / (2.0 * sigma * sigma)).exp();
                    (sum, total) = (sum + g * v, total + g);
                }
            }
            if total > 0.0 { sum / total } else { plane[i] }
        })
        .collect()
}

/// `plane` at (x, y), pixel centres at half-integers; `None` outside.
fn bilinear(plane: &[f32], w: usize, h: usize, x: f32, y: f32) -> Option<f32> {
    let inside = x >= 0.5 && y >= 0.5 && x - 0.5 <= (w - 1) as f32 && y - 0.5 <= (h - 1) as f32;
    inside.then(|| crate::image::bilinear_clamped(plane, w, h, x, y))
}

/// The strongest value of `plane` within `reach` px across the band.
fn reach_across(plane: &[f32], w: usize, h: usize, across: &[[f32; 2]], reach: usize) -> Vec<f32> {
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let [dx, dy] = across[i];
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            (-(reach as i32)..=reach as i32).fold(0.0f32, |m, t| {
                let (sx, sy) = ((x + t as f32 * dx).round(), (y + t as f32 * dy).round());
                if sx < 0.0 || sy < 0.0 || sx >= w as f32 || sy >= h as f32 { m } else { m.max(plane[sy as usize * w + sx as usize]) }
            })
        })
        .collect()
}

/// The direction across the ring at each pixel (unit vector). A ring follows the sharp edge
/// that made it (the limb, a crater's rim), so this is mostly the direction of the image's
/// gradient over about the band's width (a structure tensor); the painted band's own direction
/// (its outline faces across it on both sides) helps where the image has no clear edge. A
/// single dab of the brush has no direction of its own.
fn across_band(area: &[f32], image: &[f32], w: usize, h: usize, band: f32) -> Vec<[f32; 2]> {
    let reach = (0.6 * band).max(2.0);
    let tensor = |plane: &[f32], pre: f32| -> [Vec<f32>; 3] {
        let soft = blur(plane, w, h, pre);
        let at = |x: usize, y: usize| soft[y.min(h - 1) * w + x.min(w - 1)];
        let (mut xx, mut yy, mut xy) = (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![0.0f32; w * h]);
        for y in 0..h {
            for x in 0..w {
                let gx = 0.5 * (at(x + 1, y) - at(x.saturating_sub(1), y));
                let gy = 0.5 * (at(x, y + 1) - at(x, y.saturating_sub(1)));
                let i = y * w + x;
                (xx[i], yy[i], xy[i]) = (gx * gx, gy * gy, gx * gy);
            }
        }
        [blur(&xx, w, h, reach), blur(&yy, w, h, reach), blur(&xy, w, h, reach)]
    };
    let [ixx, iyy, ixy] = tensor(image, 1.0);
    let [axx, ayy, axy] = tensor(area, 1.0);
    // The image's direction counts fully on a clear edge, little where it is flat (there its
    // direction is the noise's); the band's counts for its direction only.
    let mut traces: Vec<f32> = (0..w * h).map(|i| ixx[i] + iyy[i]).collect();
    let mid = traces.len() / 2;
    let typical = traces.select_nth_unstable_by(mid, f32::total_cmp).1.max(1e-12);
    (0..w * h)
        .map(|i| {
            let (ni, na) = (1.0 / (ixx[i] + iyy[i] + typical), 0.5 / (axx[i] + ayy[i]).max(1e-12));
            let (xx, yy, xy) = (ixx[i] * ni + axx[i] * na, iyy[i] * ni + ayy[i] * na, ixy[i] * ni + axy[i] * na);
            let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
            [angle.cos(), angle.sin()]
        })
        .collect()
}

/// `sharp` with the ring lifted: `ring` is [`find_ring`] on it (computed here if `None`),
/// `area` the painted coverage.
pub fn dering(sharp: &Image, p: &DeringParams, area: &[f32], ring: Option<&Ring>) -> Image {
    let own;
    let ring = match ring {
        Some(r) => Some(r),
        None if !p.is_neutral() => {
            own = find_ring(sharp, area, p.width);
            own.as_ref()
        }
        None => None,
    };
    let Some(ring) = ring.filter(|r| !p.is_neutral() && r.lift.len() == sharp.channels().len() && r.map.len() == sharp.width() * sharp.height()) else {
        return sharp.clone();
    };
    let channels = sharp.channels().par_iter().zip(&ring.lift).map(|(plane, lift)| plane.iter().zip(lift).map(|(v, l)| v + p.strength * l).collect()).collect();
    Image::new(sharp.width(), sharp.height(), channels, sharp.source_bit_depth)
}

/// Gaussian blur (σ px) of a small plane, the borders extended.
fn blur(plane: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    crate::blur::gaussian_blur(plane, w, h, sigma, crate::blur::Edge::Clamp)
}

/// The disk deconvolution's anti-ringing area follows: Saturn's globe (from the rings'
/// geometry), or the planet's outline as an ellipse. `None` for the rings, or when the subject isn't a whole disk
/// (a close-up running off the frame).
pub fn find_globe(image: &Image, region: DeringRegion) -> Option<Ellipse> {
    match region {
        DeringRegion::Rings => None,
        DeringRegion::Globe => {
            let globe = mask::saturn_globe(image)?;
            let lum = working_planes(image, ColorMode::Luminance).swap_remove(0);
            Some(fit_limb(&lum, image.width(), image.height(), globe))
        }
        DeringRegion::Subject => {
            let (w, h) = (image.width(), image.height());
            let lum = working_planes(image, ColorMode::Luminance).swap_remove(0);
            let mut body = main_body(&foreground(&lum, w, h), w, h);
            // The subject mask reaches into the blurred limb: the disk ends at half its
            // brightness.
            let mut inside: Vec<f32> = body.iter().zip(&lum).filter(|(b, _)| **b).map(|(_, &v)| v).collect();
            if inside.len() < 100 {
                return None;
            }
            let mid = inside.len() / 2;
            let half = 0.5 * *inside.select_nth_unstable_by(mid, f32::total_cmp).1;
            body.iter_mut().zip(&lum).for_each(|(b, &v)| *b &= v > half);
            let (mut n, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
            for (i, _) in body.iter().enumerate().filter(|(_, b)| **b) {
                (n, sx, sy) = (n + 1.0, sx + (i % w) as f64 + 0.5, sy + (i / w) as f64 + 0.5);
            }
            if n < 100.0 {
                return None;
            }
            let (cx, cy) = (sx / n, sy / n);
            let (mut xx, mut yy, mut xy) = (0.0f64, 0.0f64, 0.0f64);
            for (i, _) in body.iter().enumerate().filter(|(_, b)| **b) {
                let (dx, dy) = ((i % w) as f64 + 0.5 - cx, (i / w) as f64 + 0.5 - cy);
                (xx, yy, xy) = (xx + dx * dx, yy + dy * dy, xy + dx * dy);
            }
            let (xx, yy, xy) = (xx / n, yy / n, xy / n);
            let (mean, diff) = ((xx + yy) / 2.0, (((xx - yy) / 2.0).powi(2) + xy * xy).sqrt());
            // A filled ellipse with semi-axes a, b has variances a²/4 and b²/4.
            let (a, b) = (2.0 * (mean + diff).sqrt(), 2.0 * (mean - diff).max(0.0).sqrt());
            let ellipse = Ellipse { cx: cx as f32, cy: cy as f32, rx: a as f32, ry: b as f32, angle: (0.5 * (2.0 * xy).atan2(xx - yy)) as f32 };
            // Only a whole disk: the ellipse must match the subject.
            let mismatch = body.iter().enumerate().filter(|(i, b)| **b != (ellipse.radius((i % w) as f32 + 0.5, (i / w) as f32 + 0.5) < 1.0)).count() as f64;
            (mismatch / n < 0.08 && a > 8.0).then_some(ellipse)
        }
    }
}

/// `globe` scaled so its outline sits where the disk falls to half its brightness: the median
/// over rays that reach the sky (the others cross the rings).
fn fit_limb(lum: &[f32], w: usize, h: usize, globe: Ellipse) -> Ellipse {
    let (sin, cos) = globe.angle.sin_cos();
    let at = |rho: f32, phi: f32| -> Option<f32> {
        let (u, v) = (rho * globe.rx * phi.cos(), rho * globe.ry * phi.sin());
        let (x, y) = (globe.cx + u * cos - v * sin, globe.cy + u * sin + v * cos);
        (x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h).then(|| lum[y as usize * w + x as usize])
    };
    let mut found: Vec<f32> = (0..180)
        .filter_map(|k| {
            let phi = k as f32 * std::f32::consts::TAU / 180.0;
            let mut inner: Vec<f32> = (0..30).filter_map(|j| at(0.5 + 0.01 * j as f32, phi)).collect();
            if inner.len() < 30 {
                return None;
            }
            let half = 0.5 * *inner.select_nth_unstable_by(15, f32::total_cmp).1;
            // Beyond the limb this ray must reach the sky.
            if (0..10).any(|j| at(1.25 + 0.02 * j as f32, phi).is_none_or(|v| v > 0.5 * half)) {
                return None;
            }
            (0..300).map(|j| 0.7 + 0.002 * j as f32).find(|&rho| at(rho, phi).is_some_and(|v| v < half))
        })
        .collect();
    if found.len() < 20 {
        return globe;
    }
    let mid = found.len() / 2;
    let scale = *found.select_nth_unstable_by(mid, f32::total_cmp).1;
    Ellipse { rx: globe.rx * scale, ry: globe.ry * scale, ..globe }
}

/// Where deconvolution's anti-ringing holds its estimate (0‥1): near the image's sharp edges,
/// within the region (on a whole planet, a band along its limb).
pub fn weight(image: &Image, p: &DeringParams) -> Vec<f32> {
    let (w, h) = (image.width(), image.height());
    let lum = working_planes(image, ColorMode::Luminance).swap_remove(0);
    // An edge counts from a range of `edges` of the subject's brightness, fully from about
    // twice that, as far away as the halos reach.
    let (lo, hi) = min_max(&lum, w, h, p.radius.max(1) as usize);
    let stride = lum.len().div_ceil(1 << 16).max(1);
    let mut sample: Vec<f32> = lum.iter().step_by(stride).copied().collect();
    let n = sample.len();
    let bright = sample.select_nth_unstable_by((n * 995 / 1000).min(n - 1), f32::total_cmp).1.max(1e-3);
    let (from, to) = (p.edges.max(0.0), 2.0 * p.edges.max(0.0) + 0.05);
    let globe = match p.region {
        // A whole planet: its limb.
        DeringRegion::Subject => find_globe(image, DeringRegion::Subject),
        _ => find_globe(image, DeringRegion::Globe),
    };
    // The globe and its limb's halo (Globe), or what is outside it (Rings).
    let margin = globe.map_or(0.0, |g| (p.radius as f32 + 2.0) / g.rx.min(g.ry));
    // On a whole planet only a band along the limb, `radius` px deep inside it (the dark ring
    // sharpening draws there) and the sky beside it: belts and spots further in, whose edges can
    // be as marked, are not ringing.
    let band = p.radius as f32 + 2.0;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let allowed = match globe {
                Some(g) => {
                    let rho = g.radius((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                    match p.region {
                        DeringRegion::Globe => ((1.0 + margin - rho) / margin.max(1e-3)).clamp(0.0, 1.0),
                        DeringRegion::Rings => ((rho - 1.0) / 0.03).clamp(0.0, 1.0),
                        DeringRegion::Subject => ((band - (1.0 - rho) * g.rx.min(g.ry)) / 2.0).clamp(0.0, 1.0),
                    }
                }
                None => 1.0,
            };
            let t = (((hi[i] - lo[i]) / bright - from) / (to - from)).clamp(0.0, 1.0);
            allowed * t * t * (3.0 - 2.0 * t)
        })
        .collect()
}

/// Minimum and maximum over the (2r+1)² square around each pixel. Lungo le righe con
/// [`row_extremes`] (costo indipendente da r); lungo le colonne combinando righe intere
/// elemento per elemento (niente trasposizioni, vettorizzabile).
pub(crate) fn min_max(plane: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    if let Some(out) = crate::gpu::for_plane(w, h, crate::gpu::Work::Light).and_then(|g| g.min_max(plane, w, h, r).ok()) {
        return out;
    }
    min_max_cpu(plane, w, h, r)
}

pub(crate) fn min_max_cpu(plane: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut row_min, mut row_max) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
    row_min.par_chunks_mut(w).zip(row_max.par_chunks_mut(w)).zip(plane.par_chunks(w)).for_each_init(
        || RowScratch::new(w),
        |scratch, ((lo, hi), row)| row_extremes(row, r, lo, hi, scratch),
    );
    let (mut lo, mut hi) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
    lo.par_chunks_mut(w).zip(hi.par_chunks_mut(w)).enumerate().for_each(|(y, (lo, hi))| {
        let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
        lo.copy_from_slice(&row_min[y0 * w..(y0 + 1) * w]);
        hi.copy_from_slice(&row_max[y0 * w..(y0 + 1) * w]);
        for yy in y0 + 1..=y1 {
            lo.iter_mut().zip(&row_min[yy * w..(yy + 1) * w]).for_each(|(o, &v)| *o = o.min(v));
            hi.iter_mut().zip(&row_max[yy * w..(yy + 1) * w]).for_each(|(o, &v)| *o = o.max(v));
        }
    });
    (lo, hi)
}

/// Minimi e massimi parziali per [`row_extremes`], riusati da una riga all'altra.
struct RowScratch {
    prefix_min: Vec<f32>,
    prefix_max: Vec<f32>,
    suffix_min: Vec<f32>,
    suffix_max: Vec<f32>,
}

impl RowScratch {
    fn new(w: usize) -> Self {
        Self { prefix_min: vec![0.0; w], prefix_max: vec![0.0; w], suffix_min: vec![0.0; w], suffix_max: vec![0.0; w] }
    }
}

/// Minimo e massimo di `row` sulla finestra [x − r, x + r] (tagliata ai bordi della riga) di
/// ogni x, con l'algoritmo di van Herk / Gil-Werman: la riga è divisa in blocchi lunghi quanto
/// la finestra, di cui si tengono minimi e massimi progressivi da sinistra e da destra; ogni
/// finestra copre al più due blocchi, quindi bastano due confronti per pixel, qualunque sia `r`.
/// Il risultato è esatto (lo stesso del confronto con ogni vicino).
fn row_extremes(row: &[f32], r: usize, lo: &mut [f32], hi: &mut [f32], s: &mut RowScratch) {
    let w = row.len();
    let block = 2 * r + 1;
    for start in (0..w).step_by(block) {
        let end = (start + block).min(w);
        let (mut mn, mut mx) = (row[start], row[start]);
        for i in start..end {
            mn = mn.min(row[i]);
            mx = mx.max(row[i]);
            s.prefix_min[i] = mn;
            s.prefix_max[i] = mx;
        }
        let (mut mn, mut mx) = (row[end - 1], row[end - 1]);
        for i in (start..end).rev() {
            mn = mn.min(row[i]);
            mx = mx.max(row[i]);
            s.suffix_min[i] = mn;
            s.suffix_max[i] = mx;
        }
    }
    for x in 0..w {
        let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
        if a / block != b / block {
            lo[x] = s.suffix_min[a].min(s.prefix_min[b]);
            hi[x] = s.suffix_max[a].max(s.prefix_max[b]);
        } else if a % block == 0 {
            // Finestra tagliata a sinistra (o che copre la riga): dall'inizio del blocco a b.
            lo[x] = s.prefix_min[b];
            hi[x] = s.prefix_max[b];
        } else {
            // Tagliata a destra: b è la fine (della riga e) del blocco.
            lo[x] = s.suffix_min[a];
            hi[x] = s.suffix_max[a];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Il minimo e il massimo per confronto diretto con ogni vicino.
    fn naive(plane: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut lo, mut hi) = (vec![0.0; w * h], vec![0.0; w * h]);
        for y in 0..h {
            for x in 0..w {
                let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        mn = mn.min(plane[yy * w + xx]);
                        mx = mx.max(plane[yy * w + xx]);
                    }
                }
                lo[y * w + x] = mn;
                hi[y * w + x] = mx;
            }
        }
        (lo, hi)
    }

    /// A sharpened disk like Mars after strong sharpening: limb darkening (the disk brighter
    /// further in), the bright rind on the edge, the dark ring just inside it, the dark halo in
    /// the sky. Size, centre and radius.
    fn sharpened_disk() -> (Image, usize, f32, f32) {
        let (n, c, r0) = (160usize, 80.0f32, 60.0f32);
        let plane: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32 + 0.5 - c, (i / n) as f32 + 0.5 - c);
                let r = (x * x + y * y).sqrt();
                if r < r0 { 0.8 * (0.4 + 0.6 * (1.0 - (r / r0).powi(2)).sqrt()) } else { 0.02 }
            })
            .collect();
        let soft = blur(&plane, n, n, 1.0);
        let wide = blur(&soft, n, n, 2.0);
        let sharp = soft.iter().zip(&wide).map(|(s, w)| s + 2.5 * (s - w)).collect();
        (Image::new(n, n, vec![sharp], 16), n, c, r0)
    }

    /// Mean of `plane` over the pixels between `from` and `to` px inside the limb.
    fn ring_mean(plane: &[f32], n: usize, c: f32, r0: f32, from: f32, to: f32) -> f32 {
        let (mut sum, mut count) = (0.0f32, 0.0f32);
        for (i, v) in plane.iter().enumerate() {
            let (x, y) = ((i % n) as f32 + 0.5 - c, (i / n) as f32 + 0.5 - c);
            let depth = r0 - (x * x + y * y).sqrt();
            if depth >= from && depth < to {
                (sum, count) = (sum + v, count + 1.0);
            }
        }
        sum / count.max(1.0)
    }

    /// A stroke all around the disk, `depth` px inside its limb.
    fn circle_stroke(c: f32, r0: f32, depth: f32, radius: f32) -> Stroke {
        let points = (0..=180).map(|k| (k as f32 * 2.0).to_radians()).map(|a| [c + (r0 - depth) * a.cos(), c + (r0 - depth) * a.sin()]).collect();
        Stroke { points, radius, hardness: 0.5, erase: false }
    }

    #[test]
    fn painted_ring_under_the_limb_is_lifted_to_the_disk() {
        let (img, n, c, r0) = sharpened_disk();
        let p = DeringParams { strokes: vec![circle_stroke(c, r0, 4.0, 4.0)], ..Default::default() };
        let area = area(&p, &img);
        let fixed = dering(&img, &p, &area, None);
        let (before, after) = (&img.channels()[0], &fixed.channels()[0]);
        // The dark ring: the darkest half-pixel ring 2–7 px under the limb, against the disk
        // just inside it.
        let low = |plane: &[f32]| (0..10).map(|k| 2.0 + 0.5 * k as f32).map(|d| ring_mean(plane, n, c, r0, d, d + 0.5)).fold(f32::MAX, f32::min);
        let disk = ring_mean(before, n, c, r0, 8.0, 10.0);
        let (ring_before, ring_after) = (disk - low(before), disk - low(after));
        assert!(ring_before > 0.03, "the synthetic ring is there: {ring_before}");
        assert!(ring_after < 0.3 * ring_before, "ring left: {ring_after:.4} of {ring_before:.4}");
        // No bright rim: nothing under the stroke above the disk beside it.
        let top = (0..14).map(|k| 1.0 + 0.5 * k as f32).map(|d| ring_mean(after, n, c, r0, d, d + 0.5)).fold(f32::MIN, f32::max);
        assert!(top < disk + 0.01, "bright rim: {top:.4} over a disk of {disk:.4}");
        // The sky and the disk further in are not touched.
        // The sky: its dark halo may rise to the sky's level, never above it.
        let sky = ring_mean(before, n, c, r0, -14.0, -10.0);
        let glow = (0..18).map(|k| -10.0 + 0.5 * k as f32).map(|d| ring_mean(after, n, c, r0, d, d + 0.5)).fold(f32::MIN, f32::max);
        assert!(glow < sky + 0.005, "sky raised to {glow:.4} (sky at {sky:.4})");
        let inner = (ring_mean(after, n, c, r0, 14.0, 30.0) - ring_mean(before, n, c, r0, 14.0, 30.0)).abs();
        assert!(inner < 0.002, "disk inside moved by {inner:.4}");
        // The limb stays where it is: the edge at half the disk's brightness doesn't move out.
        let half = |plane: &[f32]| (0..40).map(|k| -3.0 + 0.1 * k as f32).find(|&d| ring_mean(plane, n, c, r0, d, d + 0.1) > 0.5 * disk).unwrap_or(f32::NAN);
        assert!((half(after) - half(before)).abs() < 0.25, "limb moved: {} → {}", half(before), half(after));
    }

    #[test]
    fn a_wide_band_under_the_stroke_stays() {
        // A flat field with a dark band 24 px wide, painted along its middle with a stroke 8 px wide.
        let (w, h) = (120usize, 80usize);
        let plane: Vec<f32> = (0..w * h).map(|i| if ((i % w) as f32 - 60.0).abs() < 12.0 { 0.3 } else { 0.6 }).collect();
        let img = Image::new(w, h, vec![blur(&plane, w, h, 1.5)], 16);
        let stroke = Stroke { points: (0..=40).map(|k| [60.0, 20.0 + k as f32]).collect(), radius: 4.0, hardness: 0.5, erase: false };
        let p = DeringParams { strokes: vec![stroke], ..Default::default() };
        let fixed = dering(&img, &p, &area(&p, &img), None);
        let moved = (0..w * h).map(|i| (fixed.channels()[0][i] - img.channels()[0][i]).abs()).fold(0.0f32, f32::max);
        assert!(moved < 0.02, "the band was lifted by {moved:.3}");
    }

    #[test]
    fn a_stroke_over_the_sky_and_a_plain_limb_changes_little() {
        // A disk without sharpening: nothing to lift, even painted over the edge and the sky.
        let (n, c, r0) = (160usize, 80.0f32, 60.0f32);
        let plane: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32 + 0.5 - c, (i / n) as f32 + 0.5 - c);
                if (x * x + y * y).sqrt() < r0 { 0.7 } else { 0.02 }
            })
            .collect();
        let img = Image::new(n, n, vec![blur(&plane, n, n, 1.5)], 16);
        let p = DeringParams { strokes: vec![circle_stroke(c, r0, 0.0, 6.0)], ..Default::default() };
        let fixed = dering(&img, &p, &area(&p, &img), None);
        let moved = (0..n * n).map(|i| (fixed.channels()[0][i] - img.channels()[0][i]).abs()).fold(0.0f32, f32::max);
        assert!(moved < 0.02, "a plain limb was changed by {moved:.3}");
    }

    #[test]
    fn min_max_matches_naive() {
        let mut s = 5u32;
        for (w, h) in [(1, 1), (1, 7), (7, 1), (13, 9), (40, 23)] {
            let plane: Vec<f32> = (0..w * h)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s % 1000) as f32 / 7.0 - 50.0
                })
                .collect();
            for r in [0, 1, 2, 3, 5, 6, 12, 30, 50] {
                assert_eq!(min_max_cpu(&plane, w, h, r), naive(&plane, w, h, r), "{w}×{h}, r = {r}");
            }
        }
    }
}

