//! Mosaics: overlapping frames of the same subject taken at the same focal length (the Moon,
//! the Sun, a large planet), joined into one image that is then processed like any other.
//!
//! - **Registration**, pair by pair: phase correlation of reduced copies, padded so frames that
//!   only partly overlap still give one unambiguous peak, checked by the normalised
//!   correlation of the overlap. Then, at full resolution, patches across the overlap are
//!   correlated one by one and a rotation + translation fitted to them (least squares, outliers
//!   dropped), a few times over: field rotation between frames is small but real.
//! - **Arrangement**: the best-overlapping pairs form a tree from the reference frame (the
//!   first); each frame's placement is its parent's composed with their relative placement.
//! - **Brightness**: transparency and exposure change between frames, so each gets per-channel
//!   gains from the overlap with the frames already placed, then a gentle brightness *plane*
//!   (vignetting and gradients differ from frame to frame, a gain alone leaves a step).
//! - **Edges**: each frame's dirty border (zero rows, darkened rim of the stack) is trimmed.
//! - **Blending**: multiband. Each frame is split in three frequency bands; the coarse band is
//!   mixed over the whole feather width, the fine band over a few pixels, so brightness
//!   differences fade slowly while detail changes over a short span and never shows a line.
//!   The sharper frame only wins in the fine band. Every channel uses the same weights, so
//!   colours (Mineral Moon tints) are not mixed up along the join.
//!
//! The frames and their placements are kept ([`Mosaic`]): the mosaic can be rebuilt with a frame
//! left out or nudged, and the processing on top of it stays as it is.

use crate::Image;
use crate::color::{ColorMode, working_planes};
use crate::fft::{FftConvolver, next_fast_size};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Where a frame sits in the mosaic: frame point p goes to scale·R(angle)·p + (x, y).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    pub x: f32,
    pub y: f32,
    /// Radians.
    pub angle: f32,
    /// Size of the frame's pixels in the reference frame's (refocusing between panels changes
    /// the image scale slightly). 1 in mosaics saved before it existed.
    #[serde(default = "one")]
    pub scale: f32,
}

fn one() -> f32 {
    1.0
}

impl Placement {
    pub const IDENTITY: Placement = Placement {
        x: 0.0,
        y: 0.0,
        angle: 0.0,
        scale: 1.0,
    };

    /// A rotation and translation, without change of scale.
    pub fn rigid(x: f32, y: f32, angle: f32) -> Placement {
        Placement { x, y, angle, scale: 1.0 }
    }

    pub fn apply(&self, [px, py]: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.angle.sin_cos();
        let k = self.scale;
        [k * (c * px - s * py) + self.x, k * (s * px + c * py) + self.y]
    }

    pub fn invert(&self, [qx, qy]: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.angle.sin_cos();
        let (dx, dy) = ((qx - self.x) / self.scale, (qy - self.y) / self.scale);
        [c * dx + s * dy, -s * dx + c * dy]
    }

    /// `self` after `inner`: a point of `inner`'s frame placed by `inner`, then by `self`.
    pub fn then(&self, inner: &Placement) -> Placement {
        let [x, y] = self.apply([inner.x, inner.y]);
        Placement {
            x,
            y,
            angle: self.angle + inner.angle,
            scale: self.scale * inner.scale,
        }
    }
}

/// One frame of a mosaic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MosaicTile {
    pub path: PathBuf,
    pub enabled: bool,
    /// `None` until registered, or when it overlaps no other frame.
    pub placement: Option<Placement>,
    /// Per-channel brightness factors.
    pub gain: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MosaicParams {
    /// Width (px) over which a frame fades out towards its border.
    pub feather: f32,
    /// Even out the frames' brightness.
    pub match_brightness: bool,
    /// Where frames overlap, let the sharper one count more.
    pub prefer_sharp: bool,
    /// Cut the result to the largest rectangle covered by the frames (no empty corners).
    pub crop_empty: bool,
}

impl Default for MosaicParams {
    fn default() -> Self {
        Self {
            feather: 80.0,
            match_brightness: true,
            prefer_sharp: true,
            crop_empty: false,
        }
    }
}

/// A mosaic as saved: its frames (by file) and how they are joined.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mosaic {
    pub tiles: Vec<MosaicTile>,
    pub params: MosaicParams,
}

impl Mosaic {
    pub fn new(paths: Vec<PathBuf>) -> Self {
        Self {
            tiles: paths
                .into_iter()
                .map(|path| MosaicTile {
                    path,
                    enabled: true,
                    placement: None,
                    gain: [1.0; 3],
                })
                .collect(),
            params: MosaicParams::default(),
        }
    }
}

/// How two frames overlap: the placement of the second in the first's coordinates.
#[derive(Clone, Copy, Debug)]
pub struct PairMatch {
    pub placement: Placement,
    /// Normalised correlation of the overlap's fine detail (‥1).
    pub score: f32,
    /// The overlap's bounding box in the second frame (x0, y0, x1, y1).
    pub overlap: [f32; 4],
    /// The overlap's share of the smaller frame (0‥1).
    pub share: f32,
}

/// Lowest normalised correlation of a pair's overlap to count as overlapping.
const MIN_SCORE: f32 = 0.5;
/// Smallest overlap, as a fraction of the smaller frame.
const MIN_OVERLAP: f32 = 0.03;
/// Side of the reduced copies used to find the overlap.
const COARSE_SIDE: usize = 640;
/// Border of a frame left out (stacking software leaves ragged edges).
const INSET: f32 = 4.0;

/// A luminance plane with its size.
pub struct Plane {
    pub data: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    pub fn luminance(img: &Image) -> Plane {
        Plane {
            data: working_planes(img, ColorMode::Luminance).swap_remove(0),
            w: img.width(),
            h: img.height(),
        }
    }

    fn reduced(&self, f: usize) -> Plane {
        let data = crate::image::downscale_plane(&self.data, self.w, self.h, f);
        Plane {
            data,
            w: (self.w / f).max(1),
            h: (self.h / f).max(1),
        }
    }

    /// Without its smooth part: what is left after subtracting a blurred copy.
    fn detail(&self) -> Plane {
        let smooth = crate::mask::gaussian_approx(&self.data, self.w, self.h, 3.0);
        Plane {
            data: self.data.iter().zip(&smooth).map(|(v, s)| v - s).collect(),
            w: self.w,
            h: self.h,
        }
    }

    /// Without slow brightness variation (vignetting, haze): the plane minus a wide blur,
    /// where the subject is (the dark sky stays flat so the outline keeps its edge).
    fn flattened(&self) -> Plane {
        let sigma = (self.w.min(self.h) as f32 / 12.0).max(4.0);
        let smooth = crate::mask::gaussian_approx(&self.data, self.w, self.h, sigma);
        Plane {
            data: self.data.iter().zip(&smooth).map(|(v, s)| v - 0.9 * s).collect(),
            w: self.w,
            h: self.h,
        }
    }

    /// Bilinear sample; `None` outside.
    fn sample(&self, x: f32, y: f32) -> Option<f32> {
        let (x, y) = (x - 0.5, y - 0.5);
        if x < 0.0 || y < 0.0 || x > (self.w - 1) as f32 || y > (self.h - 1) as f32 {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| self.data[y * self.w + x];
        let top = at(x0, y0) + tx * (at(x1, y0) - at(x0, y0));
        let bottom = at(x0, y1) + tx * (at(x1, y1) - at(x0, y1));
        Some(top + ty * (bottom - top))
    }
}

/// Where `b` sits on `a` (both luminance, same scale), or `None` if they don't overlap.
pub fn match_pair(a: &Plane, b: &Plane) -> Option<PairMatch> {
    match_pair_checked(a, b).ok()
}

/// Like [`match_pair`], but when the frames don't match it says how close the best candidate
/// came: `Err(Some(score))` (detail correlation below [`MIN_SCORE`]), or `Err(None)` when no
/// placement even gives an overlap worth checking.
pub fn match_pair_checked(a: &Plane, b: &Plane) -> Result<PairMatch, Option<f32>> {
    let f = a.w.max(a.h).max(b.w).max(b.h).div_ceil(COARSE_SIDE).max(1);
    // Vignetting and haze differ between frames: the coarse search sees them flattened.
    let (sa, sb) = (a.reduced(f).flattened(), b.reduced(f).flattened());
    let coarse = coarse_offset(&sa, &sb).ok_or(None)?;
    let mut placement = Placement::rigid(coarse.x * f as f32, coarse.y * f as f32, coarse.angle);
    for _ in 0..4 {
        placement = refine(a, b, placement, false).unwrap_or(placement);
    }
    // Checked on the fine detail only: large smooth shapes (the limb, a mare) correlate
    // passably even where frames don't match.
    let g = (f / 2).max(1);
    let (da, db) = (a.reduced(g).detail(), b.reduced(g).detail());
    let score_of = |p: &Placement| {
        overlap_correlation(
            &da,
            &db,
            &Placement {
                x: p.x / g as f32,
                y: p.y / g as f32,
                ..*p
            },
            1,
        )
    };
    let mut score = score_of(&placement).ok_or(None)?;
    // Then with the scale free too (refocusing between panels): kept only if the detail matches
    // better, since moving shadows or refraction can also pull the fitted scale a little.
    let mut free = placement;
    for _ in 0..3 {
        free = refine(a, b, free, true).unwrap_or(free);
    }
    if free.scale != 1.0
        && let Some(s) = score_of(&free)
        && s > score + 0.005
    {
        (placement, score) = (free, s);
    }
    if score < MIN_SCORE {
        return Err(Some(score));
    }
    // The overlap, from a grid of points of `b` landing inside `a`.
    const N: usize = 48;
    let (mut x0, mut y0, mut x1, mut y1, mut inside) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN, 0usize);
    for j in 0..N {
        for i in 0..N {
            let p = [(i as f32 + 0.5) / N as f32 * b.w as f32, (j as f32 + 0.5) / N as f32 * b.h as f32];
            let q = placement.apply(p);
            if q[0] >= 0.0 && q[1] >= 0.0 && q[0] < a.w as f32 && q[1] < a.h as f32 {
                (x0, y0, x1, y1, inside) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]), inside + 1);
            }
        }
    }
    let share = inside as f32 / (N * N) as f32 * (b.w * b.h) as f32 / (a.w * a.h).min(b.w * b.h) as f32;
    Ok(PairMatch {
        placement,
        score,
        overlap: [x0, y0, x1, y1],
        share: share.min(1.0),
    })
}

/// Placement of `b` on `a` (reduced copies): the best of the strongest phase-correlation
/// peaks, with `b` turned by a few small angles (field rotation between frames blurs the peak).
fn coarse_offset(a: &Plane, b: &Plane) -> Option<Placement> {
    let (pw, ph) = (next_fast_size(a.w + b.w), next_fast_size(a.h + b.h));
    let plan = FftConvolver::plan(pw, ph);
    let fa = plan.forward(&padded(a, pw, ph));
    let centre = [b.w as f32 / 2.0, b.h as f32 / 2.0];
    let mut best: Option<(Placement, f32)> = None;
    let readings = |p: usize, n: usize, lo: f32, hi: f32| -> Vec<f32> {
        let (p, n) = (p as f32, n as f32);
        [p, p - n, -p, n - p].into_iter().filter(|&v| v > lo && v < hi).collect()
    };
    for degrees in [0.0f32, -1.0, 1.0, -2.0, 2.0] {
        let angle = degrees.to_radians();
        // `b` turned about its centre: u = R(p − c) + c.
        let turn = Placement::rigid(0.0, 0.0, angle);
        let turned = if degrees == 0.0 {
            Plane { data: b.data.clone(), w: b.w, h: b.h }
        } else {
            let mean = b.data.iter().sum::<f32>() / b.data.len() as f32;
            let data = (0..b.w * b.h)
                .map(|i| {
                    let u = [(i % b.w) as f32 + 0.5 - centre[0], (i / b.w) as f32 + 0.5 - centre[1]];
                    let [x, y] = turn.invert(u);
                    b.sample(x + centre[0], y + centre[1]).unwrap_or(mean)
                })
                .collect();
            Plane { data, w: b.w, h: b.h }
        };
        let fb = plan.forward(&padded(&turned, pw, ph));
        // Pure phase correlation gives the sharpest peaks for detail, a partial one copes better
        // with a narrow overlap: peaks of both are tried.
        for power in [1.0f32, 0.5] {
            let cross = fb
                .par_iter()
                .zip(&fa)
                .map(|(m, r)| {
                    let c = r * m.conj();
                    let mag = c.norm();
                    if mag > 1e-12 { c / mag.powf(power) } else { Default::default() }
                })
                .collect();
            let mut surface = plan.inverse(cross);
            // A peak at p means an offset of ±p modulo the padded size; every reading that keeps
            // the frames overlapping is checked on the overlap itself, for a few peaks (repeated
            // texture, the limb).
            for _ in 0..8 {
                let (peak, _) = surface.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
                let (px, py) = (peak % pw, peak / pw);
                for tx in readings(px, pw, -(b.w as f32), a.w as f32) {
                    for ty in readings(py, ph, -(b.h as f32), a.h as f32) {
                        // Frame point p lands at t + R(p − c) + c.
                        let [rx, ry] = turn.apply(centre);
                        let candidate = Placement::rigid(tx + centre[0] - rx, ty + centre[1] - ry, angle);
                        if let Some(score) = overlap_correlation(a, b, &candidate, 2)
                            && best.is_none_or(|(_, s)| score > s)
                        {
                            best = Some((candidate, score));
                        }
                    }
                }
                for dy in -8i64..=8 {
                    for dx in -8i64..=8 {
                        let (x, y) = ((px as i64 + dx).rem_euclid(pw as i64) as usize, (py as i64 + dy).rem_euclid(ph as i64) as usize);
                        surface[y * pw + x] = f32::MIN;
                    }
                }
            }
        }
    }
    best.map(|(p, _)| p)
}

/// `p` tapered towards its border, its weighted mean removed (otherwise the frames' outlines
/// themselves correlate, best at no offset at all), in a `pw`×`ph` zero canvas.
fn padded(p: &Plane, pw: usize, ph: usize) -> Vec<f32> {
    let ramp = |i: usize, n: usize| {
        let edge = (n as f32 * 0.08).max(4.0);
        (i.min(n - 1 - i) as f32 / edge).min(1.0)
    };
    let weight = |x: usize, y: usize| ramp(x, p.w) * ramp(y, p.h);
    let (mut sum, mut total) = (0.0f64, 0.0f64);
    for y in 0..p.h {
        for x in 0..p.w {
            (sum, total) = (sum + (weight(x, y) * p.data[y * p.w + x]) as f64, total + weight(x, y) as f64);
        }
    }
    let mean = (sum / total.max(1e-9)) as f32;
    let mut out = vec![0.0f32; pw * ph];
    for y in 0..p.h {
        for x in 0..p.w {
            out[y * pw + x] = (p.data[y * p.w + x] - mean) * weight(x, y);
        }
    }
    out
}

/// Normalised correlation of `a` and `b` placed on it, over their overlap (every `step` px of
/// `a`); `None` if the overlap is too small.
fn overlap_correlation(a: &Plane, b: &Plane, placement: &Placement, step: usize) -> Option<f32> {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for y in (0..a.h).step_by(step) {
        for x in (0..a.w).step_by(step) {
            let q = [x as f32 + 0.5, y as f32 + 0.5];
            let [bx, by] = placement.invert(q);
            if let Some(vb) = b.sample(bx, by) {
                let (va, vb) = (a.data[y * a.w + x] as f64, vb as f64);
                (n, sa, sb) = (n + 1.0, sa + va, sb + vb);
                (saa, sbb, sab) = (saa + va * va, sbb + vb * vb, sab + va * vb);
            }
        }
    }
    let smaller = (a.w * a.h).min(b.w * b.h) as f64 / (step * step) as f64;
    if n < MIN_OVERLAP as f64 * smaller || n < 64.0 {
        return None;
    }
    let cov = sab / n - (sa / n) * (sb / n);
    let (va, vb) = (saa / n - (sa / n).powi(2), sbb / n - (sb / n).powi(2));
    (va > 1e-12 && vb > 1e-12).then(|| (cov / (va * vb).sqrt()) as f32)
}

/// Better placement of `b` on `a` from patches across the overlap, each correlated after
/// resampling `b` onto `a` with the current placement; a rotation and translation is fitted
/// to them. `None` when too few patches have detail.
fn refine(a: &Plane, b: &Plane, current: Placement, free_scale: bool) -> Option<Placement> {
    // The overlap's bounding box in `a`.
    let corners = [[0.0, 0.0], [b.w as f32, 0.0], [0.0, b.h as f32], [b.w as f32, b.h as f32]].map(|p| current.apply(p));
    let (x0, x1) = (
        corners.iter().map(|c| c[0]).fold(f32::MAX, f32::min).max(0.0),
        corners.iter().map(|c| c[0]).fold(f32::MIN, f32::max).min(a.w as f32),
    );
    let (y0, y1) = (
        corners.iter().map(|c| c[1]).fold(f32::MAX, f32::min).max(0.0),
        corners.iter().map(|c| c[1]).fold(f32::MIN, f32::max).min(a.h as f32),
    );
    // Patches as large as a narrow overlap allows (at least 32 px), at most 256.
    let narrow = (x1 - x0).min(y1 - y0);
    let side = ((narrow / 2.5).max((narrow * 0.8).min(64.0)) as usize).min(256) & !1;
    if side < 32 {
        return None;
    }
    let plan = FftConvolver::plan(side, side);
    let half = side as f32 / 2.0;
    let centres: Vec<[f32; 2]> = (0..4)
        .flat_map(|j| (0..4).map(move |i| (i, j)))
        .map(|(i, j)| [x0 + half + (x1 - x0 - side as f32) * i as f32 / 3.0, y0 + half + (y1 - y0 - side as f32) * j as f32 / 3.0])
        .collect();
    let pairs: Vec<([f32; 2], [f32; 2])> = centres
        .par_iter()
        .filter_map(|&c| {
            let mut pa = Vec::with_capacity(side * side);
            let mut pb = Vec::with_capacity(side * side);
            for v in 0..side {
                for u in 0..side {
                    let q = [c[0] - half + u as f32 + 0.5, c[1] - half + v as f32 + 0.5];
                    pa.push(a.sample(q[0], q[1])?);
                    let [bx, by] = current.invert(q);
                    pb.push(b.sample(bx, by)?);
                }
            }
            // Skip featureless patches (sky, a flat mare).
            let mean = pa.iter().sum::<f32>() / pa.len() as f32;
            let var = pa.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / pa.len() as f32;
            if var.sqrt() < 0.01 {
                return None;
            }
            let [dx, dy] = crate::align::phase_correlate(&plan, &crate::align::taper(&pa, side, side), &crate::align::taper(&pb, side, side), side);
            // a(c) shows what b-on-a shows at c − d.
            Some((current.invert([c[0] - dx, c[1] - dy]), c))
        })
        .collect();
    if pairs.len() < 3 {
        return None;
    }
    let mut fit = rigid_fit(&pairs, free_scale)?;
    // Drop patches that disagree (moving shadows near the terminator, noise) and fit again.
    let residual = |p: &([f32; 2], [f32; 2]), t: &Placement| {
        let q = t.apply(p.0);
        (q[0] - p.1[0]).hypot(q[1] - p.1[1])
    };
    let kept: Vec<_> = pairs.iter().copied().filter(|p| residual(p, &fit) < 1.5).collect();
    if kept.len() >= 3 && kept.len() < pairs.len() {
        fit = rigid_fit(&kept, free_scale)?;
    }
    Some(fit)
}

/// Rotation, scale and translation taking the first points onto the second (least squares).
/// The scale is left at 1 unless it differs by more than the fit's own uncertainty, and is
/// bounded to [`MAX_SCALE`]: the frames are taken at the same focal length.
fn rigid_fit(pairs: &[([f32; 2], [f32; 2])], free_scale: bool) -> Option<Placement> {
    let n = pairs.len() as f64;
    let (mut px, mut py, mut qx, mut qy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (p, q) in pairs {
        (px, py, qx, qy) = (px + p[0] as f64, py + p[1] as f64, qx + q[0] as f64, qy + q[1] as f64);
    }
    let (px, py, qx, qy) = (px / n, py / n, qx / n, qy / n);
    let (mut sxx, mut sxy, mut spp) = (0.0f64, 0.0f64, 0.0f64);
    for (p, q) in pairs {
        let (ax, ay, bx, by) = (p[0] as f64 - px, p[1] as f64 - py, q[0] as f64 - qx, q[1] as f64 - qy);
        sxx += ax * bx + ay * by;
        sxy += ax * by - ay * bx;
        spp += ax * ax + ay * ay;
    }
    if sxx.abs() + sxy.abs() < 1e-9 || spp < 1e-9 {
        return None;
    }
    let angle = sxy.atan2(sxx);
    // Patches spread less than ~100 px apart say little about scale: keep 1.
    let mut scale = if free_scale && spp / n > 100.0f64.powi(2) { sxx.hypot(sxy) / spp } else { 1.0 };
    if (scale - 1.0).abs() < 2e-4 {
        scale = 1.0;
    }
    let scale = scale.clamp(1.0 / MAX_SCALE as f64, MAX_SCALE as f64);
    let (s, c) = angle.sin_cos();
    Some(Placement {
        x: (qx - scale * (c * px - s * py)) as f32,
        y: (qy - scale * (s * px + c * py)) as f32,
        angle: angle as f32,
        scale: scale as f32,
    })
}

/// Largest change of image scale between frames that the alignment follows (refocusing).
const MAX_SCALE: f32 = 1.04;

/// Placements of all frames relative to the first enabled one; `None` for those that overlap
/// none of the others. `report(done, total)` follows the pairs.
pub fn arrange(planes: &[Option<&Plane>], report: &(dyn Fn(usize, usize) + Sync)) -> Vec<Option<Placement>> {
    let enabled: Vec<bool> = planes.iter().map(Option::is_some).collect();
    tree(&enabled, &match_all(planes, report))
}

/// Every overlapping pair (first index lower) with the second frame's placement on the first.
pub fn match_all(planes: &[Option<&Plane>], report: &(dyn Fn(usize, usize) + Sync)) -> Vec<((usize, usize), PairMatch)> {
    match_from(planes, 0, report)
}

/// Like `match_all`, but only the pairs whose second frame is `from` or later: the overlaps of
/// frames just added, with each other and with those already there.
pub fn match_from(planes: &[Option<&Plane>], from: usize, report: &(dyn Fn(usize, usize) + Sync)) -> Vec<((usize, usize), PairMatch)> {
    match_from_checked(planes, from, report).0
}

/// Like [`match_from`], and also the pairs that came close without matching, with the best
/// detail correlation found (to tell the user why a frame is left out).
pub fn match_from_checked(planes: &[Option<&Plane>], from: usize, report: &(dyn Fn(usize, usize) + Sync)) -> (Vec<((usize, usize), PairMatch)>, Vec<((usize, usize), f32)>) {
    let n = planes.len();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (from.max(i + 1)..n).map(move |j| (i, j)))
        .filter(|&(i, j)| planes[i].is_some() && planes[j].is_some())
        .collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<((usize, usize), Result<PairMatch, Option<f32>>)> = pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let m = match_pair_checked(planes[i]?, planes[j]?);
            report(done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, pairs.len());
            Some(((i, j), m))
        })
        .collect();
    let mut found = Vec::new();
    let mut near = Vec::new();
    for (pair, r) in results {
        match r {
            Ok(m) => found.push((pair, m)),
            Err(Some(score)) => near.push((pair, score)),
            Err(None) => {}
        }
    }
    (found, near)
}

/// Placements of the `enabled` frames from their pairwise `matches`: the best overlaps form a
/// tree from the first enabled frame (maximum spanning tree, Prim), then every overlap is
/// taken into account at once ([`adjust`]), so the joins off the tree line up too.
pub fn tree(enabled: &[bool], matches: &[((usize, usize), PairMatch)]) -> Vec<Option<Placement>> {
    let placed = extend(enabled, matches, vec![None; enabled.len()]);
    adjust(enabled, matches, placed)
}

/// Global adjustment: the placements (scale, rotation, translation) that agree best with all the
/// pairwise overlaps together, the reference frame fixed. Each overlap gives a few points that
/// must land on the same spot from both frames (a linear least-squares problem). An overlap
/// that disagrees with the others by more than a few pixels (a wrong match) is dropped, unless
/// a frame would be left without any.
pub fn adjust(enabled: &[bool], matches: &[((usize, usize), PairMatch)], placed: Vec<Option<Placement>>) -> Vec<Option<Placement>> {
    let Some(root) = placed.iter().zip(enabled).position(|(p, &e)| e && p.is_some_and(|p| p == Placement::IDENTITY)) else {
        return placed;
    };
    let usable: Vec<&((usize, usize), PairMatch)> = matches
        .iter()
        .filter(|((i, j), _)| enabled[*i] && enabled[*j] && placed[*i].is_some() && placed[*j].is_some())
        .collect();
    // Only worth it when some frame is reached by more than one overlap.
    let frames: Vec<usize> = (0..placed.len()).filter(|&k| enabled[k] && placed[k].is_some() && k != root).collect();
    if usable.len() <= frames.len() || frames.is_empty() {
        return placed;
    }
    let mut keep = vec![true; usable.len()];
    let mut result = placed.clone();
    for _round in 0..3 {
        let Some(solved) = solve_placements(root, &frames, &usable, &keep, &placed) else { break };
        // Residual of every overlap under the solution (px, worst of its points).
        let residuals: Vec<f32> = usable
            .iter()
            .map(|((i, j), m)| {
                pair_points(m)
                    .iter()
                    .map(|&p| {
                        let (qa, qb) = (solved[*i].expect("placed").apply(m.placement.apply(p)), solved[*j].expect("placed").apply(p));
                        (qa[0] - qb[0]).hypot(qa[1] - qb[1])
                    })
                    .fold(0.0f32, f32::max)
            })
            .collect();
        result = solved;
        // Drop the worst disagreeing overlap if every frame keeps another one.
        let worst = (0..usable.len()).filter(|&e| keep[e] && residuals[e] > 3.0).max_by(|&a, &b| residuals[a].total_cmp(&residuals[b]));
        let Some(e) = worst else { break };
        let ((i, j), _) = usable[e];
        let others = |k: usize| (0..usable.len()).filter(|&f| f != e && keep[f] && (usable[f].0.0 == k || usable[f].0.1 == k)).count();
        if others(*i) == 0 || others(*j) == 0 {
            break;
        }
        keep[e] = false;
    }
    result
}

/// Points of an overlap (in the second frame) used to tie the two frames together.
fn pair_points(m: &PairMatch) -> Vec<[f32; 2]> {
    let [x0, y0, x1, y1] = m.overlap;
    (0..3)
        .flat_map(|j| (0..3).map(move |i| [x0 + (x1 - x0) * (0.1 + 0.4 * i as f32), y0 + (y1 - y0) * (0.1 + 0.4 * j as f32)]))
        .collect()
}

/// Least-squares placements of `frames` (each q = [a −b; b a]·p + t) from the kept overlaps.
fn solve_placements(root: usize, frames: &[usize], usable: &[&((usize, usize), PairMatch)], keep: &[bool], placed: &[Option<Placement>]) -> Option<Vec<Option<Placement>>> {
    const UNIT: f64 = 1000.0; // pixel coordinates in thousands, for a well-conditioned system
    let n = frames.len() * 4;
    let index = |k: usize| frames.iter().position(|&f| f == k);
    let mut m = vec![vec![0.0f64; n]; n];
    let mut r = vec![0.0f64; n];
    // One equation: Σ coef·unknown = rhs, weight w.
    let mut add = |terms: &[(usize, f64)], rhs: f64, w: f64| {
        for &(a, ca) in terms {
            for &(b, cb) in terms {
                m[a][b] += w * ca * cb;
            }
            r[a] += w * ca * rhs;
        }
    };
    for (e, ((i, j), pm)) in usable.iter().enumerate() {
        if !keep[e] {
            continue;
        }
        let w = (pm.score as f64).powi(2);
        for p in pair_points(pm) {
            let pb = [p[0] as f64 / UNIT, p[1] as f64 / UNIT];
            let pa = pm.placement.apply(p);
            let pa = [pa[0] as f64 / UNIT, pa[1] as f64 / UNIT];
            // T_j(pb) − T_i(pa) = 0, per axis; the root's terms are known.
            for axis in 0..2 {
                let mut terms = Vec::with_capacity(8);
                let mut rhs = 0.0;
                for (k, pt, sign) in [(*j, pb, 1.0), (*i, pa, -1.0)] {
                    // x: a·px − b·py + tx ; y: b·px + a·py + ty
                    let (ca, cb) = if axis == 0 { (pt[0], -pt[1]) } else { (pt[1], pt[0]) };
                    match index(k) {
                        Some(f) => {
                            terms.push((4 * f, sign * ca));
                            terms.push((4 * f + 1, sign * cb));
                            terms.push((4 * f + 2 + axis, sign));
                        }
                        None if k == root => rhs -= sign * pt[axis],
                        None => return None,
                    }
                }
                add(&terms, rhs, w);
            }
        }
    }
    // A faint pull towards the tree's placements keeps the system solvable in any layout.
    for (f, &k) in frames.iter().enumerate() {
        let p = placed[k]?;
        let (s, c) = p.angle.sin_cos();
        let prior = [p.scale as f64 * c as f64, p.scale as f64 * s as f64, p.x as f64 / UNIT, p.y as f64 / UNIT];
        for (u, v) in prior.iter().enumerate() {
            add(&[(4 * f + u, 1.0)], *v, 1e-6);
        }
    }
    let x = solve_dense(m, r)?;
    let mut out = placed.to_vec();
    for (f, &k) in frames.iter().enumerate() {
        let (a, b) = (x[4 * f], x[4 * f + 1]);
        let scale = a.hypot(b);
        if !(1.0 / MAX_SCALE as f64 - 0.01..=MAX_SCALE as f64 + 0.01).contains(&scale) {
            return None;
        }
        out[k] = Some(Placement {
            x: (x[4 * f + 2] * UNIT) as f32,
            y: (x[4 * f + 3] * UNIT) as f32,
            angle: b.atan2(a) as f32,
            scale: scale as f32,
        });
    }
    Some(out)
}

/// Gaussian elimination with partial pivoting.
fn solve_dense(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let n = r.len();
    for i in 0..n {
        let p = (i..n).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        if m[p][i].abs() < 1e-14 {
            return None;
        }
        m.swap(i, p);
        r.swap(i, p);
        for j in i + 1..n {
            let f = m[j][i] / m[i][i];
            if f != 0.0 {
                for k in i..n {
                    m[j][k] -= f * m[i][k];
                }
                r[j] -= f * r[i];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (r[i] - (i + 1..n).map(|k| m[i][k] * x[k]).sum::<f64>()) / m[i][i];
    }
    Some(x)
}

/// Places the enabled frames still without a placement from those that have one, following
/// the best overlaps; frames already placed stay where they are. With none placed, the first
/// enabled frame is the reference.
pub fn extend(enabled: &[bool], matches: &[((usize, usize), PairMatch)], mut placed: Vec<Option<Placement>>) -> Vec<Option<Placement>> {
    if !placed.iter().zip(enabled).any(|(p, &e)| e && p.is_some()) {
        let Some(root) = enabled.iter().position(|&e| e) else {
            return placed;
        };
        placed[root] = Some(Placement::IDENTITY);
    }
    loop {
        let next = matches
            .iter()
            .filter(|((i, j), _)| enabled[*i] && enabled[*j])
            .filter_map(|((i, j), m)| match (placed[*i], placed[*j]) {
                (Some(pi), None) => Some((*j, pi.then(&m.placement), m.score)),
                (None, Some(pj)) => Some((*i, pj.then(&inverse(&m.placement)), m.score)),
                _ => None,
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        match next {
            Some((k, p, _)) => placed[k] = Some(p),
            None => break,
        }
    }
    placed
}

fn inverse(p: &Placement) -> Placement {
    let inv = Placement {
        x: 0.0,
        y: 0.0,
        angle: -p.angle,
        scale: 1.0 / p.scale,
    };
    let [x, y] = inv.apply([-p.x, -p.y]);
    Placement { x, y, ..inv }
}

/// Per-channel gains evening out the frames' brightness: each frame against all the frames
/// already evened out where they overlap, from the reference outwards.
pub fn brightness(images: &[Option<&Image>], placements: &[Option<Placement>]) -> Vec<[f32; 3]> {
    let n = images.len();
    let mut gains = vec![[1.0f32; 3]; n];
    let order: Vec<usize> = (0..n).filter(|&i| images[i].is_some() && placements[i].is_some()).collect();
    let margins: Vec<[f32; 4]> = images.iter().map(|i| i.map_or([INSET; 4], margins)).collect();
    for (k, &i) in order.iter().enumerate().skip(1) {
        let (Some(img), Some(pi)) = (images[i], placements[i]) else {
            continue;
        };
        let (mut own, mut others) = ([0.0f64; 3], [0.0f64; 3]);
        let step = (img.width().max(img.height()) / 300).max(1);
        for y in (0..img.height()).step_by(step) {
            for x in (0..img.width()).step_by(step) {
                let q = pi.apply([x as f32 + 0.5, y as f32 + 0.5]);
                let v = pixel(img, x, y);
                // Bright enough to measure (not the sky), not near saturation.
                if crate::color::luma(v) < 0.08 || v.iter().any(|&c| c > 0.97) {
                    continue;
                }
                for &j in &order[..k] {
                    let (Some(other), Some(pj)) = (images[j], placements[j]) else {
                        continue;
                    };
                    let [ox, oy] = pj.invert(q);
                    if edge_distance(&margins[j], other.width() as f32, other.height() as f32, ox, oy) <= 0.0 {
                        continue;
                    }
                    let o = pixel(other, ox as usize, oy as usize);
                    for c in 0..3 {
                        own[c] += v[c] as f64;
                        others[c] += (o[c] * gains[j][c]) as f64;
                    }
                }
            }
        }
        if own[1] > 0.0 {
            gains[i] = std::array::from_fn(|c| if own[c] > 1e-9 { (others[c] / own[c]).clamp(0.25, 4.0) as f32 } else { 1.0 });
        }
    }
    gains
}

fn pixel(img: &Image, x: usize, y: usize) -> [f32; 3] {
    let i = y * img.width() + x;
    match img.channels() {
        [r, g, b] => [r[i], g[i], b[i]],
        [m] => [m[i]; 3],
        _ => [0.0; 3],
    }
}

/// Bounding box (x, y, w, h) of the placed frames, in the reference frame's coordinates.
pub fn bounds(sizes: &[(usize, usize)], placements: &[Option<Placement>]) -> Option<(f32, f32, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (&(w, h), p) in sizes.iter().zip(placements) {
        let Some(p) = p else { continue };
        for c in [[0.0, 0.0], [w as f32, 0.0], [0.0, h as f32], [w as f32, h as f32]] {
            let [x, y] = p.apply(c);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    (x1 > x0).then(|| (x0.floor(), y0.floor(), (x1.ceil() - x0.floor()) as usize, (y1.ceil() - y0.floor()) as usize))
}

/// Distance (px) from (x, y) to the border of the usable part of a `w`×`h` frame; ≤ 0 outside.
fn edge_distance(m: &[f32; 4], w: f32, h: f32, x: f32, y: f32) -> f32 {
    (x - m[0]).min(y - m[1]).min(w - m[2] - x).min(h - m[3] - y)
}

/// Margins (left, top, right, bottom) of a frame to leave out: [`INSET`] plus any dirty rim of
/// the stack: rows/columns of exact zeros, or markedly darker than the ones a few pixels in.
pub fn margins(img: &Image) -> [f32; 4] {
    let (w, h) = (img.width(), img.height());
    // Only stripes along the border are read: the luminance of those pixels alone.
    let luma = |i: usize| match img.channels() {
        [r, g, b] => crate::color::luma([r[i], g[i], b[i]]),
        [m] => m[i],
        _ => 0.0,
    };
    // Mean of the stripe `k` pixels in from `side` (0 left, 1 top, 2 right, 3 bottom); and whether it is all zero.
    let stripe = |side: usize, k: usize| -> Option<(f32, bool)> {
        let (len, depth) = if side % 2 == 0 { (h, w) } else { (w, h) };
        if k >= depth {
            return None;
        }
        let (mut sum, mut zero) = (0.0f64, true);
        for i in 0..len {
            let (x, y) = match side {
                0 => (k, i),
                1 => (i, k),
                2 => (w - 1 - k, i),
                _ => (i, h - 1 - k),
            };
            let v = luma(y * w + x);
            sum += v as f64;
            zero &= v.abs() < 1e-6;
        }
        Some(((sum / len as f64) as f32, zero))
    };
    std::array::from_fn(|side| {
        let mut k = 0;
        while k < TRIM_CAP {
            let Some((mean, zero)) = stripe(side, k) else { break };
            let inner = stripe(side, k + TRIM_LOOK).map(|(m, _)| m).unwrap_or(0.0);
            if zero || (inner > 0.1 && mean < 0.75 * inner) {
                k += 1;
            } else {
                break;
            }
        }
        INSET + k as f32
    })
}

/// Largest dirty rim trimmed from a frame (px).
const TRIM_CAP: usize = 48;
/// How far inside a rim stripe is compared with.
const TRIM_LOOK: usize = 10;

/// Brightness correction of one frame, per channel: a factor a + b·u + c·v (u, v ∈ [-1, 1]
/// across the frame) and an offset (each frame has its own veil of scattered sky light).
#[derive(Clone, Copy)]
struct Shade {
    plane: [[f32; 3]; 3],
    offset: [f32; 3],
}
const NO_SHADE: Shade = Shade {
    plane: [[1.0; 3], [0.0; 3], [0.0; 3]],
    offset: [0.0; 3],
};

fn shade_at(s: &Shade, c: usize, u: f32, v: f32) -> f32 {
    (s.plane[0][c] + s.plane[1][c] * u + s.plane[2][c] * v).clamp(0.7, 1.4)
}

/// Strongest vignetting followed: corners at most this much darker than the centre (e^0.6 ≈ 1.8×).
const MAX_VIGNETTE: f32 = 0.6;

struct Tile<'a> {
    img: &'a Image,
    place: Placement,
    gain: [f32; 3],
    quality: f32,
    margin: [f32; 4],
    shade: Shade,
    /// Smooth brightness found from all the overlaps ([`fit_flat`]): the value is ×
    /// e^(e + k·r² + tu·u + tv·v), with r = 1 in the corners; `[e, k, tu, tv]`.
    flat: [f32; 4],
}

impl Tile<'_> {
    fn size(&self) -> (f32, f32) {
        (self.img.width() as f32, self.img.height() as f32)
    }

    /// Frame coordinates of canvas point `q`, and the distance to the usable border (≤ 0 outside).
    fn locate(&self, q: [f32; 2]) -> ([f32; 2], f32) {
        let t = self.place.invert(q);
        let (tw, th) = self.size();
        (t, edge_distance(&self.margin, tw, th, t[0], t[1]))
    }

    /// Value of every channel at frame point `t`, with its gain applied and the vignetting undone.
    fn base(&self, t: [f32; 2]) -> [f32; 3] {
        let raw = bilinear(self.img, t[0], t[1]);
        let mono = self.img.channels().len() != 3;
        let [e, k, tu, tv] = self.flat;
        let flat = if self.flat == [0.0; 4] {
            1.0
        } else {
            let (w, h) = self.size();
            (-(e + k * radius2((w, h), t) + tu * (2.0 * t[0] / w - 1.0) + tv * (2.0 * t[1] / h - 1.0))).exp().clamp(0.5, 2.0)
        };
        std::array::from_fn(|c| raw[if mono { 0 } else { c }] * self.gain[c] * flat)
    }

    /// Corrected value of every channel at frame point `t`.
    fn value(&self, t: [f32; 2]) -> [f32; 3] {
        let (tw, th) = self.size();
        let (u, v) = (2.0 * t[0] / tw - 1.0, 2.0 * t[1] / th - 1.0);
        let base = self.base(t);
        std::array::from_fn(|c| base[c] * shade_at(&self.shade, c, u, v) + self.shade.offset[c])
    }
}

/// Squared distance of frame point `t` from the frame centre, 1 in the corners.
fn radius2((w, h): (f32, f32), t: [f32; 2]) -> f32 {
    let (dx, dy) = (t[0] - w / 2.0, t[1] - h / 2.0);
    (dx * dx + dy * dy) / (w * w / 4.0 + h * h / 4.0)
}

/// Smooth brightness of every frame, from all the overlaps together (log of the ratio of two
/// frames showing the same spot, block means on the subject so detail cancels and the sky's veil
/// matters little): one exposure per frame, a tilt per frame (u, v), and the vignetting shared by
/// all of them (same optics). All linear, solved at once. Vignetting and tilts can partly stand
/// for one another, so the tilts are held small and the shared vignetting takes what it can
/// explain: it is what repeats from frame to frame and makes every panel darker at its edges.
fn fit_flat(tiles: &mut [Tile]) {
    const CELLS: usize = 16;
    // Per cell: own, other luminance, r_i², r_j², u_i, v_i, u_j, v_j, count.
    const S: usize = 9;
    let n = tiles.len();
    if n < 2 {
        return;
    }
    let uv = |t: &Tile, p: [f32; 2]| {
        let (w, h) = t.size();
        [2.0 * p[0] / w - 1.0, 2.0 * p[1] / h - 1.0]
    };
    let blocks: Vec<Vec<[f64; S]>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let me = &tiles[i];
            let (tw, th) = me.size();
            let step = (tw.max(th) / 360.0).ceil().max(1.0) as usize;
            let mut cells = vec![[0.0f64; S]; n * CELLS * CELLS];
            for y in (0..th as usize).step_by(step) {
                for x in (0..tw as usize).step_by(step) {
                    let t = [x as f32 + 0.5, y as f32 + 0.5];
                    let q = me.place.apply(t);
                    if me.locate(q).1 <= 0.0 {
                        continue;
                    }
                    let own = crate::color::luma(me.base(t));
                    if !(0.08..0.97).contains(&own) {
                        continue;
                    }
                    for (j, other) in tiles.iter().enumerate().skip(i + 1) {
                        let (to, d) = other.locate(q);
                        if d <= 0.0 {
                            continue;
                        }
                        let o = crate::color::luma(other.base(to));
                        if !(0.08..0.97).contains(&o) {
                            continue;
                        }
                        let cell = ((t[1] / th * CELLS as f32) as usize).min(CELLS - 1) * CELLS + ((t[0] / tw * CELLS as f32) as usize).min(CELLS - 1);
                        let (a, b) = (uv(me, t), uv(other, to));
                        let add = [own, o, radius2(me.size(), t), radius2(other.size(), to), a[0], a[1], b[0], b[1], 1.0];
                        for (acc, v) in cells[j * CELLS * CELLS + cell].iter_mut().zip(add) {
                            *acc += v as f64;
                        }
                    }
                }
            }
            cells
        })
        .collect();
    let root = tiles.iter().position(|t| t.place == Placement::IDENTITY).unwrap_or(0);
    // Unknowns: exposure of each frame but the root, then k, then tilts (u, v) of every frame.
    let exposure = |i: usize| (i != root).then(|| if i < root { i } else { i - 1 });
    let k_at = n - 1;
    let tilt = |i: usize, axis: usize| n + 2 * i + axis;
    let m = 3 * n;
    let mut a = vec![vec![0.0f64; m]; m];
    let mut r = vec![0.0f64; m];
    let (mut total, mut equations) = (0.0f64, 0);
    for (i, cells) in blocks.iter().enumerate() {
        for (idx, b) in cells.iter().enumerate() {
            let cnt = b[S - 1];
            if cnt < 8.0 {
                continue;
            }
            let j = idx / (CELLS * CELLS);
            let mean = |s: usize| b[s] / cnt;
            // ln own − ln other = e_i − e_j + k (r_i² − r_j²) + t_i·(u_i, v_i) − t_j·(u_j, v_j)
            let y = mean(0).ln() - mean(1).ln();
            let mut terms: Vec<(usize, f64)> = vec![(k_at, mean(2) - mean(3)), (tilt(i, 0), mean(4)), (tilt(i, 1), mean(5)), (tilt(j, 0), -mean(6)), (tilt(j, 1), -mean(7))];
            terms.extend(exposure(i).map(|e| (e, 1.0)));
            terms.extend(exposure(j).map(|e| (e, -1.0)));
            for &(p, cp) in &terms {
                for &(q, cq) in &terms {
                    a[p][q] += cnt * cp * cq;
                }
                r[p] += cnt * cp * y;
            }
            (total, equations) = (total + cnt, equations + 1);
        }
    }
    if equations < 12 {
        return;
    }
    for p in 0..m {
        a[p][p] += if p >= n {
            0.03 * total
        } else if p == k_at {
            1e-4 * total
        } else {
            1e-6 * total
        };
    }
    let Some(x) = solve_dense(a, r) else { return };
    let k = (x[k_at] as f32).clamp(-MAX_VIGNETTE, 0.2);
    for (i, t) in tiles.iter_mut().enumerate() {
        let e = exposure(i).map_or(0.0, |e| x[e] as f32);
        t.flat = [e, k, x[tilt(i, 0)] as f32, x[tilt(i, 1)] as f32];
    }
}

/// What a constant gain and the shared vignetting leave over: each frame, from the reference
/// outwards, is fitted to the frames already corrected on their overlap (block means, so detail
/// cancels), with a factor a + b·u + c·v and an offset per channel. The tilt and the offset
/// are shrunk towards zero where the overlap says little about them (a thin strip, no sky),
/// and both are bounded, so they never extrapolate wildly.
fn fit_shading(tiles: &mut [Tile]) {
    const CELLS: usize = 24;
    if tiles.len() < 2 {
        return;
    }
    // From the reference outwards: each frame meets frames already corrected.
    let root = tiles.iter().position(|t| t.place == Placement::IDENTITY).unwrap_or(0);
    let centre = |t: &Tile| {
        let (w, h) = t.size();
        t.place.apply([w / 2.0, h / 2.0])
    };
    let c0 = centre(&tiles[root]);
    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_by(|&a, &b| {
        let (ca, cb) = (centre(&tiles[a]), centre(&tiles[b]));
        (ca[0] - c0[0]).hypot(ca[1] - c0[1]).total_cmp(&(cb[0] - c0[0]).hypot(cb[1] - c0[1]))
    });
    for k in 1..order.len() {
        let me = &tiles[order[k]];
        let before: Vec<&Tile> = order[..k].iter().map(|&i| &tiles[i]).collect();
        let (tw, th) = me.size();
        let step = (tw.max(th) / 320.0).ceil().max(1.0) as usize;
        // Per cell: sums of own and other values per channel, and the sample count.
        let mut cells = vec![([0.0f64; 3], [0.0f64; 3], 0u32); CELLS * CELLS];
        for y in (0..th as usize).step_by(step) {
            for x in (0..tw as usize).step_by(step) {
                let t = [x as f32 + 0.5, y as f32 + 0.5];
                let q = me.place.apply(t);
                let own = me.base(t);
                // Measurable: inside the usable area, away from saturation (the sky counts too:
                // it shows the veil).
                if me.locate(q).1 <= 0.0 || own.iter().any(|&c| c > 0.97) {
                    continue;
                }
                for other in &before {
                    let (to, d) = other.locate(q);
                    if d <= 0.0 {
                        continue;
                    }
                    let o = other.value(to);
                    if o.iter().any(|&c| c > 0.97) {
                        continue;
                    }
                    let cell = &mut cells[((t[1] / th * CELLS as f32) as usize).min(CELLS - 1) * CELLS + ((t[0] / tw * CELLS as f32) as usize).min(CELLS - 1)];
                    for c in 0..3 {
                        cell.0[c] += own[c] as f64;
                        cell.1[c] += o[c] as f64;
                    }
                    cell.2 += 1;
                }
            }
        }
        let mut shade = NO_SHADE;
        for c in 0..3 {
            // Weighted least squares of other = own·(a + b·u + c·v) + d, on cell means.
            let (mut m, mut r, mut wsum, mut n) = ([[0.0f64; 4]; 4], [0.0f64; 4], 0.0f64, 0);
            let mut bright = 0.0f64;
            for (i, cell) in cells.iter().enumerate() {
                if cell.2 < 12 {
                    continue;
                }
                let cnt = cell.2 as f64;
                let (own, other) = (cell.0[c] / cnt, cell.1[c] / cnt);
                let (u, v) = (((i % CELLS) as f64 + 0.5) / CELLS as f64 * 2.0 - 1.0, ((i / CELLS) as f64 + 0.5) / CELLS as f64 * 2.0 - 1.0);
                let basis = [own, own * u, own * v, 1.0];
                for a in 0..4 {
                    for b in 0..4 {
                        m[a][b] += cnt * basis[a] * basis[b];
                    }
                    r[a] += cnt * basis[a] * other;
                }
                (wsum, n) = (wsum + cnt, n + 1);
                bright += cnt * (own > 0.08) as u8 as f64;
            }
            // The factor needs some of the subject in the overlap.
            if n < 6 || bright < 0.05 * wsum {
                continue;
            }
            let scale = m[0][0];
            m[1][1] += 0.15 * scale;
            m[2][2] += 0.15 * scale;
            m[3][3] += 0.005 * wsum;
            if let Some(sol) = solve_dense(m.iter().map(|row| row.to_vec()).collect(), r.to_vec()) {
                for (p, v) in sol.iter().take(3).enumerate() {
                    shade.plane[p][c] = *v as f32;
                }
                shade.offset[c] = (sol[3] as f32).clamp(-0.1, 0.1);
            }
        }
        tiles[order[k]].shade = shade;
    }
}

/// Box blur (running sums, edges treated as empty) of a plane, along rows.
fn box_rows(data: &mut [f32], w: usize, r: usize) {
    data.par_chunks_mut(w).for_each(|row| {
        let src = row.to_vec();
        let mut sum = src[..r.min(w - 1) + 1].iter().map(|&v| v as f64).sum::<f64>() - 0.0;
        for x in 0..w {
            row[x] = (sum / (2 * r + 1) as f64) as f32;
            if x + r + 1 < w {
                sum += src[x + r + 1] as f64;
            }
            if x >= r {
                sum -= src[x - r] as f64;
            }
        }
    });
}

fn transpose(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = data[y * w + x];
        }
    });
    out
}

/// Gaussian-like blur (three box passes each way) of a `w`×`h` plane.
fn blur(data: &mut Vec<f32>, w: usize, h: usize, sigma: f32) {
    if sigma < 0.7 {
        return;
    }
    let r = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round().max(1.0) as usize;
    for _ in 0..3 {
        box_rows(data, w, r);
    }
    let mut t = transpose(data, w, h);
    for _ in 0..3 {
        box_rows(&mut t, h, r);
    }
    *data = transpose(&t, h, w);
}

/// Blur of the valid part only: `data` is zero where `mask` is 0, and the blurred mask
/// renormalises it, so the invalid surround does not darken the border.
fn blur_masked(data: &[f32], mask: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let mut d = data.to_vec();
    let mut m = mask.to_vec();
    blur(&mut d, w, h, sigma);
    blur(&mut m, w, h, sigma);
    for (v, &wt) in d.iter_mut().zip(&m) {
        *v = if wt > 1e-4 { *v / wt } else { 0.0 };
    }
    d
}

/// Number of frequency bands blended separately: coarse, middle, fine.
const BANDS: usize = 3;

/// Weight of a frame at distance `d` from its border, for `band`. Falls from 1 deep inside to
/// ~0 at the border over a width that is `feather` for the coarse band and narrower for finer ones.
fn band_weight(d: f32, feather: f32, band: usize) -> f32 {
    let width = match band {
        0 => feather,
        1 => feather / 3.0,
        _ => (feather / 10.0).clamp(4.0, 24.0),
    };
    let t = (d / width).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t) + 1e-4
}

/// The frames joined: each placed, scaled by its gains and brightness plane, and mixed band by
/// band (see the module notes); `feather` px is the width of the coarse mix. `scale` < 1 renders a
/// reduced copy (for previews).
pub fn compose(images: &[Option<&Image>], placements: &[Option<Placement>], gains: &[[f32; 3]], params: &MosaicParams, scale: f32) -> Option<Image> {
    let used: Vec<usize> = (0..images.len()).filter(|&i| images[i].is_some() && placements[i].is_some()).collect();
    let masked: Vec<Option<Placement>> = (0..images.len()).map(|i| if used.contains(&i) { placements[i] } else { None }).collect();
    let (ox, oy, w, h) = canvas(images, &masked, params)?;
    let (w, h) = (((w as f32 * scale).ceil() as usize).max(1), ((h as f32 * scale).ceil() as usize).max(1));
    let colour = used.iter().any(|&i| images[i].is_some_and(|img| img.channels().len() == 3));
    let channels = if colour { 3 } else { 1 };
    let feather = params.feather.max(1.0);
    let sharpness: Vec<f32> = used.iter().map(|&i| if params.prefer_sharp { sharpness(images[i].expect("used")) } else { 1.0 }).collect();
    let sharpest = sharpness.iter().copied().fold(1e-9, f32::max);
    // Twice as sharp counts sixteen times as much (in the fine band): a soft frame only fills in.
    let mut tiles: Vec<Tile> = used
        .iter()
        .zip(&sharpness)
        .map(|(&i, &q)| {
            let img = images[i].expect("used");
            Tile {
                img,
                place: placements[i].expect("used"),
                gain: if params.match_brightness { gains[i] } else { [1.0; 3] },
                quality: (q / sharpest).powi(4).max(1e-3),
                margin: margins(img),
                shade: NO_SHADE,
                flat: [0.0; 4],
            }
        })
        .collect();
    if params.match_brightness {
        fit_flat(&mut tiles);
        fit_shading(&mut tiles);
    }
    let to_canvas = |x: f32, y: f32| [ox + (x + 0.5) / scale, oy + (y + 0.5) / scale];
    // Pass 1: total weight of every band at every canvas pixel.
    let mut wsum = vec![[0.0f32; BANDS]; w * h];
    for t in &tiles {
        wsum.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, acc) in row.iter_mut().enumerate() {
                let d = t.locate(to_canvas(x as f32, y as f32)).1;
                if d > 0.0 {
                    for (b, a) in acc.iter_mut().enumerate() {
                        *a += band_weight(d, feather, b) * if b == BANDS - 1 { t.quality } else { 1.0 };
                    }
                }
            }
        });
    }
    // Pass 2: each frame's bands, weighted, into the canvas.
    let mut planes = vec![vec![0.0f32; w * h]; channels];
    let sigma = [feather * scale / 6.0, (feather * scale / 24.0).max(1.0)];
    for t in &tiles {
        let (tw, th) = t.size();
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for c in [[0.0, 0.0], [tw, 0.0], [0.0, th], [tw, th]] {
            let [x, y] = t.place.apply(c);
            (x0, y0, x1, y1) = (x0.min((x - ox) * scale), y0.min((y - oy) * scale), x1.max((x - ox) * scale), y1.max((y - oy) * scale));
        }
        let (bx, by) = ((x0.floor().max(0.0)) as usize, (y0.floor().max(0.0)) as usize);
        let (ex, ey) = ((x1.ceil().max(0.0) as usize + 1).min(w), (y1.ceil().max(0.0) as usize + 1).min(h));
        if ex <= bx || ey <= by {
            continue;
        }
        let (bw, bh) = (ex - bx, ey - by);
        // The frame on its canvas patch: values (zero outside), validity mask, distance to border.
        let mut mask = vec![0.0f32; bw * bh];
        let mut dist = vec![0.0f32; bw * bh];
        let mut vals = vec![vec![0.0f32; bw * bh]; channels];
        {
            let rows: Vec<(Vec<f32>, Vec<f32>, Vec<[f32; 3]>)> = (0..bh)
                .into_par_iter()
                .map(|y| {
                    let (mut m, mut dd, mut vv) = (vec![0.0f32; bw], vec![0.0f32; bw], vec![[0.0f32; 3]; bw]);
                    for x in 0..bw {
                        let (tp, d) = t.locate(to_canvas((bx + x) as f32, (by + y) as f32));
                        if d > 0.0 {
                            (m[x], dd[x], vv[x]) = (1.0, d, t.value(tp));
                        }
                    }
                    (m, dd, vv)
                })
                .collect();
            for (y, (m, dd, vv)) in rows.into_iter().enumerate() {
                mask[y * bw..(y + 1) * bw].copy_from_slice(&m);
                dist[y * bw..(y + 1) * bw].copy_from_slice(&dd);
                for c in 0..channels {
                    for x in 0..bw {
                        vals[c][y * bw + x] = vv[x][c];
                    }
                }
            }
        }
        // Blurred copies (renormalised over the valid part): bands are I−G(fine), G(fine)−G(coarse), G(coarse).
        let weights_wsum = |i: usize| -> [f32; BANDS] {
            let (x, y) = (i % bw + bx, i / bw + by);
            let d = dist[i];
            let ws = wsum[y * w + x];
            std::array::from_fn(|b| {
                if ws[b] > 0.0 {
                    band_weight(d, feather, b) * if b == BANDS - 1 { t.quality } else { 1.0 } / ws[b]
                } else {
                    0.0
                }
            })
        };
        for c in 0..channels {
            let coarse = blur_masked(&vals[c], &mask, bw, bh, sigma[0]);
            let fine = blur_masked(&vals[c], &mask, bw, bh, sigma[1]);
            planes[c].par_chunks_mut(w).enumerate().skip(by).take(bh).for_each(|(y, row)| {
                for x in 0..bw {
                    let i = (y - by) * bw + x;
                    if mask[i] == 0.0 {
                        continue;
                    }
                    let wt = weights_wsum(i);
                    let bands = [coarse[i], fine[i] - coarse[i], vals[c][i] - fine[i]];
                    row[bx + x] += (0..BANDS).map(|b| bands[b] * wt[b]).sum::<f32>();
                }
            });
        }
    }
    // Canvas left empty (frames turned or offset): filled with the sky around it, not black,
    // so the corner does not show against a veiled sky. Only where that is dark sky.
    let covered: Vec<f32> = wsum.iter().map(|ws| if ws[0] > 0.0 { 1.0 } else { 0.0 }).collect();
    if covered.contains(&0.0) {
        let sigma = (w.max(h) as f32 / 40.0).max(4.0);
        for plane in &mut planes {
            let around = blur_masked(plane, &covered, w, h, sigma);
            for ((v, &c), &a) in plane.iter_mut().zip(&covered).zip(&around) {
                if c == 0.0 && a < 0.1 {
                    *v = a.max(0.0);
                }
            }
        }
    }
    let depth = tiles.iter().map(|t| t.img.source_bit_depth).max().unwrap_or(16);
    Some(Image::new(w, h, planes, depth))
}

/// The mosaic's extent (x, y, w, h, in the reference frame's coordinates): around the usable part
/// of the frames (their dirty rims left out, so no empty line along the border), or the largest
/// rectangle they cover when `crop_empty` is set.
pub fn canvas(images: &[Option<&Image>], placements: &[Option<Placement>], params: &MosaicParams) -> Option<(f32, f32, usize, usize)> {
    if params.crop_empty {
        return covered_rect(images, placements);
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (img, p) in images.iter().zip(placements) {
        let (Some(img), Some(p)) = (img, p) else { continue };
        let m = margins(img);
        let (w, h) = (img.width() as f32, img.height() as f32);
        for c in [[m[0], m[1]], [w - m[2], m[1]], [m[0], h - m[3]], [w - m[2], h - m[3]]] {
            let [x, y] = p.apply(c);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    (x1 > x0 + 1.0 && y1 > y0 + 1.0).then(|| (x0.ceil(), y0.ceil(), (x1.floor() - x0.ceil()) as usize, (y1.floor() - y0.ceil()) as usize))
}

/// Largest axis-aligned rectangle (x, y, w, h, in the reference frame's coordinates) covered by
/// the usable part of the placed frames: the mosaic without empty corners.
pub fn covered_rect(images: &[Option<&Image>], placements: &[Option<Placement>]) -> Option<(f32, f32, usize, usize)> {
    let sizes: Vec<(usize, usize)> = images.iter().map(|i| i.map_or((0, 0), |i| (i.width(), i.height()))).collect();
    let used: Vec<Option<Placement>> = placements.iter().zip(images).map(|(p, i)| p.filter(|_| i.is_some())).collect();
    let (ox, oy, w, h) = bounds(&sizes, &used)?;
    let frames: Vec<(Placement, [f32; 4], (f32, f32))> = images
        .iter()
        .zip(&used)
        .filter_map(|(i, p)| {
            let img = (*i)?;
            Some(((*p)?, margins(img), (img.width() as f32, img.height() as f32)))
        })
        .collect();
    // Coverage on a grid of cells; a cell counts when its four corners are inside some frame.
    let cell = (w.max(h) as f32 / 700.0).ceil().max(1.0);
    let (gw, gh) = ((w as f32 / cell).floor() as usize, (h as f32 / cell).floor() as usize);
    if gw == 0 || gh == 0 {
        return None;
    }
    let inside = |x: f32, y: f32| {
        frames.iter().any(|(p, m, (fw, fh))| {
            let t = p.invert([x, y]);
            edge_distance(m, *fw, *fh, t[0], t[1]) > 0.0
        })
    };
    let corner: Vec<bool> = (0..(gw + 1) * (gh + 1))
        .into_par_iter()
        .map(|i| inside(ox + (i % (gw + 1)) as f32 * cell, oy + (i / (gw + 1)) as f32 * cell))
        .collect();
    let full = |x: usize, y: usize| corner[y * (gw + 1) + x] && corner[y * (gw + 1) + x + 1] && corner[(y + 1) * (gw + 1) + x] && corner[(y + 1) * (gw + 1) + x + 1];
    // Largest rectangle of full cells: row by row, the histogram of full cells above.
    let mut heights = vec![0usize; gw];
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize); // area, x, y, w, h (cells)
    for y in 0..gh {
        for (x, hgt) in heights.iter_mut().enumerate() {
            *hgt = if full(x, y) { *hgt + 1 } else { 0 };
        }
        let mut stack: Vec<usize> = Vec::new();
        for x in 0..=gw {
            let cur = if x < gw { heights[x] } else { 0 };
            while let Some(&top) = stack.last() {
                if heights[top] <= cur {
                    break;
                }
                stack.pop();
                let left = stack.last().map_or(0, |&l| l + 1);
                let (rw, rh) = (x - left, heights[top]);
                if rw * rh > best.0 {
                    best = (rw * rh, left, y + 1 - rh, rw, rh);
                }
            }
            stack.push(x);
        }
    }
    let (area, x, y, rw, rh) = best;
    (area > 0).then(|| (ox + x as f32 * cell, oy + y as f32 * cell, (rw as f32 * cell) as usize, (rh as f32 * cell) as usize))
}

/// How much fine detail a frame holds: the spread of its luminance minus a blurred copy, on
/// the subject (sky left out). Comparable between frames of the same scene.
pub fn sharpness(img: &Image) -> f32 {
    let f = img.width().max(img.height()).div_ceil(1600).max(1);
    let plane = Plane::luminance(img).reduced(f);
    let detail = plane.detail();
    let (mut n, mut sum) = (0.0f64, 0.0f64);
    for (d, v) in detail.data.iter().zip(&plane.data) {
        if *v > 0.08 {
            (n, sum) = (n + 1.0, sum + (*d as f64).powi(2));
        }
    }
    if n > 0.0 { (sum / n).sqrt() as f32 } else { 0.0 }
}

/// Bilinear sample of every channel at (x, y) (pixel centres at +0.5), edges clamped.
fn bilinear(img: &Image, x: f32, y: f32) -> [f32; 3] {
    let (w, h) = (img.width(), img.height());
    let mut out = [0.0f32; 3];
    for (o, plane) in out.iter_mut().zip(img.channels()) {
        *o = crate::image::bilinear_clamped(plane, w, h, x, y);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured scene (blurred noise on a soft gradient), `w`×`h`, values in about 0.2‥0.8.
    fn scene(w: usize, h: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        let noise: Vec<f32> = (0..w * h)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        let fine = crate::mask::gaussian_approx(&noise, w, h, 2.0);
        let coarse = crate::mask::gaussian_approx(&noise, w, h, 12.0);
        (0..w * h).map(|i| (0.5 + 2.5 * (fine[i] - 0.5) + 6.0 * (coarse[i] - 0.5)).clamp(0.05, 0.95)).collect()
    }

    /// A `pw`×`ph` frame of `src` (`sw` wide) where frame point p shows src point `place`(p),
    /// with brightness × `gain` and + `veil`.
    fn frame(src: &[f32], sw: usize, sh: usize, pw: usize, ph: usize, place: Placement, gain: f32, veil: f32) -> Image {
        let data = (0..pw * ph)
            .map(|i| {
                let q = place.apply([(i % pw) as f32 + 0.5, (i / pw) as f32 + 0.5]);
                crate::image::bilinear_clamped(src, sw, sh, q[0], q[1]) * gain + veil
            })
            .collect();
        Image::new(pw, ph, vec![data], 16)
    }

    fn corner_error(found: &Placement, truth: &Placement, w: f32, h: f32) -> f32 {
        [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]]
            .iter()
            .map(|&c| {
                let (a, b) = (found.apply(c), truth.apply(c));
                (a[0] - b[0]).hypot(a[1] - b[1])
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn placement_with_scale_composes_and_inverts() {
        let a = Placement {
            x: 10.0,
            y: -4.0,
            angle: 0.02,
            scale: 1.01,
        };
        let b = Placement {
            x: -3.0,
            y: 7.0,
            angle: -0.05,
            scale: 0.98,
        };
        let p = [123.0, 45.0];
        let via = a.apply(b.apply(p));
        let direct = a.then(&b).apply(p);
        assert!((via[0] - direct[0]).abs() < 1e-3 && (via[1] - direct[1]).abs() < 1e-3);
        let back = inverse(&a).apply(a.apply(p));
        assert!((back[0] - p[0]).abs() < 1e-3 && (back[1] - p[1]).abs() < 1e-3);
        let inv = a.invert(a.apply(p));
        assert!((inv[0] - p[0]).abs() < 1e-3 && (inv[1] - p[1]).abs() < 1e-3);
    }

    #[test]
    fn finds_a_slightly_turned_and_scaled_frame() {
        let (sw, sh) = (1100, 700);
        let src = scene(sw, sh, 7);
        let pa = Placement::rigid(40.0, 50.0, 0.0);
        let pb = Placement {
            x: 380.0,
            y: 70.0,
            angle: 1.5f32.to_radians(),
            scale: 1.02,
        };
        let a = frame(&src, sw, sh, 600, 540, pa, 1.0, 0.0);
        let b = frame(&src, sw, sh, 560, 540, pb, 1.0, 0.0);
        let m = match_pair(&Plane::luminance(&a), &Plane::luminance(&b)).expect("overlap found");
        // Truth: b's point p sits at a's pa⁻¹(pb(p)).
        let truth = inverse(&pa).then(&pb);
        let err = corner_error(&m.placement, &truth, 560.0, 540.0);
        assert!(err < 0.6, "corner error {err} px, found {:?}, truth {truth:?}", m.placement);
        assert!((m.placement.scale - 1.02).abs() < 0.003);
        assert!(m.share > 0.1 && m.share < 0.5, "share {}", m.share);
    }

    #[test]
    fn unrelated_frames_say_how_close_they_came() {
        let a = Image::new(300, 300, vec![scene(300, 300, 1)], 16);
        let b = Image::new(300, 300, vec![scene(300, 300, 2)], 16);
        match match_pair_checked(&Plane::luminance(&a), &Plane::luminance(&b)) {
            Ok(m) => panic!("matched unrelated frames: {m:?}"),
            Err(score) => assert!(score.is_none_or(|s| s < MIN_SCORE)),
        }
    }

    #[test]
    fn adjustment_spreads_a_loop_disagreement() {
        let pm = |x: f32, y: f32| PairMatch {
            placement: Placement::rigid(x, y, 0.0),
            score: 0.9,
            overlap: [0.0, 0.0, 200.0, 200.0],
            share: 0.3,
        };
        // 0→1 and 1→2 say 2 is at (600, 0); 0→2 says (604, 0).
        let matches = vec![((0, 1), pm(300.0, 0.0)), ((1, 2), pm(300.0, 0.0)), ((0, 2), pm(604.0, 0.0))];
        let placed = tree(&[true; 3], &matches);
        let x2 = placed[2].unwrap().x;
        assert!(x2 > 600.5 && x2 < 603.5, "x2 = {x2}");
        assert_eq!(placed[0], Some(Placement::IDENTITY));
    }

    #[test]
    fn evens_out_a_veil_and_a_gain() {
        let (sw, sh) = (900, 500);
        let src = scene(sw, sh, 3);
        let (pa, pb) = (Placement::rigid(20.0, 40.0, 0.0), Placement::rigid(400.0, 40.0, 0.0));
        let a = frame(&src, sw, sh, 480, 420, pa, 1.0, 0.0);
        let b = frame(&src, sw, sh, 480, 420, pb, 0.8, 0.04);
        let images = [Some(&a), Some(&b)];
        let placements = [Some(Placement::IDENTITY), Some(inverse(&pa).then(&pb))];
        let gains = brightness(&images, &placements);
        let joined = compose(
            &images,
            &placements,
            &gains,
            &MosaicParams {
                prefer_sharp: false,
                ..Default::default()
            },
            1.0,
        )
        .unwrap();
        let (ox, oy, _, _) = canvas(&images, &placements, &MosaicParams::default()).unwrap();
        // In the part only `b` covers, the mosaic matches the scene seen through `a`'s settings.
        let (mut err, mut n) = (0.0f64, 0);
        for y in (60..360).step_by(5) {
            for x in (520..820).step_by(5) {
                let v = joined.channels()[0][(y - oy as usize) * joined.width() + (x - ox as usize)];
                let s = pa.apply([x as f32 + 0.5, y as f32 + 0.5]);
                let want = crate::image::bilinear_clamped(&src, sw, sh, s[0], s[1]);
                (err, n) = (err + (v - want).abs() as f64, n + 1);
            }
        }
        let err = err / n as f64;
        assert!(err < 0.01, "mean error {err}");
    }

    #[test]
    fn crop_keeps_the_covered_rectangle() {
        let a = Image::new(200, 100, vec![vec![0.5; 200 * 100]], 16);
        let b = Image::new(200, 100, vec![vec![0.5; 200 * 100]], 16);
        let images = [Some(&a), Some(&b)];
        let placements = [Some(Placement::IDENTITY), Some(Placement::rigid(150.0, 30.0, 0.0))];
        let (_, y, w, h) = covered_rect(&images, &placements).unwrap();
        // Both frames cover rows 30‥100 (less the trimmed rims) across their whole joined width.
        assert!(w > 330 && h < 70 && h > 55 && y >= 30.0, "{w}×{h} at y {y}");
    }
}
