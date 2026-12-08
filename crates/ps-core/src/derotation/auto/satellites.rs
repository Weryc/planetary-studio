//! I satelliti fuori dal globo, trattati a parte dal pianeta.
//!
//! La derotazione gira il **pianeta**; fuori dal globo le riprese sono solo allineate sul disco.
//! Ma un satellite non gira con il pianeta: si muove sulla sua orbita, e fra una ripresa e
//! l'altra (pochi minuti) si sposta di qualche pixel. Senza far niente:
//! - nei canali di Mono → RGB ogni canale lo mostra dove era al suo momento: un satellite
//!   rosso, uno verde e uno blu uno accanto all'altro;
//! - nella somma resta solo quello della ripresa di riferimento (gli altri, che non coincidono,
//!   pesano poco), con il rumore di una ripresa sola.
//!
//! Qui ogni satellite viene trovato nella ripresa di riferimento, seguito nelle altre (vicino a
//! dove era, entro quanto può essersi mosso), e la sua posizione all'istante della derotazione
//! viene dal moto misurato (una retta nel tempo). Poi, nel disegnare il cielo di una ripresa:
//! - il satellite da solo (la ripresa meno il cielo attorno, un piano misurato sull'anello
//!   intorno che segue il bagliore del pianeta) viene tolto da dove la ripresa lo mostrava e
//!   rimesso dove sta all'istante: tutti i canali, tutte le riprese lo mettono nello stesso
//!   punto, e se non si era mosso non cambia nulla.
//!
//! I satelliti davanti al disco (transiti) e le loro ombre restano al globo.

use super::*;
use crate::mask::{components, gaussian_approx};

/// Un satellite seguito nelle riprese.
#[derive(Clone, Debug)]
pub struct Satellite {
    /// Dove sta all'istante della soluzione (piano del pianeta, raggi equatoriali).
    pub target: (f64, f64),
    /// Il raggio della zona che lo contiene con il suo alone (raggi equatoriali).
    pub radius: f64,
    /// In ogni ripresa, se trovato: dove si vede e il cielo attorno.
    tracks: Vec<Option<Track>>,
}

impl Satellite {
    /// In quante riprese è stato trovato.
    pub fn found(&self) -> usize {
        self.tracks.iter().flatten().count()
    }

    /// Dove si vede nella ripresa `k` (piano del pianeta), se trovato.
    pub fn seen_at(&self, k: usize) -> Option<(f64, f64)> {
        self.tracks.get(k)?.as_ref().map(|t| t.at)
    }
}

#[derive(Clone, Debug)]
struct Track {
    /// Dove si vede nella ripresa (piano del pianeta della ripresa).
    at: (f64, f64),
    /// Il cielo attorno, per canale, nei pixel della ripresa.
    sky: Vec<Sky>,
}

impl Track {
    fn sky_at(&self, c: usize, x: f32, y: f32) -> f32 {
        self.sky[c.min(self.sky.len() - 1)].at(x, y)
    }
}

/// Il cielo attorno a un satellite: una superficie di secondo grado attorno a (x0, y0) (il
/// bagliore del pianeta vicino al lembo non è piano), in unità di `scale` pixel.
#[derive(Clone, Copy, Debug)]
struct Sky {
    c: [f32; 6],
    x0: f32,
    y0: f32,
    scale: f32,
}

impl Sky {
    fn terms(dx: f32, dy: f32) -> [f32; 6] {
        [1.0, dx, dy, dx * dx, dx * dy, dy * dy]
    }

    fn at(&self, x: f32, y: f32) -> f32 {
        let t = Sky::terms((x - self.x0) / self.scale, (y - self.y0) / self.scale);
        t.iter().zip(&self.c).map(|(a, b)| a * b).sum()
    }
}

/// I satelliti di una soluzione (vuoto: nessuno, o non trovati).
#[derive(Clone, Debug, Default)]
pub struct Satellites {
    pub list: Vec<Satellite>,
}

/// Una macchia chiara: centro (pixel, centro del pixel a +0,5) e raggio della zona (pixel).
#[derive(Clone, Copy, Debug)]
struct Blob {
    x: f32,
    y: f32,
    r: f32,
}

/// Il più allungato che una macchia può essere (asse lungo / asse corto) per essere un satellite.
const ROUND: f32 = 1.8;

/// Quanto un punto a distanza `d` (in raggi della zona) appartiene alla zona: 1 fino a 0,6,
/// poi scende piano a 0 sul bordo.
fn inside(d: f64) -> f32 {
    1.0 - smoothstep((d - 0.6) / 0.4)
}

/// Al minuto, quanto un satellite può spostarsi rispetto al centro del pianeta (raggi
/// equatoriali): Io 17 km/s su 71 500 km, Mimas 14 su 60 300, Fobos 2,1 su 3 400.
fn speed_per_minute(body: Body) -> f64 {
    match body {
        Body::Mars => 0.04,
        _ => 0.016,
    }
}

/// La luminanza di una ripresa e dove non cercare: vicino al bordo dell'immagine o alle fasce
/// nere (o di un grigio uniforme) lasciate dall'allineamento dello stacking: il salto da quelle
/// al cielo sembra una macchia.
struct Frame {
    lum: Vec<f32>,
    w: usize,
    h: usize,
    /// La grana tipica (ogni pixel contro i quattro vicini).
    typical: f32,
    /// Quanto stare lontani da una fascia o dal bordo (pixel).
    margin: usize,
}

/// Più liscia di questa parte della grana tipica della ripresa: una fascia riempita, non cielo.
const SMOOTH_BAND: f32 = 0.2;

/// I filtri di [`blobs`] per un pianeta di raggio `r_px`: fine e largo.
fn sigmas(r_px: f32) -> (f32, f32) {
    ((r_px / 150.0).max(0.8), (r_px / 12.0).max(4.0))
}

fn frame_of(img: &Image, globe: &Globe) -> Frame {
    let (w, h) = (img.width(), img.height());
    let n = img.channels().len().max(1) as f32;
    let lum: Vec<f32> = (0..w * h).map(|i| img.channels().iter().map(|c| c[i]).sum::<f32>() / n).collect();
    // On a sample of the pixels: the median grain, raised to its mean (as it is smoothed in
    // `edge`) for noise.
    let mut sample: Vec<f32> = (0..w * h)
        .step_by(7)
        .filter(|&i| (1..w - 1).contains(&(i % w)) && (1..h - 1).contains(&(i / w)))
        .map(|i| grain_at(&lum, w, i))
        .collect();
    let typical = if sample.is_empty() {
        0.0
    } else {
        let mid = sample.len() / 2;
        1.18 * *sample.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    Frame { lum, w, h, typical, margin: (2.0 * sigmas(globe.radius.max(1.0)).1).ceil() as usize }
}

/// The grain at pixel `i` (not on the border): against the mean of its four neighbours.
fn grain_at(lum: &[f32], w: usize, i: usize) -> f32 {
    (lum[i] - 0.25 * (lum[i - 1] + lum[i + 1] + lum[i - w] + lum[i + w])).abs()
}

impl Frame {
    /// In the rectangle (`x0, y0, cw, ch`): near the image's border, a black band or one far
    /// smoother than the rest (a band filled with one value, perhaps blurred: sky has grain).
    fn edge(&self, (x0, y0, cw, ch): (usize, usize, usize, usize)) -> Vec<bool> {
        let (w, h, m) = (self.w, self.h, self.margin + 3);
        let (xa, ya) = (x0.saturating_sub(m), y0.saturating_sub(m));
        let (xb, yb) = ((x0 + cw + m).min(w), (y0 + ch + m).min(h));
        let (ew, eh) = (xb - xa, yb - ya);
        let grain: Vec<f32> = (0..ew * eh)
            .map(|j| {
                let (x, y) = (xa + j % ew, ya + j / ew);
                if x == 0 || x == w - 1 || y == 0 || y == h - 1 { 0.0 } else { grain_at(&self.lum, w, y * w + x) }
            })
            .collect();
        let grain = gaussian_approx(&grain, ew, eh, 2.0);
        let bad: Vec<f32> = (0..ew * eh)
            .map(|j| {
                let (x, y) = (xa + j % ew, ya + j / ew);
                let border = x == 0 || x == w - 1 || y == 0 || y == h - 1;
                if self.lum[y * w + x] <= 0.0 || border || grain[j] < SMOOTH_BAND * self.typical { 1.0 } else { 0.0 }
            })
            .collect();
        let (_, near) = crate::dering::min_max(&bad, ew, eh, self.margin);
        (0..cw * ch).map(|i| near[(y0 + i / cw - ya) * ew + (x0 + i % cw - xa)] > 0.5).collect()
    }
}

/// Le macchie chiare e compatte in un riquadro della luminanza (`x0, y0, cw, ch`), lontane dal
/// globo (e dagli anelli di Saturno): differenza di due sfocature, ben sopra il rumore.
fn blobs(frame: &Frame, w: usize, rect: (usize, usize, usize, usize), globe: &Globe, proj: &Projection, rings: bool, noise: f32) -> Vec<Blob> {
    let lum = &frame.lum;
    let (x0, y0, cw, ch) = rect;
    if cw < 8 || ch < 8 {
        return Vec::new();
    }
    let edge = frame.edge(rect);
    let crop: Vec<f32> = (0..cw * ch).map(|i| lum[(y0 + i / cw) * w + x0 + i % cw]).collect();
    let r_px = globe.radius.max(1.0);
    let (s1, s2) = sigmas(r_px);
    let fine = gaussian_approx(&crop, cw, ch, s1);
    let wide = gaussian_approx(&crop, cw, ch, s2);
    let dog: Vec<f32> = fine.iter().zip(&wide).map(|(a, b)| a - b).collect();
    let threshold = 6.0 * noise.max(1e-5);
    let keep_out = |i: usize| {
        let (x, y) = (x0 + i % cw, y0 + i / cw);
        let (u, v) = globe.to_plane(x as f32 + 0.5, y as f32 + 0.5);
        edge[i] || proj.rho(u, v) < 1.1 || (rings && proj.ring_radius(u, v).is_some_and(|r| r < 2.4))
    };
    let mask: Vec<bool> = dog.iter().map(|&d| d > threshold).collect();
    let largest = std::f32::consts::PI * (0.2 * r_px).powi(2);
    components(&mask, cw, ch)
        .into_iter()
        .filter(|part| part.len() >= 3 && (part.len() as f32) < largest && !part.iter().any(|&i| keep_out(i)))
        .filter_map(|part| {
            let (mut sx, mut sy, mut sw) = (0.0f32, 0.0f32, 0.0f32);
            for &i in &part {
                let wgt = dog[i];
                sx += wgt * ((x0 + i % cw) as f32 + 0.5);
                sy += wgt * ((y0 + i / cw) as f32 + 0.5);
                sw += wgt;
            }
            if sw <= 0.0 {
                return None;
            }
            let (mx, my) = (sx / sw, sy / sw);
            // Round, as a moon is: not a streak (a seam or the edge of a stacking band).
            let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
            for &i in &part {
                let (dx, dy) = ((x0 + i % cw) as f32 + 0.5 - mx, (y0 + i / cw) as f32 + 0.5 - my);
                sxx += dog[i] * dx * dx;
                syy += dog[i] * dy * dy;
                sxy += dog[i] * dx * dy;
            }
            let (a, b) = ((sxx + syy) / 2.0, (((sxx - syy) / 2.0).powi(2) + sxy * sxy).sqrt());
            if a + b > ROUND.powi(2) * (a - b).max(1e-9) {
                return None;
            }
            Some(Blob { x: mx, y: my, r: 1.5 * (part.len() as f32 / std::f32::consts::PI).sqrt() + 2.0 * s1 + 2.0 })
        })
        .collect()
}

/// Il cielo che segue meglio `plane` sull'anello fra `r0` e `r1` attorno a (x, y), senza i
/// pixel da scartare (globo, fasce nere); `None` se ne restano troppo pochi.
fn sky_fit(plane: &[f32], w: usize, h: usize, (x, y): (f32, f32), (r0, r1): (f32, f32), usable: &dyn Fn(f32, f32) -> bool) -> Option<Sky> {
    let (xa, xb) = (((x - r1).floor().max(0.0)) as usize, ((x + r1).ceil() as usize).min(w.saturating_sub(1)));
    let (ya, yb) = (((y - r1).floor().max(0.0)) as usize, ((y + r1).ceil() as usize).min(h.saturating_sub(1)));
    let mut m = [[0.0f64; 6]; 6];
    let mut rhs = [0.0f64; 6];
    let mut n = 0usize;
    for py in ya..=yb {
        for px in xa..=xb {
            let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
            let d = (cx - x).hypot(cy - y);
            if d < r0 || d > r1 || !usable(cx, cy) {
                continue;
            }
            let f = Sky::terms((cx - x) / r1, (cy - y) / r1);
            let val = plane[py * w + px] as f64;
            for a in 0..6 {
                rhs[a] += f[a] as f64 * val;
                for b in 0..6 {
                    m[a][b] += f[a] as f64 * f[b] as f64;
                }
            }
            n += 1;
        }
    }
    if n < 24 {
        return None;
    }
    let c = solve_linear(m, rhs)?;
    Some(Sky { c: c.map(|v| v as f32), x0: x, y0: y, scale: r1 })
}

/// Risolve un sistema lineare (eliminazione di Gauss con pivot).
fn solve_linear<const N: usize>(mut m: [[f64; N]; N], mut r: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let piv = (col..N).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[piv][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, piv);
        r.swap(col, piv);
        for row in 0..N {
            if row != col {
                let f = m[row][col] / m[col][col];
                for k in col..N {
                    m[row][k] -= f * m[col][k];
                }
                r[row] -= f * r[col];
            }
        }
    }
    Some(std::array::from_fn(|i| r[i] / m[i][i]))
}

/// Il centro preciso di un satellite (baricentro della luce sopra il cielo attorno, ripetuto
/// con il centro trovato) e il cielo attorno in ogni canale.
fn settle(img: &Image, frame: &Frame, start: Blob, globe: &Globe, proj: &Projection) -> Option<Track> {
    let (w, h) = (img.width(), img.height());
    let lum = &frame.lum;
    // The sky around: off the globe and off the black bands.
    let off_globe = |x: f32, y: f32| {
        let (u, v) = globe.to_plane(x, y);
        let i = (y as usize).min(h - 1) * w + (x as usize).min(w - 1);
        proj.rho(u, v) > 1.0 && lum[i] > 0.0
    };
    let core = 0.6 * start.r;
    let ring = (start.r, 1.6 * start.r);
    let (mut x, mut y) = (start.x, start.y);
    for _ in 0..3 {
        let sky = sky_fit(lum, w, h, (x, y), ring, &off_globe)?;
        let (mut sx, mut sy, mut sw) = (0.0f32, 0.0f32, 0.0f32);
        let (xa, xb) = (((x - core).floor().max(0.0)) as usize, ((x + core).ceil() as usize).min(w - 1));
        let (ya, yb) = (((y - core).floor().max(0.0)) as usize, ((y + core).ceil() as usize).min(h - 1));
        for py in ya..=yb {
            for px in xa..=xb {
                let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                if (cx - x).hypot(cy - y) > core {
                    continue;
                }
                let wgt = (lum[py * w + px] - sky.at(cx, cy)).max(0.0);
                sx += wgt * cx;
                sy += wgt * cy;
                sw += wgt;
            }
        }
        if sw <= 0.0 {
            return None;
        }
        (x, y) = (sx / sw, sy / sw);
    }
    let sky = img.channels().iter().map(|plane| sky_fit(plane, w, h, (x, y), ring, &off_globe)).collect::<Option<Vec<_>>>()?;
    Some(Track { at: globe.to_plane(x, y), sky })
}

/// Trova i satelliti nella ripresa della griglia e li segue nelle altre.
pub fn track(captures: &[Capture], prepared: &[Prepared], solution: &Solution) -> Satellites {
    let grid = solution.grid;
    let (Some(base), Some(grid_fit), Some(grid_prep)) = (captures.get(grid), solution.frames.get(grid), prepared.get(grid)) else {
        return Satellites::default();
    };
    if !matches!(solution.body, Body::Jupiter | Body::Saturn | Body::Mars) {
        return Satellites::default();
    }
    let proj = Projection::new(solution.params.tilt_deg, solution.params.oblateness);
    let rings = solution.body == Body::Saturn;
    let frames: Vec<Frame> = captures.par_iter().zip(&solution.frames).map(|(c, f)| frame_of(c.image, &f.globe)).collect();
    let img = base.image;
    let found: Vec<(Blob, Track)> = blobs(&frames[grid], img.width(), (0, 0, img.width(), img.height()), &grid_fit.globe, &proj, rings, grid_prep.noise)
        .into_iter()
        .filter_map(|b| Some((b, settle(img, &frames[grid], b, &grid_fit.globe, &proj)?)))
        .collect();
    let grid_r = grid_fit.globe.radius.max(1.0) as f64;
    let speed = speed_per_minute(solution.body);
    let mut list = Vec::new();
    for (index, (b, own)) in found.iter().enumerate() {
        let own = own.clone();
        let radius = b.r as f64 / grid_r;
        let tracks: Vec<Option<Track>> = (0..captures.len())
            .into_par_iter()
            .map(|k| {
                if k == grid {
                    return Some(own.clone());
                }
                let fit = &solution.frames[k];
                let frame = captures[k].image;
                // How far it may have gone: by the clock, else a good share of the radius.
                let minutes = match (fit.time, grid_fit.time) {
                    (Some(a), Some(g)) if a.valid() && g.valid() => Some((a.julian() - g.julian()).abs() * 24.0 * 60.0),
                    _ => None,
                };
                let reach = minutes.map_or(0.3, |m| speed * m + 0.5 * radius + 0.02);
                let r_px = fit.globe.radius.max(1.0) as f64;
                let (px, py) = fit.globe.to_pixel(own.at.0, own.at.1);
                let span = ((reach + radius) * r_px) as f32;
                let (fw, fh) = (frame.width(), frame.height());
                let xa = (px - span).floor().clamp(0.0, fw as f32) as usize;
                let ya = (py - span).floor().clamp(0.0, fh as f32) as usize;
                let xb = ((px + span).ceil() as usize).min(fw);
                let yb = ((py + span).ceil() as usize).min(fh);
                if xb <= xa || yb <= ya {
                    return None;
                }
                let near = blobs(&frames[k], fw, (xa, ya, xb - xa, yb - ya), &fit.globe, &proj, rings, prepared[k].noise);
                // The nearest one within reach, and nearer to this satellite than to any other
                // found in the grid frame (two moons side by side are not swapped).
                let pick = near
                    .iter()
                    .map(|n| (n, fit.globe.to_plane(n.x, n.y)))
                    .map(|(n, (u, v))| (n, (u - own.at.0).hypot(v - own.at.1), (u, v)))
                    .filter(|(_, d, _)| *d <= reach)
                    .filter(|(_, d, (u, v))| found.iter().enumerate().all(|(j, (_, o))| j == index || (u - o.at.0).hypot(v - o.at.1) >= *d))
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                settle(frame, &frames[k], *pick.0, &fit.globe, &proj)
            })
            .collect();
        let mut sat = Satellite { target: own.at, radius, tracks };
        if sat.found() < 2 {
            continue;
        }
        sat.target = instant_position(&sat, solution).unwrap_or(own.at);
        list.push(sat);
    }
    Satellites { list }
}

/// La posizione all'istante della soluzione: una retta nel tempo per le riprese in cui è stato
/// trovato (il moto in pochi minuti è uniforme).
fn instant_position(sat: &Satellite, solution: &Solution) -> Option<(f64, f64)> {
    let at = solution.moment.filter(Moment::valid)?.julian();
    let points: Vec<(f64, (f64, f64))> = sat
        .tracks
        .iter()
        .zip(&solution.frames)
        .filter_map(|(t, f)| Some(((f.time.filter(Moment::valid)?.julian() - at) * 24.0 * 60.0, t.as_ref()?.at)))
        .collect();
    let n = points.len() as f64;
    if points.len() < 2 {
        return None;
    }
    let mt = points.iter().map(|p| p.0).sum::<f64>() / n;
    let mu = points.iter().map(|p| p.1.0).sum::<f64>() / n;
    let mv = points.iter().map(|p| p.1.1).sum::<f64>() / n;
    let stt: f64 = points.iter().map(|p| (p.0 - mt).powi(2)).sum();
    if stt < 1e-9 {
        return Some((mu, mv));
    }
    let su: f64 = points.iter().map(|p| (p.0 - mt) * (p.1.0 - mu)).sum();
    let sv: f64 = points.iter().map(|p| (p.0 - mt) * (p.1.1 - mv)).sum();
    // At t = 0 (the instant).
    Some((mu - su / stt * mt, mv - sv / stt * mt))
}

impl Satellites {
    /// Il valore del canale `c` della ripresa `k` nel punto (u, v) del cielo, con i satelliti
    /// al loro posto: `plain` è il valore letto senza correzioni.
    pub(crate) fn read(&self, k: usize, c: usize, u: f64, v: f64, fit: &FrameFit, img: &Image, plain: f32) -> f32 {
        let plane = &img.channels()[c.min(img.channels().len() - 1)];
        let mut val = plain;
        for s in &self.list {
            let Some(t) = s.tracks.get(k).and_then(Option::as_ref) else { continue };
            // The satellite alone (the frame above the sky around it), at (qu, qv) of the frame.
            let alone = |qu: f64, qv: f64| {
                let zone = inside((qu - t.at.0).hypot(qv - t.at.1) / s.radius);
                if zone <= 0.0 {
                    return 0.0;
                }
                let (px, py) = fit.globe.to_pixel(qu, qv);
                zone * (catmull_rom(plane, img.width(), img.height(), px, py) - t.sky_at(c, px, py))
            };
            // Taken away where the frame showed it, put back where it is at the instant: if it
            // did not move, nothing changes.
            val += alone(u + t.at.0 - s.target.0, v + t.at.1 - s.target.1) - alone(u, v);
        }
        val
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 220;
    const H: usize = 200;

    fn at_minute(minute: f64) -> Moment {
        Moment::from_julian(Moment { year: 2026, month: 1, day: 10, hour: 22, minute: 0, second: 0.0 }.julian() + minute / 1440.0)
    }

    /// A banded, limb-darkened Jupiter at `globe`, a moon at `moon` (planet's plane), grain.
    fn shoot(globe: Globe, moon: (f64, f64), seed: u64) -> Image {
        let proj = Projection::new(0.0, 0.935);
        let (mx, my) = globe.to_pixel(moon.0, moon.1);
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let plane: Vec<f32> = (0..W * H)
            .map(|i| {
                let (x, y) = ((i % W) as f32 + 0.5, (i / W) as f32 + 0.5);
                let (u, v) = globe.to_plane(x, y);
                let mut val = 0.02 + match proj.to_globe(u, v) {
                    Some(p) => {
                        let (_, mu) = proj.to_plane(p);
                        let (_, lat) = lon_lat(p, 0.935);
                        (0.6 + 0.2 * (lat * 7.0).sin()) as f32 * (mu.max(0.0).powf(0.35)) as f32
                    }
                    None => 0.0,
                };
                let (dx, dy) = (x - mx, y - my);
                val += 0.4 * (-(dx * dx + dy * dy) / (2.0 * 1.6 * 1.6)).exp();
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                val + 0.004 * (((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5) as f32
            })
            .collect();
        Image::new(W, H, vec![gaussian_approx(&plane, W, H, 1.2)], 16)
    }

    /// R, G, B 10 minutes apart, the moon moving 4 px along the equator meanwhile and the red
    /// and blue disks a pixel off: derotated, every channel shows the moon where it was at the
    /// middle instant, not a red, a green and a blue moon side by side.
    #[test]
    fn moons_in_channels_meet_at_the_instant() {
        let minutes = [-10.0, 0.0, 10.0];
        let moon = |k: usize| (-1.05 + 0.03 * (k as f64 - 1.0), 0.95);
        let globes = [Globe { cx: 110.2, cy: 112.0, radius: 66.0, angle: 0.02 }, Globe { cx: 110.0, cy: 111.0, radius: 66.0, angle: 0.02 }, Globe { cx: 109.7, cy: 110.2, radius: 66.0, angle: 0.02 }];
        let images: Vec<Image> = (0..3).map(|k| shoot(globes[k], moon(k), k as u64 + 3)).collect();
        let caps: Vec<Capture> = images.iter().zip(minutes).map(|(image, m)| Capture { image, time: Some(at_minute(m)), globe: None }).collect();
        let channels = derotate_channels(&caps, &Settings::new(Body::Jupiter), 1).unwrap();
        let g = channels.solution.frames[1].globe;
        // Roughly where it is (the window to measure it in).
        let (ex, ey) = g.to_pixel(moon(1).0, moon(1).1);
        // The moon's centre in a plane: the light above the sky around it.
        let centre = |plane: &[f32]| {
            let near = |r0: f32, r1: f32| (0..W * H).filter(move |&i| (r0..r1).contains(&((i % W) as f32 + 0.5 - ex).hypot((i / W) as f32 + 0.5 - ey)));
            let mut ring: Vec<f32> = near(11.0, 15.0).map(|i| plane[i]).collect();
            ring.sort_by(f32::total_cmp);
            let sky = ring[ring.len() / 2];
            let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
            for i in near(0.0, 8.0) {
                let wgt = (plane[i] - sky).max(0.0);
                sx += wgt * ((i % W) as f32 + 0.5);
                sy += wgt * ((i / W) as f32 + 0.5);
                sw += wgt;
            }
            (sx / sw, sy / sw)
        };
        let settings = Settings { weigh_sharpness: false, pin_limb: true, ..Settings::new(Body::Jupiter) };
        let prepared = prepare_all(&caps, &settings, &|_| {}).unwrap();
        let sats = track(&caps, &prepared, &channels.solution);
        assert_eq!(sats.list.len(), 1);
        assert_eq!(sats.list[0].found(), 3);
        // Green was taken at the middle instant: where it shows the moon untouched is the place.
        let plain = |k: usize| centre(&render_channel(&caps, &prepared, &channels.solution, &Satellites::default(), k));
        let (gx, gy) = plain(1);
        for k in 0..3 {
            let (x, y) = centre(&channels.planes[k]);
            assert!((x - gx).hypot(y - gy) < 0.2, "channel {k}: moon at ({x:.2}, {y:.2}), green at ({gx:.2}, {gy:.2})");
        }
        // Without the tracking red and blue keep it where it was at their own times.
        for k in [0, 2] {
            let (x, y) = plain(k);
            assert!((x - gx).hypot(y - gy) > 1.5, "channel {k}: moon at ({x:.2}, {y:.2}) already in place");
        }
    }

    /// The same moon in a sum: put where it is at the instant, once.
    #[test]
    fn moon_in_a_sum_at_the_instant() {
        let minutes = [-6.0, 0.0, 6.0];
        let moon = |k: usize| (1.08 + 0.025 * (k as f64 - 1.0), -0.9);
        let globes = [Globe { cx: 110.6, cy: 110.4, radius: 66.0, angle: 0.0 }, Globe { cx: 110.0, cy: 111.0, radius: 66.0, angle: 0.0 }, Globe { cx: 109.5, cy: 111.3, radius: 66.0, angle: 0.0 }];
        let images: Vec<Image> = (0..3).map(|k| shoot(globes[k], moon(k), k as u64 + 11)).collect();
        let caps: Vec<Capture> = images.iter().zip(minutes).map(|(image, m)| Capture { image, time: Some(at_minute(m)), globe: None }).collect();
        let settings = Settings::new(Body::Jupiter);
        let prepared = prepare_all(&caps, &settings, &|_| {}).unwrap();
        let solution = solve(&caps, &prepared, &settings).unwrap();
        let sats = track(&caps, &prepared, &solution);
        assert_eq!(sats.list.len(), 1);
        assert_eq!(sats.list[0].found(), 3);
        let out = render(&caps, &prepared, &solution, 1.0, None).unwrap();
        let g = solution.frames[solution.grid].globe;
        let (ex, ey) = g.to_pixel(moon(1).0, moon(1).1);
        let plane = &out.channels()[0];
        // The peak where expected, and no second moon a few pixels off.
        let at = |x: f32, y: f32| plane[(y as usize) * W + x as usize];
        let peak = at(ex, ey);
        for (dx, dy) in [(-3.0, 0.0), (3.0, 0.0), (0.0, -3.0), (0.0, 3.0)] {
            assert!(at(ex + dx, ey + dy) < 0.8 * peak, "around ({ex:.1}, {ey:.1}): {} vs {peak}", at(ex + dx, ey + dy));
        }
    }
}
