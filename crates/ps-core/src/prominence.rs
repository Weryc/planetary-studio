//! Composito disco + protuberanze per le immagini del Sole (H-alfa soprattutto, ma anche luce
//! bianca e Calcio K).
//!
//! Le protuberanze fuori dal lembo sono decine di volte più deboli del disco: con un solo tono
//! o si vede il disco o si vedono loro. Qui il lembo è trovato in automatico (cerchio: centro e
//! raggio, anche quando il Sole esce dall'inquadratura) e fuori dal disco si applica un tono
//! separato che le fa emergere; dentro il disco resta il tono della pipeline, oppure il suo
//! negativo ("disco invertito", molto usato in H-alfa) con le protuberanze sempre positive.
//!
//! Come si evita il gradino sul lembo:
//! - la luminosità fuori dal disco si misura in unità del lembo: `u = (L − cielo)/(lembo − cielo)`,
//!   dove "lembo" è il livello del disco appena dentro il bordo (già scurito dall'oscuramento al
//!   bordo) e "cielo" il fondo fuori. Il tono esterno porta `u` in `0‥1` con una curva che a
//!   `u = 1` dà esattamente il valore che il disco ha al lembo: le due parti si raccordano;
//! - la curva esterna non supera mai quel valore: la coda sfocata del bordo (seeing) stirata
//!   resta sotto il lembo e scende verso il cielo, senza alone più chiaro del bordo;
//! - il passaggio dal tono interno a quello esterno avviene appena *dentro* il lembo, dove i due
//!   toni coincidono; l'anello scuro del ringing della nitidezza appena fuori dal bordo resta
//!   sotto il nero e non viene schiarito.
//!
//! Il lembo si cerca sull'immagine intera (nel worker, come le maschere) e arriva alla pipeline
//! come piano del raggio normalizzato `ρ = distanza dal centro / raggio` ([`rho_plane`]): così
//! un'anteprima ridotta o una regione ingrandita vedono lo stesso cerchio. `globe::fit_limb`
//! non serve qui: presuppone il globo intero nell'inquadratura e un raggio già noto.

use crate::Image;
use crate::color::{ColorMode, luma, working_planes};
use crate::i18n::tl;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Il lembo trovato, in pixel dell'immagine su cui è stato cercato.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limb {
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    /// Parte della circonferenza dentro l'inquadratura (1 = tutto il disco visibile).
    pub visible: f32,
    /// Scarto quadratico medio dei punti del bordo tenuti, pixel.
    pub rms: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProminenceParams {
    /// Quanto si schiarisce la luce debole fuori dal disco (0 = lineare, come il disco).
    pub boost: f32,
    /// Gamma del tono esterno (sotto 1 schiarisce le parti più deboli).
    pub gamma: f32,
    /// Nero del cielo fuori dal disco, in frazione del salto fra cielo e lembo.
    pub black: f32,
    /// Larghezza della sfumatura sul lembo, in frazione del raggio.
    pub feather: f32,
    /// Il disco in negativo, le protuberanze in positivo.
    pub invert_disk: bool,
}

impl Default for ProminenceParams {
    fn default() -> Self {
        Self { boost: 6.0, gamma: 0.8, black: 0.01, feather: 0.01, invert_disk: false }
    }
}

impl ProminenceParams {
    /// Il tono esterno uguale a quello del disco e nessuna inversione.
    pub fn neutral() -> Self {
        Self { boost: 0.0, gamma: 1.0, black: 0.0, ..Default::default() }
    }

    pub fn is_neutral(&self) -> bool {
        self.boost <= 0.0 && (self.gamma - 1.0).abs() < 1e-6 && self.black <= 0.0 && !self.invert_disk
    }
}

/// Lato più lungo su cui si fa la prima ricerca del disco (px).
const WORK_SIDE: usize = 800;

/// Trova il lembo del Sole in `img`: `None` se non c'è un bordo circolare netto (un primo piano
/// della superficie senza bordo, un disco non rotondo).
pub fn find_limb(img: &Image) -> Option<Limb> {
    let (w, h) = (img.width(), img.height());
    if w < 32 || h < 32 {
        return None;
    }
    // 1. Prima stima su un'immagine ridotta: la regione chiara più grande, il suo contorno verso
    //    il cielo e un cerchio robusto su quel contorno.
    let k = w.max(h).div_ceil(WORK_SIDE).max(1);
    let small = if k > 1 { img.downscaled(k) } else { img.clone() };
    let (sw, sh) = (small.width(), small.height());
    let lum = working_planes(&small, ColorMode::Luminance).swap_remove(0);
    let lum = crate::mask::gaussian_approx(&lum, sw, sh, 1.0);
    let (sky, top) = (percentile(&lum, 0.02), percentile(&lum, 0.98));
    if top - sky < 1e-4 {
        return None;
    }
    let disk = largest_component(&lum.iter().map(|&v| v > sky + 0.35 * (top - sky)).collect::<Vec<_>>(), sw, sh)?;
    let outside = connected_to_border(&disk.iter().map(|&d| !d).collect::<Vec<_>>(), sw, sh);
    let mut edge = Vec::new();
    for y in 1..sh - 1 {
        for x in 1..sw - 1 {
            let i = y * sw + x;
            if disk[i] && (outside[i - 1] || outside[i + 1] || outside[i - sw] || outside[i + sw]) {
                edge.push(((x as f64 + 0.5) * k as f64, (y as f64 + 0.5) * k as f64));
            }
        }
    }
    if edge.len() < 20 {
        return None;
    }
    let start = kasa(&edge)?;
    let start = fit_circle(&edge, start, 2.0 * k as f64).map_or(start, |f| (f.0, f.1, f.2));
    if !(8.0..10.0 * w.max(h) as f64).contains(&start.2) {
        return None;
    }
    // 2. Raffinamento a piena risoluzione: lungo raggi uscenti, il punto di discesa più ripida
    //    (il bordo a metà altezza), poi un cerchio robusto su quei punti.
    let full = working_planes(img, ColorMode::Luminance).swap_remove(0);
    refine(&full, w, h, start, top - sky)
}

/// Raffina il cerchio `start` (cx, cy, r) sui punti di discesa più ripida lungo i raggi.
fn refine(lum: &[f32], w: usize, h: usize, start: (f64, f64, f64), step: f32) -> Option<Limb> {
    let (cx, cy, r0) = start;
    let span = (0.03 * r0).max(8.0);
    let rays = ((TAU * r0 / 3.0) as usize).clamp(90, 2880);
    let dr = 0.5;
    let sample = |x: f64, y: f64| bilinear(lum, w, h, x as f32, y as f32) as f64;
    let found: Vec<Option<(f64, f64, f64)>> = (0..rays)
        .into_par_iter()
        .map(|j| {
            let t = TAU * (j as f64 + 0.5) / rays as f64;
            let (ux, uy) = (t.cos(), t.sin());
            // Il tratto nell'immagine (anche i campioni tangenziali), accorciato vicino ai bordi
            // del fotogramma (un disco che quasi li tocca) ma con almeno un terzo per parte.
            let inside = |r: f64| {
                let (x, y) = (cx + ux * r, cy + uy * r);
                x >= 2.0 && y >= 2.0 && x <= w as f64 - 3.0 && y <= h as f64 - 3.0
            };
            if !inside(r0) {
                return None;
            }
            let steps = (span / dr) as usize;
            let lo = (0..=steps).take_while(|&k| inside(r0 - k as f64 * dr)).last().unwrap_or(0);
            let hi = (0..=steps).take_while(|&k| inside(r0 + k as f64 * dr)).last().unwrap_or(0);
            if lo * 3 < steps || hi * 3 < steps {
                return None;
            }
            let (start_r, n) = (r0 - lo as f64 * dr, lo + hi);
            // Profilo lungo il raggio, mediato su tre campioni tangenziali (meno rumore).
            let profile: Vec<f64> = (0..=n)
                .map(|i| {
                    let r = start_r + i as f64 * dr;
                    let (x, y) = (cx + ux * r, cy + uy * r);
                    (sample(x - uy, y + ux) + sample(x, y) + sample(x + uy, y - ux)) / 3.0
                })
                .collect();
            // Discesa su 2 px (4 campioni da mezzo pixel).
            let d = |i: usize| profile[(i + 2).min(n)] - profile[i.saturating_sub(2)];
            let (best, i) = (2..=n - 2).map(|i| (-d(i), i)).fold((0.0f64, 0usize), |a, b| if b.0 > a.0 { b } else { a });
            if best <= 0.04 * step as f64 {
                return None;
            }
            let (dm, d0, dp) = (-d(i - 1), -d(i), -d(i + 1));
            let denom = dm - 2.0 * d0 + dp;
            let off = if denom.abs() > 1e-12 { (0.5 * (dm - dp) / denom).clamp(-0.5, 0.5) } else { 0.0 };
            let r = start_r + (i as f64 + off) * dr;
            Some((cx + ux * r, cy + uy * r, best))
        })
        .collect();
    let mut points: Vec<(f64, f64, f64)> = found.into_iter().flatten().collect();
    if points.len() < 24 {
        return None;
    }
    // Solo i bordi netti: almeno un terzo della discesa tipica (una protuberanza o una macchia
    // sul bordo danno discese più deboli o spostate).
    let mut strengths: Vec<f64> = points.iter().map(|p| p.2).collect();
    let median = *strengths.select_nth_unstable_by(points.len() / 2, f64::total_cmp).1;
    points.retain(|p| p.2 > median / 3.0);
    let xy: Vec<(f64, f64)> = points.iter().map(|p| (p.0, p.1)).collect();
    let (cx, cy, r, rms, used) = fit_circle(&xy, start, 1.0)?;
    if used < 24 || (used as f32) < 0.05 * rays as f32 || rms > (0.01 * r).max(1.5) {
        return None;
    }
    // Il disco deve essere ben più chiaro appena dentro che appena fuori.
    let ring = |lo: f64, hi: f64| -> Option<f64> {
        let mut v: Vec<f64> = (0..360)
            .flat_map(|a| {
                let t = TAU * a as f64 / 360.0;
                (0..4).map(move |s| (t, lo + (hi - lo) * s as f64 / 3.0))
            })
            .filter_map(|(t, f)| {
                let (x, y) = (cx + t.cos() * f * r, cy + t.sin() * f * r);
                (x >= 0.0 && y >= 0.0 && x < w as f64 - 1.0 && y < h as f64 - 1.0).then(|| sample(x, y))
            })
            .collect();
        (v.len() >= 8).then(|| {
            let k = v.len() / 2;
            *v.select_nth_unstable_by(k, f64::total_cmp).1
        })
    };
    let (Some(inner), Some(outer)) = (ring(0.9, 0.97), ring(1.04, 1.12)) else { return None };
    if inner - outer < 0.25 * step as f64 {
        return None;
    }
    // Quanta parte del cerchio cade nell'inquadratura.
    let visible = (0..720)
        .filter(|&a| {
            let t = TAU * a as f64 / 720.0;
            let (x, y) = (cx + t.cos() * r, cy + t.sin() * r);
            x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64
        })
        .count() as f32
        / 720.0;
    Some(Limb { cx: cx as f32, cy: cy as f32, radius: r as f32, visible, rms: rms as f32 })
}

/// Il piano del raggio normalizzato `ρ = distanza dal centro / raggio` per `img` (1 sul lembo),
/// con il lembo trovato da [`find_limb`]; tutto a [`NO_LIMB`] se non c'è.
pub fn rho_plane(img: &Image) -> Vec<f32> {
    let (w, h) = (img.width(), img.height());
    match find_limb(img) {
        Some(l) => rho_for(&l, w, h),
        None => vec![NO_LIMB; w * h],
    }
}

/// Il piano di [`rho_plane`] per un lembo dato.
pub fn rho_for(l: &Limb, w: usize, h: usize) -> Vec<f32> {
    let r = l.radius.max(1e-3);
    (0..w * h).into_par_iter().map(|i| ((i % w) as f32 + 0.5 - l.cx).hypot((i / w) as f32 + 0.5 - l.cy) / r).collect()
}

/// Valore di [`rho_plane`] quando il lembo non c'è.
pub const NO_LIMB: f32 = -1.0;

/// Se il piano porta un lembo (ridotto o ritagliato, resta negativo dove non c'è).
pub fn has_limb(rho: &[f32]) -> bool {
    rho.iter().any(|&r| r >= 0.0)
}

/// Da mostrare sull'immagine: il lembo come linea piena e la zona delle protuberanze velata.
pub fn limb_view(rho: &[f32]) -> Vec<f32> {
    rho.par_iter()
        .map(|&r| {
            if r < 0.0 {
                0.0
            } else if (r - 1.0).abs() < 0.004 {
                1.0
            } else if r > 1.0 {
                0.3
            } else {
                0.0
            }
        })
        .collect()
}

/// Livelli misurati sull'immagine che entra nel passo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// Fondo del cielo fuori dal disco.
    pub sky: f32,
    /// Il disco appena dentro il lembo.
    pub edge: f32,
}

/// Misura cielo e lembo su `img` con il piano `rho`: `Err` con il motivo se non si può.
pub fn measure(img: &Image, rho: &[f32], p: &ProminenceParams) -> Result<Levels, &'static str> {
    let n = img.width() * img.height();
    if rho.len() != n || !has_limb(rho) {
        return Err(tl("non trovo il lembo del Sole: lascio l'immagine com'era"));
    }
    let f = feather(p);
    let lum_at = |i: usize| pixel_luma(img, i);
    let mut edge: Vec<f32> = (0..n).filter(|&i| (1.0 - 3.0 * f..1.0 - f).contains(&rho[i])).map(lum_at).collect();
    if edge.len() < 20 {
        // Una regione ingrandita lontana dal bordo: il disco che c'è.
        edge = (0..n).filter(|&i| (0.0..1.0 - f).contains(&rho[i])).map(lum_at).collect();
    }
    if edge.is_empty() {
        return Err(tl("non trovo il disco del Sole: lascio l'immagine com'era"));
    }
    let edge = percentile(&edge, 0.5);
    let far = 1.0 + (2.0 * f).max(0.03);
    let mut sky: Vec<f32> = (0..n).filter(|&i| rho[i] >= far).map(lum_at).collect();
    if sky.len() < 50 {
        sky = (0..n).filter(|&i| rho[i] > 1.0).map(lum_at).collect();
    }
    // Senza cielo (il disco riempie tutto) le protuberanze non ci sono: conta solo l'inversione.
    let sky = if sky.is_empty() { 0.0 } else { percentile(&sky, 0.5).min(edge) };
    if edge - sky < 1e-4 {
        return Err(tl("il disco del Sole non si stacca dal cielo: lascio l'immagine com'era"));
    }
    Ok(Levels { sky, edge })
}

fn feather(p: &ProminenceParams) -> f32 {
    p.feather.clamp(0.002, 0.1)
}

fn pixel_luma(img: &Image, i: usize) -> f32 {
    match img.channels() {
        [r, g, b] => luma([r[i], g[i], b[i]]),
        ch => ch[0][i],
    }
}

/// Il tono esterno: `u` in unità del lembo (0 = cielo, 1 = lembo) → frazione del valore del
/// lembo (0‥1). Con `boost` 0 e gamma 1 è la retta; cresce prima e satura dolcemente con
/// `boost` alto, e non supera mai 1 (il lembo).
pub fn outside_curve(u: f32, p: &ProminenceParams) -> f32 {
    let black = p.black.clamp(0.0, 0.9);
    let u = ((u - black) / (1.0 - black)).clamp(0.0, 1.0);
    let b = p.boost.max(0.0);
    let g = if b < 1e-3 { u } else { (1.0 - (-b * u).exp()) / (1.0 - (-b).exp()) };
    g.powf(p.gamma.clamp(0.2, 3.0))
}

/// Il composito: dentro il disco il tono della pipeline (o il suo negativo), fuori il tono
/// delle protuberanze, raccordati appena dentro il lembo.
pub fn apply(img: &Image, rho: &[f32], p: &ProminenceParams, levels: Levels) -> Image {
    let (w, h) = (img.width(), img.height());
    let f = feather(p);
    let Levels { sky, edge } = levels;
    let span = (edge - sky).max(1e-6);
    let inside = |l: f32| if p.invert_disk { 1.0 - l } else { l };
    // Il valore del disco al lembo, dopo il tono interno: lì arriva il tono esterno.
    let top = inside(edge);
    let new_luma = |l: f32, r: f32| -> f32 {
        if r < 0.0 {
            return l;
        }
        // Vicino al lembo il tono dipende solo dal valore: quello del disco sopra il livello
        // del lembo, quello delle protuberanze sotto; le due parti valgono `top` al lembo e
        // salgono entrambe verso di lui, quindi il profilo resta continuo e senza alone.
        let near = smoothstep(1.0 - 3.0 * f, 1.0 - f, r);
        if near <= 0.0 {
            return inside(l);
        }
        let lout = top * outside_curve((l - sky) / span, p);
        // Lontano dal disco solo la curva delle protuberanze (anche dove sono più chiare del lembo).
        let far = smoothstep(1.0 + f, 1.0 + 3.0 * f, r);
        let by_value = if l >= edge { inside(l) } else { lout };
        let toned = by_value * (1.0 - far) + lout * far;
        inside(l) * (1.0 - near) + toned * near
    };
    let channels: Vec<Vec<f32>> = match img.channels() {
        [r, g, b] => {
            // Stessa tinta, nuova luminosità; il buio (rumore del cielo) va verso il grigio.
            const DELTA: f32 = 0.01;
            let out: Vec<[f32; 3]> = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let c = [r[i], g[i], b[i]];
                    let l = luma(c);
                    let nl = new_luma(l, rho[i]);
                    if (nl - l).abs() < 1e-7 {
                        return c;
                    }
                    let k = nl / (l.max(0.0) + DELTA);
                    c.map(|v| (v.max(0.0) + DELTA) * k)
                })
                .collect();
            (0..3).map(|c| out.iter().map(|p| p[c]).collect()).collect()
        }
        ch => ch.iter().map(|plane| plane.par_iter().zip(rho.par_iter()).map(|(&l, &r)| new_luma(l, r)).collect()).collect(),
    };
    Image::new(w, h, channels, img.source_bit_depth)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Impostazioni di partenza misurate su `img`: quanto schiarire perché le protuberanze più
/// chiare arrivino a circa tre quarti del lembo, e un nero appena sopra il rumore del cielo.
pub fn auto_params(img: &Image) -> ProminenceParams {
    let d = ProminenceParams::default();
    let rho = rho_plane(img);
    let Ok(levels) = measure(img, &rho, &d) else { return d };
    let n = img.width() * img.height();
    let span = (levels.edge - levels.sky).max(1e-6);
    let w = img.width();
    let u = |i: usize| (pixel_luma(img, i) - levels.sky) / span;
    // Il rumore del cielo dalle differenze fra pixel vicini (non risente della luce diffusa,
    // che sale lentamente verso il lembo).
    let diffs: Vec<f32> = (0..n).filter(|&i| i % w + 1 < w && rho[i] > 1.05 && rho[i + 1] > 1.05).map(|i| (u(i) - u(i + 1)).abs()).collect();
    if diffs.len() < 100 {
        return d;
    }
    let noise = 1.4826 * percentile(&diffs, 0.5) / std::f32::consts::SQRT_2;
    let black = (3.0 * noise).clamp(0.0, 0.05);
    // Le protuberanze stanno nella fascia appena fuori dal lembo: le più chiare (la coda alta)
    // arrivano a circa tre quarti del lembo.
    let shell: Vec<f32> = (0..n).filter(|&i| (1.01..1.12).contains(&rho[i])).map(u).collect();
    if shell.len() < 100 {
        return ProminenceParams { black, ..d };
    }
    let bright = (percentile(&shell, 0.995) - black).max(0.02);
    // (1 − e^(−b·x)) / (1 − e^(−b)) ≈ 0.75 per x = bright: b·x ≈ 1.5 quando x è piccolo.
    let boost = (1.5 / bright).clamp(1.0, 20.0);
    ProminenceParams { boost, black, ..d }
}

// ---- strumenti -------------------------------------------------------------------------

fn percentile(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    let k = ((s.len() as f32 * q) as usize).min(s.len() - 1);
    *s.select_nth_unstable_by(k, f32::total_cmp).1
}

fn bilinear(p: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    // Coordinate in pixel con il centro del pixel a +0.5.
    let (x, y) = ((x - 0.5).clamp(0.0, w as f32 - 1.001), (y - 0.5).clamp(0.0, h as f32 - 1.001));
    let (x0, y0) = (x as usize, y as usize);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let i = y0 * w + x0;
    let top = p[i] * (1.0 - fx) + p[i + 1] * fx;
    let bottom = p[i + w] * (1.0 - fx) + p[i + w + 1] * fx;
    top * (1.0 - fy) + bottom * fy
}

/// La componente connessa (4 vicini) più grande di `mask`.
fn largest_component(mask: &[bool], w: usize, h: usize) -> Option<Vec<bool>> {
    let mut label = vec![0u32; w * h];
    let (mut best, mut best_size, mut next) = (0u32, 0usize, 1u32);
    let mut stack = Vec::new();
    for s in 0..w * h {
        if !mask[s] || label[s] != 0 {
            continue;
        }
        label[s] = next;
        stack.push(s);
        let mut size = 0;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                if mask[j] && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            }
        }
        if size > best_size {
            (best, best_size) = (next, size);
        }
        next += 1;
    }
    (best_size > 0).then(|| label.iter().map(|&l| l == best).collect())
}

/// I pixel di `mask` collegati al bordo dell'immagine (il cielo, non i buchi del disco).
fn connected_to_border(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).filter(|&i| mask[i]).collect();
    stack.iter().for_each(|&i| out[i] = true);
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
            if mask[j] && !out[j] {
                out[j] = true;
                stack.push(j);
            }
        }
    }
    out
}

/// Cerchio algebrico (Kåsa) ai minimi quadrati: (cx, cy, r).
fn kasa(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    // Coordinate centrate per la stabilità numerica.
    let n = points.len() as f64;
    let (mx, my) = points.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &(x, y) in points {
        let (x, y) = (x - mx, y - my);
        let row = [x, y, 1.0];
        let rhs = -(x * x + y * y);
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += row[i] * row[j];
            }
            b[i] += row[i] * rhs;
        }
    }
    let [d, e, f] = solve3(a, b)?;
    let (cx, cy) = (-d / 2.0, -e / 2.0);
    let r2 = cx * cx + cy * cy - f;
    (r2 > 0.0).then(|| (cx + mx, cy + my, r2.sqrt()))
}

/// Cerchio geometrico robusto (Gauss–Newton con pesi biquadratici) da `start`:
/// (cx, cy, r, scarto quadratico medio dei punti tenuti, quanti).
fn fit_circle(points: &[(f64, f64)], start: (f64, f64, f64), min_scale: f64) -> Option<(f64, f64, f64, f64, usize)> {
    let mut p = [start.0, start.1, start.2];
    let mut scale = (0.05 * start.2).max(min_scale);
    for _ in 0..30 {
        let res: Vec<(f64, f64, f64, f64)> = points
            .iter()
            .map(|&(x, y)| {
                let (dx, dy) = (x - p[0], y - p[1]);
                let d = dx.hypot(dy).max(1e-9);
                (d - p[2], dx / d, dy / d, d)
            })
            .collect();
        let mut abs: Vec<f64> = res.iter().map(|r| r.0.abs()).collect();
        let k = abs.len() / 2;
        let mad = 1.4826 * *abs.select_nth_unstable_by(k, f64::total_cmp).1;
        scale = (0.5 * scale + 0.5 * 3.0 * mad).max(min_scale);
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        for &(r, ux, uy, _) in &res {
            let t = r / scale;
            if t.abs() >= 1.0 {
                continue;
            }
            let wgt = (1.0 - t * t).powi(2);
            // ∂r/∂(cx, cy, R).
            let j = [-ux, -uy, -1.0];
            for i in 0..3 {
                for m in 0..3 {
                    a[i][m] += wgt * j[i] * j[m];
                }
                b[i] -= wgt * j[i] * r;
            }
        }
        let delta = solve3(a, b)?;
        for i in 0..3 {
            p[i] += delta[i];
        }
        if delta.iter().map(|d| d.abs()).fold(0.0, f64::max) < 1e-4 {
            break;
        }
    }
    let kept: Vec<f64> = points.iter().map(|&(x, y)| (x - p[0]).hypot(y - p[1]) - p[2]).filter(|r| r.abs() < scale).collect();
    if kept.is_empty() || !p.iter().all(|v| v.is_finite()) || p[2] <= 0.0 {
        return None;
    }
    let rms = (kept.iter().map(|r| r * r).sum::<f64>() / kept.len() as f64).sqrt();
    Some((p[0], p[1], p[2], rms, kept.len()))
}

/// Sistema 3×3 con eliminazione di Gauss e pivot parziale.
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for c in 0..3 {
        let piv = (c..3).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..3 {
            let f = a[r][c] / a[c][c];
            for k in c..3 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        x[r] = (b[r] - (r + 1..3).map(|k| a[r][k] * x[k]).sum::<f64>()) / a[r][r];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un Sole sintetico: disco con oscuramento al bordo e granulazione, bordo sfocato come dal
    /// seeing, protuberanze deboli (3–8 % del lembo) e un cielo con un po' di rumore.
    fn synthetic_sun(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Image {
        let mut s = 12345u32;
        let mut noise = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32 - 0.5
        };
        let sigma = 2.0f32;
        let prominences = [(0.6f32, 0.06f32, 0.05f32), (2.2, 0.04, 0.08), (4.0, 0.03, 0.04)];
        let plane: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5 - cx, (i / w) as f32 + 0.5 - cy);
                let d = x.hypot(y);
                let mu = (1.0 - (d / r).min(1.0).powi(2)).max(0.0).sqrt();
                // Oscuramento al bordo (lineare in μ), poi il bordo sfocato.
                let disk = 0.8 * (0.45 + 0.55 * mu) * (1.0 + 0.04 * ((x * 0.31).sin() * (y * 0.27).cos()));
                let cover = 0.5 * (1.0 - erf((d - r) / (sigma * std::f32::consts::SQRT_2)));
                let edge_level = 0.8 * 0.45;
                let theta = y.atan2(x);
                let mut prom = 0.0;
                for &(angle, height, level) in &prominences {
                    let da = ((theta - angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI).abs();
                    let above = (d - r) / r;
                    if da < 0.05 && above > 0.0 && above < height {
                        prom += level * edge_level * (1.0 - da / 0.05);
                    }
                }
                let sky = 0.01;
                disk.max(edge_level) * cover + (1.0 - cover) * (sky + prom) + 0.002 * noise()
            })
            .collect();
        Image::new(w, h, vec![plane], 16)
    }

    fn erf(x: f32) -> f32 {
        // Abramowitz–Stegun 7.1.26.
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
        y.copysign(x)
    }

    #[test]
    fn finds_the_whole_limb() {
        let img = synthetic_sun(600, 560, 297.3, 284.6, 210.0);
        let l = find_limb(&img).expect("limb");
        assert!((l.cx - 297.3).abs() < 0.5 && (l.cy - 284.6).abs() < 0.5, "{l:?}");
        assert!((l.radius - 210.0).abs() < 0.7, "{l:?}");
        assert!(l.visible > 0.9, "{l:?}");
    }

    #[test]
    fn finds_a_partial_limb() {
        // Il Sole esce dall'inquadratura a destra e in basso.
        let img = synthetic_sun(500, 400, 380.0, 330.0, 260.0);
        let l = find_limb(&img).expect("limb");
        assert!((l.cx - 380.0).abs() < 1.5 && (l.cy - 330.0).abs() < 1.5, "{l:?}");
        assert!((l.radius - 260.0).abs() < 1.5, "{l:?}");
        assert!(l.visible < 0.6, "{l:?}");
    }

    #[test]
    fn no_limb_on_a_surface_close_up() {
        let (w, h) = (300, 300);
        let plane: Vec<f32> = (0..w * h).map(|i| 0.5 + 0.1 * (((i % w) as f32 * 0.21).sin() * ((i / w) as f32 * 0.17).cos())).collect();
        assert!(find_limb(&Image::new(w, h, vec![plane], 16)).is_none());
    }

    /// Profilo radiale medio (lungo un settore senza protuberanze) del piano `p`.
    fn profile(p: &[f32], w: usize, cx: f32, cy: f32, r: f32, from: f32, to: f32) -> Vec<f32> {
        let steps = ((to - from) * r) as usize;
        (0..steps)
            .map(|k| {
                let d = from * r + k as f32;
                let mut sum = 0.0;
                for a in 0..40 {
                    // Settore fra 2.8 e 3.6 rad: nessuna protuberanza.
                    let t = 2.8 + 0.8 * a as f32 / 40.0;
                    sum += bilinear(p, w, p.len() / w, cx + t.cos() * d, cy + t.sin() * d);
                }
                sum / 40.0
            })
            .collect()
    }

    #[test]
    fn lifts_outside_keeps_inside_no_step() {
        let (w, h, cx, cy, r) = (600, 600, 300.0, 300.0, 200.0);
        let img = synthetic_sun(w, h, cx, cy, r);
        let rho = rho_plane(&img);
        let p = ProminenceParams::default();
        let levels = measure(&img, &rho, &p).expect("levels");
        let out = apply(&img, &rho, &p, levels);
        let (a, b) = (&img.channels()[0], &out.channels()[0]);
        // Dentro il disco (lontano dal lembo) nulla cambia.
        for i in (0..w * h).filter(|&i| rho[i] < 0.95) {
            assert!((a[i] - b[i]).abs() < 1e-6);
        }
        // Una protuberanza (a 0.6 rad, 2 % sopra il lembo) è molto più chiara.
        let at = |t: f32, f: f32| ((cy + t.sin() * f * r) as usize) * w + (cx + t.cos() * f * r) as usize;
        let i = at(0.6, 1.02);
        assert!(b[i] > 3.0 * a[i], "{} → {}", a[i], b[i]);
        assert!(b[i] < levels.edge + 1e-3);
        // Il cielo resta scuro.
        let s = at(3.2, 1.3);
        assert!(b[s] < 0.1 * levels.edge, "{}", b[s]);
        // Sul lembo: nessun gradino né tacca (dal disco al cielo il profilo scende sempre, a
        // meno del rumore), nessun alone più chiaro del lembo fuori dal disco, e il salto più
        // grande fra due pixel vicini resta una frazione del salto fra lembo e cielo.
        let after = profile(b, w, cx, cy, r, 0.9, 1.15);
        for q in after.windows(2) {
            assert!(q[1] <= q[0] + 0.004, "{after:?}");
        }
        let limb_at = ((1.0 - 0.9) * r) as usize;
        let peak_outside = after[limb_at..].iter().copied().fold(0.0, f32::max);
        assert!(peak_outside <= levels.edge + 1e-3, "alone: {peak_outside} contro {}", levels.edge);
        let jump = after.windows(2).map(|q| (q[1] - q[0]).abs()).fold(0.0, f32::max);
        assert!(jump < 0.5 * (levels.edge - levels.sky), "{after:?}");
    }

    #[test]
    fn inverted_disk() {
        let (w, h, cx, cy, r) = (500, 500, 250.0, 250.0, 170.0);
        let img = synthetic_sun(w, h, cx, cy, r);
        let rho = rho_plane(&img);
        let p = ProminenceParams { invert_disk: true, ..Default::default() };
        let levels = measure(&img, &rho, &p).expect("levels");
        let out = apply(&img, &rho, &p, levels);
        let (a, b) = (&img.channels()[0], &out.channels()[0]);
        let centre = 250 * w + 250;
        assert!((b[centre] - (1.0 - a[centre])).abs() < 1e-6);
        // Protuberanza positiva: più chiara del cielo vicino.
        let at = |t: f32, f: f32| ((cy + t.sin() * f * r) as usize) * w + (cx + t.cos() * f * r) as usize;
        assert!(b[at(0.6, 1.04)] > b[at(1.2, 1.04)] + 0.1, "{} {}", b[at(0.6, 1.04)], b[at(1.2, 1.04)]);
        // Niente anello chiaro sul lembo oltre il disco invertito.
        let after = profile(b, w, cx, cy, r, 0.9, 1.15);
        let limb_at = ((1.0 - 0.9) * r) as usize;
        let rim = after[limb_at - 6..].iter().copied().fold(0.0, f32::max);
        assert!(rim < 1.0 - levels.edge + 0.08, "{rim}");
    }

    #[test]
    fn colour_keeps_its_hue() {
        let mono = synthetic_sun(300, 300, 150.0, 150.0, 100.0);
        let red: Vec<f32> = mono.channels()[0].clone();
        let gb: Vec<f32> = red.iter().map(|v| v * 0.3).collect();
        let img = Image::new(300, 300, vec![red, gb.clone(), gb], 16);
        let rho = rho_plane(&img);
        let p = ProminenceParams::default();
        let out = apply(&img, &rho, &p, measure(&img, &rho, &p).expect("levels"));
        let i = (150.0 + 0.6f32.sin() * 102.0) as usize * 300 + (150.0 + 0.6f32.cos() * 102.0) as usize;
        let c = out.channels();
        assert!(c[0][i] > 2.0 * c[1][i], "{} {}", c[0][i], c[1][i]);
    }

    #[test]
    fn auto_settings_are_sensible() {
        let img = synthetic_sun(500, 500, 250.0, 250.0, 170.0);
        let p = auto_params(&img);
        assert!((1.0..=20.0).contains(&p.boost) && p.black < 0.05, "{p:?}");
    }

    #[test]
    fn neutral_curve_is_linear() {
        let p = ProminenceParams::neutral();
        assert!(p.is_neutral());
        for u in [0.0, 0.2, 0.7, 1.0] {
            assert!((outside_curve(u, &p) - u).abs() < 1e-6);
        }
    }

    #[test]
    fn messages_are_translated() {
        use crate::i18n::{Lang, with_lang};
        let p = ProminenceParams::default();
        let empty = Image::new(40, 40, vec![vec![0.0; 1600]], 16);
        let why = measure(&empty, &vec![NO_LIMB; 1600], &p).expect_err("no limb");
        let en = with_lang(Lang::En, || measure(&empty, &vec![NO_LIMB; 1600], &p).expect_err("no limb"));
        assert_ne!(why, en);
        assert_ne!(with_lang(Lang::En, || crate::pipeline::Stage::Prominence.name()), "Disco e protuberanze");
    }

    /// Nella pipeline vera: il passo è un modulo spento di partenza, acceso cambia solo fuori dal
    /// disco, e un'anteprima ridotta vede lo stesso lembo.
    #[test]
    fn runs_in_the_pipeline() {
        use crate::pipeline::{Aux, Module, Pipeline, Processor, Stage, masks_for, next_generation};
        use std::sync::Arc;
        let img = Arc::new(synthetic_sun(400, 400, 200.0, 200.0, 140.0));
        let mut p = Pipeline { deconv: Module::off(Default::default()), denoise: Module::off(Default::default()), wavelet: Module::off(Default::default()), smart: Module::off(Default::default()), ..Default::default() };
        assert!(!p.prominence.enabled);
        p.prominence = Module::on(ProminenceParams::default());
        let run = |p: &Pipeline, img: &Arc<Image>| {
            let masks = masks_for(p, img);
            let aux = Aux { masks: &masks, ..Default::default() };
            Processor::default().run(Arc::clone(img), next_generation(), p, &aux, &|| false, &|_, _| {}).expect("run")
        };
        let out = run(&p, &img);
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert!(out.timings.iter().any(|t| t.stage == Stage::Prominence));
        let (a, b) = (&img.channels()[0], &out.image.channels()[0]);
        let centre = 200 * 400 + 200;
        assert!((a[centre] - b[centre]).abs() < 1e-6);
        let prom = ((200.0 + 0.6f32.sin() * 143.0) as usize) * 400 + (200.0 + 0.6f32.cos() * 143.0) as usize;
        assert!(b[prom] > 2.0 * a[prom]);
        // Anteprima ridotta di 2: il piano del raggio ridotto porta lo stesso cerchio.
        let small = Arc::new(img.downscaled(2));
        let masks: Vec<_> = masks_for(&p, &img).into_iter().map(|(id, plane, g)| (id, Arc::new(crate::image::downscale_plane(&plane, 400, 400, 2)), g)).collect();
        let aux = Aux { masks: &masks, ..Default::default() };
        let quick = Processor::default().run(Arc::clone(&small), next_generation(), &p.downscaled(2), &aux, &|| false, &|_, _| {}).expect("run");
        let q = &quick.image.channels()[0];
        let i = (prom / 400 / 2) * 200 + (prom % 400) / 2;
        assert!((q[i] - b[prom]).abs() < 0.1, "{} {}", q[i], b[prom]);
        // Senza lembo (un primo piano): un avviso, l'immagine resta com'era.
        let flat = Arc::new(Image::new(200, 200, vec![(0..40000).map(|i| 0.5 + 0.05 * ((i % 200) as f32 * 0.3).sin()).collect()], 16));
        let out = run(&p, &flat);
        assert!(out.warnings.iter().any(|(s, _)| *s == Stage::Prominence));
        assert_eq!(out.image.channels()[0], flat.channels()[0]);
    }
}
