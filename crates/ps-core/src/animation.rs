//! Animazione da poche riprese: le immagini della stessa sera, ordinate per ora, diventano una
//! sequenza fluida di molti fotogrammi (50–60 al secondo) interpolando fra una ripresa e la
//! successiva; e il globo che ruota, disegnato dalla mappa di una derotazione.
//!
//! Tre modi di interpolare le riprese:
//! - **Globo** (Giove, Saturno, Marte): la derotazione automatica ([`auto`]) misura il lembo di
//!   ogni ripresa, la sua rotazione (dalle ore o dalle immagini) e la luce, separata dal
//!   dettaglio; il fotogramma all'istante `t` è fatto delle due riprese vicine girate fino a `t`
//!   sul globo ([`auto::render_view`]), con la luce di quell'istante. I dettagli si muovono
//!   davvero, invece di dissolversi, e ogni fotogramma è una derotazione come quella della
//!   finestra Derotazione.
//! - **Flusso** (Luna, Sole, o senza rotazione nota): flusso ottico denso (Horn–Schunck a più
//!   scale) fra riprese vicine; i pixel si spostano lungo il flusso e le due immagini si mescolano.
//! - **Dissolvenza**: solo la miscela, il minimo.
//!
//! Il lavoro costoso (misura dei globi, rotazioni, allineamenti) sta in [`Motion`], che non
//! dipende da durata, velocità, dimensione: la finestra lo tiene e cambia solo il [`Plan`].
//! [`Spin`] è il globo che ruota da una [`PlanetMap`]. Entrambi sono [`Sequence`]: l'esportatore
//! (`ps_io::video`) prende fotogrammi RGB a 8 bit qualsiasi.

use crate::analysis::{Analysis, ImageKind};
use crate::capture::{Body, Moment};
use crate::derotation::auto::{self, Capture, Look, View};
use crate::derotation::{Globe, catmull_rom, rotation_period};
use crate::globe::{GlobeView, PlanetMap, Projection, Shading, Unseen};
use crate::image::{Image, bilinear_clamped};
use crate::tr;
use rayon::prelude::*;
use std::sync::Arc;

/// Come interpolare fra le riprese.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Il globo se il pianeta gira (Giove, Saturno, Marte) e la rotazione è nota, altrimenti il
    /// flusso ottico.
    #[default]
    Auto,
    Globe,
    Flow,
    Fade,
}

/// Una ripresa.
#[derive(Clone)]
pub struct Shot {
    pub image: Arc<Image>,
    pub time: Option<Moment>,
    /// Il globo (centro, raggio, direzione dell'equatore), se l'analisi lo ha trovato: serve ai
    /// modi Flusso e Dissolvenza (il modo Globo misura il lembo da sé).
    pub globe: Option<Globe>,
    /// Mezza estensione del soggetto in pixel (con gli anelli di Saturno è più del raggio).
    pub extent: f32,
}

impl Shot {
    /// Analizza l'immagine per trovarne il disco.
    pub fn from_image(image: Arc<Image>, time: Option<Moment>) -> Shot {
        let analysis = crate::analysis::analyze(&image);
        Shot::from_analysis(image, time, &analysis)
    }

    /// Come [`Shot::from_image`] con l'analisi già fatta.
    pub fn from_analysis(image: Arc<Image>, time: Option<Moment>, analysis: &Analysis) -> Shot {
        let globe = crate::derotation::find_globe(&image, analysis);
        let extent = match (&globe, analysis.kind) {
            (Some(g), ImageKind::Saturn) => (analysis.subject_size / 2.0).max(g.radius),
            (Some(g), _) => g.radius,
            _ => 0.0,
        };
        Shot { image, time, globe, extent }
    }
}

/// Le scelte dell'utente.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub interpolation: Interpolation,
    pub body: Option<Body>,
    /// Verso di rotazione: `None` = trovato dalla derotazione (ore, immagini, lune).
    pub mirrored: Option<bool>,
    /// Durata di tutto il ciclo, secondi.
    pub seconds: f32,
    pub fps: f32,
    /// Avanti e indietro invece di ricominciare dal primo.
    pub ping_pong: bool,
    /// Ritaglia attorno al pianeta (altrimenti il fotogramma intero).
    pub crop: bool,
    /// Lato maggiore dell'uscita in pixel (0 = la dimensione originale).
    pub size: usize,
    /// Uniforma la luminosità fra le riprese.
    pub match_brightness: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { interpolation: Interpolation::Auto, body: None, mirrored: None, seconds: 6.0, fps: 50.0, ping_pong: true, crop: true, size: 600, match_brightness: true }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Servono almeno due riprese utilizzabili.
    TooFew,
    /// Il modo "globo" non si può usare: non è Giove, Saturno o Marte, manca il disco, o la
    /// rotazione fra le riprese non è nota (né dalle ore né dalle immagini).
    NotGlobe,
}

/// Una sequenza di fotogrammi da esportare.
pub trait Sequence: Send + Sync {
    /// Fotogrammi in un ciclo.
    fn frames(&self) -> usize;
    /// Dimensione dei fotogrammi.
    fn size(&self) -> (usize, usize);
    /// Il fotogramma `k` (0 ≤ k < [`Sequence::frames`]).
    fn render(&self, k: usize) -> Image;
    /// L'istante del fotogramma `k`, se noto.
    fn moment(&self, k: usize) -> Option<Moment>;
}

/// Fotogrammi in un ciclo di `seconds` a `fps` (con l'andata e ritorno, un numero pari).
fn cycle_frames(seconds: f32, fps: f32, ping_pong: bool) -> usize {
    let pass = (seconds.max(0.2) * fps.clamp(1.0, 120.0)).round().max(2.0) as usize;
    if ping_pong { (pass + 2).div_ceil(2) * 2 - 2 } else { pass }
}

/// Posizione 0‥1 del fotogramma `k` lungo l'andata. `cyclic`: l'ultimo fotogramma non ripete
/// il primo (un giro completo).
fn cycle_position(k: usize, total: usize, ping_pong: bool, cyclic: bool) -> f64 {
    let k = k.min(total.saturating_sub(1));
    if ping_pong {
        let half = (total / 2).max(1); // forward frames 0..=half, back half+1..total
        let i = if k <= half { k } else { 2 * half - k };
        i as f64 / half as f64
    } else if cyclic {
        k as f64 / total.max(1) as f64
    } else {
        k as f64 / (total.max(2) - 1) as f64
    }
}

/// Il lavoro costoso, fatto una volta per un insieme di riprese e un modo.
pub struct Motion {
    shots: Vec<Shot>,
    /// Le riprese usate, nell'ordine della linea del tempo.
    order: Vec<usize>,
    /// La posizione di ogni ripresa di `order` sulla linea del tempo: ore dall'istante di
    /// riferimento (Globo) o 0, 1, 2… (gli altri).
    timeline: Vec<f64>,
    mode: Interpolation,
    /// Notes on the shots left out.
    left_out: Vec<String>,
    kind: Kind,
}

enum Kind {
    Globe(Box<GlobeFit>),
    Registered(Registered),
}

/// The derotation of the shots.
struct GlobeFit {
    prepared: Vec<auto::Prepared>,
    solution: auto::Solution,
    /// The light of all the shots together (brightness evened out).
    light: Shading,
    /// Extent of the subject over the radius (Saturn's rings).
    ratio: f32,
}

/// The shots only registered on their disks.
struct Registered {
    /// Each shot's globe (common radius and direction), centres refined.
    globes: Vec<Globe>,
    gains: Vec<[f32; 3]>,
    radius: f32,
    ratio: f32,
}

fn median(mut v: Vec<f32>, fallback: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(fallback)
}

impl Motion {
    /// Misura le riprese per il modo scelto. Dipende solo da riprese, modo, pianeta e verso.
    pub fn new(shots: &[Shot], opts: &Options) -> Result<Motion, Error> {
        // In order of time (those without one keep their place after the others).
        let mut shots: Vec<Shot> = shots.to_vec();
        shots.sort_by(|a, b| match (a.time, b.time) {
            (Some(x), Some(y)) => x.julian().total_cmp(&y.julian()),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        });
        if shots.len() < 2 {
            return Err(Error::TooFew);
        }
        let turns = opts.body.filter(|b| rotation_period(*b, crate::derotation::JupiterSystem::II).is_some());
        if matches!(opts.interpolation, Interpolation::Auto | Interpolation::Globe) {
            match turns.and_then(|body| Motion::globe(&shots, body, opts)) {
                Some(m) => return Ok(m),
                None if opts.interpolation == Interpolation::Globe => return Err(Error::NotGlobe),
                None => {}
            }
        }
        let mode = if opts.interpolation == Interpolation::Fade { Interpolation::Fade } else { Interpolation::Flow };
        let registered = Motion::register(&shots);
        Ok(Motion { order: (0..shots.len()).collect(), timeline: (0..shots.len()).map(|i| i as f64).collect(), shots, mode, left_out: Vec::new(), kind: Kind::Registered(registered) })
    }

    /// The globe mode, when the derotation finds the disks and every shot's turn. A shot whose
    /// disk can't be fitted is left out (with a note), as long as two remain.
    fn globe(shots: &[Shot], body: Body, opts: &Options) -> Option<Motion> {
        let mut settings = auto::Settings::new(body);
        settings.mirrored = opts.mirrored;
        settings.weigh_sharpness = false;
        let mut shots: Vec<Shot> = shots.to_vec();
        let mut left_out = Vec::new();
        let prepared = loop {
            let captures: Vec<Capture> = shots.iter().map(|s| Capture { image: &s.image, time: s.time, globe: None }).collect();
            match auto::prepare_all(&captures, &settings, &|_| {}) {
                Ok(p) => break p,
                Err(auto::Error::NoDisk(i)) if shots.len() > 2 => {
                    let when = shots[i].time.map_or_else(|| tr!("senza ora", "without a time"), |t| format!("{:02}:{:02}:{:02} UT", t.hour, t.minute, t.second.floor() as u32));
                    left_out.push(tr!("Una ripresa ({when}) è lasciata fuori: il disco del pianeta non si trova.", "One shot ({when}) is left out: the planet's disk was not found."));
                    shots.remove(i);
                }
                Err(_) => return None,
            }
        };
        let captures: Vec<Capture> = shots.iter().map(|s| Capture { image: &s.image, time: s.time, globe: None }).collect();
        let solution = auto::solve(&captures, &prepared, &settings).ok()?;
        drop(captures);
        let used: Vec<usize> = (0..shots.len()).filter(|&i| solution.frames[i].weight > 0.0).collect();
        // A turn neither from the times nor from the images: the globe can't be turned.
        if used.len() < 2 || used.iter().any(|&i| solution.frames[i].source == auto::TurnSource::None) {
            return None;
        }
        let period = solution.params.period_hours;
        let hours = |i: usize| solution.frames[i].turn_deg / 360.0 * period;
        let mut order = used.clone();
        order.sort_by(|&a, &b| hours(a).total_cmp(&hours(b)));
        let timeline: Vec<f64> = order.iter().map(|&i| hours(i)).collect();
        if timeline[timeline.len() - 1] - timeline[0] < 1e-6 {
            return None;
        }
        let light = Shading::mean(&used.iter().map(|&i| (&prepared[i].shading, 1.0f32)).collect::<Vec<_>>())?;
        let fallback = if body == Body::Saturn { 2.3 } else { 1.0 };
        let ratio = median(shots.iter().filter_map(|s| s.globe.map(|g| s.extent / g.radius.max(1.0))).collect(), fallback).max(1.0);
        Some(Motion { shots, order, timeline, mode: Interpolation::Globe, left_out, kind: Kind::Globe(Box::new(GlobeFit { prepared, solution, light, ratio })) })
    }

    /// Flow and fade: the shots registered on their disks (common radius and direction, the
    /// median of those found; a shot without one centred on the frame), the centres refined on
    /// the detail, the brightness of each disk brought to the middle shot's.
    fn register(shots: &[Shot]) -> Registered {
        let size0 = (shots[0].image.width(), shots[0].image.height());
        let radius = median(shots.iter().filter_map(|s| s.globe.map(|g| g.radius)).collect(), size0.0.min(size0.1) as f32 / 3.0);
        let angle = median(shots.iter().filter_map(|s| s.globe.map(|g| g.angle)).collect(), 0.0);
        let ratio = median(shots.iter().filter_map(|s| s.globe.map(|g| s.extent / g.radius.max(1.0))).collect(), 1.0).max(1.0);
        let mut globes: Vec<Globe> = shots
            .iter()
            .map(|s| s.globe.map_or(Globe { cx: s.image.width() as f32 / 2.0, cy: s.image.height() as f32 / 2.0, radius, angle }, |g| Globe { radius, angle, ..g }))
            .collect();
        let mid = shots.len() / 2;
        let means: Vec<[f32; 3]> = shots.iter().zip(&globes).map(|(s, g)| disk_means(&s.image, g)).collect();
        let gains: Vec<[f32; 3]> = if shots.iter().all(|s| s.globe.is_some()) {
            means.iter().map(|m| std::array::from_fn(|c| if m[c] > 1e-6 && means[mid][c] > 1e-6 { means[mid][c] / m[c] } else { 1.0 })).collect()
        } else {
            vec![[1.0; 3]; shots.len()]
        };
        // Centres refined by phase correlation on a working window of at most 512 pixels.
        let side = ((2.0 * ratio * radius * 1.12).ceil() as usize).max(16);
        let scale = (512.0 / side as f32).min(1.0);
        let w = ((side as f32 * scale).round() as usize).max(16);
        let view = View { width: w, height: w, globe: Globe { cx: w as f32 / 2.0, cy: w as f32 / 2.0, radius: radius * scale, angle } };
        let lum = |i: usize, g: &Globe| -> Vec<f32> {
            let img = register(&shots[i].image, g, gains[i], &view);
            let c = img.channels();
            (0..w * w).map(|k| c.iter().map(|p| p[k]).sum::<f32>() / c.len() as f32).collect()
        };
        let target = lum(mid, &globes[mid]);
        let shifts: Vec<[f32; 2]> = (0..shots.len()).into_par_iter().map(|i| if i == mid { [0.0; 2] } else { crate::align::measure_shift(&target, &lum(i, &globes[i]), w, w) }).collect();
        for (g, [dx, dy]) in globes.iter_mut().zip(shifts) {
            // Window pixels to the shot's own (the window and the shots share the direction).
            g.cx -= dx / scale;
            g.cy -= dy / scale;
        }
        Registered { globes, gains, radius, ratio }
    }

    /// Il modo usato davvero.
    pub fn mode(&self) -> Interpolation {
        self.mode
    }

    /// Il verso di rotazione trovato (modo Globo).
    pub fn mirrored(&self) -> Option<bool> {
        match &self.kind {
            Kind::Globe(g) => Some(g.solution.params.mirrored),
            Kind::Registered(_) => None,
        }
    }

    /// Le osservazioni della derotazione (ore corrette, verso…), nella lingua corrente.
    pub fn notes(&self) -> Vec<String> {
        let mut notes = self.left_out.clone();
        if let Kind::Globe(g) = &self.kind {
            notes.extend(g.solution.notes.iter().cloned());
        }
        notes
    }

    /// Le riprese usate, in ordine di tempo.
    pub fn shots(&self) -> Vec<&Shot> {
        self.order.iter().map(|&i| &self.shots[i]).collect()
    }

    /// Minuti fra la prima e l'ultima ripresa, se noti.
    pub fn span_minutes(&self) -> Option<f64> {
        match &self.kind {
            Kind::Globe(_) => Some((self.timeline[self.timeline.len() - 1] - self.timeline[0]) * 60.0),
            Kind::Registered(_) => {
                let (a, b) = (self.shots[self.order[0]].time?, self.shots[*self.order.last()?].time?);
                Some((b.julian() - a.julian()) * 1440.0)
            }
        }
    }

    /// (indice in `order` precedente, successivo, peso del successivo, tempo) alla posizione `p`.
    fn locate(&self, p: f64) -> (usize, usize, f32, f64) {
        let n = self.timeline.len();
        let t = self.timeline[0] + p * (self.timeline[n - 1] - self.timeline[0]);
        let b = (1..n).find(|&i| self.timeline[i] >= t).unwrap_or(n - 1);
        let a = b - 1;
        let span = self.timeline[b] - self.timeline[a];
        let s = if span > 1e-12 { ((t - self.timeline[a]) / span).clamp(0.0, 1.0) as f32 } else { 0.0 };
        (a, b, s, t)
    }
}

/// `img` resampled into `view` (Catmull–Rom), its disk being `globe` there, times `gain`.
fn register(img: &Image, globe: &Globe, gain: [f32; 3], view: &View) -> Image {
    let (w, h) = (view.width, view.height);
    let channels = img
        .channels()
        .iter()
        .enumerate()
        .map(|(c, plane)| {
            (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (u, v) = view.globe.to_plane((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                    let (x, y) = globe.to_pixel(u, v);
                    catmull_rom(plane, img.width(), img.height(), x, y) * gain[c.min(2)]
                })
                .collect()
        })
        .collect();
    Image::new(w, h, channels, img.source_bit_depth)
}

/// Mean of each channel inside 90 % of the globe (for matching brightness).
fn disk_means(img: &Image, globe: &Globe) -> [f32; 3] {
    let (w, h) = (img.width(), img.height());
    let mut sums = [0.0f64; 3];
    let mut n = 0usize;
    let r2 = (0.9 * globe.radius).powi(2);
    let (y0, y1) = ((globe.cy - globe.radius).floor().max(0.0) as usize, ((globe.cy + globe.radius).ceil().max(0.0) as usize).min(h));
    let (x0, x1) = ((globe.cx - globe.radius).floor().max(0.0) as usize, ((globe.cx + globe.radius).ceil().max(0.0) as usize).min(w));
    let nc = img.channels().len().min(3);
    for y in y0..y1 {
        for x in x0..x1 {
            if (x as f32 + 0.5 - globe.cx).powi(2) + (y as f32 + 0.5 - globe.cy).powi(2) <= r2 {
                for (c, s) in sums.iter_mut().enumerate().take(nc) {
                    *s += img.channels()[c][y * w + x] as f64;
                }
                n += 1;
            }
        }
    }
    std::array::from_fn(|c| if n == 0 { 0.0 } else { (sums[c.min(nc - 1)] / n as f64) as f32 })
}

/// The output window: a square around the planet (`crop`) or the whole frame of `base`, at
/// most `size` pixels on its longest side and never above the shots' own resolution.
fn window(base: (usize, usize), globe: Globe, radius: f32, ratio: f32, crop: bool, size: usize) -> View {
    let (frame, centre) = if crop {
        let side = ((2.0 * ratio * radius * 1.12).ceil() as usize).max(16);
        ((side, side), (side as f32 / 2.0, side as f32 / 2.0))
    } else {
        (base, (globe.cx, globe.cy))
    };
    let scale = if size == 0 { 1.0 } else { (size as f32 / frame.0.max(frame.1) as f32).clamp(0.01, 1.0) };
    View {
        width: ((frame.0 as f32 * scale).round() as usize).max(1),
        height: ((frame.1 as f32 * scale).round() as usize).max(1),
        globe: Globe { cx: centre.0 * scale, cy: centre.1 * scale, radius: radius * scale, angle: globe.angle },
    }
}

/// Tutto quanto serve a disegnare un fotogramma qualsiasi, già preparato.
pub struct Plan {
    motion: Arc<Motion>,
    view: View,
    /// Le riprese già allineate all'uscita, nell'ordine della linea del tempo (Flusso e
    /// Dissolvenza).
    aligned: Vec<Image>,
    flows: Vec<Flow>,
    total: usize,
    ping_pong: bool,
    even_out: bool,
}

impl Plan {
    pub fn new(shots: &[Shot], opts: &Options) -> Result<Plan, Error> {
        Ok(Plan::with(Arc::new(Motion::new(shots, opts)?), opts))
    }

    /// Il piano per un [`Motion`] già misurato (durata, velocità, dimensione da `opts`).
    pub fn with(motion: Arc<Motion>, opts: &Options) -> Plan {
        let view = match &motion.kind {
            Kind::Globe(g) => {
                let grid = g.solution.grid;
                let img = &motion.shots[grid].image;
                let globe = g.solution.frames[grid].globe;
                window((img.width(), img.height()), globe, globe.radius, g.ratio, opts.crop, opts.size)
            }
            Kind::Registered(r) => {
                let first = motion.order[0];
                let img = &motion.shots[first].image;
                window((img.width(), img.height()), r.globes[first], r.radius, r.ratio, opts.crop, opts.size)
            }
        };
        let mut aligned = Vec::new();
        let mut flows = Vec::new();
        if let Kind::Registered(r) = &motion.kind {
            let gain = |i: usize| if opts.match_brightness { r.gains[i] } else { [1.0; 3] };
            aligned = motion.order.par_iter().map(|&i| register(&motion.shots[i].image, &r.globes[i], gain(i), &view)).collect();
            if motion.mode == Interpolation::Flow {
                flows = aligned.windows(2).collect::<Vec<_>>().par_iter().map(|w| Flow::between(&w[0], &w[1])).collect();
            }
        }
        Plan { view, aligned, flows, total: cycle_frames(opts.seconds, opts.fps, opts.ping_pong), ping_pong: opts.ping_pong, even_out: opts.match_brightness, motion }
    }

    /// Fotogrammi in tutto (un ciclo).
    pub fn frames(&self) -> usize {
        self.total
    }

    /// Dimensione dei fotogrammi.
    pub fn size(&self) -> (usize, usize) {
        (self.view.width, self.view.height)
    }

    pub fn mode(&self) -> Interpolation {
        self.motion.mode
    }

    /// Il verso di rotazione usato (solo in modo Globo).
    pub fn mirrored(&self) -> Option<bool> {
        self.motion.mirrored()
    }

    /// Le riprese in ordine di tempo.
    pub fn shots(&self) -> Vec<&Shot> {
        self.motion.shots()
    }

    /// Minuti fra la prima e l'ultima ripresa, se noti.
    pub fn span_minutes(&self) -> Option<f64> {
        self.motion.span_minutes()
    }

    fn position(&self, k: usize) -> f64 {
        cycle_position(k, self.total, self.ping_pong, false)
    }

    /// L'istante del fotogramma `k`, se le riprese hanno l'ora.
    pub fn moment(&self, k: usize) -> Option<Moment> {
        let (a, b, s, t) = self.motion.locate(self.position(k));
        match &self.motion.kind {
            Kind::Globe(g) => g.solution.moment.map(|m| Moment::from_julian(m.julian() + t / 24.0)),
            Kind::Registered(_) => {
                let (ta, tb) = (self.motion.shots[self.motion.order[a]].time?.julian(), self.motion.shots[self.motion.order[b]].time?.julian());
                Some(Moment::from_julian(ta + (tb - ta) * s as f64))
            }
        }
    }

    /// Il fotogramma `k` (0 ≤ k < [`Plan::frames`]).
    pub fn render(&self, k: usize) -> Image {
        let (a, b, s, t) = self.motion.locate(self.position(k));
        match &self.motion.kind {
            Kind::Globe(g) => {
                let m = &self.motion;
                let captures: Vec<Capture> = m.shots.iter().zip(&g.solution.frames).map(|(s, f)| Capture { image: &s.image, time: s.time, globe: Some(f.globe) }).collect();
                // The two shots around `t`, turned to it.
                let mut solution = g.solution.clone();
                let turn = t / solution.params.period_hours * 360.0;
                for f in &mut solution.frames {
                    f.turn_deg -= turn;
                    f.weight = 0.0;
                }
                solution.frames[m.order[a]].weight = 1.0 - s;
                solution.frames[m.order[b]].weight += s;
                let look = Look { clip: None, anchored: false, light: self.even_out.then_some(&g.light), even_out: self.even_out, satellites: None };
                auto::render_view(&captures, &g.prepared, &solution, &self.view, &look).unwrap_or_else(|| blank(self.size()))
            }
            Kind::Registered(_) if self.motion.mode == Interpolation::Flow => blend_flow(&self.aligned[a], &self.aligned[b], &self.flows[a], s),
            Kind::Registered(_) => blend(&self.aligned[a], &self.aligned[b], s),
        }
    }
}

impl Sequence for Plan {
    fn frames(&self) -> usize {
        Plan::frames(self)
    }
    fn size(&self) -> (usize, usize) {
        Plan::size(self)
    }
    fn render(&self, k: usize) -> Image {
        Plan::render(self, k)
    }
    fn moment(&self, k: usize) -> Option<Moment> {
        Plan::moment(self, k)
    }
}

fn blank((w, h): (usize, usize)) -> Image {
    Image::new(w, h, vec![vec![0.0; w * h]; 3], 16)
}

/// `(1 − s)·a + s·b`.
fn blend(a: &Image, b: &Image, s: f32) -> Image {
    let channels = a.channels().iter().zip(b.channels()).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + (q - p) * s).collect()).collect();
    Image::new(a.width(), a.height(), channels, a.source_bit_depth)
}

// ───────────────────────────── il globo che ruota ─────────────────────────────

/// Quanto fa girare il globo [`Spin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Sweep {
    /// Un giro completo (360°, ciclico).
    Full,
    /// Mezzo giro, 90° prima e dopo l'istante di riferimento.
    Half,
    /// Avanti e indietro solo sulle longitudini viste bene.
    #[default]
    Covered,
}

/// Di quanto il giro "parte vista" resta dentro le longitudini viste, gradi per lato.
const COVERED_MARGIN: f64 = 30.0;

/// Il globo che ruota, disegnato dalla mappa della derotazione: la superficie gira, la luce
/// (bordo, fase) resta; il cielo, le lune e gli anelli di Saturno davanti al globo vengono
/// dalla somma derotata e restano fermi. Le longitudini che nessuna ripresa ha visto sfumano
/// verso la media della loro latitudine, più scura.
pub struct Spin {
    map: Arc<PlanetMap>,
    view: View,
    /// The sum resampled into the view: sky, moons, rings.
    backdrop: Image,
    /// How much of each pixel is the turning globe.
    mask: Vec<f32>,
    /// Turn at the start and at the end of the sweep, degrees.
    turns: (f64, f64),
    cyclic: bool,
    total: usize,
    ping_pong: bool,
}

impl Spin {
    /// La larghezza della mappa che basta per un globo di `radius` pixel.
    pub fn map_width(radius: f32) -> usize {
        ((std::f32::consts::TAU * radius * 1.25) as usize).clamp(720, 4096)
    }

    /// Il globo di `map` sulla somma `sum` (in cui il globo è `globe`), con durata, velocità,
    /// dimensione e ritaglio di `opts`.
    pub fn new(map: Arc<PlanetMap>, sum: &Image, globe: Globe, body: Body, opts: &Options, sweep: Sweep) -> Spin {
        let ratio = if body == Body::Saturn { crate::globe::SATURN_RINGS.1 as f32 + 0.05 } else { 1.0 };
        let view = window((sum.width(), sum.height()), globe, globe.radius, ratio, opts.crop, opts.size);
        let backdrop = register(sum, &globe, [1.0; 3], &view);
        let proj = Projection::new(map.tilt_deg, map.oblateness);
        let mask = auto::globe_mask(view.width, view.height, &view.globe, &proj, body == Body::Saturn);
        let (turns, cyclic) = match sweep {
            Sweep::Full => ((0.0, 360.0), true),
            Sweep::Half => ((-90.0, 90.0), false),
            Sweep::Covered => {
                // The central meridian shows the map's α = −turn; 30° short of the ends, so that
                // little of the unseen side comes onto the disk.
                let (lo, hi) = Spin::covered(&map);
                let (lo, hi) = (lo + COVERED_MARGIN, hi - COVERED_MARGIN);
                let (lo, hi) = if hi - lo < 30.0 { ((lo + hi) / 2.0 - 15.0, (lo + hi) / 2.0 + 15.0) } else { (lo, hi) };
                ((-hi, -lo), false)
            }
        };
        Spin { map, view, backdrop, mask, turns, cyclic, total: cycle_frames(opts.seconds, opts.fps, opts.ping_pong), ping_pong: opts.ping_pong }
    }

    /// Le longitudini della mappa (α, gradi, dal meridiano centrale di riferimento) dove il
    /// meridiano centrale vede una superficie osservata bene: dove la copertura della fascia
    /// equatoriale (±30°) supera un quarto del massimo, attorno ad α = 0.
    pub fn covered(map: &PlanetMap) -> (f64, f64) {
        let (w, h) = (map.width, map.height);
        let rows: Vec<usize> = (0..h).filter(|&j| ((j as f64 + 0.5) / h as f64 - 0.5).abs() < 1.0 / 6.0).collect();
        let column: Vec<f32> = (0..w).map(|i| rows.iter().map(|&j| map.coverage[j * w + i]).fold(0.0, f32::max)).collect();
        let top = column.iter().copied().fold(0.0f32, f32::max);
        if top <= 0.0 {
            return (0.0, 0.0);
        }
        let alpha = |i: usize| -180.0 + 360.0 * (i as f64 + 0.5) / w as f64;
        let centre = w / 2;
        let good = |i: usize| column[i] >= 0.25 * top;
        let (mut lo, mut hi) = (centre, centre);
        while lo > 0 && good(lo - 1) {
            lo -= 1;
        }
        while hi + 1 < w && good(hi + 1) {
            hi += 1;
        }
        (alpha(lo), alpha(hi))
    }

    /// L'arco percorso: rotazione all'inizio e alla fine dell'andata, gradi.
    pub fn turns(&self) -> (f64, f64) {
        self.turns
    }

    /// Il periodo di rotazione della mappa, ore.
    pub fn period_hours(&self) -> f64 {
        self.map.period_hours
    }

    /// Di quanto è girato il pianeta al fotogramma `k`, gradi.
    pub fn turn(&self, k: usize) -> f64 {
        let p = cycle_position(k, self.total, self.ping_pong, self.cyclic && !self.ping_pong);
        self.turns.0 + p * (self.turns.1 - self.turns.0)
    }
}

impl Sequence for Spin {
    fn frames(&self) -> usize {
        self.total
    }
    fn size(&self) -> (usize, usize) {
        (self.view.width, self.view.height)
    }
    fn render(&self, k: usize) -> Image {
        let gv = GlobeView { width: self.view.width, height: self.view.height, globe: self.view.globe, tilt_deg: self.map.tilt_deg, turn_deg: self.turn(k), lit: true, unseen: Unseen::Faded, background: 0.0 };
        let globe = self.map.render_globe(&gv);
        let channels = globe
            .channels()
            .iter()
            .zip(self.backdrop.channels())
            .map(|(g, b)| g.iter().zip(b).zip(&self.mask).map(|((g, b), m)| m * g + (1.0 - m) * b).collect())
            .collect();
        Image::new(self.view.width, self.view.height, channels, self.backdrop.source_bit_depth)
    }
    fn moment(&self, k: usize) -> Option<Moment> {
        let m = self.map.moment?;
        Some(Moment::from_julian(m.julian() + self.turn(k) / 360.0 * self.map.period_hours / 24.0))
    }
}

// ───────────────────────────── flusso ottico ─────────────────────────────

/// Movimento denso da A a B: un punto in `p` di A è in `p + (u, v)` in B.
struct Flow {
    u: Vec<f32>,
    v: Vec<f32>,
}

impl Flow {
    fn between(a: &Image, b: &Image) -> Flow {
        let (w, h) = (a.width(), a.height());
        let lum = |im: &Image| -> Vec<f32> {
            let c = im.channels();
            (0..w * h).map(|i| 255.0 * c.iter().map(|p| p[i]).sum::<f32>() / c.len() as f32).collect()
        };
        estimate_flow(&lum(a), &lum(b), w, h)
    }
}

/// Horn–Schunck on a pyramid, with warping at each level.
fn estimate_flow(a: &[f32], b: &[f32], w: usize, h: usize) -> Flow {
    let mut pyramid = vec![(a.to_vec(), b.to_vec(), w, h)];
    while pyramid.len() < 5 {
        let (pa, pb, pw, ph) = pyramid.last().expect("not empty");
        if (*pw).min(*ph) < 40 {
            break;
        }
        let (na, nb) = (crate::image::downscale_plane(pa, *pw, *ph, 2), crate::image::downscale_plane(pb, *pw, *ph, 2));
        let (nw, nh) = (*pw / 2, *ph / 2);
        pyramid.push((na, nb, nw, nh));
    }
    let (mut u, mut v): (Vec<f32>, Vec<f32>) = {
        let (_, _, cw, ch) = pyramid.last().expect("not empty");
        (vec![0.0; cw * ch], vec![0.0; cw * ch])
    };
    let (mut fw, mut fh) = {
        let (_, _, cw, ch) = pyramid.last().expect("not empty");
        (*cw, *ch)
    };
    for (level, (la, lb, lw, lh)) in pyramid.iter().enumerate().rev() {
        let (lw, lh) = (*lw, *lh);
        if (lw, lh) != (fw, fh) {
            // Up from the coarser level: sizes double (the odd row or column is repeated).
            let up = |p: &[f32]| -> Vec<f32> { (0..lw * lh).map(|i| bilinear_clamped(p, fw, fh, ((i % lw) as f32 + 0.5) * fw as f32 / lw as f32, ((i / lw) as f32 + 0.5) * fh as f32 / lh as f32) * (lw as f32 / fw as f32)).collect() };
            u = up(&u);
            v = up(&v);
        }
        (fw, fh) = (lw, lh);
        let alpha2 = 100.0f32;
        for _ in 0..if level == 0 { 2 } else { 3 } {
            // B brought back by the flow so far; what is left is a small step.
            let warped: Vec<f32> = (0..lw * lh).map(|i| bilinear_clamped(lb, lw, lh, (i % lw) as f32 + 0.5 + u[i], (i / lw) as f32 + 0.5 + v[i])).collect();
            let at = |p: &[f32], x: isize, y: isize| p[y.clamp(0, lh as isize - 1) as usize * lw + x.clamp(0, lw as isize - 1) as usize];
            let (mut ix, mut iy, mut it) = (vec![0.0f32; lw * lh], vec![0.0f32; lw * lh], vec![0.0f32; lw * lh]);
            for y in 0..lh {
                for x in 0..lw {
                    let (xi, yi) = (x as isize, y as isize);
                    let k = y * lw + x;
                    ix[k] = 0.25 * (at(la, xi + 1, yi) - at(la, xi - 1, yi) + at(&warped, xi + 1, yi) - at(&warped, xi - 1, yi));
                    iy[k] = 0.25 * (at(la, xi, yi + 1) - at(la, xi, yi - 1) + at(&warped, xi, yi + 1) - at(&warped, xi, yi - 1));
                    it[k] = warped[k] - la[k];
                }
            }
            let (mut du, mut dv) = (vec![0.0f32; lw * lh], vec![0.0f32; lw * lh]);
            for _ in 0..40 {
                let (mut nu, mut nv) = (vec![0.0f32; lw * lh], vec![0.0f32; lw * lh]);
                nu.par_chunks_mut(lw).zip(nv.par_chunks_mut(lw)).enumerate().for_each(|(y, (ru, rv))| {
                    for x in 0..lw {
                        let (xi, yi) = (x as isize, y as isize);
                        let mean = |p: &[f32]| 0.25 * (at(p, xi - 1, yi) + at(p, xi + 1, yi) + at(p, xi, yi - 1) + at(p, xi, yi + 1));
                        let (ub, vb) = (mean(&du), mean(&dv));
                        let k = y * lw + x;
                        let common = (ix[k] * ub + iy[k] * vb + it[k]) / (alpha2 + ix[k] * ix[k] + iy[k] * iy[k]);
                        ru[x] = ub - ix[k] * common;
                        rv[x] = vb - iy[k] * common;
                    }
                });
                du = nu;
                dv = nv;
                // A step of more than a pixel and a half is the linearisation failing.
                du.iter_mut().chain(dv.iter_mut()).for_each(|d| *d = d.clamp(-1.5, 1.5));
            }
            for i in 0..lw * lh {
                u[i] += du[i];
                v[i] += dv[i];
            }
        }
    }
    Flow { u, v }
}

/// The flow seen from the instant `s` between the frames: each pixel of A carries its motion
/// to where it will be then (bright pixels count most, so the sky doesn't wash out the
/// planet's motion), and the gaps are filled from their neighbours.
fn flow_at(a: &Image, flow: &Flow, s: f32) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (a.width(), a.height());
    let c = a.channels();
    let lum = |i: usize| c.iter().map(|p| p[i]).sum::<f32>() / c.len() as f32;
    let (mut su, mut sv, mut sw) = (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![0.0f32; w * h]);
    for i in 0..w * h {
        let (x, y) = ((i % w) as f32 + s * flow.u[i], (i / w) as f32 + s * flow.v[i]);
        let weight = 0.002 + lum(i).max(0.0);
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        for (dx, dy, k) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
            let (px, py) = (x0 as isize + dx, y0 as isize + dy);
            if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                let j = py as usize * w + px as usize;
                su[j] += weight * k * flow.u[i];
                sv[j] += weight * k * flow.v[i];
                sw[j] += weight * k;
            }
        }
    }
    let mut known: Vec<bool> = sw.iter().map(|&k| k > 1e-4).collect();
    for i in 0..w * h {
        if known[i] {
            su[i] /= sw[i];
            sv[i] /= sw[i];
        } else {
            su[i] = 0.0;
            sv[i] = 0.0;
        }
    }
    // Holes take the mean of the known neighbours, a ring at a time.
    for _ in 0..24 {
        if known.iter().all(|&k| k) {
            break;
        }
        let mut next = known.clone();
        let (mut nu, mut nv) = (su.clone(), sv.clone());
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if known[i] {
                    continue;
                }
                let (mut u, mut v, mut n) = (0.0, 0.0, 0.0);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let (px, py) = (x as isize + dx, y as isize + dy);
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h && known[py as usize * w + px as usize] {
                        let j = py as usize * w + px as usize;
                        u += su[j];
                        v += sv[j];
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    nu[i] = u / n;
                    nv[i] = v / n;
                    next[i] = true;
                }
            }
        }
        (su, sv, known) = (nu, nv, next);
    }
    (su, sv)
}

/// The frame at fraction `s` of the way from `a` to `b`: both are carried along the flow to
/// that instant and mixed.
fn blend_flow(a: &Image, b: &Image, flow: &Flow, s: f32) -> Image {
    if s <= 0.0 {
        return a.clone();
    }
    if s >= 1.0 {
        return b.clone();
    }
    let (w, h) = (a.width(), a.height());
    let (fu, fv) = flow_at(a, flow, s);
    let channels: Vec<Vec<f32>> = a
        .channels()
        .iter()
        .zip(b.channels())
        .map(|(pa, pb)| {
            (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                    let (u, v) = (fu[i], fv[i]);
                    let from_a = bilinear_clamped(pa, w, h, x - s * u, y - s * v);
                    let from_b = bilinear_clamped(pb, w, h, x + (1.0 - s) * u, y + (1.0 - s) * v);
                    from_a + (from_b - from_a) * s
                })
                .collect()
        })
        .collect();
    Image::new(w, h, channels, a.source_bit_depth)
}

// ───────────────────────────── uscita ─────────────────────────────

/// A frame as 8-bit RGB with the capture time written in the corner (when `label`).
pub fn to_rgb8(img: &Image, label: Option<&str>) -> Vec<u8> {
    let (w, h) = (img.width(), img.height());
    let rgba = img.to_rgba8();
    let mut rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    if let Some(text) = label {
        draw_label(&mut rgb, w, h, text);
    }
    rgb
}

/// "2019-07-05 22:16:11 UT".
pub fn format_moment(m: &Moment) -> String {
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02} UT", m.year, m.month, m.day, m.hour, m.minute, m.second.floor() as u32)
}

/// Text at the bottom left, white with a dark outline so it reads on any sky.
fn draw_label(rgb: &mut [u8], w: usize, h: usize, text: &str) {
    let k = (h / 220).max(1);
    let y = h.saturating_sub(crate::overlay::text_height(k) + 4 * k);
    crate::overlay::draw_text_rgb8(rgb, w, h, text, 4 * k as isize, y as isize, k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::globe::lon_lat;
    use std::f64::consts::PI;

    const W: usize = 220;
    const H: usize = 200;

    /// A banded, spotted Jupiter seen with `globe`, turned by `minutes` of rotation.
    fn planet(globe: Globe, minutes: f64, seed: u64) -> Image {
        let proj = Projection::new(0.0, 0.935);
        let turn = 2.0 * PI * minutes / 60.0 / crate::derotation::JUPITER_SYSTEM_II_HOURS;
        let surface = |lon: f64, lat: f64| {
            let mut v = 0.8 + 0.08 * (lat * 9.0).sin() + 0.05 * (lat * 23.0 + 0.5).cos();
            for (sl, sb, a, amp) in [(0.0, -0.35, 0.12, -0.35), (0.7, 0.3, 0.07, -0.3), (-0.6, 0.05, 0.06, 0.25), (1.2, -0.2, 0.08, -0.3), (-1.1, 0.25, 0.07, -0.3)] {
                let dl = (lon - sl + PI).rem_euclid(2.0 * PI) - PI;
                v += amp * (-(dl / a).powi(2) / 2.0 - ((lat - sb) / a).powi(2) / 2.0).exp();
            }
            v + 0.04 * (lon * 31.0).sin() * (lat * 27.0).cos()
        };
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let plane: Vec<f32> = (0..W * H)
            .map(|i| {
                let (u, v) = globe.to_plane((i % W) as f32 + 0.5, (i / W) as f32 + 0.5);
                let value = match proj.to_globe(u, v) {
                    Some(p) => {
                        let (_, mu) = proj.to_plane(p);
                        let (alpha, lat) = lon_lat(p, 0.935);
                        0.02 + 0.8 * surface(alpha - turn, lat) * mu.max(0.0).powf(0.35)
                    }
                    None => 0.02,
                };
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (value + 0.008 * (((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5)) as f32
            })
            .collect();
        let plane = crate::mask::gaussian_approx(&plane, W, H, 1.4);
        Image::new(W, H, vec![plane.clone(), plane.clone(), plane], 16)
    }

    fn at_minute(m: f64) -> Moment {
        Moment::from_julian(Moment { year: 2026, month: 1, day: 10, hour: 22, minute: 0, second: 0.0 }.julian() + m / 1440.0)
    }

    fn globe(dx: f32, angle_deg: f32) -> Globe {
        Globe { cx: 110.0 + dx, cy: 100.0, radius: 80.0, angle: angle_deg.to_radians() }
    }

    fn shots(minutes: &[f64]) -> Vec<Shot> {
        minutes.iter().enumerate().map(|(k, &m)| Shot::from_image(Arc::new(planet(globe(k as f32 * 1.3 - 1.0, 1.5 - k as f32), m, k as u64 + 1)), Some(at_minute(m)))).collect()
    }

    /// RMS difference inside 80 % of the globe centred in `view`.
    fn rms(a: &Image, b: &Image, g: Globe) -> f32 {
        let w = a.width();
        let inside: Vec<usize> = (0..w * a.height()).filter(|&i| ((i % w) as f32 + 0.5 - g.cx).hypot((i / w) as f32 + 0.5 - g.cy) < 0.8 * g.radius).collect();
        let (pa, pb) = (&a.channels()[0], &b.channels()[0]);
        (inside.iter().map(|&i| (pa[i] - pb[i]).powi(2)).sum::<f32>() / inside.len() as f32).sqrt()
    }

    #[test]
    fn cycle_positions() {
        assert_eq!(cycle_frames(2.0, 10.0, false), 20);
        let n = cycle_frames(2.0, 10.0, true);
        assert_eq!(n % 2, 0);
        assert_eq!(cycle_position(0, n, true, false), 0.0);
        assert_eq!(cycle_position(n / 2, n, true, false), 1.0);
        assert!(cycle_position(n - 1, n, true, false) < 0.2);
        assert_eq!(cycle_position(19, 20, false, false), 1.0);
        assert_eq!(cycle_position(10, 20, false, true), 0.5);
    }

    /// The globe mode on the new derotation: the first and last frames are the first and last
    /// shots (turned to their own instants), the middle one the planet at the middle instant,
    /// with the times of the shots on the labels.
    #[test]
    fn globe_frames_follow_the_rotation() {
        let minutes = [-8.0, 0.0, 8.0];
        let shots = shots(&minutes);
        let opts = Options { body: Some(Body::Jupiter), seconds: 2.0, fps: 10.0, ping_pong: false, crop: true, size: 0, ..Default::default() };
        let plan = Plan::new(&shots, &opts).unwrap();
        assert_eq!(plan.mode(), Interpolation::Globe);
        assert_eq!(plan.mirrored(), Some(false));
        assert!((plan.span_minutes().unwrap() - 16.0).abs() < 0.01);
        let n = plan.frames();
        let (w, h) = plan.size();
        assert_eq!(w, h);
        let g = Globe { cx: w as f32 / 2.0, cy: h as f32 / 2.0, ..plan.view.globe };
        // The truth seen in the plan's window (centred, the grid shot's direction).
        let truth = |m: f64| {
            let full = planet(Globe { cx: 110.0, cy: 100.0, radius: 80.0, angle: g.angle }, m, 50);
            register(&full, &Globe { cx: 110.0, cy: 100.0, radius: 80.0, angle: g.angle }, [1.0; 3], &plan.view)
        };
        for (k, m) in [(0, -8.0), (n / 2, 0.0), (n - 1, 8.0)] {
            let frame = plan.render(k);
            assert_eq!((frame.width(), frame.height()), (w, h));
            let other = if m < 8.0 { m + 8.0 } else { m - 8.0 };
            let (right, wrong) = (rms(&frame, &truth(m), g), rms(&frame, &truth(other), g));
            assert!(right < 0.6 * wrong, "frame {k} (minute {m}): {right} vs {wrong}");
            let t = plan.moment(k).unwrap();
            assert!((t.julian() - at_minute(m).julian()).abs() * 1440.0 < 0.6, "frame {k}: {:?}", t);
        }
    }

    /// Without a planet that turns, the shots are registered and the optical flow carries them.
    #[test]
    fn flow_and_fade_without_rotation() {
        let shots = shots(&[0.0, 6.0, 12.0]);
        for (mode, expected) in [(Interpolation::Auto, Interpolation::Flow), (Interpolation::Fade, Interpolation::Fade)] {
            let opts = Options { body: Some(Body::Moon), interpolation: mode, seconds: 1.0, fps: 10.0, size: 120, ..Default::default() };
            let plan = Plan::new(&shots, &opts).unwrap();
            assert_eq!(plan.mode(), expected);
            assert!(plan.size().0 <= 120 && plan.size().1 <= 120);
            let f = plan.render(3);
            assert!(f.channels()[0].iter().all(|v| v.is_finite()));
            assert!(plan.moment(0).is_some());
        }
        assert_eq!(Plan::new(&shots, &Options { body: Some(Body::Moon), interpolation: Interpolation::Globe, ..Default::default() }).err(), Some(Error::NotGlobe));
        assert_eq!(Plan::new(&shots[..1], &Options::default()).err(), Some(Error::TooFew));
    }

    /// The turning globe from a derotation's map: a full turn loops, the covered sweep stays on
    /// the longitudes seen, the sky comes from the sum.
    #[test]
    fn spinning_globe_from_the_map() {
        let shots = shots(&[-8.0, 0.0, 8.0]);
        let captures: Vec<Capture> = shots.iter().map(|s| Capture { image: &s.image, time: s.time, globe: None }).collect();
        let settings = auto::Settings::new(Body::Jupiter);
        let prepared = auto::prepare_all(&captures, &settings, &|_| {}).unwrap();
        let solution = auto::solve(&captures, &prepared, &settings).unwrap();
        let grid = solution.frames[solution.grid].globe;
        let map = Arc::new(auto::planet_map(&captures, &prepared, &solution, Spin::map_width(grid.radius)).unwrap());
        let sum = auto::render(&captures, &prepared, &solution, 1.0, None).unwrap();
        let (lo, hi) = Spin::covered(&map);
        assert!(lo < -40.0 && hi > 40.0 && hi - lo < 200.0, "{lo} {hi}");
        let opts = Options { seconds: 2.0, fps: 10.0, ping_pong: false, size: 0, ..Default::default() };
        let full = Spin::new(Arc::clone(&map), &sum, grid, Body::Jupiter, &opts, Sweep::Full);
        assert_eq!(full.frames(), 20);
        assert_eq!(full.turn(0), 0.0);
        assert!((full.turn(10) - 180.0).abs() < 1e-9);
        // At turn 0 the globe is the sum.
        let first = full.render(0);
        let g = Globe { cx: first.width() as f32 / 2.0, cy: first.height() as f32 / 2.0, ..full.view.globe };
        let sum_view = register(&sum, &grid, [1.0; 3], &full.view);
        assert!(rms(&first, &sum_view, g) < 0.03, "{}", rms(&first, &sum_view, g));
        // Half a turn later the far side, unseen: darker, smooth (the latitudes' mean).
        let far = full.render(10);
        let mean = |img: &Image| img.channels()[0].iter().sum::<f32>() / img.channels()[0].len() as f32;
        assert!(mean(&far) < mean(&first));
        let later = full.moment(10).unwrap();
        assert!((later.julian() - solution.moment.unwrap().julian()) * 24.0 - map.period_hours / 2.0 < 1e-6);
        let covered = Spin::new(map, &sum, grid, Body::Jupiter, &Options { ping_pong: true, ..opts }, Sweep::Covered);
        assert!((covered.turn(0) + hi - COVERED_MARGIN).abs() < 1e-9 && (covered.turn(covered.frames() / 2) + lo + COVERED_MARGIN).abs() < 1e-9);
    }
}
