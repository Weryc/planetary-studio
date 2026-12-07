//! The animation window, in two forms.
//! - **Animation**: several captures of one subject (typically five or six shots of Jupiter
//!   from one evening) become a smooth GIF or MP4. The captures are ordered by time, the planet
//!   is turned between them on the globe (or the optical flow carries them) and the result is
//!   interpolated up to 50–60 frames per second ([`ps_core::animation`]).
//! - **Turning globe**: the map of a derotation drawn on a globe that turns, a full or half
//!   turn or only over the longitudes seen ([`animation::Spin`]); opened from the Derotation
//!   window.
//!
//! The preview plays the result (play/pause, scrub) and the export writes it
//! ([`ps_io::video`]). The expensive part of an animation ([`Motion`]: limbs, rotations,
//! alignment) is kept while only duration, speed or size change. The window saves the file
//! itself: nothing opens in the main view.

use crate::instrument::CaptureState;
use crate::theme::{self, TEXT, TEXT_WEAK};
use crate::widgets::{ParamSlider, caps, primary_button, toggle_row};
use eframe::egui::{self, ColorImage, RichText, TextureHandle, Vec2};
use egui_material_icons::icons::*;
use ps_core::animation::{self, Interpolation, Motion, Options, Plan, Sequence, Shot, Spin, Sweep};
use ps_core::capture::Body;
use ps_core::derotation::Globe;
use ps_core::globe::PlanetMap;
use ps_core::image::Image;
use ps_core::tr;
use ps_io::video::{self, FrameSource, RgbFrame};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

/// Side of the preview, pixels.
const PREVIEW_SIDE: usize = 320;
/// Frame rate of the preview (the machine's drawing, not the file's).
const PREVIEW_FPS: f32 = 25.0;

/// Frames of a sequence as an exporter source.
struct SequenceSource {
    sequence: Box<dyn Sequence>,
    label: bool,
}

impl SequenceSource {
    fn rgb(&self, k: usize) -> (usize, usize, Vec<u8>) {
        let img = self.sequence.render(k);
        let text = if self.label { self.sequence.moment(k).map(|m| animation::format_moment(&m)) } else { None };
        (img.width(), img.height(), animation::to_rgb8(&img, text.as_deref()))
    }
}

impl FrameSource for SequenceSource {
    fn len(&self) -> usize {
        self.sequence.frames()
    }
    fn size(&self) -> (usize, usize) {
        self.sequence.size()
    }
    fn frame(&self, k: usize) -> RgbFrame {
        let (w, h, rgb) = self.rgb(k);
        RgbFrame::new(w, h, rgb)
    }
}

/// One capture.
struct Item {
    path: PathBuf,
    name: String,
    shot: Option<Shot>,
    time_from: &'static str,
    enabled: bool,
    error: Option<String>,
}

/// The turning globe's material, from the derotation window.
#[derive(Clone)]
pub struct SpinInput {
    pub map: Arc<PlanetMap>,
    /// The derotated sum (sky, moons and rings around the globe).
    pub sum: Arc<Image>,
    /// The globe in `sum`.
    pub globe: Globe,
    pub body: Body,
    /// Where the captures came from, for the file name.
    pub source: Option<PathBuf>,
}

/// Prepares the turning globe's material, off the UI thread.
pub type SpinMaker = Box<dyn FnOnce() -> Option<SpinInput> + Send>;

/// What a sequence is built from (moved to a worker thread).
#[derive(Clone)]
enum Job {
    Shots { shots: Vec<Shot>, key: String, motion: Option<Arc<Motion>> },
    Spin { input: SpinInput, sweep: Sweep },
}

/// A sequence and what the window shows about it.
struct Built {
    sequence: Box<dyn Sequence>,
    /// The motion measured, to keep for the next preview or the export.
    motion: Option<(String, Arc<Motion>)>,
    info: Info,
}

#[derive(Clone, Default)]
struct Info {
    /// How the shots were interpolated (`None` for the turning globe).
    mode: Option<Interpolation>,
    mirrored: Option<bool>,
    span_minutes: Option<f64>,
    /// The derotation's remarks (times corrected, direction…).
    notes: Vec<String>,
    /// The turning globe's arc, degrees.
    arc: Option<f64>,
}

fn build(job: Job, opts: &Options) -> Result<Built, String> {
    match job {
        Job::Shots { shots, key, motion } => {
            let motion = match motion {
                Some(m) => m,
                None => Arc::new(Motion::new(&shots, opts).map_err(plan_error)?),
            };
            let info = Info { mode: Some(motion.mode()), mirrored: motion.mirrored(), span_minutes: motion.span_minutes(), notes: motion.notes(), arc: None };
            let plan = Plan::with(Arc::clone(&motion), opts);
            Ok(Built { sequence: Box::new(plan), motion: Some((key, motion)), info })
        }
        Job::Spin { input, sweep } => {
            let spin = Spin::new(input.map, &input.sum, input.globe, input.body, opts, sweep);
            let (a, b) = spin.turns();
            let arc = (b - a).abs();
            let info = Info { span_minutes: Some(arc / 360.0 * spin.period_hours() * 60.0), arc: Some(arc), ..Default::default() };
            Ok(Built { sequence: Box::new(spin), motion: None, info })
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Gif,
    Mp4,
}

enum Msg {
    Progress(String),
    Loaded { items: Vec<Item>, body: Option<Body> },
    SpinReady(Option<SpinInput>),
    Preview { generation: u64, result: Result<PreviewFrames, String>, motion: Option<(String, Arc<Motion>)> },
    Exporting { done: usize, total: usize },
    Exported(Result<String, String>),
}

struct PreviewFrames {
    frames: Vec<ColorImage>,
    info: Info,
}

pub struct AnimationEditor {
    pub open: bool,
    items: Vec<Item>,
    /// The turning globe instead of the captures, and its material once ready.
    spin_mode: bool,
    spin: Option<SpinInput>,
    sweep: Sweep,
    body: Option<Body>,
    interpolation: Interpolation,
    auto_mirror: bool,
    /// Height of the save buttons under the settings, measured on the last frame.
    actions_height: f32,
    mirrored: bool,
    seconds: f32,
    fps: f32,
    size: usize,
    ping_pong: bool,
    crop: bool,
    label: bool,
    brightness: bool,
    busy: Option<String>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    /// The motion of the enabled shots, with what it was measured for.
    motion: Option<(String, Arc<Motion>)>,
    // The preview: what it was drawn with, its frames, the texture shown, the playback.
    generation: u64,
    preview_running: bool,
    dirty: bool,
    preview_key: String,
    preview: Option<PreviewFrames>,
    texture: Option<TextureHandle>,
    shown: Option<usize>,
    playing: bool,
    frame: usize,
    clock: f64,
    warning: Option<String>,
    // The export.
    ffmpeg: Option<std::path::PathBuf>,
    exporting: Option<(usize, usize)>,
    cancel: Arc<AtomicBool>,
    message: Option<(bool, String)>,
}

impl Default for AnimationEditor {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self {
            open: false,
            items: Vec::new(),
            spin_mode: false,
            spin: None,
            sweep: Sweep::Covered,
            body: None,
            interpolation: Interpolation::Auto,
            auto_mirror: true,
            actions_height: 80.0,
            mirrored: false,
            seconds: 6.0,
            fps: 50.0,
            size: 600,
            ping_pong: true,
            crop: true,
            label: true,
            brightness: true,
            busy: None,
            tx,
            rx,
            motion: None,
            generation: 0,
            preview_running: false,
            dirty: false,
            preview_key: String::new(),
            preview: None,
            texture: None,
            shown: None,
            playing: true,
            frame: 0,
            clock: 0.0,
            warning: None,
            ffmpeg: None,
            exporting: None,
            cancel: Arc::new(AtomicBool::new(false)),
            message: None,
        }
    }
}

impl AnimationEditor {
    /// The preview drawn: its frames and how they were interpolated (for the tests).
    #[cfg(test)]
    #[allow(dead_code)] // used by app_tests.rs, kept out of the published sources
    pub(crate) fn preview_summary(&self) -> Option<(usize, Interpolation)> {
        self.preview.as_ref().map(|p| (p.frames.len(), p.info.mode.unwrap_or(Interpolation::Globe)))
    }

    /// Open the window on these captures.
    pub fn start(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>, body: Option<Body>) {
        *self = Self { open: true, body, ffmpeg: video::find_ffmpeg(), ..Default::default() };
        self.busy = Some(tr!("Caricamento di {} immagini…", "Loading {} images…", paths.len()));
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let total = paths.len();
            let mut detected = body;
            let mut items = Vec::with_capacity(total);
            for (k, path) in paths.into_iter().enumerate() {
                tx.send(Msg::Progress(tr!("Analisi dell'immagine {} di {total}…", "Analysing image {} of {total}…", k + 1))).ok();
                ctx.request_repaint();
                let capture = CaptureState::read(&path);
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
                let mut item = Item { path, name, shot: None, time_from: capture.time_from, enabled: false, error: None };
                match ps_io::load(&item.path) {
                    Ok(image) => {
                        let analysis = ps_core::analysis::analyze(&image);
                        if detected.is_none() {
                            detected = capture.body.or(match analysis.kind {
                                ps_core::analysis::ImageKind::Saturn => Some(Body::Saturn),
                                _ => analysis.planet,
                            });
                        }
                        item.shot = Some(Shot::from_analysis(Arc::new(image), capture.info.time, &analysis));
                        item.enabled = true;
                    }
                    Err(e) => item.error = Some(format!("{}: {e}", item.name)),
                }
                items.push(item);
            }
            items.sort_by(|a, b| match (a.shot.as_ref().and_then(|s| s.time), b.shot.as_ref().and_then(|s| s.time)) {
                (Some(x), Some(y)) => x.julian().total_cmp(&y.julian()),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.path.cmp(&b.path),
            });
            tx.send(Msg::Loaded { items, body: detected }).ok();
            ctx.request_repaint();
        });
    }

    /// Open the window on the turning globe of a derotation's map, prepared by `make`.
    pub fn start_spin(&mut self, ctx: &egui::Context, make: SpinMaker) {
        *self = Self { open: true, spin_mode: true, ffmpeg: video::find_ffmpeg(), seconds: 8.0, ..Default::default() };
        self.busy = Some(tr!("Preparazione del globo…", "Preparing the globe…"));
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            tx.send(Msg::SpinReady(make())).ok();
            ctx.request_repaint();
        });
    }

    fn shots(&self) -> Vec<Shot> {
        self.items.iter().filter(|i| i.enabled).filter_map(|i| i.shot.clone()).collect()
    }

    /// The options as set, for a file at `fps` and `size` pixels.
    fn options(&self, fps: f32, size: usize) -> Options {
        Options {
            interpolation: self.interpolation,
            body: self.body,
            mirrored: if self.auto_mirror { None } else { Some(self.mirrored) },
            seconds: self.seconds,
            fps,
            ping_pong: self.ping_pong,
            crop: self.crop,
            size,
            match_brightness: self.brightness,
        }
    }

    /// What the motion depends on: the shots used, the interpolation, the body, the direction.
    fn motion_key(&self) -> String {
        let enabled: Vec<bool> = self.items.iter().map(|i| i.enabled).collect();
        let o = self.options(0.0, 0);
        format!("{enabled:?}|{:?}|{:?}|{:?}", o.interpolation, o.body, o.mirrored)
    }

    /// What the preview depends on.
    fn key(&self) -> String {
        format!("{}|{:?}|{}|{:?}|{}", self.motion_key(), self.options(PREVIEW_FPS, PREVIEW_SIDE), self.label, self.sweep, self.spin_mode)
    }

    /// What to build a sequence from, now.
    fn job(&self) -> Result<Job, String> {
        if self.spin_mode {
            let input = self.spin.as_ref().ok_or_else(|| tr!("La mappa del pianeta non si è potuta preparare.", "The planet's map could not be prepared."))?;
            return Ok(Job::Spin { input: input.clone(), sweep: self.sweep });
        }
        let shots = self.shots();
        if shots.len() < 2 {
            return Err(tr!("Servono almeno due immagini.", "At least two images are needed."));
        }
        let key = self.motion_key();
        let motion = self.motion.as_ref().filter(|(k, _)| *k == key).map(|(_, m)| Arc::clone(m));
        Ok(Job::Shots { shots, key, motion })
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Progress(text) => self.busy = Some(text),
                Msg::Loaded { items, body } => {
                    self.items = items;
                    self.body = body;
                    self.busy = None;
                    self.dirty = true;
                }
                Msg::SpinReady(input) => {
                    self.busy = None;
                    self.dirty = true;
                    if input.is_none() {
                        self.warning = Some(tr!("La mappa del pianeta non si è potuta preparare.", "The planet's map could not be prepared."));
                    }
                    self.body = input.as_ref().map(|i| i.body);
                    self.spin = input;
                }
                Msg::Preview { generation, result, motion } => {
                    self.preview_running = false;
                    if motion.is_some() {
                        self.motion = motion;
                    }
                    if generation != self.generation {
                        continue;
                    }
                    match result {
                        Ok(p) => {
                            self.warning = None;
                            // Keep the place in the cycle.
                            let old = self.preview.as_ref().map_or(0, |q| q.frames.len());
                            let n = p.frames.len().max(1);
                            self.frame = (self.frame * n).checked_div(old).map_or(0, |f| f.min(n - 1));
                            self.preview = Some(p);
                            self.shown = None;
                            self.clock = ctx.input(|i| i.time);
                        }
                        Err(why) => {
                            self.warning = Some(why);
                            self.preview = None;
                        }
                    }
                }
                Msg::Exporting { done, total } => self.exporting = Some((done, total)),
                Msg::Exported(result) => {
                    self.exporting = None;
                    self.message = Some(match result {
                        Ok(text) => (true, text),
                        Err(why) => (false, why),
                    });
                }
            }
        }
    }

    /// Draw the preview again when something it depends on changed (one at a time).
    fn refresh_preview(&mut self, ctx: &egui::Context) {
        let key = self.key();
        if key != self.preview_key {
            self.preview_key = key;
            self.dirty = true;
            self.generation += 1;
        }
        if !self.dirty || self.preview_running || self.busy.is_some() {
            return;
        }
        self.dirty = false;
        let generation = self.generation;
        let job = match self.job() {
            Ok(job) => job,
            Err(why) => {
                self.preview = None;
                self.warning = Some(why);
                return;
            }
        };
        self.preview_running = true;
        let (opts, label, tx, ctx) = (self.options(PREVIEW_FPS, PREVIEW_SIDE), self.label, self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let (result, motion) = match build(job, &opts) {
                Ok(built) => {
                    let source = SequenceSource { sequence: built.sequence, label };
                    let frames = (0..source.len())
                        .into_par_iter()
                        .map(|k| {
                            let (w, h, rgb) = source.rgb(k);
                            ColorImage::from_rgb([w, h], &rgb)
                        })
                        .collect();
                    (Ok(PreviewFrames { frames, info: built.info }), built.motion)
                }
                Err(why) => (Err(why), None),
            };
            tx.send(Msg::Preview { generation, result, motion }).ok();
            ctx.request_repaint();
        });
    }

    /// Ask where to save, then write the file off the UI thread.
    fn export(&mut self, ctx: &egui::Context, format: Format) {
        let first = match &self.spin {
            Some(s) => s.source.clone(),
            None => self.items.iter().find(|i| i.enabled).map(|i| i.path.clone()),
        };
        let stem = first.as_ref().and_then(|p| p.file_stem()).and_then(|s| s.to_str()).unwrap_or("animazione");
        let what = if self.spin_mode { tr!("globo", "globe") } else { tr!("animazione", "animation") };
        let (ext, name) = match format {
            Format::Gif => ("gif", tr!("GIF animata", "Animated GIF")),
            Format::Mp4 => ("mp4", tr!("Video MP4", "MP4 video")),
        };
        let mut dialog = crate::dialog::FileDialog::new().set_title(tr!("Salva l'animazione", "Save the animation")).add_filter(name, &[ext]).set_file_name(format!("{stem}_{what}.{ext}"));
        if let Some(dir) = first.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else { return };
        let job = match self.job() {
            Ok(job) => job,
            Err(why) => {
                self.message = Some((false, why));
                return;
            }
        };
        let fps = match format {
            Format::Gif => self.fps.min(video::GIF_MAX_FPS),
            Format::Mp4 => self.fps,
        };
        let opts = self.options(fps, self.size);
        let (label, tx, ctx, cancel) = (self.label, self.tx.clone(), ctx.clone(), Arc::clone(&self.cancel));
        let ffmpeg = self.ffmpeg.clone();
        self.cancel.store(false, Ordering::Relaxed);
        self.exporting = Some((0, 0));
        self.message = None;
        std::thread::spawn(move || {
            let result = (|| -> Result<String, String> {
                let built = build(job, &opts)?;
                let source = SequenceSource { sequence: built.sequence, label };
                let ((w, h), n) = (source.size(), source.len());
                let mut progress = |done: usize, total: usize| {
                    tx.send(Msg::Exporting { done, total }).ok();
                    ctx.request_repaint();
                    !cancel.load(Ordering::Relaxed)
                };
                match format {
                    Format::Gif => {
                        let mut file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
                        let stats = video::write_gif(&source, &video::GifOptions { fps, ..Default::default() }, &mut file, &mut progress).map_err(|e| e.to_string());
                        if stats.is_err() {
                            std::fs::remove_file(&path).ok();
                        }
                        let stats = stats?;
                        Ok(tr!("GIF salvata: {n} fotogrammi {w}×{h} a {fps:.0} fps, {:.1} MB", "GIF saved: {n} frames {w}×{h} at {fps:.0} fps, {:.1} MB", stats.bytes as f32 / 1e6))
                    }
                    Format::Mp4 => {
                        let ffmpeg = ffmpeg.ok_or_else(no_ffmpeg)?;
                        video::write_mp4(&source, &video::Mp4Options { fps, ..Default::default() }, &ffmpeg, &path, &mut progress).map_err(|e| e.to_string())?;
                        Ok(tr!("Video salvato: {n} fotogrammi {w}×{h} a {fps:.0} fps", "Video saved: {n} frames {w}×{h} at {fps:.0} fps"))
                    }
                }
            })();
            tx.send(Msg::Exported(result)).ok();
            ctx.request_repaint();
        });
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        self.receive(ctx);
        self.refresh_preview(ctx);
        let mut open = self.open;
        let title = if self.spin_mode { tr!("Globo che ruota", "Turning globe") } else { tr!("Animazione", "Animation") };
        crate::widgets::window(ctx, &title).open(&mut open).default_size([780.0, 600.0]).min_size([640.0, 440.0]).show(ctx, |ui| {
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(300.0);
                    // The settings scroll; the save buttons stay in view below them.
                    let room = (ui.available_height() - self.actions_height).max(120.0);
                    egui::ScrollArea::vertical().id_salt("animation-side").max_height(room).show(ui, |ui| self.side(ui));
                    let top = ui.cursor().top();
                    self.actions(ui, ctx);
                    let height = ui.min_rect().bottom() - top;
                    if (height - self.actions_height).abs() > 0.5 {
                        self.actions_height = height;
                        ctx.request_repaint();
                    }
                });
                ui.vertical(|ui| self.canvas(ui, ctx));
            });
        });
        self.open &= open;
        if !self.open {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }

    fn side(&mut self, ui: &mut egui::Ui) {
        if self.spin_mode {
            self.spin_side(ui);
        } else {
            self.shots_side(ui);
        }

        ui.add_space(theme::space::M);
        ui.label(caps(&tr!("USCITA", "OUTPUT")));
        ParamSlider::new(&tr!("Durata", "Duration"), &mut self.seconds, 1.0..=30.0, 6.0).decimals(1).suffix(" s").help(&tr!("Durata di un ciclo completo (andata e ritorno se è attivo)", "Length of one whole cycle (there and back when that is on)")).show(ui);
        ParamSlider::new(&tr!("Fotogrammi/s", "Frames/s"), &mut self.fps, 10.0..=60.0, 50.0).decimals(0).help(&tr!("La GIF arriva a 50 al secondo, il formato non permette di più; l'MP4 usa il valore scelto", "A GIF goes up to 50 a second, the format allows no more; the MP4 uses the chosen value")).show(ui);
        let mut size = self.size as f32;
        if ParamSlider::new(&tr!("Dimensione", "Size"), &mut size, 200.0..=1200.0, 600.0).decimals(0).suffix(" px").help(&tr!("Lato maggiore: non supera quello delle immagini originali", "Longest side: it never exceeds the original images'")).show(ui) {
            self.size = size.round() as usize;
        }
        let back = if self.spin_mode { tr!("Dopo l'ultimo fotogramma torna indietro invece di ricominciare", "After the last frame it goes back instead of starting again") } else { tr!("Dopo l'ultima ripresa torna indietro invece di ricominciare dalla prima", "After the last shot it goes back instead of starting again from the first") };
        toggle_row(ui, &mut self.ping_pong, tr!("Avanti e indietro", "Ping-pong")).on_hover_text(back);
        toggle_row(ui, &mut self.crop, tr!("Ritaglia sul pianeta", "Crop on the planet")).on_hover_text(tr!("Centra il pianeta e taglia il cielo attorno", "Centres the planet and trims the sky around it"));
        if !self.spin_mode {
            toggle_row(ui, &mut self.brightness, tr!("Uniforma la luminosità", "Even out the brightness")).on_hover_text(tr!("Porta il disco di ogni ripresa allo stesso livello", "Brings each shot's disk to the same level"));
        }
        toggle_row(ui, &mut self.label, tr!("Data e ora in sovrimpressione", "Date and time overlay")).on_hover_text(tr!("Scrive l'ora (UT) del fotogramma in basso a sinistra", "Writes the frame's time (UT) at the bottom left"));
    }

    fn actions(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(theme::space::M);
        let ready = self.preview.is_some() && self.exporting.is_none();
        let gif = primary_button(Some(ICON_GIF), &tr!("Salva GIF…", "Save GIF…")).min_size(Vec2::new(ui.available_width(), 32.0));
        if ui.add_enabled(ready, gif).on_hover_text(tr!("Animazione ciclica fino a 50 fotogrammi al secondo", "A looping animation of up to 50 frames a second")).clicked() {
            self.export(ctx, Format::Gif);
        }
        ui.add_space(theme::space::XS);
        let mp4 = egui::Button::new((ICON_MOVIE.rich_text(), tr!("Salva MP4…", "Save MP4…"))).min_size(Vec2::new(ui.available_width(), 32.0));
        let response = ui.add_enabled(ready && self.ffmpeg.is_some(), mp4);
        if self.ffmpeg.is_none() {
            response.on_disabled_hover_text(no_ffmpeg());
            ui.label(RichText::new(no_ffmpeg()).size(theme::size::SMALL).color(theme::WARNING));
        } else if response.on_hover_text(tr!("Video H.264, fluido a 60 fotogrammi al secondo", "H.264 video, smooth at 60 frames a second")).clicked() {
            self.export(ctx, Format::Mp4);
        }
        if let Some((done, total)) = self.exporting {
            ui.add_space(theme::space::S);
            ui.add(egui::ProgressBar::new(if total == 0 { 0.0 } else { done as f32 / total as f32 }).text(tr!("Scrittura {done}/{total}", "Writing {done}/{total}")));
            if ui.button(tr!("Annulla", "Cancel")).clicked() {
                self.cancel.store(true, Ordering::Relaxed);
            }
        }
        if let Some((ok, text)) = &self.message {
            ui.add_space(theme::space::S);
            ui.add(egui::Label::new(RichText::new(text).size(theme::size::SMALL).color(if *ok { TEXT } else { theme::DANGER })).wrap());
        }
    }

    fn shots_side(&mut self, ui: &mut egui::Ui) {
        ui.label(caps(&tr!("RIPRESE", "SHOTS")));
        if self.items.is_empty()
            && let Some(text) = &self.busy
        {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK));
            });
        }
        egui::ScrollArea::vertical().id_salt("animation-items").max_height(130.0).show(ui, |ui| {
            for item in &mut self.items {
                ui.horizontal(|ui| {
                    if item.shot.is_some() {
                        ui.checkbox(&mut item.enabled, "");
                    }
                    let detail = match (&item.error, item.shot.as_ref()) {
                        (Some(e), _) => e.clone(),
                        (None, Some(s)) => match s.time {
                            Some(t) => format!("{:02}:{:02}:{:02} UT", t.hour, t.minute, t.second.floor() as u32),
                            None => tr!("senza ora", "no time"),
                        },
                        _ => String::new(),
                    };
                    let hover = if item.time_from.is_empty() { item.path.display().to_string() } else { format!("{} · {}", item.path.display(), item.time_from) };
                    ui.add(egui::Label::new(RichText::new(format!("{}   {detail}", item.name)).size(theme::size::SMALL).color(if item.enabled { TEXT } else { TEXT_WEAK })).truncate()).on_hover_text(hover);
                });
            }
        });

        ui.add_space(theme::space::M);
        ui.label(caps(&tr!("INTERPOLAZIONE", "INTERPOLATION")));
        let (auto, globe, flow, fade) = (tr!("Auto", "Auto"), tr!("Globo", "Globe"), tr!("Flusso", "Flow"), tr!("Dissolvenza", "Fade"));
        crate::widgets::segmented(ui, &mut self.interpolation, &[(Interpolation::Auto, None, auto.as_str()), (Interpolation::Globe, None, globe.as_str()), (Interpolation::Flow, None, flow.as_str()), (Interpolation::Fade, None, fade.as_str())]);
        crate::panels::hint(
            ui,
            &match self.interpolation {
                Interpolation::Auto => tr!("Giove, Saturno e Marte: il pianeta gira davvero fra una ripresa e l'altra. Altrimenti il flusso ottico.", "Jupiter, Saturn and Mars: the planet really turns between one shot and the next. Otherwise optical flow."),
                Interpolation::Globe => tr!("Fra due riprese il pianeta gira sul globo come nella derotazione: la rotazione viene dalle ore o, se mancano, dalle immagini stesse.", "Between two shots the planet turns on the globe as in the derotation: the rotation comes from the times or, without them, from the images themselves."),
                Interpolation::Flow => tr!("Il movimento dei dettagli viene stimato fra le immagini e seguito: per la Luna, il Sole, o riprese senza ora.", "The motion of the details is estimated between images and followed: for the Moon, the Sun, or shots without a time."),
                Interpolation::Fade => tr!("Solo una dissolvenza fra le immagini.", "Just a cross-fade between the images."),
            },
        );
        if matches!(self.interpolation, Interpolation::Auto | Interpolation::Globe) {
            // Same choice, same words as in the derotation window.
            ui.label(RichText::new(tr!("Verso di rotazione", "Turning direction")).size(theme::size::SMALL));
            let mut choice = if self.auto_mirror { None } else { Some(self.mirrored) };
            let (auto_label, normal, mirrored) = (tr!("Automatico", "Automatic"), tr!("Normale", "Normal"), tr!("Specchiato", "Mirrored"));
            let options = [(None, None, auto_label.as_str()), (Some(false), None, normal.as_str()), (Some(true), None, mirrored.as_str())];
            if crate::widgets::segmented(ui, &mut choice, &options) {
                self.auto_mirror = choice.is_none();
                if let Some(m) = choice {
                    self.mirrored = m;
                }
            }
            ui.label(RichText::new(tr!("Con un diagonale o un riflettore l'immagine può essere specchiata: i dettagli girano da destra a sinistra. Automatico: dalle ore e dalle immagini.", "With a diagonal or a reflector the image may be mirrored: the details turn right to left. Automatic: from the times and the images.")).small().color(TEXT_WEAK));
        }
    }

    fn spin_side(&mut self, ui: &mut egui::Ui) {
        ui.label(caps(&tr!("ROTAZIONE", "ROTATION")));
        if let Some(text) = &self.busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK));
            });
        }
        let (full, half, seen) = (tr!("Giro intero", "Full turn"), tr!("Mezzo giro", "Half turn"), tr!("Parte vista", "Seen part"));
        crate::widgets::segmented(ui, &mut self.sweep, &[(Sweep::Covered, None, seen.as_str()), (Sweep::Half, None, half.as_str()), (Sweep::Full, None, full.as_str())]);
        crate::panels::hint(
            ui,
            &match self.sweep {
                Sweep::Covered => tr!("Il globo gira avanti e indietro solo sulle longitudini riprese.", "The globe turns back and forth over the longitudes captured only."),
                Sweep::Half => tr!("Un quarto di giro prima e dopo l'istante della derotazione.", "A quarter turn before and after the derotation's instant."),
                Sweep::Full => tr!("Un giro intero: le longitudini mai riprese sfumano verso la media della loro latitudine, più scura.", "A whole turn: the longitudes never captured fade towards their latitude's mean, darker."),
            },
        );
    }

    fn canvas(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let side = (ui.available_width().min(ui.available_height() - 90.0)).clamp(240.0, 480.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), egui::Sense::hover());
        ui.painter().rect_filled(rect, egui::CornerRadius::same(theme::radius::M), egui::Color32::BLACK);
        if let Some(p) = &self.preview {
            let n = p.frames.len().max(1);
            let now = ctx.input(|i| i.time);
            if self.playing {
                let steps = ((now - self.clock) * PREVIEW_FPS as f64).floor();
                if steps >= 1.0 {
                    self.frame = (self.frame + steps as usize) % n;
                    self.clock += steps / PREVIEW_FPS as f64;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(20));
            }
            let k = self.frame.min(n - 1);
            if self.shown != Some(k) {
                match &mut self.texture {
                    Some(tex) => tex.set(p.frames[k].clone(), egui::TextureOptions::LINEAR),
                    None => self.texture = Some(ctx.load_texture("animation-preview", p.frames[k].clone(), egui::TextureOptions::LINEAR)),
                }
                self.shown = Some(k);
            }
            if let Some(tex) = &self.texture {
                let [w, h] = p.frames[k].size;
                let scale = (side / w as f32).min(side / h as f32);
                let r = egui::Rect::from_center_size(rect.center(), Vec2::new(w as f32 * scale, h as f32 * scale));
                ui.painter().image(tex.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
            }
            if self.preview_running || self.dirty {
                ui.put(egui::Rect::from_min_size(rect.right_top() + Vec2::new(-30.0, 6.0), Vec2::splat(20.0)), egui::Spinner::new());
            }
            // Play/pause and scrub.
            ui.add_space(theme::space::XS);
            ui.horizontal(|ui| {
                let (icon, tip) = if self.playing { (ICON_PAUSE, tr!("Pausa", "Pause")) } else { (ICON_PLAY_ARROW, tr!("Riproduci", "Play")) };
                if ui.button(icon).on_hover_text(tip).clicked() {
                    self.playing = !self.playing;
                    self.clock = now;
                }
                let mut f = self.frame;
                ui.spacing_mut().slider_width = (side - 44.0).max(80.0);
                if ui.add(egui::Slider::new(&mut f, 0..=n - 1).show_value(false)).changed() {
                    self.frame = f;
                    self.playing = false;
                }
            });
        } else if self.busy.is_some() || self.preview_running || self.dirty {
            ui.put(egui::Rect::from_center_size(rect.center(), Vec2::splat(24.0)), egui::Spinner::new());
        }
        ui.add_space(theme::space::S);
        if let Some(why) = &self.warning {
            ui.add(egui::Label::new(RichText::new(why).size(theme::size::SMALL).color(theme::WARNING)).wrap());
        } else if let Some(p) = &self.preview {
            let mut text = match (p.info.mode, p.info.arc) {
                (_, Some(arc)) => tr!("giro di {arc:.0}°", "a {arc:.0}° turn"),
                (Some(mode), None) => {
                    let mode = match mode {
                        Interpolation::Globe => tr!("rotazione del globo", "globe rotation"),
                        Interpolation::Flow => tr!("flusso ottico", "optical flow"),
                        _ => tr!("dissolvenza", "cross-fade"),
                    };
                    tr!("{} riprese · {mode}", "{} shots · {mode}", self.shots().len())
                }
                (None, None) => String::new(),
            };
            if let Some(m) = p.info.span_minutes {
                text += &tr!(" · {m:.0} min di rotazione", " · {m:.0} min of rotation");
            }
            if p.info.mirrored == Some(true) {
                text += &tr!(" · immagine specchiata", " · mirrored image");
            }
            ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK));
            for note in &p.info.notes {
                ui.add(egui::Label::new(RichText::new(note).size(theme::size::SMALL).color(TEXT_WEAK)).wrap());
            }
            let fps = if self.fps > video::GIF_MAX_FPS { format!("{} / {}", video::GIF_MAX_FPS, self.fps.round()) } else { format!("{}", self.fps.round()) };
            let frames = (self.seconds * self.fps).round() as usize;
            ui.label(RichText::new(tr!("≈ {frames} fotogrammi a {fps} fps (GIF / MP4); l'anteprima è a bassa risoluzione, a 25 fps.", "≈ {frames} frames at {fps} fps (GIF / MP4); the preview is low resolution, at 25 fps.")).size(theme::size::SMALL).color(TEXT_WEAK));
        }
    }
}

fn no_ffmpeg() -> String {
    tr!("Per il video MP4 serve ffmpeg, che non è installato (per esempio: brew install ffmpeg). La GIF funziona comunque.", "ffmpeg is needed for MP4 video and is not installed (for example: brew install ffmpeg). The GIF works anyway.")
}

fn plan_error(e: animation::Error) -> String {
    match e {
        animation::Error::TooFew => tr!("Servono almeno due immagini.", "At least two images are needed."),
        animation::Error::NotGlobe => tr!(
            "La rotazione del globo vale per Giove, Saturno e Marte quando la rotazione fra le riprese si conosce (dalle ore o dalle immagini): scegli un'altra interpolazione.",
            "Globe rotation applies to Jupiter, Saturn and Mars when the rotation between the shots is known (from the times or the images): choose another interpolation."
        ),
    }
}
