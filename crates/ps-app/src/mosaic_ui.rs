//! The mosaic window: the frames to join, how they line up (found automatically, nudged by
//! dragging), a preview; then the mosaic becomes the image being processed.

use crate::theme::{self, ACCENT, TEXT, TEXT_WEAK};
use crate::widgets::{ParamSlider, caps, primary_button, toggle, toggle_row};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2};
use egui_material_icons::icons::*;
use ps_core::Image;
use ps_core::i18n::tl;
use ps_core::mosaic::{self, Mosaic, PairMatch, Placement, Plane};
use ps_core::tr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

/// What the window asks the app to do.
pub enum MosaicOutcome {
    /// Join the frames at full size and open the result. `keep_settings`: it replaces the open
    /// mosaic, whose processing settings stay.
    Create { mosaic: Mosaic, images: Vec<Option<Arc<Image>>>, keep_settings: bool },
}

/// Results of the background work.
enum Job {
    Loaded(Vec<Result<Arc<Image>, String>>),
    Progress(String),
    Matched(Vec<((usize, usize), PairMatch)>, Vec<((usize, usize), f32)>),
    /// Frames added to those already there, in order.
    Added(Vec<Result<Arc<Image>, String>>),
    /// The overlaps of the added frames.
    MatchedAdded(Vec<((usize, usize), PairMatch)>, Vec<((usize, usize), f32)>),
}

pub struct MosaicEditor {
    pub open: bool,
    mosaic: Mosaic,
    images: Vec<Option<Arc<Image>>>,
    /// Pairwise overlaps, from which placements follow (empty for a saved mosaic until
    /// realigned).
    matches: Vec<((usize, usize), PairMatch)>,
    /// Pairs that were compared but did not match, with the detail similarity found (to say why
    /// a frame is left out).
    misses: Vec<((usize, usize), f32)>,
    /// What is being done in the background.
    busy: Option<String>,
    errors: Vec<String>,
    tx: Sender<Job>,
    rx: Receiver<Job>,
    /// The preview, its scale and the mosaic coordinates of its top-left corner.
    preview: Option<(TextureHandle, f32, [f32; 2])>,
    /// The rectangle kept by "crop empty borders" (mosaic coordinates), when chosen.
    crop: Option<(f32, f32, usize, usize)>,
    dirty: bool,
    selected: Option<usize>,
    /// The tile being dragged and where it started.
    drag: Option<(usize, Placement)>,
    /// The mosaic being edited is the open document.
    editing_open: bool,
}

impl Default for MosaicEditor {
    fn default() -> Self {
        let (tx, rx) = channel();
        Self {
            open: false,
            mosaic: Mosaic::default(),
            images: Vec::new(),
            matches: Vec::new(),
            misses: Vec::new(),
            busy: None,
            errors: Vec::new(),
            tx,
            rx,
            preview: None,
            crop: None,
            dirty: false,
            selected: None,
            drag: None,
            editing_open: false,
        }
    }
}

impl MosaicEditor {
    /// Something runs in the background (for the tests).
    #[cfg(test)]
    #[allow(dead_code)] // used by app_tests.rs, kept out of the published sources
    pub(crate) fn is_busy(&self) -> bool {
        self.busy.is_some()
    }

    /// A new mosaic of these frames, aligned automatically.
    pub fn start(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        *self = Self {
            open: true,
            mosaic: Mosaic::new(paths),
            ..Default::default()
        };
        self.load(ctx, true);
    }

    /// Edit a mosaic (the open one, or a saved one) as it was joined.
    pub fn edit(&mut self, ctx: &egui::Context, mosaic: Mosaic, editing_open: bool) {
        *self = Self {
            open: true,
            mosaic,
            editing_open,
            ..Default::default()
        };
        self.load(ctx, false);
    }

    fn load(&mut self, ctx: &egui::Context, align: bool) {
        let paths: Vec<PathBuf> = self.mosaic.tiles.iter().map(|t| t.path.clone()).collect();
        self.busy = Some(tr!("Caricamento di {} immagini…", "Loading {} images…", paths.len()));
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let images: Vec<Result<Arc<Image>, String>> = paths
                .iter()
                .map(|p| ps_io::load(p).map(Arc::new).map_err(|e| format!("{}: {e}", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))))
                .collect();
            let loaded: Vec<Option<Arc<Image>>> = images.iter().map(|r| r.as_ref().ok().cloned()).collect();
            tx.send(Job::Loaded(images)).ok();
            ctx.request_repaint();
            if align {
                Self::align_in_background(&tx, &ctx, &loaded);
            }
        });
    }

    /// Adds frames after those already there and places them from their overlaps: the others
    /// keep their placements (moved by hand too) and whether they are left out.
    fn add(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        let from = self.mosaic.tiles.len();
        self.mosaic.tiles.extend(Mosaic::new(paths.clone()).tiles);
        self.busy = Some(tr!("Caricamento di {} immagini…", "Loading {} images…", paths.len()));
        let (tx, ctx, mut images) = (self.tx.clone(), ctx.clone(), self.images.clone());
        std::thread::spawn(move || {
            let added: Vec<Result<Arc<Image>, String>> = paths
                .iter()
                .map(|p| ps_io::load(p).map(Arc::new).map_err(|e| format!("{}: {e}", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"))))
                .collect();
            images.extend(added.iter().map(|r| r.as_ref().ok().cloned()));
            tx.send(Job::Added(added)).ok();
            ctx.request_repaint();
            tx.send(Job::Progress(tl("Allineamento…").into())).ok();
            let planes: Vec<Option<Plane>> = images.iter().map(|i| i.as_deref().map(Plane::luminance)).collect();
            let refs: Vec<Option<&Plane>> = planes.iter().map(Option::as_ref).collect();
            let report = |done: usize, total: usize| {
                tx.send(Job::Progress(tr!("Allineamento: coppia {done} di {total}…", "Aligning: pair {done} of {total}…"))).ok();
                ctx.request_repaint();
            };
            let (found, near) = mosaic::match_from_checked(&refs, from, &report);
            tx.send(Job::MatchedAdded(found, near)).ok();
            ctx.request_repaint();
        });
    }

    fn realign(&mut self, ctx: &egui::Context) {
        self.busy = Some(tl("Allineamento…").into());
        let (tx, ctx, images) = (self.tx.clone(), ctx.clone(), self.images.clone());
        std::thread::spawn(move || Self::align_in_background(&tx, &ctx, &images));
    }

    fn align_in_background(tx: &Sender<Job>, ctx: &egui::Context, images: &[Option<Arc<Image>>]) {
        tx.send(Job::Progress(tl("Allineamento…").into())).ok();
        let planes: Vec<Option<Plane>> = images.iter().map(|i| i.as_deref().map(Plane::luminance)).collect();
        let refs: Vec<Option<&Plane>> = planes.iter().map(Option::as_ref).collect();
        let report = |done: usize, total: usize| {
            tx.send(Job::Progress(tr!("Allineamento: coppia {done} di {total}…", "Aligning: pair {done} of {total}…"))).ok();
            ctx.request_repaint();
        };
        let (found, near) = mosaic::match_from_checked(&refs, 0, &report);
        tx.send(Job::Matched(found, near)).ok();
        ctx.request_repaint();
    }

    /// Placements from the overlaps for the enabled frames, then their brightness.
    fn arrange(&mut self) {
        if !self.matches.is_empty() {
            let enabled: Vec<bool> = self.mosaic.tiles.iter().zip(&self.images).map(|(t, i)| t.enabled && i.is_some()).collect();
            for (tile, p) in self.mosaic.tiles.iter_mut().zip(mosaic::tree(&enabled, &self.matches)) {
                tile.placement = p;
            }
        }
        self.update_gains();
    }

    fn update_gains(&mut self) {
        let placements: Vec<Option<Placement>> = self.mosaic.tiles.iter().map(|t| t.placement).collect();
        let gains = mosaic::brightness(&self.used_images(), &placements);
        for (tile, g) in self.mosaic.tiles.iter_mut().zip(gains) {
            tile.gain = g;
        }
        self.dirty = true;
    }

    /// The enabled, loaded frames.
    fn used_images(&self) -> Vec<Option<&Image>> {
        self.mosaic.tiles.iter().zip(&self.images).map(|(t, i)| i.as_deref().filter(|_| t.enabled)).collect()
    }

    fn receive(&mut self) {
        while let Ok(job) = self.rx.try_recv() {
            match job {
                Job::Loaded(images) => {
                    self.errors = images.iter().filter_map(|r| r.as_ref().err().cloned()).collect();
                    self.images = images.into_iter().map(Result::ok).collect();
                    self.busy = None;
                    self.update_gains();
                }
                Job::Progress(text) => self.busy = Some(text),
                Job::Matched(matches, misses) => {
                    self.matches = matches;
                    self.misses = misses;
                    self.busy = None;
                    self.arrange();
                }
                Job::Added(images) => {
                    self.errors.extend(images.iter().filter_map(|r| r.as_ref().err().cloned()));
                    self.images.extend(images.into_iter().map(Result::ok));
                }
                Job::MatchedAdded(matches, misses) => {
                    self.matches.extend(matches);
                    self.misses.extend(misses);
                    self.busy = None;
                    let enabled: Vec<bool> = self.mosaic.tiles.iter().zip(&self.images).map(|(t, i)| t.enabled && i.is_some()).collect();
                    let placed = self.mosaic.tiles.iter().map(|t| t.placement).collect();
                    for (tile, p) in self.mosaic.tiles.iter_mut().zip(mosaic::extend(&enabled, &self.matches, placed)) {
                        tile.placement = p;
                    }
                    self.update_gains();
                }
            }
        }
    }

    fn refresh_preview(&mut self, ctx: &egui::Context) {
        self.dirty = false;
        let images = self.used_images();
        let placements: Vec<Option<Placement>> = self.mosaic.tiles.iter().map(|t| t.placement).collect();
        let gains: Vec<[f32; 3]> = self.mosaic.tiles.iter().map(|t| t.gain).collect();
        let used: Vec<Option<Placement>> = placements.iter().zip(&images).map(|(p, i)| p.filter(|_| i.is_some())).collect();
        // The whole extent is shown; the crop, if chosen, is drawn on top.
        let params = mosaic::MosaicParams {
            crop_empty: false,
            ..self.mosaic.params.clone()
        };
        let Some((ox, oy, w, h)) = mosaic::canvas(&images, &used, &params) else {
            self.preview = None;
            return;
        };
        let crop = if self.mosaic.params.crop_empty { mosaic::covered_rect(&images, &used) } else { None };
        let scale = (1400.0 / w.max(h) as f32).min(1.0);
        let Some(img) = mosaic::compose(&images, &placements, &gains, &params, scale) else {
            self.preview = None;
            return;
        };
        drop(images);
        self.crop = crop;
        let pixels = ColorImage::from_rgba_unmultiplied([img.width(), img.height()], &img.to_rgba8());
        let texture = ctx.load_texture("mosaic-preview", pixels, egui::TextureOptions::LINEAR);
        self.preview = Some((texture, scale, [ox, oy]));
    }

    pub fn show(&mut self, ctx: &egui::Context) -> Option<MosaicOutcome> {
        if !self.open {
            return None;
        }
        self.receive();
        if self.dirty && self.drag.is_none() {
            self.refresh_preview(ctx);
        }
        let mut outcome = None;
        let mut open = self.open;
        crate::widgets::window(ctx, tl("Mosaico"))
            .open(&mut open)
            .default_size([1080.0, 720.0])
            .min_size([700.0, 420.0])
            .show(ctx, |ui| {
                egui::Panel::right("mosaic-side")
                    .resizable(false)
                    .exact_size(300.0)
                    .frame(egui::Frame::NONE.inner_margin(egui::Margin { left: 12, ..Default::default() }))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                            outcome = self.actions(ui);
                            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                                egui::ScrollArea::vertical().id_salt("mosaic-side-scroll").show(ui, |ui| self.side(ui));
                            });
                        });
                    });
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| self.canvas(ui));
            });
        // Closed with ×, or by creating the mosaic.
        self.open &= open;
        outcome
    }

    /// The best overlap of frame `i` with another enabled, placed frame: (other, share 0‥1).
    fn link(&self, i: usize) -> Option<(usize, f32)> {
        let usable = |k: usize| self.mosaic.tiles.get(k).is_some_and(|t| t.enabled && t.placement.is_some());
        self.matches
            .iter()
            .filter_map(|((a, b), m)| match (*a == i, *b == i) {
                (true, _) if usable(*b) => Some((*b, m.share)),
                (_, true) if usable(*a) => Some((*a, m.share)),
                _ => None,
            })
            .max_by(|x, y| x.1.total_cmp(&y.1))
    }

    /// Why frame `i` is not placed: the closest it came to another enabled frame.
    fn why_not(&self, i: usize) -> String {
        let enabled = |k: usize| self.mosaic.tiles.get(k).is_some_and(|t| t.enabled) && self.images.get(k).is_some_and(Option::is_some);
        let best = self
            .misses
            .iter()
            .filter(|((a, b), _)| (*a == i && enabled(*b)) || (*b == i && enabled(*a)))
            .max_by(|x, y| x.1.total_cmp(&y.1));
        match best {
            Some(((a, b), score)) if *score > 0.15 => tr!(
                "Non si aggancia: la zona più simile (con la {}) combacia al {:.0} %, ne serve il 50 %. Forse non si sovrappone abbastanza, o ha ingrandimento o elaborazione diversi.",
                "Does not join: the most similar area (with {}) matches {:.0} %, 50 % is needed. Perhaps it overlaps too little, or has a different magnification or processing.",
                if *a == i { b + 1 } else { a + 1 },
                score.max(0.0) * 100.0
            ),
            _ => tr!(
                "Non si aggancia: non trova zone in comune con le altre. Serve un po' di sovrapposizione (10–30 %), con la stessa focale e lo stesso ingrandimento.",
                "Does not join: no area in common with the others was found. It needs some overlap (10–30 %), with the same focal length and magnification."
            ),
        }
    }

    /// Steps, frames and settings (scrolls; the buttons are in [`Self::actions`]).
    fn side(&mut self, ui: &mut egui::Ui) {
        let loaded = self.images.iter().filter(|i| i.is_some()).count();
        let (placed, unplaced) = self.counts();

        // What to do, in three steps, each ticked when done.
        ui.label(caps(tl("COME SI FA")));
        let step = |ui: &mut egui::Ui, n: usize, done: bool, title: String, detail: String| {
            ui.horizontal(|ui| {
                let mark = if done {
                    RichText::new(ICON_CHECK_CIRCLE.codepoint).color(theme::SUCCESS)
                } else {
                    RichText::new(format!("{n}")).strong().color(ACCENT)
                };
                ui.add_sized([18.0, 18.0], egui::Label::new(mark.size(theme::size::BODY)));
                ui.vertical(|ui| {
                    ui.label(RichText::new(title).size(theme::size::BODY).color(TEXT));
                    if !detail.is_empty() {
                        ui.add(egui::Label::new(RichText::new(detail).size(theme::size::SMALL).color(TEXT_WEAK)).wrap());
                    }
                });
            });
        };
        let busy = self.busy.is_some();
        step(
            ui,
            1,
            loaded >= 2,
            tl("Aggiungi le immagini").into(),
            tl("Riprese dello stesso soggetto, stessa focale, che si sovrappongono un po' (10–30 %).").into(),
        );
        step(
            ui,
            2,
            !busy && placed >= 2 && unplaced == 0,
            tl("Controlla che siano tutte agganciate").into(),
            if busy {
                String::new()
            } else if unplaced == 1 {
                tl("Una non si aggancia: leggi il motivo nell'elenco; escludila o riprendila.").into()
            } else if unplaced > 0 {
                tr!(
                    "{unplaced} non si agganciano: leggi il motivo nell'elenco; escludile o riprendile.",
                    "{unplaced} do not join: see why in the list; leave them out or shoot them again."
                )
            } else {
                tl("Nell'anteprima le zone più colorate sono quelle in comune. Trascina un riquadro per ritoccarlo.").into()
            },
        );
        step(
            ui,
            3,
            false,
            tl("Premi «Crea il mosaico»").into(),
            tl("Unisce a piena risoluzione e apre il risultato per l'elaborazione.").into(),
        );
        ui.add_space(theme::space::M);

        ui.label(caps(tl("IMMAGINI")));
        let mut changed = false;
        let statuses: Vec<(String, Color32)> = (0..self.mosaic.tiles.len())
            .map(|i| {
                let tile = &self.mosaic.tiles[i];
                let loaded = self.images.get(i).is_some_and(Option::is_some);
                match (loaded, tile.enabled, tile.placement) {
                    (false, ..) if busy => (tl("in caricamento").into(), TEXT_WEAK),
                    (false, ..) => (tl("non si apre").into(), theme::DANGER),
                    (_, false, _) => (tl("esclusa").into(), TEXT_WEAK),
                    (_, true, None) if busy => (tl("in allineamento").into(), TEXT_WEAK),
                    (_, true, None) => (self.why_not(i), theme::WARNING),
                    (_, true, Some(p)) => {
                        let mut text = if p == Placement::IDENTITY { tl("riferimento").to_string() } else { tl("agganciata").to_string() };
                        if let Some((other, share)) = self.link(i) {
                            text += &tr!(" · in comune con la {} per il {:.0} %", " · shares {1:.0} % with {0}", other + 1, share * 100.0);
                        }
                        // A frame much darker or brighter than the others: evened out, but worth a look.
                        let g = (tile.gain[0] + tile.gain[1] + tile.gain[2]) / 3.0;
                        let colour = if !(0.75..=1.35).contains(&g) {
                            text += &if g > 1.0 {
                                tr!(" · molto più scura delle altre ({:.0} %)", " · much darker than the others ({:.0} %)", (1.0 / g - 1.0) * 100.0)
                            } else {
                                tr!(" · molto più chiara delle altre (+{:.0} %)", " · much brighter than the others (+{:.0} %)", (1.0 / g - 1.0) * 100.0)
                            };
                            theme::WARNING
                        } else {
                            theme::SUCCESS
                        };
                        (text, colour)
                    }
                }
            })
            .collect();
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            for (i, tile) in self.mosaic.tiles.iter_mut().enumerate() {
                let loaded = self.images.get(i).is_some_and(Option::is_some);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled_ui(loaded, |ui| toggle(ui, &mut tile.enabled))
                        .inner
                        .on_hover_text(tl("Usa o escludi questa immagine"))
                        .changed()
                    {
                        changed = true;
                    }
                    let name = tile.path.file_stem().and_then(|s| s.to_str()).unwrap_or("?");
                    let selected = self.selected == Some(i);
                    let badge = RichText::new(format!(" {} ", i + 1))
                        .strong()
                        .size(theme::size::BODY)
                        .color(Color32::BLACK)
                        .background_color(tile_colour(i));
                    ui.label(badge);
                    let text = RichText::new(name).size(theme::size::BODY).color(if selected { ACCENT } else { TEXT });
                    if ui.add(egui::Label::new(text).truncate().sense(Sense::click())).on_hover_text(tile.path.display().to_string()).clicked() {
                        self.selected = Some(i);
                    }
                });
                let (status, colour) = &statuses[i];
                ui.horizontal(|ui| {
                    ui.add_space(44.0);
                    ui.add(egui::Label::new(RichText::new(status).size(theme::size::SMALL).color(*colour)).wrap());
                });
                ui.add_space(theme::space::S);
            }
        });
        if changed {
            self.arrange();
        }
        for e in &self.errors {
            ui.label(RichText::new(e).size(theme::size::SMALL).color(theme::DANGER));
        }
        ui.add_space(theme::space::S);
        ui.horizontal(|ui| {
            // Not while loading or aligning: the new frames go after a complete list.
            if ui
                .add_enabled(self.busy.is_none(), egui::Button::new((ICON_ADD.rich_text(), tl("Aggiungi…"))))
                .on_hover_text(tl("Aggiunge altre immagini: quelle già allineate restano dove sono"))
                .clicked()
                && let Some(more) = crate::dialog::FileDialog::new()
                    .set_title(tl("Aggiungi immagini al mosaico"))
                    .add_filter(tl("Immagini"), ps_io::READ_EXTENSIONS)
                    .pick_files()
            {
                let mut new: Vec<PathBuf> = Vec::new();
                for p in more {
                    if !self.mosaic.tiles.iter().any(|t| t.path == p) && !new.contains(&p) {
                        new.push(p);
                    }
                }
                self.add(ui.ctx(), new);
            }
            if ui
                .add_enabled(self.busy.is_none() && !self.images.is_empty(), egui::Button::new((ICON_AUTO_FIX_HIGH.rich_text(), tl("Riallinea"))))
                .on_hover_text(tl("Ritrova automaticamente le posizioni (i ritocchi a mano si perdono)"))
                .clicked()
            {
                self.realign(ui.ctx());
            }
        });

        ui.add_space(theme::space::M);
        ui.label(caps(tl("UNIONE")));
        let p = &mut self.mosaic.params;
        let before = p.clone();
        ParamSlider::new(tl("Sfumatura bordi"), &mut p.feather, 0.0..=400.0, 80.0)
            .decimals(0)
            .suffix(" px")
            .help(tl("Su quanti pixel un'immagine sfuma nell'altra: più ampia nasconde meglio le giunture"))
            .show(ui);
        toggle_row(ui, &mut p.match_brightness, tl("Uniforma la luminosità")).on_hover_text(tl(
            "Esposizione, trasparenza, vignettatura e velo del cielo cambiano da un'immagine all'altra: le porta allo stesso livello dove si sovrappongono",
        ));
        toggle_row(ui, &mut p.prefer_sharp, tl("Preferisci la più nitida")).on_hover_text(tl("Dove le immagini si sovrappongono conta di più quella con più dettaglio"));
        toggle_row(ui, &mut p.crop_empty, tl("Ritaglia i bordi vuoti")).on_hover_text(tl(
            "Tiene solo il rettangolo coperto da tutte le immagini, senza angoli vuoti (tratteggiato nell'anteprima). Spento, gli angoli vuoti prendono il colore del cielo vicino.",
        ));
        if *p != before {
            self.dirty = true;
        }
    }

    /// Counts of the enabled, loaded frames: (placed, not placed).
    fn counts(&self) -> (usize, usize) {
        let enabled = (0..self.mosaic.tiles.len()).filter(|&i| self.mosaic.tiles[i].enabled && self.images.get(i).is_some_and(Option::is_some));
        enabled.fold((0, 0), |(p, u), i| if self.mosaic.tiles[i].placement.is_some() { (p + 1, u) } else { (p, u + 1) })
    }

    /// The buttons at the foot of the side panel, always in sight. Laid out bottom-up.
    fn actions(&mut self, ui: &mut egui::Ui) -> Option<MosaicOutcome> {
        let mut outcome = None;
        let (placed, unplaced) = self.counts();
        let ready = self.busy.is_none() && placed >= 1;
        if ui
            .add_enabled(ready, egui::Button::new((ICON_SAVE.rich_text(), tl("Salva mosaico…"))).min_size(Vec2::new(ui.available_width(), 26.0)))
            .on_hover_text(tl("Salva l'elenco delle immagini e le loro posizioni, per riaprire il mosaico in seguito"))
            .clicked()
            && let Err(e) = save(&self.mosaic)
        {
            self.errors.push(tr!("Mosaico non salvato: {e}", "Mosaic not saved: {e}"));
        }
        ui.add_space(theme::space::S);
        let label = if self.editing_open { tl("Aggiorna il mosaico") } else { tl("Crea il mosaico") };
        let create = primary_button(Some(ICON_CHECK), label).min_size(Vec2::new(ui.available_width(), 32.0));
        if ui
            .add_enabled(ready, create)
            .on_hover_text(tl(
                "Unisce le immagini a piena risoluzione e le apre per l'elaborazione; il mosaico resta modificabile (File › Modifica mosaico)",
            ))
            .clicked()
        {
            outcome = Some(MosaicOutcome::Create {
                mosaic: self.mosaic.clone(),
                images: self.images.clone(),
                keep_settings: self.editing_open,
            });
            self.open = false;
        }
        ui.add_space(theme::space::S);
        if self.busy.is_none() && unplaced > 0 && placed >= 1 {
            let text = if unplaced == 1 {
                tl("L'immagine non agganciata resta fuori dal mosaico.").to_string()
            } else {
                tr!(
                    "Le {unplaced} immagini non agganciate restano fuori dal mosaico.",
                    "The {unplaced} frames that do not join are left out of the mosaic."
                )
            };
            ui.add(egui::Label::new(RichText::new(text).size(theme::size::SMALL).color(theme::WARNING)).wrap());
        }
        if let Some(text) = &self.busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK));
            });
        }
        ui.add_space(theme::space::S);
        ui.separator();
        outcome
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 8.0, theme::BG);
        let Some((texture, scale, [ox, oy])) = &self.preview else {
            let text = if self.busy.is_some() {
                tl("Preparazione dell'anteprima…")
            } else {
                tl("Nessuna immagine allineata")
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(14.0), TEXT_WEAK);
            return;
        };
        let size = texture.size_vec2();
        let fit = ((rect.width() - 24.0) / size.x).min((rect.height() - 24.0) / size.y);
        let shown = Rect::from_center_size(rect.center(), size * fit);
        painter.image(texture.id(), shown, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        // Mosaic coordinates ↔ screen.
        let px = scale * fit;
        let (ox, oy) = (*ox, *oy);
        let to_screen = |[x, y]: [f32; 2]| Pos2::new(shown.left() + (x - ox) * px, shown.top() + (y - oy) * px);
        let sizes: Vec<Option<(f32, f32)>> = self.images.iter().map(|i| i.as_ref().map(|i| (i.width() as f32, i.height() as f32))).collect();
        let outline = |i: usize, p: &Placement| -> Option<[Pos2; 4]> {
            let (w, h) = (*sizes.get(i)?)?;
            Some([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|c| to_screen(p.apply(c))))
        };
        // Click to select (the last drawn on top), drag to move.
        let inside = |q: Pos2, c: &[Pos2; 4]| {
            (0..4).all(|k| {
                let (a, b) = (c[k], c[(k + 1) % 4]);
                (b - a).x * (q - a).y - (b - a).y * (q - a).x >= 0.0
            })
        };
        if (response.clicked() || response.drag_started())
            && let Some(pos) = response.interact_pointer_pos()
        {
            let hit = self
                .mosaic
                .tiles
                .iter()
                .enumerate()
                .rev()
                .find(|(i, t)| t.enabled && t.placement.and_then(|p| outline(*i, &p)).is_some_and(|c| inside(pos, &c)));
            self.selected = hit.map(|(i, _)| i);
            if response.drag_started()
                && let Some((i, t)) = hit
            {
                self.drag = t.placement.map(|p| (i, p));
            }
        }
        if let Some((i, start)) = self.drag {
            let delta = response.drag_delta() / px;
            if let Some(p) = &mut self.mosaic.tiles[i].placement {
                p.x += delta.x;
                p.y += delta.y;
            }
            if response.drag_stopped() {
                self.drag = None;
                if self.mosaic.tiles[i].placement != Some(start) {
                    self.update_gains();
                }
            }
        }
        // Every frame tinted in its own colour: where frames overlap the tints add up, so the
        // overlaps stand out; the outline and number in the same colour as the list.
        for (i, tile) in self.mosaic.tiles.iter().enumerate() {
            let (Some(p), true) = (tile.placement, tile.enabled) else { continue };
            let Some(c) = outline(i, &p) else { continue };
            let col = tile_colour(i);
            painter.add(egui::Shape::convex_polygon(c.to_vec(), Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28), Stroke::NONE));
        }
        for (i, tile) in self.mosaic.tiles.iter().enumerate() {
            let (Some(p), true) = (tile.placement, tile.enabled) else { continue };
            let Some(c) = outline(i, &p) else { continue };
            let selected = self.selected == Some(i);
            let col = tile_colour(i);
            painter.add(egui::Shape::closed_line(c.to_vec(), Stroke::new(if selected { 3.0 } else { 1.5 }, col)));
            let centre = Pos2::new(c.iter().map(|p| p.x).sum::<f32>() / 4.0, c.iter().map(|p| p.y).sum::<f32>() / 4.0);
            painter.circle(centre, 13.0, Color32::from_black_alpha(190), Stroke::new(if selected { 2.5 } else { 1.5 }, col));
            painter.text(centre, egui::Align2::CENTER_CENTER, format!("{}", i + 1), egui::FontId::proportional(14.0), col);
        }
        // The rectangle kept by "crop empty borders", dashed.
        if let Some((x, y, w, h)) = self.crop {
            let r = Rect::from_min_max(to_screen([x, y]), to_screen([x + w as f32, y + h as f32]));
            let pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
            painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.5, TEXT), 8.0, 5.0));
        }
        let unplaced: Vec<String> = (0..self.mosaic.tiles.len())
            .filter(|&i| self.mosaic.tiles[i].enabled && self.mosaic.tiles[i].placement.is_none() && self.images.get(i).is_some_and(Option::is_some))
            .map(|i| (i + 1).to_string())
            .collect();
        if !unplaced.is_empty() && self.busy.is_none() {
            let text = tr!("Fuori dal mosaico: {} (non si agganciano)", "Left out: {} (do not join)", unplaced.join(", "));
            let at = rect.left_bottom() + Vec2::new(14.0, -14.0);
            let galley = painter.layout_no_wrap(text, egui::FontId::proportional(13.0), theme::WARNING);
            painter.rect_filled(
                Rect::from_min_size(at - Vec2::new(6.0, galley.size().y + 4.0), galley.size() + Vec2::new(12.0, 8.0)),
                6.0,
                Color32::from_black_alpha(200),
            );
            painter.galley(at - Vec2::new(0.0, galley.size().y), galley, theme::WARNING);
        }
        if self.drag.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
    }
}

/// Ask where and save the mosaic's description (`.psmosaic`, JSON). `Ok` also when the user
/// gives up.
fn save(mosaic: &Mosaic) -> Result<(), String> {
    let stem = mosaic.tiles.first().and_then(|t| t.path.file_stem()).and_then(|s| s.to_str()).unwrap_or(tl("mosaico"));
    let dir = mosaic.tiles.first().and_then(|t| t.path.parent().map(PathBuf::from));
    let mut dialog = crate::dialog::FileDialog::new()
        .set_title(tl("Salva mosaico"))
        .set_file_name(tr!("{stem}_mosaico.psmosaic", "{stem}_mosaic.psmosaic"))
        .add_filter(tl("Mosaico Planetary Studio"), &["psmosaic"]);
    if let Some(dir) = dir {
        dialog = dialog.set_directory(dir);
    }
    let Some(path) = dialog.save_file() else { return Ok(()) };
    let json = serde_json::to_string_pretty(mosaic).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())
}

/// A saved mosaic (`.psmosaic`).
pub fn read(path: &std::path::Path) -> Result<Mosaic, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| tr!("file di mosaico non valido: {e}", "invalid mosaic file: {e}"))
}

/// The colour of frame `i` in the list and the preview.
fn tile_colour(i: usize) -> Color32 {
    const COLOURS: [Color32; 6] = [
        Color32::from_rgb(240, 168, 72),
        Color32::from_rgb(110, 170, 250),
        Color32::from_rgb(120, 215, 140),
        Color32::from_rgb(235, 110, 160),
        Color32::from_rgb(180, 140, 245),
        Color32::from_rgb(90, 210, 215),
    ];
    COLOURS[i % COLOURS.len()]
}

#[cfg(test)]
mod tests {
    /// A `.psmosaic` saved before frames could differ in scale, or be cropped, still opens.
    #[test]
    fn older_saved_mosaics_open() {
        let json = r#"{"tiles":[{"path":"a.tif","enabled":true,"placement":{"x":0.0,"y":0.0,"angle":0.0},"gain":[1.0,1.0,1.0]},
            {"path":"b.tif","enabled":true,"placement":{"x":812.5,"y":-20.0,"angle":0.001},"gain":[1.1,1.0,0.9]}],
            "params":{"feather":60.0,"match_brightness":true,"prefer_sharp":false}}"#;
        let path = std::env::temp_dir().join(format!("ps_mosaic_test_{}.psmosaic", std::process::id()));
        std::fs::write(&path, json).unwrap();
        let mosaic = super::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let p = mosaic.tiles[1].placement.unwrap();
        assert_eq!((p.x, p.scale), (812.5, 1.0));
        assert!(!mosaic.params.crop_empty && !mosaic.params.prefer_sharp);
    }
}
