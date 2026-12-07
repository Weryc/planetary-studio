//! «Qual è lo stack migliore?»: several stacks of one evening, measured one after the other in
//! the background and listed from the sharpest, with a 0–1 score relative to the group, a
//! thumbnail, the name and the time. A click opens the one chosen as a normal image. The
//! measure is `ps_core::best` (the derotation's, for Jupiter, Saturn and Mars).

use crate::instrument::CaptureState;
use crate::theme::{self, TEXT, TEXT_WEAK};
use crate::widgets::caps;
use eframe::egui::{self, ColorImage, RichText, TextureHandle, Vec2};
use egui_material_icons::icons::*;
use ps_core::best::{self, Measured, Verdict};
use ps_core::capture::{Body, Moment};
use ps_core::i18n::tl;
use ps_core::tr;
use ps_core::Image;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

/// Side of the thumbnail kept for each stack (shown smaller in the list, whole on hover).
const THUMB: usize = 240;
/// Side of the thumbnail in the list.
const ROW_THUMB: f32 = 56.0;
/// Scores closer than this to the best are «as sharp as the best».
pub const TIE: f32 = 0.03;

/// One stack of the list.
struct Row {
    path: PathBuf,
    name: String,
    time: Option<Moment>,
    measured: Option<Measured>,
    error: Option<String>,
    thumb: Option<TextureHandle>,
}

enum Msg {
    Body(Option<Body>),
    Measured { index: usize, result: Result<(Measured, ColorImage), String> },
    Finished,
}

#[derive(Default)]
pub struct BestEditor {
    pub open: bool,
    rows: Vec<Row>,
    body: Option<Body>,
    running: bool,
    rx: Option<Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    /// A word about the last folder chosen.
    note: Option<String>,
}

/// The readable images directly inside `dir`, by name.
pub fn images_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && readable(p)).collect())
        .unwrap_or_default();
    files.sort();
    files
}

fn readable(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    !name.starts_with('.') && path.extension().and_then(|e| e.to_str()).is_some_and(|e| ps_io::READ_EXTENSIONS.iter().any(|r| r.eq_ignore_ascii_case(e)))
}

/// A thumbnail stretched to its own highlights (raw stacks are often dark).
fn thumbnail(img: &Image) -> ColorImage {
    let f = img.width().max(img.height()).div_ceil(THUMB).max(1);
    let small = if f > 1 { img.downscaled(f) } else { img.clone() };
    let mut values: Vec<f32> = small.channels().iter().flat_map(|c| c.iter().step_by(5).copied()).collect();
    let k = ((values.len() as f32 * 0.999) as usize).min(values.len().saturating_sub(1));
    let peak = if values.is_empty() { 1.0 } else { *values.select_nth_unstable_by(k, f32::total_cmp).1 };
    let gain = if peak > 1e-6 { 1.0 / peak } else { 1.0 };
    let scaled = Image::new(small.width(), small.height(), small.channels().iter().map(|c| c.iter().map(|v| (v * gain).min(1.0)).collect()).collect(), 16);
    crate::worker::display_image(&scaled, THUMB)
}

/// "20:09 UT", with the date when the stacks are not all of one day.
fn time_label(t: &Moment, with_date: bool) -> String {
    if with_date { format!("{:04}-{:02}-{:02} {:02}:{:02} UT", t.year, t.month, t.day, t.hour, t.minute) } else { format!("{:02}:{:02} UT", t.hour, t.minute) }
}

impl BestEditor {
    /// Measure `paths` in the background. `body` is the subject if already known (else from the
    /// names, then from the first image's pixels).
    pub fn start(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>, body: Option<Body>) {
        self.cancel.store(true, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        let rows = paths
            .iter()
            .map(|p| Row { path: p.clone(), name: p.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string(), time: CaptureState::read(p).info.time, measured: None, error: None, thumb: None })
            .collect();
        let body = body.or_else(|| crate::derotation_ui::named_body(&paths));
        let (tx, rx) = channel();
        *self = Self { open: true, rows, body, running: true, rx: Some(rx), cancel: Arc::clone(&cancel), note: None };
        let ctx = ctx.clone();
        let times: Vec<Option<Moment>> = self.rows.iter().map(|r| r.time).collect();
        std::thread::spawn(move || {
            let (mut body, mut asked) = (body, false);
            for (index, path) in paths.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let result = ps_io::load(path).map_err(|e| e.to_string()).map(|img| {
                    if body.is_none() && !asked {
                        asked = true;
                        body = crate::derotation_ui::body_from_pixels(&img);
                        tx.send(Msg::Body(body)).ok();
                    }
                    (best::measure(&img, body, times[index]), thumbnail(&img))
                });
                tx.send(Msg::Measured { index, result }).ok();
                ctx.request_repaint();
            }
            tx.send(Msg::Finished).ok();
            ctx.request_repaint();
        });
    }

    /// Something runs in the background (for the tests).
    #[allow(dead_code)]
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Take what the thread reported.
    pub fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.rx else { return };
        while let Ok(msg) = rx.try_recv() {
            match msg {
                Msg::Body(b) => self.body = b,
                Msg::Measured { index, result } => {
                    let row = &mut self.rows[index];
                    match result {
                        Ok((m, thumb)) => {
                            row.measured = Some(m);
                            row.thumb = Some(ctx.load_texture(format!("best-stack-{index}"), thumb, egui::TextureOptions::LINEAR));
                        }
                        Err(e) => row.error = Some(e),
                    }
                }
                Msg::Finished => self.running = false,
            }
        }
    }

    /// The verdict on every measured stack, in the order of the rows (`None` while unmeasured
    /// or unreadable).
    fn verdicts(&self) -> Vec<Option<Verdict>> {
        let measured: Vec<(usize, Measured)> = self.rows.iter().enumerate().filter_map(|(i, r)| r.measured.map(|m| (i, m))).collect();
        let judged = best::rank(&measured.iter().map(|m| m.1).collect::<Vec<_>>());
        let mut out = vec![None; self.rows.len()];
        for ((i, _), v) in measured.iter().zip(judged) {
            out[*i] = Some(v);
        }
        out
    }

    /// The rows from the sharpest: then those apart, those not measured yet, those unreadable.
    #[allow(dead_code)] // also used by the tests
    pub fn ranked(&self) -> Vec<(PathBuf, Option<f32>)> {
        let verdicts = self.verdicts();
        self.order(&verdicts).into_iter().map(|i| (self.rows[i].path.clone(), verdicts[i].and_then(Verdict::score))).collect()
    }

    fn order(&self, verdicts: &[Option<Verdict>]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.rows.len()).collect();
        let key = |i: usize| match (verdicts[i], &self.rows[i].error) {
            (Some(Verdict::Score(s)), _) => s,
            (Some(Verdict::Apart(_)), _) => -1.0,
            (None, None) => -2.0,
            (None, Some(_)) => -3.0,
        };
        idx.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        idx
    }

    fn stop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.running = false;
    }

    /// The window. Returns the stack to open.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<PathBuf> {
        if !self.open {
            return None;
        }
        self.poll(ctx);
        let mut chosen = None;
        let mut folder = false;
        let mut open = self.open;
        let verdicts = self.verdicts();
        let order = self.order(&verdicts);
        let done = self.rows.iter().filter(|r| r.measured.is_some() || r.error.is_some()).count();
        // Which measure ranked them: the derotation's only if every stack compared has its globe.
        let compared: Vec<&Measured> = self.rows.iter().zip(&verdicts).filter(|(_, v)| v.and_then(Verdict::score).is_some()).filter_map(|(r, _)| r.measured.as_ref()).collect();
        let on_globe = !compared.is_empty() && compared.iter().all(|m| m.globe.is_some());
        let days: std::collections::HashSet<(i32, u32, u32)> = self.rows.iter().filter_map(|r| r.time.map(|t| (t.year, t.month, t.day))).collect();
        crate::widgets::window(ctx, tl("Qual è lo stack migliore?")).open(&mut open).default_width(520.0).default_height(560.0).show(ctx, |ui| {
            ui.horizontal(|ui| {
                let subject = self.body.map_or(String::new(), |b| format!(" · {}", b.label()));
                ui.label(RichText::new(tr!("{} stack{}", "{} stacks{}", self.rows.len(), subject)).color(TEXT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button((ICON_FOLDER_OPEN.rich_text(), tl("Scegli una cartella…"))).on_hover_text(tl("Confronta tutte le immagini di una cartella")).clicked() {
                        folder = true;
                    }
                });
            });
            ui.label(
                RichText::new(if on_globe {
                    tl("Nitidezza come la pesa la derotazione: dettaglio fine sul globo sopra il rumore, a parità di luminosità. 1 = il più nitido del gruppo.")
                } else {
                    tl("Nitidezza: dettaglio fine sopra il rumore, a parità di luminosità. 1 = il più nitido del gruppo.")
                })
                .small()
                .color(TEXT_WEAK),
            );
            if let Some(note) = &self.note {
                ui.label(RichText::new(note).small().color(theme::WARNING));
            }
            ui.add_space(theme::space::S);
            if self.running {
                ui.horizontal(|ui| {
                    ui.add(egui::ProgressBar::new(done as f32 / self.rows.len().max(1) as f32).text(tr!("Misura {} / {}", "Measuring {} / {}", done, self.rows.len())).desired_width(ui.available_width() - 90.0));
                    if ui.button(tl("Interrompi")).clicked() {
                        self.stop();
                    }
                });
                ctx.request_repaint_after(std::time::Duration::from_millis(250));
            }
            ui.add_space(theme::space::XS);
            ui.label(caps(tl("DAL PIÙ NITIDO")));
            // Many stacks scroll inside the window: it must stay on screen with its note below.
            let max_list = (ctx.content_rect().height() - 300.0).max(180.0);
            egui::ScrollArea::vertical().id_salt("best-stacks").auto_shrink([false, true]).max_height(max_list).show(ui, |ui| {
                let mut place = 0;
                for &i in &order {
                    let row = &self.rows[i];
                    let verdict = verdicts[i];
                    if matches!(verdict, Some(Verdict::Score(_))) {
                        place += 1;
                    }
                    let response = ui
                        .horizontal(|ui| {
                            ui.set_min_height(ROW_THUMB + 4.0);
                            let rank = if matches!(verdict, Some(Verdict::Score(_))) { format!("{place}.") } else { "–".into() };
                            ui.add_sized(Vec2::new(24.0, ROW_THUMB), egui::Label::new(RichText::new(rank).color(TEXT_WEAK)));
                            let (rect, _) = ui.allocate_exact_size(Vec2::splat(ROW_THUMB), egui::Sense::hover());
                            ui.painter().rect_filled(rect, egui::CornerRadius::same(theme::radius::S), egui::Color32::BLACK);
                            if let Some(t) = &row.thumb {
                                let [w, h] = t.size().map(|v| v as f32);
                                let k = (ROW_THUMB / w.max(1.0)).min(ROW_THUMB / h.max(1.0));
                                let r = egui::Rect::from_center_size(rect.center(), Vec2::new(w * k, h * k));
                                ui.painter().image(t.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                            }
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.add(egui::Label::new(RichText::new(&row.name).color(TEXT)).truncate());
                                let when = row.time.map_or_else(|| tl("ora non nota").to_string(), |t| time_label(&t, days.len() > 1));
                                ui.label(RichText::new(when).small().color(TEXT_WEAK));
                                match (verdict, &row.error) {
                                    (Some(Verdict::Score(s)), _) => {
                                        ui.horizontal(|ui| {
                                            ui.add(egui::ProgressBar::new(s).desired_width(120.0).desired_height(8.0).fill(if s >= 1.0 - TIE { theme::ACCENT } else { theme::ACCENT_DIM }));
                                            ui.label(RichText::new(format!("{s:.2}")).small().strong().color(TEXT));
                                            if s >= 1.0 - TIE && place > 1 {
                                                ui.label(RichText::new(tl("come il migliore")).small().color(TEXT_WEAK));
                                            }
                                        });
                                    }
                                    (Some(Verdict::Apart(a)), _) => {
                                        ui.label(RichText::new(a.reason()).small().color(theme::WARNING));
                                    }
                                    (None, Some(e)) => {
                                        ui.label(RichText::new(tr!("non si apre: {e}", "cannot be opened: {e}")).small().color(theme::DANGER));
                                    }
                                    (None, None) => {
                                        ui.label(RichText::new(tl("in attesa…")).small().color(TEXT_WEAK));
                                    }
                                }
                            });
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add_enabled(row.error.is_none(), egui::Button::new(tl("Apri"))).on_hover_text(tl("Apri questo stack come immagine da elaborare")).clicked() {
                                    chosen = Some(row.path.clone());
                                }
                            });
                        })
                        .response;
                    let response = ui.interact(response.rect, egui::Id::unique(("best-row", i)), egui::Sense::click());
                    if let Some(t) = &row.thumb {
                        response.clone().on_hover_ui(|ui| {
                            ui.label(RichText::new(&row.name).small());
                            ui.image((t.id(), t.size_vec2()));
                        });
                    }
                    if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() && row.error.is_none() {
                        chosen = Some(row.path.clone());
                    }
                    ui.separator();
                }
            });
            if !self.running {
                ui.label(RichText::new(tr!("Differenze sotto {:.2} non contano: quegli stack sono nitidi uguali.", "Differences under {:.2} do not count: those stacks are equally sharp.", TIE)).small().color(TEXT_WEAK));
            }
        });
        if folder
            && let Some(dir) = crate::dialog::FileDialog::new().set_title(tl("Cartella con gli stack")).pick_folder()
        {
            let files = images_in(&dir);
            if files.is_empty() {
                self.note = Some(tr!("Nessuna immagine in {}", "No images in {}", dir.display()));
            } else {
                self.start(ctx, files, None);
            }
        }
        if !open {
            self.stop();
        }
        self.open &= open;
        if chosen.is_some() {
            self.stop();
            self.open = false;
        }
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_listing_keeps_images_only() {
        let dir = std::env::temp_dir().join(format!("ps-best-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("elaborate")).unwrap();
        for f in ["b.tif", "a.FITS", "note.txt", ".nascosto.tif", "log.as3"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let names: Vec<String> = images_in(&dir).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["a.FITS", "b.tif"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn times_show_the_date_only_across_days() {
        let t = ps_core::capture::from_name("2026-08-29-2009_9-U-RGB-Jup").time.unwrap();
        assert_eq!(time_label(&t, false), "20:09 UT");
        assert_eq!(time_label(&t, true), "2026-08-29 20:09 UT");
    }
    /// A banded disk on a dark sky, blurred by `blur` px.
    fn stack(blur: usize) -> Image {
        let side = 200;
        let mut plane: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32 - 100.0, (i / side) as f32 - 100.0);
                if x.hypot(y) < 70.0 { 0.5 + 0.15 * (y * 0.5).sin() + 0.08 * (x * 0.8 + y * 0.4).sin() } else { 0.02 }
            })
            .collect();
        for _ in 0..blur {
            let p = plane.clone();
            for y in 1..side - 1 {
                for x in 1..side - 1 {
                    let i = y * side + x;
                    plane[i] = (p[i] * 4.0 + p[i - 1] + p[i + 1] + p[i - side] + p[i + side]) / 8.0;
                }
            }
        }
        Image::new(side, side, vec![plane.clone(), plane.clone(), plane], 16)
    }

    #[test]
    fn the_sharpest_stack_comes_first_and_unreadable_files_last() {
        let dir = std::env::temp_dir().join(format!("ps-best-run-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files: Vec<PathBuf> = ["soft.tif", "sharp.tif", "medium.tif"].iter().map(|n| dir.join(n)).collect();
        for (f, blur) in files.iter().zip([8, 0, 3]) {
            ps_io::save(f, &stack(blur)).unwrap();
        }
        let broken = dir.join("broken.tif");
        std::fs::write(&broken, b"not an image").unwrap();
        let ctx = egui::Context::default();
        let mut editor = BestEditor::default();
        let mut all = files.clone();
        all.push(broken.clone());
        editor.start(&ctx, all, None);
        let start = std::time::Instant::now();
        while editor.is_running() && start.elapsed().as_secs() < 60 {
            editor.poll(&ctx);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let ranked = editor.ranked();
        let names: Vec<String> = ranked.iter().map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["sharp.tif", "medium.tif", "soft.tif", "broken.tif"]);
        assert_eq!(ranked[0].1, Some(1.0));
        assert!(ranked[1].1.unwrap() < 1.0 && ranked[2].1.unwrap() < ranked[1].1.unwrap());
        assert_eq!(ranked[3].1, None);
        std::fs::remove_dir_all(&dir).ok();
    }
}
