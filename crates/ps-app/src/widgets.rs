//! Small custom widgets that give the app its look: switches, segmented controls,
//! labelled sliders with reset, and the histogram.

use ps_core::tr;
use crate::theme::{self, ACCENT, BG, BORDER, SURFACE_HOVER, TEXT, TEXT_WEAK};
use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Response, RichText, Sense, Stroke, Ui, Vec2, emath};
use egui_material_icons::MaterialIcon;
use std::ops::RangeInclusive;

use theme::lerp_color;

/// iOS-style animated on/off switch. It has no text of its own: name it for screen readers
/// with `labelled_by`, or use [`toggle_row`] for a switch with its label.
pub fn toggle(ui: &mut Ui, on: &mut bool) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(30.0, 17.0), Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| egui::WidgetInfo::selected(egui::accesskit::Role::Switch, ui.is_enabled(), *on, ""));
    let t = ui.ctx().animate_bool_responsive(response.id, *on);
    let radius = rect.height() / 2.0;
    let painter = ui.painter();
    painter.rect_filled(rect, radius, lerp_color(BORDER, ACCENT, t));
    let x = egui::lerp(rect.left() + radius..=rect.right() - radius, t);
    painter.circle_filled(Pos2::new(x, rect.center().y), radius - 2.5, Color32::WHITE);
    response
}

/// A switch followed by its label, on one row. Clicking the label flips the switch too, and
/// screen readers read the label as the switch's name. The response covers both (for tooltips)
/// and reports `changed` when the switch was flipped.
pub fn toggle_row(ui: &mut Ui, on: &mut bool, label: impl Into<egui::WidgetText>) -> Response {
    ui.horizontal(|ui| {
        let switch = toggle(ui, on);
        let label = ui.add(egui::Label::new(label).sense(Sense::click()));
        let mut switch = switch.labelled_by(label.id);
        if label.clicked() {
            *on = !*on;
            switch.mark_changed();
        }
        switch | label
    })
    .inner
}

/// A pill of mutually exclusive options. Returns true if the value changed.
pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, options: &[(T, Option<MaterialIcon>, &str)]) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(BG)
        .corner_radius(CornerRadius::same(theme::radius::L))
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.spacing_mut().button_padding = Vec2::new(8.0, 3.0);
            // In a right-to-left parent the row inherits that direction; add the options in
            // reverse so they still read left to right.
            let reversed = ui.layout().main_dir() == egui::Direction::RightToLeft;
            ui.horizontal(|ui| {
                let ordered: Vec<_> = if reversed { options.iter().rev().collect() } else { options.iter().collect() };
                for &&(option, icon, label) in &ordered {
                    let selected = *value == option;
                    let color = if selected { ACCENT } else { TEXT_WEAK };
                    let text = RichText::new(label).color(color);
                    let button = match icon {
                        Some(icon) => egui::Button::new((icon.rich_text().color(color).size(theme::size::ICON_SMALL), text)),
                        None => egui::Button::new(text),
                    };
                    let button = button
                        .fill(if selected { SURFACE_HOVER } else { Color32::TRANSPARENT })
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(theme::radius::M));
                    if ui.add(button).clicked() && !selected {
                        *value = option;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// A small «?» that explains on hover: the place for descriptions that would otherwise take up
/// room in the panel.
pub fn help_icon(ui: &mut Ui, text: &str) -> Response {
    ui.add(egui::Label::new(egui_material_icons::icons::ICON_HELP.rich_text().size(theme::size::ICON_SMALL).color(TEXT_WEAK)).sense(Sense::hover()))
        .on_hover_cursor(egui::CursorIcon::Help)
        .on_hover_text(text)
}

/// A number with − and + buttons, moving by `step` and kept on the step's grid within `range`.
pub fn stepper(ui: &mut Ui, value: &mut f32, range: RangeInclusive<f32>, step: f32, prefix: &str) -> Response {
    let (lo, hi) = (*range.start(), *range.end());
    let snap = |v: f32| ((v / step).round() * step).clamp(lo, hi);
    let mut changed = false;
    let mut response = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 1.0;
            let size = Vec2::splat(ui.spacing().interact_size.y - 4.0);
            let step_button = |ui: &mut Ui, icon: MaterialIcon, enabled: bool| {
                ui.add_enabled(enabled, egui::Button::new(icon.rich_text().size(theme::size::ICON_SMALL)).frame(false).min_size(size))
            };
            if step_button(ui, egui_material_icons::icons::ICON_REMOVE, *value > lo + 1e-4).clicked() {
                *value = snap(*value - step);
                changed = true;
            }
            let drag = egui::DragValue::new(&mut *value).range(range).speed(step * 0.2).fixed_decimals(1).prefix(prefix);
            if ui.add(drag).changed() {
                *value = snap(*value);
                changed = true;
            }
            if step_button(ui, egui_material_icons::icons::ICON_ADD, *value < hi - 1e-4).clicked() {
                *value = snap(*value + step);
                changed = true;
            }
        })
        .response;
    if changed {
        response.mark_changed();
    }
    response
}

/// Frameless icon button with tooltip.
pub fn icon_button(ui: &mut Ui, icon: MaterialIcon, tooltip: &str) -> Response {
    ui.add(egui::Button::new(icon.rich_text().size(theme::size::ICON)).frame(false)).on_hover_text(tooltip)
}

/// Frameless toolbar button: icon and label, in the accent colour while its mode is on.
pub fn tool_button(ui: &mut Ui, icon: MaterialIcon, label: &str, on: bool) -> Response {
    let colour = if on { ACCENT } else { TEXT };
    // A framed button: it lights up under the pointer, like the menus beside it.
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        w.inactive.weak_bg_fill = Color32::TRANSPARENT;
        w.inactive.bg_stroke = Stroke::NONE;
        w.hovered.bg_stroke = Stroke::NONE;
        ui.add(egui::Button::new((icon.rich_text().size(theme::size::ICON).color(colour), RichText::new(label).size(theme::size::BODY).color(colour))).frame(true)).on_hover_cursor(egui::CursorIcon::PointingHand)
    })
    .inner
}

/// A floating window with the look every window of the app shares: bold title, panel fill with
/// a border, resizable, never collapsed to its title bar.
pub fn window<'a>(ctx: &egui::Context, title: &str) -> egui::Window<'a> {
    egui::Window::new(RichText::new(title).strong())
        .collapsible(false)
        .resizable(true)
        .frame(egui::Frame::window(&ctx.global_style()).fill(theme::PANEL).stroke(Stroke::new(1.0, BORDER)))
}

/// Frame radius of buttons that stand alone (primary actions, switch rows).
const BUTTON_RADIUS: u8 = theme::radius::L;

/// The one button of a view that carries out its main action: accent fill, dark text.
pub fn primary_button(icon: Option<MaterialIcon>, text: &str) -> egui::Button<'static> {
    let label = RichText::new(text).color(Color32::BLACK).strong();
    let button = match icon {
        Some(icon) => egui::Button::new((icon.rich_text().color(Color32::BLACK), label)),
        None => egui::Button::new(label),
    };
    button.fill(ACCENT).corner_radius(CornerRadius::same(BUTTON_RADIUS))
}

/// Text of a section heading in capitals ("AVANZATE", "OGGETTO"…).
pub fn caps(text: &str) -> RichText {
    RichText::new(text).size(theme::size::SMALL).strong().extra_letter_spacing(0.8).color(TEXT_WEAK)
}

/// Text of the title of a group of controls inside a card ("Curva", "Livelli"…).
pub fn subheading(text: impl Into<String>) -> RichText {
    RichText::new(text).size(theme::size::SMALL).strong().color(TEXT_WEAK)
}

/// A grey note, wrapped and shown in full (`panels::hint` keeps only the first sentence).
pub fn note(ui: &mut Ui, text: &str) -> Response {
    ui.add(egui::Label::new(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK)).wrap())
}

/// One row: label, slider, editable value and a reset button, shown when the value differs
/// from `default` (double-clicking the slider resets too).
pub struct ParamSlider<'a, N: emath::Numeric> {
    label: &'a str,
    value: &'a mut N,
    range: RangeInclusive<N>,
    default: N,
    decimals: usize,
    logarithmic: bool,
    suffix: &'a str,
    help: Option<&'a str>,
}

impl<'a, N: emath::Numeric> ParamSlider<'a, N> {
    pub fn new(label: &'a str, value: &'a mut N, range: RangeInclusive<N>, default: N) -> Self {
        Self { label, value, range, default, decimals: 2, logarithmic: false, suffix: "", help: None }
    }

    pub fn decimals(mut self, decimals: usize) -> Self {
        self.decimals = decimals;
        self
    }

    pub fn logarithmic(mut self) -> Self {
        self.logarithmic = true;
        self
    }

    pub fn suffix(mut self, suffix: &'a str) -> Self {
        self.suffix = suffix;
        self
    }

    pub fn help(mut self, help: &'a str) -> Self {
        self.help = Some(help);
        self
    }

    /// Returns true if the value changed.
    pub fn show(self, ui: &mut Ui) -> bool {
        const VALUE_W: f32 = 64.0;
        const RESET_W: f32 = 16.0;
        let mut changed = false;
        let modified = self.value.to_f64() != self.default.to_f64();
        ui.horizontal(|ui| {
            let label_w = (ui.available_width() * 0.34).min(120.0);
            let row_h = ui.spacing().interact_size.y;
            ui.allocate_ui_with_layout(Vec2::new(label_w, row_h), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.set_width(label_w);
                let text = RichText::new(self.label).color(if modified { TEXT } else { TEXT_WEAK });
                let label = ui.add(egui::Label::new(text).truncate());
                if let Some(help) = self.help {
                    label.on_hover_text(help);
                }
            });
            // Leave a few points of slack: in a resizable panel, content even 1 pt wider than
            // the panel makes it grow every frame.
            ui.spacing_mut().slider_width = (ui.available_width() - VALUE_W - RESET_W - 3.0 * ui.spacing().item_spacing.x - 6.0).max(40.0);
            let mut slider = egui::Slider::new(&mut *self.value, self.range.clone()).show_value(false);
            if self.logarithmic {
                slider = slider.logarithmic(true).smallest_positive(1e-4);
            }
            let response = ui.add(slider);
            changed |= response.changed();
            // The slider only senses drags, so its own response never reports a double click:
            // read it from the pointer while it is over the slider.
            if response.hovered() && ui.input(|i| i.pointer.button_double_clicked(egui::PointerButton::Primary)) {
                *self.value = self.default;
                changed = true;
            }
            let speed = (self.range.end().to_f64() - self.range.start().to_f64()) / 300.0;
            let drag = egui::DragValue::new(self.value).range(self.range).speed(speed).fixed_decimals(self.decimals).suffix(self.suffix);
            changed |= ui.add_sized([VALUE_W, row_h - 4.0], drag).changed();
            // The space is always taken, so rows don't shift when the button appears.
            let (rect, response) = ui.allocate_exact_size(Vec2::new(RESET_W, row_h), if modified { Sense::click() } else { Sense::hover() });
            if modified {
                let icon = egui_material_icons::icons::ICON_RESTART_ALT;
                let color = if response.hovered() { ACCENT } else { TEXT_WEAK };
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, icon.codepoint, egui::FontId::new(14.0, icon.font_family()), color);
                if response.on_hover_text(tr!("Ripristina ({})", "Reset ({})", fmt_default(self.default.to_f64(), self.decimals))).clicked() {
                    *self.value = self.default;
                    changed = true;
                }
            }
        });
        changed
    }
}

/// A value for reading: with the decimal comma in Italian, the point in English.
pub(crate) fn fmt_default(v: f64, decimals: usize) -> String {
    let text = format!("{v:.decimals$}");
    if ps_core::i18n::is_en() { text } else { text.replace('.', ",") }
}

/// How the large histograms (levels, curves) are drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HistogramMode {
    /// Luminance, in grey.
    Luminance,
    /// Red, green and blue, overlaid.
    #[default]
    Rgb,
}

const BINS: usize = 256;

/// Per-channel 256-bin histogram (`channels`, each bin normalised to 0‥1, for the small one) and
/// the raw counts, per channel and of the luminance, that the large one redraws and remaps.
#[derive(Clone, Default)]
pub struct Histogram {
    pub channels: Vec<Vec<f32>>,
    counts: Vec<Vec<f32>>,
    luma: Vec<f32>,
}

/// √count scaled to the tallest bin away from the ends (the black sky and clipped highlights
/// would dwarf everything else).
fn normalised(series: &[&Vec<f32>]) -> Vec<Vec<f32>> {
    let max = series.iter().flat_map(|c| c[1..BINS - 1].iter().copied()).fold(1.0, f32::max).sqrt();
    series.iter().map(|c| c.iter().map(|v| (v.sqrt() / max).min(1.0)).collect()).collect()
}

impl Histogram {
    pub fn compute(img: &ps_core::Image) -> Self {
        // A strided sample keeps this under a few ms even on 50 MP images.
        let n = img.width() * img.height();
        let stride = n.div_ceil(1 << 20).max(1);
        let bin = |v: f32| (v.clamp(0.0, 1.0) * (BINS - 1) as f32) as usize;
        // Conteggi interi in parallelo: con al più 2^20 campioni sono esatti anche in f32,
        // quindi uguali a quelli contati in serie.
        let count = |value: &(dyn Fn(usize) -> f32 + Sync)| -> Vec<f32> {
            use rayon::prelude::*;
            (0..n.div_ceil(stride))
                .into_par_iter()
                .fold(
                    || vec![0u32; BINS],
                    |mut bins, j| {
                        bins[bin(value(j * stride))] += 1;
                        bins
                    },
                )
                .reduce(
                    || vec![0u32; BINS],
                    |mut a, b| {
                        a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                        a
                    },
                )
                .into_iter()
                .map(|c| c as f32)
                .collect()
        };
        let counts: Vec<Vec<f32>> = img.channels().iter().map(|plane| count(&|i| plane[i])).collect();
        let luma = match img.channels() {
            [r, g, b] => count(&|i| ps_core::color::luma([r[i], g[i], b[i]])),
            _ => counts[0].clone(),
        };
        Self::from_counts(counts, luma)
    }

    /// Se i conteggi sono quelli del conteggio seriale di prima (test di confronto).
    #[cfg(test)]
    pub fn same_as_serial(&self, img: &ps_core::Image) -> bool {
        let t = std::time::Instant::now();
        let fresh = Self::compute(img);
        let fast = t.elapsed();
        let t = std::time::Instant::now();
        let stride = (img.width() * img.height()).div_ceil(1 << 20).max(1);
        let bin = |v: f32| (v.clamp(0.0, 1.0) * (BINS - 1) as f32) as usize;
        let counts: Vec<Vec<f32>> = img
            .channels()
            .iter()
            .map(|plane| {
                let mut bins = vec![0.0f32; BINS];
                for &v in plane.iter().step_by(stride) {
                    bins[bin(v)] += 1.0;
                }
                bins
            })
            .collect();
        let mut luma = vec![0.0f32; BINS];
        match img.channels() {
            [r, g, b] => {
                for i in (0..r.len()).step_by(stride) {
                    luma[bin(ps_core::color::luma([r[i], g[i], b[i]]))] += 1.0;
                }
            }
            _ => luma.clone_from(&counts[0]),
        }
        eprintln!("Histogram::compute {}×{}: {fast:?} (prima {:?})", img.width(), img.height(), t.elapsed());
        fresh.counts == counts && fresh.luma == luma && self.counts == counts && self.luma == luma
    }

    fn from_counts(counts: Vec<Vec<f32>>, luma: Vec<f32>) -> Self {
        let channels = normalised(&counts.iter().collect::<Vec<_>>());
        Self { channels, counts, luma }
    }

    /// The histogram after passing every value through `map(channel, v)` (`None` for the
    /// luminance and for mono images): how it will look once an adjustment is applied, without
    /// waiting for the image to be processed.
    pub fn mapped(&self, map: impl Fn(Option<usize>, f32) -> f32) -> Histogram {
        let colour = self.counts.len() == 3;
        let remap = |series: &[f32], channel: Option<usize>| {
            let mut out = vec![0.0f32; BINS];
            for (i, &n) in series.iter().enumerate() {
                if n > 0.0 {
                    let v = map(channel, i as f32 / (BINS - 1) as f32);
                    out[(v.clamp(0.0, 1.0) * (BINS - 1) as f32).round() as usize] += n;
                }
            }
            out
        };
        let counts = self.counts.iter().enumerate().map(|(c, series)| remap(series, colour.then_some(c))).collect();
        Self::from_counts(counts, remap(&self.luma, None))
    }

    /// Share of the pixels at pure black and at pure white (luminance).
    pub fn clipped(&self) -> (f32, f32) {
        let total: f32 = self.luma.iter().sum::<f32>().max(1.0);
        (self.luma.first().copied().unwrap_or(0.0) / total, self.luma.last().copied().unwrap_or(0.0) / total)
    }

    /// The small histogram under the panel.
    pub fn show(&self, ui: &mut Ui) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 84.0), Sense::hover());
        let painter = ui.painter_at(rect);
        frame(&painter, rect);
        let colors: &[Color32] = match self.channels.len() {
            3 => &theme::HISTOGRAM_CHANNELS,
            _ => &[theme::HISTOGRAM_LUMA],
        };
        for (bins, &color) in self.channels.iter().zip(colors) {
            bars(&painter, rect.shrink(4.0), bins, color);
        }
    }

    /// The large histogram of the levels card. `ghost`: the histogram before the adjustment,
    /// drawn faintly behind; `channel`: draw only that channel. Below it, how much of the image
    /// is pushed to pure black and pure white.
    pub fn show_large(&self, ui: &mut Ui, mode: HistogramMode, ghost: Option<&Histogram>, channel: Option<usize>) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 150.0), Sense::hover());
        let painter = ui.painter_at(rect);
        frame(&painter, rect);
        self.paint(&painter, rect.shrink(4.0), mode, ghost, channel, 1.0);
        self.clip_labels(ui);
    }

    /// Bars of this histogram over the outline of `ghost`, on the same scale so the change is a
    /// true comparison. `alpha` dims both (behind a curve).
    fn paint(&self, painter: &egui::Painter, inner: Rect, mode: HistogramMode, ghost: Option<&Histogram>, channel: Option<usize>, alpha: f32) {
        let series = |h: &Histogram| -> Vec<(Vec<f32>, Color32)> {
            match (channel.filter(|_| h.counts.len() == 3), mode, h.counts.len()) {
                (Some(c), _, _) => vec![(h.counts[c].clone(), theme::HISTOGRAM_CHANNELS[c])],
                (None, HistogramMode::Rgb, 3) => h.counts.iter().cloned().zip(theme::HISTOGRAM_CHANNELS).collect(),
                _ => vec![(h.luma.clone(), theme::HISTOGRAM_LUMA)],
            }
        };
        let now = series(self);
        let before = ghost.map(series).unwrap_or_default();
        let all: Vec<&Vec<f32>> = now.iter().chain(&before).map(|(s, _)| s).collect();
        let scaled = normalised(&all);
        let (now_scaled, before_scaled) = scaled.split_at(now.len());
        for (bins, (_, colour)) in before_scaled.iter().zip(&before) {
            outline(painter, inner, bins, colour.gamma_multiply(0.5 * alpha));
        }
        for (bins, (_, colour)) in now_scaled.iter().zip(&now) {
            bars(painter, inner, bins, colour.gamma_multiply(alpha));
        }
    }

    /// How much of the image is at pure black and pure white.
    fn clip_labels(&self, ui: &mut Ui) {
        let (black, white) = self.clipped();
        let label = |frac: f32| if frac >= 0.001 { format!("{:.1} %", frac * 100.0) } else { "0 %".into() };
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr!("neri pieni {}", "solid blacks {}", label(black))).size(theme::size::SMALL).color(TEXT_WEAK));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(tr!("bianchi pieni {}", "solid whites {}", label(white))).size(theme::size::SMALL).color(TEXT_WEAK));
            });
        });
    }
}

/// The histogram drawn behind a curve: as the image will look (`now`), over how it is
/// (`before`).
pub struct Backdrop<'a> {
    pub now: &'a Histogram,
    pub before: &'a Histogram,
    pub mode: HistogramMode,
    pub channel: Option<usize>,
}


fn frame(painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, CornerRadius::same(theme::RADIUS), BG);
    for q in 1..4 {
        let x = rect.left() + rect.width() * q as f32 / 4.0;
        painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, Color32::from_white_alpha(8)));
    }
}

fn bars(painter: &egui::Painter, inner: Rect, bins: &[f32], color: Color32) {
    let dx = inner.width() / bins.len() as f32;
    for (i, &v) in bins.iter().enumerate() {
        if v > 0.0 {
            let x = inner.left() + i as f32 * dx;
            painter.rect_filled(Rect::from_min_max(Pos2::new(x, inner.bottom() - v * inner.height()), Pos2::new(x + dx.max(1.0), inner.bottom())), 0.0, color);
        }
    }
}

fn outline(painter: &egui::Painter, inner: Rect, bins: &[f32], color: Color32) {
    let dx = inner.width() / bins.len() as f32;
    let points: Vec<Pos2> = bins.iter().enumerate().map(|(i, &v)| Pos2::new(inner.left() + (i as f32 + 0.5) * dx, inner.bottom() - v * inner.height())).collect();
    painter.add(egui::Shape::line(points, Stroke::new(1.0, color)));
}

/// Tone-curve editor: click to add a point, drag to move it, double-click to remove it.
/// The end points move only vertically. `backdrop`: the histogram drawn behind it, with the
/// black/white clipping below. Returns true if the curve changed.
/// `colour`: of the curve (the accent for the master curve, the channel's otherwise).
pub fn curve_editor(ui: &mut Ui, points: &mut Vec<[f32; 2]>, backdrop: Option<Backdrop>, colour: Color32) -> bool {
    const HIT: f32 = 9.0;
    let height = if backdrop.is_some() { ui.available_width().min(380.0) * 0.8 } else { ui.available_width().min(260.0) * 0.75 };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::click_and_drag());
    let plot = rect.shrink(6.0);
    let to_screen = |p: [f32; 2]| Pos2::new(plot.left() + p[0] * plot.width(), plot.bottom() - p[1] * plot.height());
    let to_curve = |s: Pos2| [((s.x - plot.left()) / plot.width()).clamp(0.0, 1.0), ((plot.bottom() - s.y) / plot.height()).clamp(0.0, 1.0)];
    let drag_id = response.id.with("dragging");
    let mut changed = false;

    let nearest = |pos: Pos2, points: &[[f32; 2]]| {
        points.iter().enumerate().map(|(i, &p)| (i, to_screen(p).distance(pos))).filter(|(_, d)| *d < HIT).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    };

    if response.drag_started()
        && let Some(pos) = ui.input(|i| i.pointer.press_origin())
    {
        let index = nearest(pos, points).unwrap_or_else(|| {
            points.push(to_curve(pos));
            points.sort_by(|a, b| a[0].total_cmp(&b[0]));
            changed = true;
            points.iter().position(|p| *p == to_curve(pos)).unwrap_or(0)
        });
        ui.data_mut(|d| d.insert_temp(drag_id, index));
    }
    if response.dragged()
        && let (Some(index), Some(pos)) = (ui.data(|d| d.get_temp::<usize>(drag_id)), response.interact_pointer_pos())
        && index < points.len()
    {
        let mut p = to_curve(pos);
        let last = points.len() - 1;
        p[0] = match index {
            0 => 0.0,
            i if i == last => 1.0,
            i => p[0].clamp(points[i - 1][0] + 0.01, points[i + 1][0] - 0.01),
        };
        if points[index] != p {
            points[index] = p;
            changed = true;
        }
    }
    if response.drag_stopped() {
        ui.data_mut(|d| d.remove::<usize>(drag_id));
    }
    if response.clicked()
        && let Some(pos) = response.interact_pointer_pos()
        && nearest(pos, points).is_none()
    {
        points.push(to_curve(pos));
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        changed = true;
    }
    if response.double_clicked()
        && let Some(pos) = response.interact_pointer_pos()
        && let Some(i) = nearest(pos, points)
        && i != 0
        && i != points.len() - 1
    {
        points.remove(i);
        changed = true;
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(theme::RADIUS), BG);
    let grid = Stroke::new(1.0, Color32::from_white_alpha(10));
    for k in 1..4 {
        let t = k as f32 / 4.0;
        painter.line_segment([Pos2::new(plot.left() + t * plot.width(), plot.top()), Pos2::new(plot.left() + t * plot.width(), plot.bottom())], grid);
        painter.line_segment([Pos2::new(plot.left(), plot.top() + t * plot.height()), Pos2::new(plot.right(), plot.top() + t * plot.height())], grid);
    }
    if let Some(b) = &backdrop {
        b.now.paint(&painter, plot, b.mode, Some(b.before), b.channel, 0.45);
    }
    painter.line_segment([plot.left_bottom(), plot.right_top()], Stroke::new(1.0, Color32::from_white_alpha(25)));
    let lut = ps_core::adjust::curve_lut(points);
    let line: Vec<Pos2> = (0..=64).map(|k| k as f32 / 64.0).map(|x| to_screen([x, ps_core::adjust::lookup(&lut, x)])).collect();
    painter.add(egui::Shape::line(line, Stroke::new(2.0, colour)));
    for &p in points.iter() {
        painter.circle_filled(to_screen(p), 4.5, colour);
        painter.circle_stroke(to_screen(p), 4.5, Stroke::new(1.0, Color32::BLACK));
    }
    if let Some(b) = &backdrop {
        b.now.clip_labels(ui);
    }
    changed
}
