//! The right-hand panel: image type, then one collapsible card per module. Each card shows
//! the few controls that matter; everything else lives under a collapsed "Avanzate" section.

use ps_core::i18n::tl;
use ps_core::tr;
use crate::prefs::{Group, stage_icon};
use crate::theme::{self, ACCENT, ACCENT_DIM, BG, BORDER, SUCCESS, SURFACE_HOVER, TEXT, TEXT_WEAK, WARNING};
use std::collections::HashMap;
use crate::naming::NameKeyword;
use crate::widgets::{Backdrop, Histogram, HistogramMode, ParamSlider, caps, curve_editor, icon_button, note, primary_button, segmented, subheading, toggle, toggle_row};
use eframe::egui::{self, Color32, CornerRadius, RichText, Sense, Stroke, TextureHandle, TextureOptions, Ui, Vec2};
use egui_material_icons::MaterialIcon;
use egui_material_icons::icons::*;
use ps_core::adjust::{ColorParams, MineralParams};
use ps_core::align::AlignParams;
use ps_core::analysis::{Analysis, Confidence, ImageKind};
use ps_core::preset::AutoStrength;
use ps_core::bxt::BxtParams;
use ps_core::capture::Body;
use ps_core::color::ColorMode;
use ps_core::deconv::{DeconvAlgorithm, DeconvParams, DeconvReport};
use ps_core::dering::DeringParams;
use ps_core::enhance::{ContrastParams, NoiseMethod, NoiseParams, ToneParams};
use ps_core::mask::{AutoRegion, MaskShape};
use ps_core::pipeline::{Layer, LayerRole, Stage, StageTiming};
use ps_core::psf::{Kernel2D, Psf};
use ps_core::smart::{SmartCurve, SmartParams, SmartView};
use ps_core::wavelet::{MAX_LAYERS, ScaleMode, ThresholdMode, WaveletKernel, WaveletLayer, WaveletParams};

pub fn format_duration(d: std::time::Duration) -> String {
    let ms = d.as_secs_f64() * 1e3;
    if ms < 1000.0 { format!("{ms:.0} ms") } else { format!("{:.2} s", ms / 1e3) }
}

/// A grey hint of one sentence; anything after it is shown on hover, so cards stay short.
pub fn hint(ui: &mut Ui, text: &str) {
    let (first, rest) = match text.find(". ").or_else(|| text.find(": ")) {
        Some(i) if i + 2 < text.len() => (&text[..=i], Some(text)),
        _ => (text, None),
    };
    let label = ui.add(egui::Label::new(RichText::new(first).size(theme::size::SMALL).color(TEXT_WEAK)).wrap());
    if let Some(full) = rest {
        label.on_hover_text(full);
    }
}

/// Requests from the panel that the app carries out.
pub enum PanelAction {
    SelectSubject(Subject),
    /// The automatic amounts back to the starting point (the automatic switch turned off).
    RemoveAuto,
    /// Show the PSF shapes and algorithms side by side.
    CompareDeconvolution,
    /// Every automatic setting, simple ones included.
    AutoAll,
    /// Automatic settings for one module.
    AutoModule(Stage),
    /// A module's settings back to the starting point.
    ResetModule(Stage),
    /// Drop every setting the analysis chose and go back to nothing applied.
    ClearAuto,
    /// Export next to the original, in the chosen format.
    Export,
    /// Export choosing where.
    ExportAs,
    /// Open the Identifica tab on its annotation half.
    OpenAnnotation,
    /// Turn the image (after a left-right mirror when `mirror`) so north is up.
    NorthUp { mirror: bool, degrees: f32 },
    SavePreset,
    LoadPreset,
    OpenSettings,
    LoadLuminance,
    ClearLuminance,
    AddLayer(LayerTemplate),
    /// Automatic black/white points, for the whole image (`None`) or a layer.
    AutoLevels(Option<u64>),
    /// Click on the image to set the black or white point.
    Pick(PickTarget),
    /// Add the preconfigured mask for the rings or the moons.
    CreateRole(LayerRole),
    /// Put the preconfigured mask (by layer id) back to its recommended settings.
    RestoreRole(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickTarget {
    Black,
    White,
    /// A star or small moon whose shape becomes the PSF.
    Psf,
}

#[derive(Clone, Copy)]
pub enum LayerTemplate {
    Auto(AutoRegion),
    Ellipse,
    Rectangle,
    /// Empty mask, painted with the brush.
    Brush,
}

// ---- image type --------------------------------------------------------------------------

fn kind_icon(kind: ImageKind) -> MaterialIcon {
    match kind {
        ImageKind::Planet => ICON_PUBLIC,
        ImageKind::Saturn => ICON_PLANET,
        ImageKind::FullDisk => ICON_BRIGHTNESS_1,
        ImageKind::Surface => ICON_TERRAIN,
    }
}

/// The planets offered under "Pianeta", each with the image type it is processed as.
pub(crate) const PLANETS: [(Body, ImageKind, &str); 7] = [
    (Body::Jupiter, ImageKind::Planet, "bande e macchie"),
    (Body::Mars, ImageKind::Planet, "calotte e albedo"),
    (Body::Saturn, ImageKind::Saturn, "con gli anelli"),
    (Body::Venus, ImageKind::Planet, "nubi, spesso in fase"),
    (Body::Mercury, ImageKind::Planet, "piccolo, in fase"),
    (Body::Uranus, ImageKind::Planet, "piccolo disco"),
    (Body::Neptune, ImageKind::Planet, "piccolo disco"),
];

/// What the image shows: its type (how it is processed) and, for planets, which one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subject {
    pub kind: ImageKind,
    pub body: Option<Body>,
}

impl Subject {
    fn label(self) -> String {
        match (self.kind, self.body) {
            (ImageKind::Saturn, _) => tl("Pianeta · Saturno").into(),
            (ImageKind::Planet, Some(b)) => tr!("Pianeta · {}", "Planet · {}", b.label()),
            (ImageKind::Planet, None) => tl("Pianeta").into(),
            (kind, Some(b @ (Body::Moon | Body::Sun))) => format!("{} · {}", kind.label(), b.label()),
            (kind, _) => kind.label().into(),
        }
    }
}

/// What the start row needs to know about the image.
pub struct StartView<'a> {
    pub subject: Subject,
    pub analysis: &'a Analysis,
    /// The subject named in the file name or log, if any.
    pub named: Option<Body>,
    /// Settings differ from the automatic ones.
    pub customised: bool,
    /// Settings are the generic starting point: no automatic amount applied.
    pub untouched: bool,
}

/// Whether the settings are the pre-processed ones, the raw starting point, or neither.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Opening {
    Raw,
    Preprocessed,
    Modified,
}

/// The panel's first rows: what the image is (detected, or chosen from the menu), then two
/// switches: the structural settings that follow the image, and the automatic amounts, with
/// their strength in the arrow menu.
pub fn start_row(ui: &mut Ui, view: StartView, strength: &mut AutoStrength, actions: &mut Vec<PanelAction>) {
    let StartView { subject, analysis, named, customised, untouched } = view;
    let current = subject.kind;
    ui.horizontal(|ui| {
        ui.label(kind_icon(current).rich_text().size(theme::size::ICON).color(ACCENT));
        egui::ComboBox::from_id_salt("image-kind")
            .width(170.0)
            .selected_text(RichText::new(subject.label()).size(theme::size::BODY))
            .show_ui(ui, |ui| {
                let heading = |ui: &mut Ui, text: &str| {
                    ui.add_space(theme::space::XS);
                    ui.label(caps(text));
                };
                let mut entry = |ui: &mut Ui, pick: Subject, icon: MaterialIcon, name: &str, what: &str| {
                    let text = (icon.rich_text().size(theme::size::ICON), RichText::new(name).size(theme::size::BODY), RichText::new(format!("  {what}")).size(theme::size::SMALL).color(TEXT_WEAK));
                    if ui.add(egui::Button::selectable(pick == subject, text)).clicked() && pick != subject {
                        actions.push(PanelAction::SelectSubject(pick));
                    }
                };
                heading(ui, tl("PIANETA"));
                for (body, kind, what) in PLANETS.map(|(b, k, w)| (b, k, tl(w))) {
                    entry(ui, Subject { kind, body: Some(body) }, kind_icon(kind), body.label(), what);
                }
                entry(ui, Subject { kind: ImageKind::Planet, body: None }, ICON_PUBLIC, tl("Altro / non indicato"), tl("trattato come un pianeta"));
                ui.separator();
                heading(ui, tl("LUNA E SOLE"));
                for kind in [ImageKind::FullDisk, ImageKind::Surface] {
                    let body = subject.body.filter(|b| matches!(b, Body::Moon | Body::Sun) && matches!(subject.kind, ImageKind::FullDisk | ImageKind::Surface));
                    entry(ui, Subject { kind, body }, kind_icon(kind), kind.label(), kind.description());
                }
            });
        // Moon or Sun: which one, as a second small choice.
        if matches!(current, ImageKind::FullDisk | ImageKind::Surface) {
            let mut body = subject.body.filter(|b| matches!(b, Body::Moon | Body::Sun));
            let before = body;
            egui::ComboBox::from_id_salt("image-body").width(70.0).selected_text(RichText::new(body.map_or("—", |b| b.label())).size(theme::size::BODY)).show_ui(ui, |ui| {
                ui.selectable_value(&mut body, Some(Body::Moon), tl("Luna"));
                ui.selectable_value(&mut body, Some(Body::Sun), tl("Sole"));
                ui.selectable_value(&mut body, None, tl("Non indicato"));
            });
            if body != before {
                actions.push(PanelAction::SelectSubject(Subject { kind: current, body }));
            }
        }
        let recognised = current == analysis.kind && (subject.body.is_none() || subject.body == named || subject.body == analysis.planet);
        let (mark, text) = if recognised { (ICON_AUTO_AWESOME, tl("riconosciuto")) } else { (ICON_TOUCH_APP, tl("scelto a mano")) };
        let confidence = match analysis.confidence {
            Confidence::High => tl("alta"),
            Confidence::Medium => tl("media"),
            Confidence::Low => tl("bassa"),
        };
        let mut facts = vec![tr!("Rilevato: {} (affidabilità {confidence})", "Detected: {} (confidence {confidence})", analysis.kind.label()), format!("SNR {:.0}", analysis.snr)];
        match (named, analysis.planet) {
            (Some(b), _) => facts.push(tr!("Soggetto dal nome del file o dal log: {}", "Subject from the file name or the log: {}", b.label())),
            (None, Some(b)) => facts.push(tr!("Dall'aspetto sembra {}: se non lo è, sceglilo dal menu", "It looks like {}: if it is not, choose it from the menu", b.label())),
            _ => {}
        }
        if let Some(s) = analysis.psf_sigma {
            facts.push(tr!("Sfocatura misurata sul bordo: σ {s:.2} px", "Blur measured at the limb: σ {s:.2} px"));
        }
        if let Some((fwhm, beta)) = analysis.psf_moffat {
            facts.push(tr!("Ali di seeing (Moffat): FWHM {fwhm:.1} px, β {beta:.1}", "Seeing wings (Moffat): FWHM {fwhm:.1} px, β {beta:.1}"));
        }
        ui.label(mark.rich_text().size(theme::size::SMALL).color(TEXT_WEAK));
        ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK)).on_hover_text(facts.join("\n"));
    });
    ui.add_space(theme::space::M);

    // The automatic amounts: on while the settings are exactly the automatic ones. Turning it
    // on applies them; off goes back to the starting point. Touching any setting turns it off
    // ("modificate"), and turning it on again re-applies them.
    let mut on = !customised;
    let state = if on {
        (tl("accese"), ACCENT)
    } else if untouched {
        (tl("spente"), TEXT_WEAK)
    } else {
        (tl("modificate"), TEXT_WEAK)
    };
    let undo = ui.ctx().format_shortcut(&crate::app::UNDO);
    let tip = if on {
        tr!("Nitidezza (deconvoluzione, wavelet, dering) e riduzione del rumore hanno i valori scelti dall'analisi. Spegnendo si torna a nulla applicato. Si annulla con {}.", "Sharpening (deconvolution, wavelets, dering) and noise reduction have the values chosen by the analysis. Switching off returns to nothing applied. Undo with {}.", undo)
    } else {
        tr!("Accendi per impostare nitidezza (deconvoluzione, wavelet, dering) e riduzione del rumore con i valori scelti dall'analisi. Si annulla con {}.", "Switch on to set sharpening (deconvolution, wavelets, dering) and noise reduction to the values chosen by the analysis. Undo with {}.", undo)
    };
    let label = tr!("Regolazioni automatiche · {}", "Automatic adjustments · {}", strength.label());
    let changed = switch_row(ui, &mut on, &label, state, true, &tip, |ui| {
        let arrow = egui::Button::new(ICON_EXPAND_MORE.rich_text().color(TEXT_WEAK)).frame(false);
        egui::containers::menu::MenuButton::from_button(arrow).ui(ui, |ui| {
            ui.label(RichText::new(tl("Intensità")).size(theme::size::SMALL).color(TEXT_WEAK));
            for (s, what) in [
                (AutoStrength::Gentle, tl("naturale, quasi senza artefatti")),
                (AutoStrength::Normal, tl("il compromesso consigliato")),
                (AutoStrength::Strong, tl("tutto il dettaglio che i dati contengono")),
            ] {
                if ui.add(egui::Button::selectable(*strength == s, (RichText::new(s.label()), RichText::new(format!("  {what}")).size(theme::size::SMALL).color(TEXT_WEAK)))).clicked() && *strength != s {
                    *strength = s;
                    if !customised {
                        // Already on: follow the new strength.
                        actions.push(PanelAction::AutoAll);
                    }
                }
            }
            ui.separator();
            if ui.button((ICON_AUTO_FIX_OFF.rich_text(), tl("Togli tutte le regolazioni"))).on_hover_text(tr!("Torna a nulla applicato. I livelli restano. Si annulla con {}.", "Back to nothing applied. Layers stay. Undo with {}.", undo)).clicked() {
                actions.push(PanelAction::ClearAuto);
            }
        });
    });
    if changed {
        actions.push(if on { PanelAction::AutoAll } else { PanelAction::RemoveAuto });
    }
}

/// A framed row with a switch, a title and its state spelled out on the right. `minor` rows
/// are lower and quieter. `extra` adds controls just before the state. Returns whether the
/// switch was flipped.
fn switch_row(ui: &mut Ui, on: &mut bool, title: &str, state: (&str, Color32), minor: bool, tip: &str, extra: impl FnOnce(&mut Ui)) -> bool {
    let lit = *on;
    let frame = egui::Frame::new()
        .fill(if lit && !minor { theme::SURFACE } else { theme::PANEL })
        .stroke(Stroke::new(1.0, if lit { ACCENT_DIM } else { BORDER }))
        .corner_radius(CornerRadius::same(theme::radius::L))
        .inner_margin(if minor { egui::Margin::symmetric(10, 3) } else { egui::Margin::symmetric(10, 6) });
    let mut changed = false;
    frame
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let switch = toggle(ui, on);
                let size = if minor { theme::size::SMALL + 1.0 } else { theme::size::BODY };
                let label = ui.label(RichText::new(title).size(size).color(if minor { TEXT_WEAK } else { TEXT }));
                changed = switch.labelled_by(label.id).changed();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(state.0).size(size).strong().color(state.1));
                    extra(ui);
                });
            });
        })
        .response
        .on_hover_text(tip);
    changed
}

/// One tab per area: icon over name, the open one underlined in the accent colour, a count of
/// the modules acting in each.
pub fn area_tabs(ui: &mut Ui, areas: &[(Group, usize)], current: &mut Group) {
    let gap = 2.0;
    let n = areas.len().max(1) as f32;
    let width = ((ui.available_width() - gap * (n - 1.0)) / n).floor();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (k, (group, count)) in areas.iter().enumerate() {
            let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 50.0), Sense::click());
            let selected = *group == *current;
            let painter = ui.painter_at(rect);
            let fill = if selected { theme::SURFACE } else if response.hovered() { theme::SURFACE_HOVER } else { theme::PANEL };
            painter.rect_filled(rect, CornerRadius::same(theme::radius::M), fill);
            if selected {
                painter.rect_filled(egui::Rect::from_min_max(egui::pos2(rect.left() + 8.0, rect.bottom() - 3.0), egui::pos2(rect.right() - 8.0, rect.bottom())), CornerRadius::same(2), ACCENT);
            }
            let colour = if selected { TEXT } else { TEXT_WEAK };
            let icon = group.icon();
            // Names too long for the tab go on two lines (split at the space nearest the middle).
            let mut font = egui::FontId::proportional(theme::size::SMALL);
            let name = group.label();
            let text_width = |font: &egui::FontId, text: &str| ui.fonts_mut(|f| f.layout_no_wrap(text.to_string(), font.clone(), colour).size().x);
            let fits = text_width(&font, name) <= width - 6.0;
            let lines: Vec<&str> = match name.char_indices().filter(|(_, c)| *c == ' ').min_by_key(|(i, _)| i.abs_diff(name.len() / 2)) {
                Some((i, _)) if !fits => vec![&name[..i], &name[i + 1..]],
                _ => vec![name],
            };
            // A single word still too wide (narrow tabs, longer names in English): a smaller font.
            let widest = lines.iter().map(|l| text_width(&font, l)).fold(0.0f32, f32::max);
            if widest > width - 4.0 {
                font.size = (font.size * (width - 4.0) / widest).max(theme::size::CHART);
            }
            let icon_y = if lines.len() == 1 { 15.0 } else { 11.0 };
            painter.text(rect.center_top() + Vec2::new(0.0, icon_y), egui::Align2::CENTER_CENTER, icon.codepoint, egui::FontId::new(18.0, icon.font_family()), if selected { ACCENT } else { colour });
            for (k, line) in lines.iter().enumerate() {
                let y = if lines.len() == 1 { 36.0 } else { 28.0 + 12.5 * k as f32 };
                painter.text(rect.center_top() + Vec2::new(0.0, y), egui::Align2::CENTER_CENTER, *line, font.clone(), colour);
            }
            if *count > 0 {
                let badge = rect.right_top() + Vec2::new(-11.0, 10.0);
                painter.circle_filled(badge, 8.0, theme::SUCCESS);
                painter.text(badge, egui::Align2::CENTER_CENTER, count.to_string(), egui::FontId::proportional(theme::size::CHART), Color32::BLACK);
            }
            response.widget_info(|| egui::WidgetInfo::selected(egui::accesskit::Role::Tab, true, selected, name));
            let tip = format!("{} ({}){}", group.label(), k + 1, if *count > 0 { tr!(" · {count} attivi", " · {count} active") } else { String::new() });
            if response.on_hover_text(tip).clicked() {
                *current = *group;
            }
        }
    });
}

// ---- module card -------------------------------------------------------------------------

/// What a card shows about the last run of its stage.
#[derive(Default, Clone, Copy)]
pub struct StageStatus<'a> {
    pub timing: Option<&'a StageTiming>,
    pub running: Option<f32>,
    pub warning: Option<&'a str>,
}

/// Header buttons of a card: offered (`auto`/`reset` on entry) and clicked (on return).
#[derive(Clone, Copy, Default)]
pub struct CardButtons {
    pub auto: bool,
    pub reset: bool,
}

/// Collapsible card for a pipeline module, with "automatic" and "reset" buttons in the header.
/// `active`: the module currently changes the image (only then is the card highlighted).
/// Returns which of the buttons was clicked.
#[allow(clippy::too_many_arguments)]
pub fn module_card(ui: &mut Ui, stage: Stage, enabled: Option<&mut bool>, active: bool, collapsed: &mut bool, status: StageStatus, body: impl FnOnce(&mut Ui)) -> CardButtons {
    if stage == Stage::Layers {
        card(ui, stage_icon(stage), stage.name(), Some(&crate::help::stage(stage)), CardStyle::Main, enabled, active, collapsed, status, None, body);
        return CardButtons::default();
    }
    // Colour matching has one way to work: no automatic settings to offer.
    let mut buttons = CardButtons { auto: stage != Stage::PhotoColor, reset: true };
    let style = if stage == Stage::Smart { CardStyle::Featured } else { CardStyle::Main };
    card(ui, stage_icon(stage), stage.name(), Some(&crate::help::stage(stage)), style, enabled, active, collapsed, status, Some(&mut buttons), body);
    buttons
}

/// A plain collapsible card for a tab's section (no switch, no buttons): the same look as the
/// module cards. `collapsed`: whether it is folded.
pub fn section_card(ui: &mut Ui, icon: MaterialIcon, title: &str, collapsed: &mut bool, body: impl FnOnce(&mut Ui)) {
    card(ui, icon, title, None, CardStyle::Main, None, false, collapsed, StageStatus::default(), None, body);
}

/// A section card with the on/off switch on the right, like the module cards', whose body stays
/// usable while it is off (the switch only turns its effect on the image on and off).
pub fn switch_card(ui: &mut Ui, icon: MaterialIcon, title: &str, on: &mut bool, collapsed: &mut bool, body: impl FnOnce(&mut Ui)) {
    let active = *on;
    card(ui, icon, title, None, CardStyle::Switch, Some(on), active, collapsed, StageStatus::default(), None, body);
}

/// How a card looks: a module card, the one to reach for first (highlighted, with a badge), or
/// a section inside a layer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CardStyle {
    Main,
    /// Like `Main`, with a switch whose off state leaves the body usable.
    Switch,
    Featured,
    Nested,
}

/// Collapsible card: chevron + icon + title (click to fold, double click to switch off), then
/// timing, the automatic and reset buttons and the on/off switch. Folded cards show only the
/// header; the body is dimmed when off. The accent marks `active` cards, the ones changing the
/// image. In `nested` cards (sections of a layer) the switch means "own settings instead of the
/// whole image's".
#[allow(clippy::too_many_arguments)]
fn card(
    ui: &mut Ui,
    icon: MaterialIcon,
    title: &str,
    help: Option<&str>,
    style: CardStyle,
    enabled: Option<&mut bool>,
    active: bool,
    collapsed: &mut bool,
    status: StageStatus,
    buttons: Option<&mut CardButtons>,
    body: impl FnOnce(&mut Ui),
) {
    let nested = style == CardStyle::Nested;
    let featured = style == CardStyle::Featured;
    let on = enabled.as_ref().is_none_or(|e| **e);
    let active = active && on;
    let stroke = match () {
        _ if featured => Stroke::new(1.5, if active { ACCENT } else { ACCENT_DIM }),
        _ => Stroke::new(1.0, if active { ACCENT_DIM } else { BORDER }),
    };
    let frame = match style {
        CardStyle::Nested => egui::Frame::new().fill(BG).corner_radius(CornerRadius::same(theme::radius::L)).inner_margin(egui::Margin::same(8)),
        CardStyle::Main | CardStyle::Switch => theme::card().inner_margin(egui::Margin::symmetric(12, 6)),
        // Tinted with the accent, so it stands out among the cards.
        CardStyle::Featured => theme::card().fill(theme::lerp_color(theme::SURFACE, ACCENT, 0.07)).inner_margin(egui::Margin::symmetric(12, 6)),
    };
    if featured {
        // Set apart from the cards above, and says where it sits: on top of everything above it.
        ui.add_space(theme::space::L);
        ui.horizontal(|ui| {
            ui.add_space(theme::space::L);
            ui.label(ICON_SOUTH.rich_text().size(theme::size::ICON_SMALL).color(ACCENT_DIM));
            ui.label(RichText::new(tl("riceve il risultato delle schede sopra")).size(theme::size::SMALL).color(TEXT_WEAK));
        });
        ui.add_space(theme::space::XS);
    }
    let was_collapsed = *collapsed;
    let mut header = egui::Rect::NOTHING;
    let shown = frame.stroke(stroke).show(ui, |ui| {
        ui.set_width(ui.available_width());
        header = ui.horizontal(|ui| {
            let chevron = if *collapsed { ICON_KEYBOARD_ARROW_RIGHT } else { ICON_KEYBOARD_ARROW_DOWN };
            let size = if nested { theme::size::BODY } else { theme::size::TITLE };
            let title = egui::Button::new((
                chevron.rich_text().size(theme::size::ICON).color(TEXT_WEAK),
                icon.rich_text().size(size + 5.0).color(if active { ACCENT } else { TEXT_WEAK }),
                RichText::new(title).size(size).strong().color(if on { TEXT } else { TEXT_WEAK }),
            ))
            .frame(false);
            let tip = if nested || enabled.is_none() { tl("Clic: apri o chiudi") } else { tl("Clic: apri o chiudi · doppio clic: escludi o riattiva") };
            let tip = if featured { tr!("{tip}\nDi solito è la scheda più utile: da sola dà quasi tutta la nitidezza che l'immagine può avere", "{tip}\nUsually the most useful card: on its own it gives almost all the sharpness the image can have") } else { tip.to_string() };
            let title = ui.add(title).on_hover_text(tip);
            if let Some(help) = help
                && !nested
            {
                crate::widgets::help_icon(ui, help);
            }
            let mut enabled = enabled;
            if title.double_clicked()
                && !nested
                && let Some(e) = enabled.as_deref_mut()
            {
                // The first click of the two folded or unfolded the card: put it back.
                *e = !*e;
                *collapsed = !*collapsed;
            } else if title.clicked() {
                *collapsed = !*collapsed;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(enabled) = enabled {
                    let tip = if nested {
                        tl("Impostazioni proprie del livello invece di quelle dell'immagine intera")
                    } else if *enabled {
                        tl("Acceso: clic per spegnerlo e vedere l'immagine senza")
                    } else {
                        tl("Spento: clic per accenderlo")
                    };
                    toggle(ui, enabled).on_hover_text(tip);
                }
                if let Some(b) = buttons {
                    let offered = *b;
                    *b = CardButtons::default();
                    if offered.auto {
                        b.auto = icon_button(ui, ICON_AUTO_FIX_HIGH, tl("Impostazioni automatiche per questo modulo")).clicked();
                    }
                    if offered.reset {
                        b.reset = icon_button(ui, ICON_RESTART_ALT, tl("Ripristina le impostazioni iniziali di questo modulo")).clicked();
                    }
                }
                // Only a slow card says how long it took (to know which one to switch off while
                // trying settings); fast and cached ones stay quiet.
                if on
                    && status.running.is_none()
                    && let Some(t) = status.timing
                    && !t.cached
                    && t.elapsed.as_secs_f32() >= 1.0
                {
                    ui.label(RichText::new(format_duration(t.elapsed)).size(theme::size::SMALL).color(TEXT_WEAK))
                        .on_hover_text(tr!("Tempo di calcolo di questa scheda: se rallenta le prove, spegnila e riaccendila alla fine", "Computing time of this card: if it slows your tries down, switch it off and back on at the end"));
                }
            });
        })
        .response
        .rect;
        // The progress strip always takes its space, so nothing below moves while processing.
        let (strip, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 3.0), Sense::hover());
        if let Some(f) = status.running.filter(|_| on) {
            ui.painter().rect_filled(strip, CornerRadius::same(1), theme::SURFACE_HOVER);
            let done = egui::Rect::from_min_size(strip.min, Vec2::new(strip.width() * f.clamp(0.0, 1.0), strip.height()));
            ui.painter().rect_filled(done, CornerRadius::same(1), ACCENT);
        }
        if let Some(w) = status.warning.filter(|_| on) {
            ui.horizontal_wrapped(|ui| {
                ui.label(ICON_WARNING.rich_text().color(ui.visuals().warn_fg_color));
                ui.label(RichText::new(w).size(theme::size::SMALL).color(ui.visuals().warn_fg_color));
            });
        }
        if !*collapsed {
            ui.add_space(if nested { theme::space::S } else { theme::space::M });
            ui.add_enabled_ui(on || style == CardStyle::Switch, body);
        }
    });
    if !nested && !was_collapsed && !*collapsed {
        sticky_header(ui, shown.response.rect, header, icon, title, active, on, collapsed);
    }
    ui.add_space(if nested { theme::space::S } else { theme::space::M });
}

/// While an open card's own header has scrolled out of view above and its body still fills
/// the top of the panel, a copy of the header stays pinned there: it says which card this is
/// and closes it with a click (scrolling back to where the card starts).
#[allow(clippy::too_many_arguments)]
fn sticky_header(ui: &mut Ui, card: egui::Rect, header: egui::Rect, icon: MaterialIcon, title: &str, active: bool, on: bool, collapsed: &mut bool) {
    let clip = ui.clip_rect();
    let height = 32.0;
    if header.top() >= clip.top() || card.bottom() < clip.top() + height + 8.0 {
        return;
    }
    // Pushed up by the card's bottom edge as it leaves, like a list's section headers.
    let top = clip.top().min(card.bottom() - height);
    let bar = egui::Rect::from_min_size(egui::pos2(card.left(), top), Vec2::new(card.width(), height));
    let response = ui.interact(bar, egui::Id::unique(("sticky-header", title)), Sense::click());
    let painter = ui.painter().with_clip_rect(clip);
    let fill = if response.hovered() { SURFACE_HOVER } else { theme::SURFACE };
    painter.rect_filled(bar, CornerRadius { nw: 0, ne: 0, sw: 8, se: 8 }, fill);
    painter.line_segment([bar.left_bottom(), bar.right_bottom()], Stroke::new(1.0, if active { ACCENT_DIM } else { BORDER }));
    let mut x = bar.left() + 12.0;
    let y = bar.center().y;
    let chevron = ICON_KEYBOARD_ARROW_DOWN;
    painter.text(egui::pos2(x + 8.0, y), egui::Align2::CENTER_CENTER, chevron.codepoint, egui::FontId::new(16.0, chevron.font_family()), TEXT_WEAK);
    x += 20.0;
    painter.text(egui::pos2(x + 10.0, y), egui::Align2::CENTER_CENTER, icon.codepoint, egui::FontId::new(theme::size::TITLE + 3.0, icon.font_family()), if active { ACCENT } else { TEXT_WEAK });
    x += 26.0;
    painter.text(egui::pos2(x, y), egui::Align2::LEFT_CENTER, title, egui::FontId::proportional(theme::size::TITLE), if on { TEXT } else { TEXT_WEAK });
    painter.text(bar.right_center() - Vec2::new(12.0, 0.0), egui::Align2::RIGHT_CENTER, tl("chiudi"), egui::FontId::proportional(theme::size::SMALL), TEXT_WEAK);
    if response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tl("Clic: chiudi la scheda")).clicked() {
        *collapsed = true;
        ui.scroll_to_rect(header, Some(egui::Align::TOP));
    }
}

/// "Why these settings": the reasoning behind the automatic choices for this image.
fn why_box(ui: &mut Ui, lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    ui.add_space(theme::space::S);
    egui::Frame::new().fill(theme::SURFACE).corner_radius(CornerRadius::same(theme::radius::M)).inner_margin(egui::Margin::same(8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(ICON_INFO.rich_text().size(theme::size::ICON_SMALL).color(ACCENT));
            ui.label(RichText::new(tl("Perché queste impostazioni")).size(theme::size::SMALL).strong().color(TEXT));
        });
        for line in lines {
            ui.add(egui::Label::new(RichText::new(format!("• {line}")).size(theme::size::SMALL).color(TEXT_WEAK)).wrap());
        }
    });
}

/// Sub-section of a card, boxed so it reads as nested inside it, that opens and closes.
/// `title` is shown in capitals; `open`: whether it starts open (`id` remembers it after).
pub(crate) fn advanced(ui: &mut Ui, id: &str, title: &str, open: bool, body: impl FnOnce(&mut Ui)) {
    ui.add_space(theme::space::M);
    egui::Frame::new()
        .fill(BG)
        .corner_radius(CornerRadius::same(theme::radius::M))
        .inner_margin(egui::Margin { left: 6, right: 8, top: 2, bottom: 4 })
        .stroke(Stroke::new(1.0, BORDER))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::CollapsingHeader::new(caps(&title.to_uppercase()))
                .icon(|ui, openness, response| {
                    let chevron = if openness > 0.5 { ICON_KEYBOARD_ARROW_DOWN } else { ICON_KEYBOARD_ARROW_RIGHT };
                    let color = ui.style().interact(response).fg_stroke.color;
                    ui.painter().text(response.rect.center(), egui::Align2::CENTER_CENTER, chevron.codepoint, egui::FontId::new(14.0, chevron.font_family()), color);
                })
            .id_salt(id)
            .default_open(open)
            .show(ui, |ui| {
                ui.add_space(theme::space::S);
                body(ui);
            });
        });
}

fn field_label(ui: &mut Ui, text: &str) {
    ui.add_space(theme::space::XS);
    ui.label(RichText::new(text).color(TEXT_WEAK));
}

fn color_mode(ui: &mut Ui, mode: &mut ColorMode) {
    field_label(ui, tl("Colore"));
    segmented(ui, mode, &[(ColorMode::Luminance, None, tl("Luminanza")), (ColorMode::Rgb, None, "R · G · B")]);
}

// ---- RGB alignment -----------------------------------------------------------------------

pub fn align_body(ui: &mut Ui, p: &mut AlignParams, mono: bool) {
    if mono {
        hint(ui, tl("Disponibile solo per immagini a colori."));
        return;
    }
    ui.horizontal(|ui| {
        hint(ui, tl("Spostamento dei canali rispetto al verde"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, ICON_RESTART_ALT, tl("Azzera")).clicked() {
                *p = AlignParams::default();
            }
        });
    });
    ui.add_space(theme::space::XS);
    let red = theme::CHANNEL_R;
    let blue = theme::CHANNEL_B;
    for (name, color, shift) in [(tl("Rosso"), red, &mut p.red), (tl("Blu"), blue, &mut p.blue)] {
        ui.label(RichText::new(name).size(theme::size::SMALL).strong().color(color));
        ParamSlider::new(tl("Orizzontale"), &mut shift[0], -8.0..=8.0, 0.0).suffix(" px").show(ui);
        ParamSlider::new(tl("Verticale"), &mut shift[1], -8.0..=8.0, 0.0).suffix(" px").show(ui);
    }
}

// ---- BlurXTerminator ---------------------------------------------------------------------

pub fn bxt_body(ui: &mut Ui, p: &mut BxtParams, configured: bool, running: Option<f32>, why: &[String], actions: &mut Vec<PanelAction>) {
    if !configured {
        hint(ui, tl("Indica dove si trova lo strumento rc-astro di RC Astro."));
        if ui.button((ICON_SETTINGS.rich_text(), tl("Apri impostazioni"))).clicked() {
            actions.push(PanelAction::OpenSettings);
        }
        return;
    }
    hint(ui, tl("Deconvoluzione IA di RC Astro, con il programma esterno rc-astro. Più lenta: ogni modifica richiede qualche secondo per passaggio."));
    // What is happening right now, since the work runs in another program.
    let passes = p.passes.clamp(1, 5);
    let status = match running {
        Some(f) => tr!("In corso: passaggio {} di {passes}…", "Running: pass {} of {passes}…", ((f * passes as f32) as u32 + 1).min(passes)),
        None => tl("Pronto: il risultato è in cache finché non cambi le impostazioni.").to_string(),
    };
    ui.horizontal(|ui| {
        if running.is_some() {
            ui.add(egui::Spinner::new().size(12.0).color(ACCENT));
        }
        ui.label(RichText::new(status).size(theme::size::SMALL).color(if running.is_some() { ACCENT } else { TEXT_WEAK }));
    });
    ui.add_space(theme::space::XS);
    toggle_row(ui, &mut p.lunar_planetary, tl("Modalità Luna e pianeti")).on_hover_text(tl("--lunar-planetary: modello dedicato (rc-astro 2.6 o successivo)"));
    ui.add_enabled_ui(!p.correct_only, |ui| {
        ParamSlider::new(tl("Nitidezza"), &mut p.sharpen_nonstellar, 0.0..=1.0, 1.0).help(tl("--sharpen-nonstellar: quanto rendere nitidi i dettagli estesi")).show(ui);
    });
    ParamSlider::new(tl("Passaggi"), &mut p.passes, 1..=3, 1)
        .decimals(0)
        .help(tl("Esegue BlurXTerminator più volte di seguito, ognuna sul risultato della precedente"))
        .show(ui);
    if !p.auto_psf {
        ParamSlider::new(tl("Diametro PSF"), &mut p.psf_diameter, 0.0..=8.0, 3.0)
            .suffix(" px")
            .help(tl("--nonstellar-diameter: impostato dalla sfocatura misurata sul bordo del disco"))
            .show(ui);
    }
    advanced(ui, "bxt-advanced", tl("AVANZATE"), false, |ui| {
        toggle_row(ui, &mut p.auto_psf, tl("PSF stimata da BlurXTerminator")).on_hover_text(tl("La stima usa le stelle: utile solo se nell'immagine ce ne sono"));
        toggle_row(ui, &mut p.correct_only, tl("Solo correzione (senza aumentare la nitidezza)"));
        ui.add_enabled_ui(!p.correct_only, |ui| {
            ParamSlider::new(tl("Nitidezza stelle"), &mut p.sharpen_stars, 0.0..=0.7, 0.0).show(ui);
        });
        why_box(ui, why);
    });
}

// ---- deconvolution -----------------------------------------------------------------------

/// What the deconvolution card needs besides its settings. `gpu`: a graphics card is available
/// and allowed; `report`: what the last run did.
pub struct DeconvView<'a> {
    /// The automatic settings for this image: what the ↺ buttons go back to.
    pub auto: &'a DeconvParams,
    /// The equipment's optics, for the Airy PSF.
    pub optics: Option<ps_core::equipment::Optics>,
    pub preview: &'a mut PsfPreview,
    pub why: &'a [String],
    pub gpu: bool,
    pub report: Option<DeconvReport>,
    /// What the last measurement on a star or moon found (or why it failed).
    pub probe: Option<&'a str>,
}

/// One control, the width of the blur to remove, with the PSF drawn beside it; how many
/// iterations and when to stop are automatic (advanced settings).
pub fn deconvolution_body(ui: &mut Ui, p: &mut DeconvParams, view: DeconvView, actions: &mut Vec<PanelAction>) {
    let DeconvView { auto, optics, preview, why, gpu, report, probe } = view;
    let algorithm = match p.algorithm {
        DeconvAlgorithm::RichardsonLucy => "Richardson–Lucy",
        DeconvAlgorithm::Wiener => "Wiener",
    };
    let status = match (p.algorithm, report.filter(|r| r.iterations > 0)) {
        (DeconvAlgorithm::Wiener, _) => tl(" · in un passo").to_string(),
        (_, Some(r)) if p.auto_stop && r.iterations < p.iterations => tr!(" · fermata da sola dopo {} iterazioni", " · stopped by itself after {} iterations", r.iterations),
        (_, Some(r)) => tr!(" · {} iterazioni", " · {} iterations", r.iterations),
        _ => String::new(),
    };
    let on_gpu = gpu && p.algorithm == DeconvAlgorithm::RichardsonLucy && matches!(p.psf, Psf::Gaussian { .. });
    hint(ui, &format!("{algorithm} · {}{status}{}", psf_name(&p.psf), if on_gpu { tl(" · su GPU") } else { "" }));
    ui.add_space(theme::space::S);
    match p.psf {
        Psf::Measured { fwhm } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new(tr!("PSF misurata sull'immagine, larga {fwhm:.1} px", "PSF measured on the image, {fwhm:.1} px wide")).color(TEXT));
                if ui.button((ICON_RESTART_ALT.rich_text(), tl("Torna alla PSF automatica"))).clicked() {
                    (p.psf, p.measured) = (auto.psf, None);
                }
            });
        }
        psf => {
            let mut fwhm = psf.fwhm_px();
            let changed = ParamSlider::new(tl("Sfocatura da togliere"), &mut fwhm, 0.5..=12.0, auto.psf.fwhm_px())
                .suffix(" px")
                .help(tl("Quanto è larga la sfocatura che la deconvoluzione toglie (FWHM della PSF). Il valore automatico viene dallo spettro dell'immagine e ↺ lo ripristina. Più larga = più nitidezza; se esagerata compaiono macchie e aloni."))
                .show(ui);
            if changed {
                p.psf = psf.with_fwhm(fwhm);
            }
        }
    }
    ui.horizontal(|ui| {
        preview.show(ui, &p.kernel(1.0), 48.0);
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            hint(ui, psf_shape_note(&p.psf));
        });
    });
    ui.add_space(theme::space::S);
    ui.horizontal_wrapped(|ui| {
        if ui.add(egui::Button::new((ICON_GRID_VIEW.rich_text(), tl("Confronta")))).on_hover_text(tl("Le tre forme di PSF e i due algoritmi affiancati, sulla zona visibile dell'immagine")).clicked() {
            actions.push(PanelAction::CompareDeconvolution);
        }
        if ui.add(egui::Button::new((ICON_HIGHLIGHT_ALT.rich_text(), tl("Misura su stella o luna")))).on_hover_text(tl("Disegna un riquadro attorno a una stella o a una piccola luna: la sua forma diventa la PSF")).clicked() {
            actions.push(PanelAction::Pick(PickTarget::Psf));
        }
        let automatic = p.psf == auto.psf && p.algorithm == auto.algorithm && p.iterations == auto.iterations && p.auto_stop == auto.auto_stop;
        if !automatic && ui.add(egui::Button::new((ICON_RESTART_ALT.rich_text(), tl("Valori automatici")))).on_hover_text(tl("PSF, algoritmo e iterazioni come li sceglie il programma per questa immagine")).clicked() {
            let measured = None;
            *p = DeconvParams { measured, ..auto.clone() };
        }
    });
    if let Some(note) = probe {
        hint(ui, note);
    }
    advanced(ui, "deconv-advanced", tl("AVANZATE"), false, |ui| {
        deconvolution_advanced(ui, p, auto, optics, preview, report);
        why_box(ui, why);
    });
}

fn psf_name(psf: &Psf) -> &'static str {
    match psf {
        Psf::Gaussian { .. } => tl("PSF gaussiana"),
        Psf::Moffat { .. } => tl("PSF di Moffat"),
        Psf::Airy { .. } => tl("PSF di Airy"),
        Psf::Measured { .. } => tl("PSF misurata"),
    }
}

/// What a PSF shape is, in a sentence.
fn psf_shape_note(psf: &Psf) -> &'static str {
    match psf {
        Psf::Gaussian { .. } => tl("Gaussiana, una campana senza ali. Va bene con seeing calmo."),
        Psf::Moffat { .. } => tl("Moffat, nucleo stretto e ali larghe come il seeing reale degli stack. È la scelta automatica."),
        Psf::Airy { .. } => tl("Airy, il disco di diffrazione del telescopio con i suoi anelli. Ha senso solo con seeing eccellente."),
        Psf::Measured { .. } => tl("Misurata, la forma vera presa da una stella o da una luna dell'immagine."),
    }
}

fn deconvolution_advanced(ui: &mut Ui, p: &mut DeconvParams, auto: &DeconvParams, optics: Option<ps_core::equipment::Optics>, preview: &mut PsfPreview, report: Option<DeconvReport>) {
    field_label(ui, tl("Algoritmo"));
    segmented(ui, &mut p.algorithm, &[(DeconvAlgorithm::RichardsonLucy, None, "Richardson–Lucy"), (DeconvAlgorithm::Wiener, None, "Wiener")]);
    hint(
        ui,
        match p.algorithm {
            DeconvAlgorithm::RichardsonLucy => {
                tl("Consigliato per pianeti, Luna e Sole. Ricostruisce l'immagine a passi e si ferma quando ha recuperato il dettaglio che sta sopra il rumore; conserva la luminosità e non crea valori negativi.")
            }
            DeconvAlgorithm::Wiener => {
                tl("Un solo passo, istantaneo. Utile per provare velocemente una PSF o su immagini molto pulite; con il rumore crea più facilmente grana e aloni e non sa quando fermarsi.")
            }
        },
    );

    field_label(ui, tl("Forma della PSF"));
    let mut kind = match p.psf {
        Psf::Gaussian { .. } => 0,
        Psf::Moffat { .. } => 1,
        Psf::Airy { .. } => 2,
        Psf::Measured { .. } => 3,
    };
    let mut options = vec![(0, None, tl("Gaussiana")), (1, None, "Moffat"), (2, None, "Airy")];
    if p.measured.is_some() {
        options.push((3, None, tl("Misurata")));
    }
    if segmented(ui, &mut kind, &options) {
        p.psf = match (kind, &p.measured) {
            (3, Some(k)) => Psf::Measured { fwhm: ps_core::psf::kernel_fwhm(k) },
            _ => convert_psf(p.psf, kind, optics),
        };
    }
    hint(ui, psf_shape_note(&p.psf));
    ui.add_space(theme::space::S);
    let kernel = p.kernel(1.0);
    ui.horizontal(|ui| {
        preview.show(ui, &kernel, 76.0);
        ui.vertical(|ui| {
            ui.label(RichText::new("FWHM").size(theme::size::SMALL).color(TEXT_WEAK));
            ui.label(RichText::new(format!("{:.2} px", p.psf.fwhm_px())).size(theme::size::VALUE).color(TEXT));
            ui.label(RichText::new(format!("kernel {0}×{0}", kernel.size())).size(theme::size::SMALL).color(TEXT_WEAK));
        });
    });
    match &mut p.psf {
        Psf::Gaussian { .. } | Psf::Measured { .. } => {}
        Psf::Moffat { beta, .. } => {
            let default = match auto.psf {
                Psf::Moffat { beta, .. } => beta,
                _ => 2.0,
            };
            ParamSlider::new(tl("Ali (β)"), beta, 1.5..=10.0, default).help(tl("Basso = ali larghe, seeing turbolento; alto = quasi una gaussiana")).show(ui);
        }
        Psf::Airy { aperture_mm, wavelength_nm, arcsec_per_px, obstruction } => {
            if let Some(o) = optics
                && ui.button((ICON_PHOTO_CAMERA.rich_text(), tl("Dallo strumento"))).on_hover_text(tl("Apertura, filtro, scala e ostruzione indicati nella scheda Strumento")).clicked()
                && let Psf::Airy { aperture_mm: a, wavelength_nm: l, arcsec_per_px: s, obstruction: ob } = o.psf
            {
                (*aperture_mm, *wavelength_nm, *arcsec_per_px, *obstruction) = (a, l, s, ob);
            }
            ParamSlider::new(tl("Apertura"), aperture_mm, 50.0..=1000.0, 235.0).decimals(0).suffix(" mm").show(ui);
            ParamSlider::new(tl("Lunghezza d'onda"), wavelength_nm, 350.0..=1000.0, 550.0).decimals(0).suffix(" nm").show(ui);
            ParamSlider::new(tl("Campionamento"), arcsec_per_px, 0.02..=1.0, 0.1).decimals(3).logarithmic().suffix(" ″/px").show(ui);
            ParamSlider::new(tl("Ostruzione"), obstruction, 0.0..=0.6, 0.33).help(tl("Diametro dello specchio secondario diviso per l'apertura (0 per i rifrattori)")).show(ui);
        }
    }

    match p.algorithm {
        DeconvAlgorithm::RichardsonLucy => {
            field_label(ui, tl("Iterazioni"));
            toggle_row(ui, &mut p.auto_stop, tl("Fermati da sola")).on_hover_text(tl("Si ferma quando l'immagine è ricostruita fino al livello del rumore: oltre si amplificherebbe solo rumore"));
            let label = if p.auto_stop { tl("Al massimo") } else { tl("Iterazioni") };
            ParamSlider::new(label, &mut p.iterations, 1..=150, auto.iterations).decimals(0).suffix(" it").help(tl("Con l'arresto automatico è solo il limite; senza, è il numero di passi")).show(ui);
            if let Some(r) = report.filter(|r| r.iterations > 0) {
                let text = if p.auto_stop && r.iterations < p.iterations {
                    tr!("Fermata dopo {} iterazioni: oltre avrebbe amplificato il rumore.", "Stopped after {} iterations: beyond that it would have amplified the noise.", r.iterations)
                } else if p.auto_stop {
                    tr!("Usate tutte le {} iterazioni: si può alzare il massimo.", "All {} iterations used: the maximum can be raised.", r.iterations)
                } else {
                    tr!("{} iterazioni.", "{} iterations.", r.iterations)
                };
                hint(ui, &text);
            }
            ParamSlider::new(tl("Anti-rumore"), &mut p.damping, 0.0..=5.0, auto.damping).suffix(" σ").help(tl("Smette di \"inseguire\" variazioni piccole come il rumore (damped RL)")).show(ui);
            ParamSlider::new("Anti-ringing", &mut p.deringing, 0.0..=1.0, auto.deringing)
                .help(tl("Durante le iterazioni, sul bordo e nel cielo (l'area del Dering), la stima non può uscire dall'intervallo dell'immagine osservata: gli anelli non si formano. 0 = spento"))
                .show(ui);
            ui.add_space(theme::space::S);
            toggle_row(ui, &mut p.accelerate, tl("Accelerazione Biggs–Andrews")).on_hover_text(tl("Stessa qualità con molte meno iterazioni"));
            ui.add_space(theme::space::S);
            ParamSlider::new(tl("Regolarizzazione TV"), &mut p.tv_lambda, 0.0..=0.02, auto.tv_lambda)
                .decimals(4)
                .help(tl("Total Variation (Dey 2006): riduce ringing e rumore sui bordi. Tipico 0.001–0.003"))
                .show(ui);
        }
        DeconvAlgorithm::Wiener => {
            field_label(ui, tl("Rumore"));
            toggle_row(ui, &mut p.auto_k, tl("Rapporto rumore automatico")).on_hover_text(tl("Calcolato dal rumore misurato sull'immagine"));
            ui.add_enabled_ui(!p.auto_k, |ui| {
                ParamSlider::new(tl("Rapporto rumore"), &mut p.wiener_k, 0.0001..=0.5, 0.01).decimals(4).logarithmic().help(tl("Più alto = più morbido e meno rumore")).show(ui);
            });
        }
    }
    color_mode(ui, &mut p.color);
    if p.color == ColorMode::Rgb && !matches!(p.psf, Psf::Measured { .. }) {
        field_label(ui, tl("Sfocatura per canale"));
        hint(ui, tl("Quanto è più larga la PSF di ogni canale (il seeing sfoca di più il blu)."));
        for (k, name) in [tl("Rosso"), tl("Verde"), tl("Blu")].into_iter().enumerate() {
            ParamSlider::new(name, &mut p.channel_scale[k], 0.5..=2.0, auto.channel_scale[k]).suffix("×").show(ui);
        }
    }
}

/// Switch PSF family keeping the FWHM (Airy from the equipment when known, else a typical
/// telescope, then widened or narrowed to the same FWHM).
pub fn convert_psf(psf: Psf, kind: u8, optics: Option<ps_core::equipment::Optics>) -> Psf {
    let fwhm = psf.fwhm_px();
    match kind {
        0 => Psf::Gaussian { sigma: (fwhm / 2.3548).max(0.3) },
        1 => Psf::Moffat { fwhm: fwhm.max(0.5), beta: if let Psf::Moffat { beta, .. } = psf { beta } else { 2.0 } },
        _ => optics.map_or(Psf::Airy { aperture_mm: 235.0, wavelength_nm: 550.0, arcsec_per_px: 0.1, obstruction: 0.33 }, |o| o.psf).with_fwhm(fwhm),
    }
}

/// Texture cache for the PSF thumbnail.
#[derive(Default)]
pub struct PsfPreview {
    kernel: Option<Kernel2D>,
    texture: Option<TextureHandle>,
}

impl PsfPreview {
    fn show(&mut self, ui: &mut Ui, k: &Kernel2D, side: f32) {
        if self.kernel.as_ref() != Some(k) || self.texture.is_none() {
            let size = k.size();
            let max = k.data.iter().copied().fold(f32::MIN, f32::max).max(1e-12);
            let [r, g, b, _] = ACCENT.to_array();
            let pixels = k
                .data
                .iter()
                .map(|&v| {
                    // Square root lifts the faint wings and Airy rings into view.
                    let t = (v / max).max(0.0).sqrt();
                    Color32::from_rgb((r as f32 * t) as u8, (g as f32 * t) as u8, (b as f32 * t) as u8)
                })
                .collect();
            let image = egui::ColorImage::new([size, size], pixels);
            self.texture = Some(ui.ctx().load_texture("psf", image, TextureOptions::NEAREST));
            self.kernel = Some(k.clone());
        }
        let texture = self.texture.as_ref().unwrap();
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::same(theme::radius::M), Color32::BLACK);
        // Show at most ±12 px around the centre so small PSFs stay legible.
        let size = texture.size()[0] as f32;
        let visible = size.min(25.0) / size;
        let uv = egui::Rect::from_center_size(egui::pos2(0.5, 0.5), Vec2::splat(visible));
        ui.painter().image(texture.id(), rect.shrink(4.0), uv, Color32::WHITE);
    }
}

// ---- smart sharpening ---------------------------------------------------------------------

/// Colour of the finest detail present, over the periods `range` spans: from white-yellow
/// (finest) through orange and red to violet (coarsest). `None` where there is no detail.
pub fn resolution_colour(period: f32, range: (f32, f32)) -> Option<Color32> {
    if period <= 0.0 {
        return None;
    }
    let (lo, hi) = (range.0.max(0.1).ln(), range.1.max(range.0 * 1.01).ln());
    let t = ((period.ln() - lo) / (hi - lo)).clamp(0.0, 1.0);
    let stops = [(255.0, 250.0, 200.0), (250.0, 190.0, 70.0), (225.0, 90.0, 60.0), (150.0, 60.0, 170.0), (60.0, 70.0, 160.0)];
    let x = t * (stops.len() - 1) as f32;
    let (i, f) = ((x.floor() as usize).min(stops.len() - 2), x - x.floor());
    let (a, b) = (stops[i], stops[i + 1]);
    let mix = |p: f32, q: f32| (p + (q - p) * f) as u8;
    Some(Color32::from_rgb(mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2)))
}

/// What the final sharpening receives: every earlier sharpening step, as chips joined by arrows
/// (the ones acting lit), ending in this one.
fn input_chain(ui: &mut Ui, upstream: &[(Stage, bool)]) {
    let steps: Vec<&str> = upstream.iter().filter(|(_, on)| *on).map(|(s, _)| s.name()).collect();
    let chain = if steps.is_empty() { tl("l'immagine così com'è").to_string() } else { steps.join(" → ") };
    ui.horizontal(|ui| {
        ui.label(ICON_HELP.rich_text().size(theme::size::ICON_SMALL).color(TEXT_WEAK)).on_hover_text(tr!("Lavora sul risultato di: {chain} → questa scheda.\nNon parte dall'immagine grezza: prende tutto ciò che le schede sopra hanno già fatto e aggiunge solo la nitidezza che manca. Di solito basta questa.", "Works on the result of: {chain} → this card.\nIt does not start from the raw image: it takes everything the cards above have already done and adds only the sharpness that is missing. This one is usually enough."
        ));
        ui.label(RichText::new(tl("Dopo le altre nitidezze")).size(theme::size::SMALL).color(TEXT_WEAK));
    });
}

/// Set while the control choosing what the smart sharpening shows over the image is on screen.
pub const SMART_ZONES_SWITCH_SHOWN: &str = "smart-zones-switch-shown";

/// What the learned curve shows besides the settings.
pub struct LearnedView<'a> {
    /// What was measured on the image (the curve explains itself with it).
    pub analysis: &'a Analysis,
    /// The curve under the three hypotheses on the seeing, as thumbnails to pick from.
    pub thumbs: &'a [(ps_core::learned::Night, egui::TextureHandle)],
    /// They are being made.
    pub busy: bool,
}

/// `view`: what is shown over the image; `legend`: the periods (px) the resolution colours span.
/// `upstream`: the sharpening steps before it, with whether each changes the image.
pub fn smart_body(ui: &mut Ui, p: &mut SmartParams, auto: &SmartParams, view: &mut SmartView, legend: Option<(f32, f32)>, upstream: &[(Stage, bool)], learned: LearnedView) {
    let analysis = learned.analysis;
    input_chain(ui, upstream);
    ui.add_space(theme::space::S);
    smart_controls(ui, p, auto, Some(analysis));
    if p.curve == SmartCurve::Learned {
        night_choice(ui, p, &learned);
        learned_why(ui, p, analysis);
    }
    if p.curve == SmartCurve::Network {
        network_note(ui, analysis);
    }
    smart_rest(ui, p, view, legend, analysis);
}

/// What the network's curve rests on: the subject, the sky, how sure it is.
fn network_note(ui: &mut Ui, analysis: &Analysis) {
    let Some(n) = &analysis.curve_net else { return };
    let mut lines = vec![tr!("Rete per {}: picco della spinta su dettagli di {:.1} px", "Network for {}: boost peaks on {:.1} px detail", n.body.label(), 1.0 / n.cutoff.max(1e-3))];
    lines.push(match n.sky_note {
        Some(why) => tr!("Cielo non usato: {}", "Sky not used: {}", tl(why)),
        None => tl("Rumore misurato nel cielo attorno al disco").to_string(),
    });
    if n.spread > 0.3 {
        lines.push(tl("Le reti non sono d'accordo su questa immagine: confronta con le altre curve").to_string());
    }
    ui.add_space(theme::space::XS);
    for l in lines {
        ui.label(RichText::new(l).size(theme::size::SMALL).color(TEXT_WEAK));
    }
}

fn night_name(n: ps_core::learned::Night) -> &'static str {
    match n {
        ps_core::learned::Night::Calm => tl("Seeing calmo"),
        ps_core::learned::Night::Average => tl("Seeing medio"),
        ps_core::learned::Night::Turbulent => tl("Seeing turbolento"),
    }
}

/// How much halo the night's seeing left can't be told well from the image: when the three
/// hypotheses give different curves, the subject under each, side by side; a click picks one.
fn night_choice(ui: &mut Ui, p: &mut SmartParams, nights: &LearnedView) {
    if !ps_core::learned::nights_differ(&p.learned_nights) {
        if !p.learned_nights.is_empty() {
            note(ui, tl("Seeing calmo, medio o turbolento danno quasi la stessa curva: nessun dubbio da sciogliere."));
        }
        return;
    }
    advanced(ui, "smart-nights", tl("Tre ipotesi sul seeing"), true, |ui| {
        note(ui, tl("Quanto alone ha lasciato il seeing non si capisce bene dall'immagine. Scegli la versione che sembra più giusta (passa sopra per ingrandire)."));
        if nights.thumbs.is_empty() {
            if nights.busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(tl("Preparo le anteprime…")).size(theme::size::SMALL).color(TEXT_WEAK));
                });
            }
            return;
        }
        let gap = theme::space::S;
        let side = ((ui.available_width() - 2.0 * gap) / 3.0).floor().max(40.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (night, texture) in nights.thumbs {
                let chosen = p.night == Some(*night);
                ui.vertical(|ui| {
                    ui.set_width(side);
                    let image = egui::Image::new(texture).fit_to_exact_size(Vec2::splat(side)).corner_radius(CornerRadius::same(theme::radius::S)).sense(Sense::click());
                    let response = ui.add(image).on_hover_ui(|ui| {
                        ui.add(egui::Image::new(texture).fit_to_exact_size(Vec2::splat(320.0)));
                    });
                    if chosen {
                        ui.painter().rect_stroke(response.rect.expand(1.5), CornerRadius::same(theme::radius::S), Stroke::new(2.0, ACCENT), egui::StrokeKind::Outside);
                    }
                    if response.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        // The strength stays as it is: the hypotheses differ in shape only, so
                        // they compare at the same sharpness and the slider moves all of them.
                        p.night = if chosen { None } else { Some(*night) };
                    }
                    ui.label(RichText::new(night_name(*night)).size(theme::size::SMALL).color(if chosen { ACCENT } else { TEXT_WEAK }));
                });
            }
        });
        let text = match p.night {
            Some(n) => tr!("In uso: {}. Clic di nuovo per tornare alla scelta del modello.", "In use: {}. Click again to go back to the model's choice.", night_name(n)),
            None => tl("In uso: la scelta del modello, che tiene conto di tutte e tre.").to_string(),
        };
        note(ui, &text);
    });
}

/// Widths (px) of a banded globe's belts and zones as a range of periods of detail: a band `w`
/// wide is mostly detail of period `2w`.
fn band_periods(analysis: &Analysis) -> Option<(f32, f32)> {
    let b = analysis.bands.as_ref()?;
    let all: Vec<f32> = b.dark.iter().chain(&b.bright).copied().collect();
    let (lo, hi) = (all.iter().copied().fold(f32::MAX, f32::min), all.iter().copied().fold(0.0f32, f32::max));
    (hi > 0.0).then_some((2.0 * lo, 2.0 * hi))
}

/// Why the learned curve is what it is: what was measured, where it falls on the curve, and
/// which of those pushed the model's answer up or down against an average image.
fn learned_why(ui: &mut Ui, p: &SmartParams, analysis: &Analysis) {
    let Some(why) = ps_core::learned::explain(analysis) else { return };
    let cutoff = if p.cutoff > 0.0 { p.cutoff } else { analysis.spectral.map_or(0.2, |s| s.cutoff) };
    let gain = |period: f32| p.target(1.0 / period.max(1.0), cutoff);
    advanced(ui, "smart-learned-why", tl("Perché questa curva"), false, |ui| {
        let line = |ui: &mut Ui, text: String| {
            ui.add(egui::Label::new(RichText::new(format!("• {text}")).size(theme::size::SMALL).color(TEXT_WEAK)).wrap());
        };
        ui.label(subheading(tl("Cosa ha misurato")));
        let finest = 1.0 / cutoff;
        line(ui, tr!("Dettaglio più fine: {finest:.1} px, rinforzato ×{:.1}", "Finest detail: {finest:.1} px, boosted ×{:.1}", gain(finest)));
        if let Some(b) = &analysis.bands {
            let range = |v: &[f32]| match (v.first(), v.last()) {
                (Some(a), Some(z)) if (z - a) >= 1.0 => format!("{a:.0}–{z:.0} px"),
                (Some(a), _) => format!("{a:.0} px"),
                _ => "—".to_string(),
            };
            line(ui, tr!("Bande scure: {}, larghe {}", "Dark belts: {}, {} wide", b.dark.len(), range(&b.dark)));
            if !b.bright.is_empty() {
                line(ui, tr!("Zone chiare: {}, larghe {}", "Bright zones: {}, {} wide", b.bright.len(), range(&b.bright)));
            }
            if let Some((lo, hi)) = band_periods(analysis) {
                line(ui, tr!("Su quelle dimensioni la curva rinforza ×{:.1}–{:.1}", "At those sizes the curve boosts ×{:.1}–{:.1}", gain(hi), gain(lo)));
            }
        }
        if let Some(b) = analysis.bands.as_ref().filter(|b| b.storms > 0.0) {
            line(ui, tr!("Dettaglio che attraversa le bande (tempeste, festoni): {:.0} %", "Detail breaking across the bands (storms, festoons): {:.0} %", b.storms * 100.0));
        }
        if let Some(d) = analysis.red_spot {
            line(ui, tr!("Macchia Rossa: {d:.0} px, rinforzata ×{:.1}", "Great Red Spot: {d:.0} px, boosted ×{:.1}", gain(2.0 * d)));
        }
        if let Some(r) = analysis.rings {
            line(ui, tr!("Anelli: {:.0} px; divisione di Cassini profonda {:.0} %", "Rings: {:.0} px; Cassini division {:.0} % deep", 2.0 * r.outer, r.cassini * 100.0));
        }
        let size = analysis.subject_size;
        let colour = if analysis.colour { tl("a colori") } else { tl("in bianco e nero") };
        let body = analysis.planet.map_or(String::new(), |b| format!("{}, ", b.label()));
        line(ui, tr!("Soggetto: {body}{size:.0} px, {colour}", "Subject: {body}{size:.0} px, {colour}"));
        line(ui, tr!("Segnale sul rumore: {:.0}", "Signal over noise: {:.0}", analysis.snr));
        ui.add_space(theme::space::S);
        ui.label(subheading(tl("Cosa ha pesato di più")));
        hint(ui, tl("Rispetto a un'immagine media fra quelle su cui ha imparato."));
        let mut factors = why.factors.clone();
        factors.sort_by(|a, b| (b.1.abs() + b.2.abs()).total_cmp(&(a.1.abs() + a.2.abs())));
        let percent = |ln: f32| {
            let v = (ln.exp() - 1.0) * 100.0;
            if v.abs() < 0.5 { "0 %".to_string() } else { format!("{v:+.0} %") }
        };
        for &(factor, peak, broad) in factors.iter().take(3) {
            let name = match factor {
                ps_core::learned::Factor::Cutoff => tl("Dove finisce il dettaglio"),
                ps_core::learned::Factor::Noise => tl("Il rumore"),
                ps_core::learned::Factor::Spectrum => tl("Come sfuma il dettaglio"),
                ps_core::learned::Factor::Size => tl("La grandezza del soggetto"),
                ps_core::learned::Factor::Colour => tl("Colore o bianco e nero"),
                ps_core::learned::Factor::Subject => tl("Il tipo di soggetto"),
                ps_core::learned::Factor::Bands => tl("Le bande del pianeta"),
                ps_core::learned::Factor::Storms => tl("Tempeste e festoni"),
                ps_core::learned::Factor::RedSpot => tl("La Macchia Rossa"),
                ps_core::learned::Factor::Rings => tl("Anelli e divisione di Cassini"),
            };
            line(ui, tr!("{name}: picco {}, strutture grandi {}", "{name}: peak {}, broad structures {}", percent(peak), percent(broad)));
        }
    });
}

/// The main controls: how much, where, which curve, how much to spare the limb.
/// `analysis`: the image's, to choose how the learned curve treats colour (none for a layer:
/// colour then stays as the image's automatic setting).
fn smart_controls(ui: &mut Ui, p: &mut SmartParams, auto: &SmartParams, analysis: Option<&Analysis>) {
    let mut strength = p.strength * 100.0;
    if ParamSlider::new(tl("Nitidezza"), &mut strength, 0.0..=ps_core::smart::MAX_STRENGTH * 100.0, 0.0)
        .decimals(0)
        .suffix(" %")
        .help(tl("Quanto rinforzare il dettaglio vero. 100 % = quanto fa di solito BlurXTerminator; oltre si spinge di più. Più è alta, più pulisce anche la grana oltre il dettaglio più fine."))
        .show(ui)
    {
        p.strength = strength / 100.0;
    }
    let mut peak = p.peak * 100.0;
    if ParamSlider::new(tl("Forma della risposta"), &mut peak, 60.0..=140.0, auto.peak * 100.0)
        .decimals(0)
        .suffix(" %")
        .help(tl("Su quale dimensione di dettaglio cade la spinta massima, rispetto al dettaglio più fine misurato: più alto = più fine (più nitido ma più rumore), più basso = strutture più grandi"))
        .show(ui)
    {
        p.peak = peak / 100.0;
    }
    ui.add_space(theme::space::S);
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl("Curva")).size(theme::size::BODY));
        crate::widgets::help_icon(ui, p.curve.description());
        egui::ComboBox::from_id_salt("smart-curve").width(170.0).selected_text(RichText::new(p.curve_label(p.curve)).size(theme::size::BODY)).show_ui(ui, |ui| {
            // The standard curve, and the learned one when there is a network for the subject
            // (Jupiter for now). A project saved with the older learned shape keeps showing it.
            let network = (!p.network.is_empty()).then_some(SmartCurve::Network);
            let older = (p.curve == SmartCurve::Learned).then_some(SmartCurve::Learned);
            for curve in network.into_iter().chain(older).chain(SmartCurve::ALL) {
                let text = (RichText::new(p.curve_label(curve)).size(theme::size::BODY), RichText::new(if curve == auto.curve { tl("  predefinita") } else { "" }).size(theme::size::SMALL).color(TEXT_WEAK));
                if ui.add(egui::Button::selectable(curve == p.curve, text)).on_hover_text(curve.description()).clicked() {
                    // A learned shape comes with its own strength, the network's too.
                    let suggested = match curve {
                        SmartCurve::Learned => p.learned_strength,
                        SmartCurve::Network => p.network_strength,
                        _ => 0.0,
                    };
                    if curve != p.curve && suggested > 0.0 {
                        p.strength = suggested;
                    }
                    // And with its own way of treating colour (R, G, B on a colour planet).
                    let own_colour = |c: SmartCurve| matches!(c, SmartCurve::Learned | SmartCurve::Network);
                    if curve != p.curve && (own_colour(curve) || own_colour(p.curve)) {
                        p.color = match analysis {
                            Some(a) if own_colour(curve) => ps_core::preset::learned_colour(a),
                            _ => auto.color,
                        };
                    }
                    // Saturn's learned curves were measured best with no edge protection (on the
                    // simulated stacks it held back the globe, its limb included, and the rings):
                    // choosing them (the default there) starts it at 0, the other curves get Saturn's usual one.
                    if curve != p.curve && analysis.is_some_and(|a| a.kind == ps_core::analysis::ImageKind::Saturn && a.curve_net.is_some()) && (curve == SmartCurve::Network || p.curve == SmartCurve::Network) {
                        p.limb_protection = if curve == SmartCurve::Network { 0.0 } else { ps_core::preset::SATURN_LIMB.0 };
                    }
                    p.curve = curve;
                }
            }
        });
    });
    ParamSlider::new(tl("Protezione del bordo"), &mut p.limb_protection, 0.0..=1.0, auto.limb_protection)
        .help(tl("Meno nitidezza dove il soggetto confina con il cielo (bordo del disco, anelli), dentro e subito fuori dal bordo, dove si formano gli aloni. Il resto del disco non cambia"))
        .show(ui);
}

/// The final sharpening's explanation, graph, map over the image and advanced settings.
fn smart_rest(ui: &mut Ui, p: &mut SmartParams, view: &mut SmartView, legend: Option<(f32, f32)>, analysis: &Analysis) {
    ui.add_space(theme::space::S);
    let period = if p.base_cutoff() > 0.0 { format!("{:.1} px", 1.0 / p.base_cutoff()) } else { tl("quello misurato sull'immagine").to_string() };
    ui.horizontal(|ui| {
        ui.label(subheading(tl("Curva di risposta")));
        crate::widgets::help_icon(ui, &tr!("Aggiunge solo la nitidezza che ancora manca, fino al dettaglio più fine misurato: {period}.", "Adds only the sharpness that is still missing, down to the finest measured detail: {period}."));
    });
    response_graph(ui, p, band_periods(analysis));
    ui.add_space(theme::space::S);
    field_label(ui, tl("Mostra sull'immagine"));
    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique(SMART_ZONES_SWITCH_SHOWN), true));
    segmented(ui, view, &[(SmartView::None, None, tl("Niente")), (SmartView::HoldBack, None, tl("Dove frena")), (SmartView::Resolution, None, tl("Risoluzione"))]);
    match *view {
        SmartView::None => {}
        SmartView::HoldBack => {
            ui.horizontal_wrapped(|ui| {
                let mut items = vec![(ZONES_COLOUR, tl("Segui le zone: solo rumore")), (EDGE_COLOUR, tl("Protezione del bordo"))];
                if !p.include_sky {
                    items.push((SKY_COLOUR, tl("Cielo escluso")));
                }
                for (colour, text) in items {
                    swatch(ui, Color32::from_rgb(colour[0], colour[1], colour[2]));
                    ui.label(RichText::new(text).size(theme::size::SMALL).color(TEXT_WEAK));
                }
            });
            hint(ui, tl("Più il colore è intenso, più la nitidezza è ridotta lì. Dove l'immagine resta com'è, la nitidezza agisce piena."));
        }
        SmartView::Resolution => match legend {
            Some(range) => {
                resolution_legend(ui, range);
                hint(ui, tl("La dimensione del dettaglio presente in ogni zona del soggetto: più chiaro = più fine. Grigio scuro: niente sopra le zone più lisce. Cielo e bordo del disco non sono colorati."));
            }
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(tl("Calcolo della mappa…")).size(theme::size::SMALL).color(TEXT_WEAK));
                });
            }
        },
    }
    advanced(ui, "smart-advanced", tl("AVANZATE"), false, |ui| {
        let mut leave_sky = !p.include_sky;
        toggle_row(ui, &mut leave_sky, tl("Escludi il cielo")).on_hover_text(tl("Rende nitidi solo pianeta, anelli e lune. Il cielo contiene solo rumore, e la nitidezza lì farebbe solo grana e aloni accanto al bordo"));
        p.include_sky = !leave_sky;
        hint(ui, if leave_sky { tl("Il cielo resta com'è, perché lì c'è solo rumore.") } else { tl("La nitidezza agisce anche sul cielo e sulle zone scure.") });
        toggle_row(ui, &mut p.adaptive, tl("Segui le zone")).on_hover_text(tl("Rinforza ogni scala solo dove contiene dettaglio vero e non rumore. Spento = la stessa nitidezza ovunque"));
        toggle_row(ui, &mut p.protect_highlights, tl("Proteggi i bianchi")).on_hover_text(tl("Le zone più luminose si avvicinano al bianco senza mai bruciarsi, così si può spingere la nitidezza del resto"));
        color_mode(ui, &mut p.color);
    });
}

fn swatch(ui: &mut Ui, colour: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(12.0, 12.0), Sense::hover());
    ui.painter().rect_filled(rect, 2.0, colour);
}

/// The resolution map's colour bar, with the periods (px) at a few points.
fn resolution_legend(ui: &mut Ui, range: (f32, f32)) {
    let width = ui.available_width() - 4.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::hover());
    let painter = ui.painter_at(rect);
    let bar = egui::Rect::from_min_size(rect.min, Vec2::new(width, 12.0));
    const STEPS: usize = 48;
    for k in 0..STEPS {
        let t = (k as f32 + 0.5) / STEPS as f32;
        let period = range.0 * (range.1 / range.0).powf(t);
        let x0 = bar.left() + k as f32 / STEPS as f32 * bar.width();
        let cell = egui::Rect::from_min_max(egui::pos2(x0, bar.top()), egui::pos2(x0 + bar.width() / STEPS as f32 + 0.5, bar.bottom()));
        painter.rect_filled(cell, 0.0, resolution_colour(period, range).unwrap_or(Color32::BLACK));
    }
    for k in 0..5 {
        let t = k as f32 / 4.0;
        let period = range.0 * (range.1 / range.0).powf(t);
        let x = bar.left() + t * bar.width();
        let align = match k {
            0 => egui::Align2::LEFT_TOP,
            4 => egui::Align2::RIGHT_TOP,
            _ => egui::Align2::CENTER_TOP,
        };
        let text = if period < 10.0 { format!("{period:.1} px") } else { format!("{period:.0} px") };
        painter.text(egui::pos2(x, bar.bottom() + 3.0), align, text, egui::FontId::proportional(theme::size::SMALL), TEXT_WEAK);
    }
}

/// Colours of the map of where the smart sharpening holds back.
pub const ZONES_COLOUR: [u8; 3] = [70, 150, 255];
pub const EDGE_COLOUR: [u8; 3] = [255, 150, 40];
pub const SKY_COLOUR: [u8; 3] = [120, 120, 135];

/// The target response: how much each size of detail is amplified (1 = unchanged). `bands`:
/// the periods (px) a banded globe's belts and zones span, shaded.
fn response_graph(ui: &mut Ui, p: &SmartParams, bands: Option<(f32, f32)>) {
    let cutoff = if p.base_cutoff() > 0.0 { p.base_cutoff() } else { 0.2 };
    let width = ui.available_width() - 4.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 90.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, BG);
    let plot = rect.shrink2(Vec2::new(8.0, 12.0));
    let (lo, hi) = (0.01f32.ln(), 0.5f32.ln());
    let x = |f: f32| plot.left() + (f.ln() - lo) / (hi - lo) * plot.width();
    let peak = (0..=80).map(|i| p.target(0.01 * 50f32.powf(i as f32 / 80.0), cutoff)).fold(1.0f32, f32::max);
    let top = (peak * 1.15).max(4.0);
    let y = |g: f32| plot.bottom() - g.clamp(0.0, top) / top * plot.height();
    painter.line_segment([egui::pos2(plot.left(), y(1.0)), egui::pos2(plot.right(), y(1.0))], Stroke::new(1.0, BORDER));
    if let Some((short, long)) = bands {
        let span = egui::Rect::from_x_y_ranges(x(1.0 / long.max(2.0))..=x(1.0 / short.max(2.0)), plot.top()..=plot.bottom());
        painter.rect_filled(span, 0.0, ACCENT_DIM.gamma_multiply(0.35));
        painter.text(egui::pos2(span.center().x, plot.bottom() - 2.0), egui::Align2::CENTER_BOTTOM, tl("bande"), egui::FontId::proportional(theme::size::CHART), TEXT_WEAK);
    }
    for px in [64.0f32, 16.0, 4.0, 2.0] {
        painter.text(egui::pos2(x(1.0 / px), rect.bottom() - 1.0), egui::Align2::CENTER_BOTTOM, format!("{px:.0} px"), egui::FontId::proportional(theme::size::CHART), TEXT_WEAK);
    }
    let points: Vec<egui::Pos2> = (0..=80).map(|i| 0.01 * 50f32.powf(i as f32 / 80.0)).map(|f| egui::pos2(x(f), y(p.target(f, cutoff)))).collect();
    painter.add(egui::Shape::line(points, Stroke::new(1.8, ACCENT)));
    let xc = x(cutoff);
    painter.line_segment([egui::pos2(xc, plot.top()), egui::pos2(xc, plot.bottom())], Stroke::new(1.0, TEXT_WEAK));
    painter.text(egui::pos2(xc + 3.0, plot.top()), egui::Align2::LEFT_TOP, tl("limite del dettaglio"), egui::FontId::proportional(theme::size::CHART), TEXT_WEAK);
    painter.text(egui::pos2(plot.left(), plot.top()), egui::Align2::LEFT_TOP, tr!("picco ×{peak:.1}", "peak ×{peak:.1}"), egui::FontId::proportional(theme::size::CHART), ACCENT);
}

// ---- wavelets ----------------------------------------------------------------------------

fn layer_name(j: usize) -> &'static str {
    match j {
        0 => tl("Dettagli finissimi"),
        1 => tl("Dettagli fini"),
        2 => tl("Dettagli medi"),
        3 => tl("Strutture medie"),
        4 => tl("Strutture grandi"),
        _ => tl("Strutture molto grandi"),
    }
}

/// What the wavelet card needs besides the settings.
pub struct WaveletView<'a> {
    /// The image's starting point: what each control's reset goes back to.
    pub start: &'a WaveletParams,
    /// Reasons for the automatic choices; `None` for layers, which share the global transform
    /// settings and don't show the advanced section.
    pub why: Option<&'a [String]>,
    /// Finest real detail of the image (cycles/px), marked on the response graph.
    pub cutoff: Option<f32>,
}

pub fn wavelet_body(ui: &mut Ui, p: &mut WaveletParams, view: WaveletView) {
    let WaveletView { start, why, cutoff } = view;
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl("Dal dettaglio più fine")).size(theme::size::SMALL).color(TEXT_WEAK));
        crate::widgets::help_icon(ui, tl("Nitidezza e rumore per ogni dimensione del dettaglio, dalla più fine"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, ICON_RESTART_ALT, tl("Azzera tutti i livelli")).clicked() {
                p.layers.iter_mut().for_each(|l| *l = WaveletLayer::default());
                (p.amplify, p.grain_denoise) = (1.0, 0.0);
            }
        });
    });
    if why.is_some() {
        let mut free = p.scale_mode == ScaleMode::Free;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl("Scale")).color(TEXT_WEAK));
            crate::widgets::help_icon(
                ui,
                if free {
                    tl("Il primo livello parte da dove finisce il dettaglio vero dell'immagine, misurato sul suo spettro. Quello che è più fine è solo grana: non viene mai reso più nitido.")
                } else {
                    tl("Le scale classiche: ogni livello raddoppia partendo da un passo intero (1 o 2 px). Il primo livello spesso contiene quasi solo rumore e il secondo è già un po' grosso.")
                },
            );
        });
        // The app re-derives the transform (and carries the gains over) when this changes.
        if segmented(ui, &mut free, &[(true, None, tl("Libere")), (false, None, tl("Classiche 1·2·4·8"))]) {
            p.scale_mode = if free { ScaleMode::Free } else { ScaleMode::Dyadic };
        }
    }
    ui.add_space(theme::space::XS);
    if p.scale_mode == ScaleMode::Free {
        let below = ps_core::wavelet::grain_period(p).unwrap_or(2.0 * p.first_scale);
        grain_row(ui, below, &mut p.grain_denoise);
    }
    let periods = ps_core::wavelet::layer_periods(p);
    for (j, &period) in periods.iter().enumerate().take(p.layers.len()) {
        let scale = p.scale(j);
        layer_row(ui, j, scale, period, &mut p.layers[j]);
    }
    advanced(ui, "wavelet-response", tl("Risposta complessiva e protezioni"), false, |ui| {
        wavelet_response_graph(ui, p, cutoff);
        ui.add_space(theme::space::XS);
        ParamSlider::new(tl("Sopra il rumore"), &mut p.noise_adaptive, 0.0..=5.0, start.noise_adaptive)
            .suffix(" σ")
            .help(tl("Nitidezza adattiva: un dettaglio riceve tutta la nitidezza solo se supera il rumore di questo numero di σ, meno se è più debole. Si può spingere di più senza far crescere la grana. 0 = spento"))
            .show(ui);
        ParamSlider::new(tl("Protezione bordi"), &mut p.edge_protection, 0.0..=1.0, start.edge_protection)
            .help(tl("Meno nitidezza sui bordi molto forti (lembo, anelli), dove si formano gli aloni. 0 = spenta, 1 = nessuna nitidezza in più sui bordi più forti"))
            .show(ui);
    });
    if let Some(why) = why {
        advanced(ui, "wavelet-advanced", tl("AVANZATE"), false, |ui| {
            wavelet_advanced(ui, p, start);
            why_box(ui, why);
        });
    }
}

/// What is finer than the first free-scale layer: only ever cleaned.
fn grain_row(ui: &mut Ui, below: f32, denoise: &mut f32) {
    let active = *denoise != 0.0;
    egui::Frame::new()
        .fill(BG)
        .corner_radius(CornerRadius::same(theme::radius::L))
        .inner_margin(egui::Margin::symmetric(10, 5))
        .stroke(Stroke::new(1.0, if active { ACCENT_DIM } else { Color32::TRANSPARENT }))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl("Grana")).strong().color(if active { TEXT } else { TEXT_WEAK }));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(tr!("dettagli sotto ≈{} px", "details below ≈{} px", scale_label(below))).size(theme::size::SMALL).color(TEXT_WEAK))
                        .on_hover_text(tl("Periodo del dettaglio: più fine di così la grana ne contiene più del primo livello"));
                });
            });
            ParamSlider::new(tl("Rumore"), denoise, 0.0..=5.0, 0.0)
                .suffix(" σ")
                .help(tl("Più fine del primo livello c'è solo rumore: qui si può solo ripulire. Elimina le variazioni più piccole di N volte il rumore stimato"))
                .show(ui);
        });
    ui.add_space(theme::space::S);
}

/// "1", "1.5", "3.2": sizes in pixels without needless decimals.
fn scale_label(px: f32) -> String {
    if (px - px.round()).abs() < 0.05 { format!("{px:.0}") } else { format!("{px:.1}") }
}

/// `period`: the size of detail the layer acts on most (px); `scale`: the layer's own size.
fn layer_row(ui: &mut Ui, j: usize, scale: f32, period: f32, layer: &mut WaveletLayer) {
    let active = layer.gain != 0.0 || layer.denoise != 0.0;
    ui.push_id(j, |ui| {
        egui::Frame::new()
            .fill(BG)
            .corner_radius(CornerRadius::same(theme::radius::L))
            .inner_margin(egui::Margin::symmetric(10, 5))
            .stroke(Stroke::new(1.0, if active { ACCENT_DIM } else { Color32::TRANSPARENT }))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                    ui.painter().circle_filled(rect.center(), 10.0, if active { ACCENT } else { SURFACE_HOVER });
                    let number_color = if active { Color32::BLACK } else { TEXT };
                    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, format!("{}", j + 1), egui::FontId::proportional(11.0), number_color);
                    ui.label(RichText::new(layer_name(j)).strong().color(if active { TEXT } else { TEXT_WEAK }));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if (active || layer.mult != 1.0) && icon_button(ui, ICON_RESTART_ALT, tl("Azzera livello")).clicked() {
                            *layer = WaveletLayer::default();
                        }
                        crate::widgets::stepper(ui, &mut layer.mult, 1.0..=2.5, 0.1, "×")
                            .on_hover_text(tl("Moltiplicatore di questo livello: moltiplica la sua nitidezza quando il cursore a fondo scala non basta"));
                        ui.label(RichText::new(tr!("dettagli ≈{} px", "details ≈{} px", scale_label(period))).size(theme::size::SMALL).color(TEXT_WEAK))
                            .on_hover_text(tr!("Agisce soprattutto sui dettagli con un periodo di circa {} px (scala del livello {} px)", "Acts mainly on details with a period of about {} px (level scale {} px)", scale_label(period), scale_label(scale)));
                    });
                });
                // Linear: a logarithmic scale spent three quarters of the track below a gain of 1,
                // where nothing visible happens.
                ParamSlider::new(tl("Nitidezza"), &mut layer.gain, -1.0..=8.0, 0.0).help(tl("0 = invariato, 1 = dettaglio raddoppiato, −1 = livello rimosso")).show(ui);
                ParamSlider::new(tl("Rumore"), &mut layer.denoise, 0.0..=5.0, 0.0)
                    .suffix(" σ")
                    .help(tl("Elimina le variazioni più piccole di N volte il rumore stimato su questo livello"))
                    .show(ui);
            });
    });
    ui.add_space(theme::space::S);
}

fn wavelet_advanced(ui: &mut Ui, p: &mut WaveletParams, start: &WaveletParams) {
    let mut levels = p.layers.len();
    if ParamSlider::new(tl("Numero di livelli"), &mut levels, 1..=MAX_LAYERS, start.layers.len()).decimals(0).show(ui) {
        p.layers.resize(levels, WaveletLayer::default());
    }
    if p.scale_mode == ScaleMode::Free {
        ParamSlider::new(tl("Primo livello"), &mut p.first_scale, 1.0..=4.0, start.first_scale)
            .suffix(" px")
            .help(tl("Dimensione del livello più fine (agisce su dettagli circa 3 volte più grandi); ogni livello successivo la raddoppia. Scelta in automatico dallo spettro dell'immagine"))
            .show(ui);
        p.first_scale = (p.first_scale * 20.0).round() / 20.0;
    } else {
        classic_scales(ui, p, start);
    }
    field_label(ui, tl("Soglia del rumore"));
    hint(ui, tl("Morbida riduce tutti i coefficienti. Netta azzera solo quelli sotto soglia: più dettaglio, più artefatti."));
    segmented(ui, &mut p.threshold, &[(ThresholdMode::Soft, None, tl("Morbida")), (ThresholdMode::Hard, None, tl("Netta"))]);
    color_mode(ui, &mut p.color);
}

fn classic_scales(ui: &mut Ui, p: &mut WaveletParams, start: &WaveletParams) {
    field_label(ui, "Kernel");
    let mut kernel = match p.kernel {
        WaveletKernel::B3Spline => 0,
        WaveletKernel::Linear => 1,
        WaveletKernel::Gaussian { .. } => 2,
    };
    hint(ui, tl("Il filtro tra una scala e l'altra. Decide quanto sono \"morbidi\" i livelli."));
    if segmented(ui, &mut kernel, &[(0, None, "B3-spline"), (1, None, tl("Lineare")), (2, None, tl("Gaussiano"))]) {
        p.kernel = match kernel {
            0 => WaveletKernel::B3Spline,
            1 => WaveletKernel::Linear,
            _ => WaveletKernel::Gaussian { sigma: 1.0 },
        };
    }
    if let WaveletKernel::Gaussian { sigma } = &mut p.kernel {
        ParamSlider::new(tl("Sigma kernel"), sigma, 0.3..=4.0, 1.0).show(ui);
    }
    field_label(ui, tl("Progressione delle scale"));
    hint(ui, tl("Come cresce la dimensione dei dettagli da un livello al successivo."));
    segmented(ui, &mut p.scale_mode, &[(ScaleMode::Dyadic, None, tl("Diadica 1·2·4·8")), (ScaleMode::Linear, None, tl("Lineare 1·2·3·4"))]);
    ui.add_space(theme::space::S);
    ParamSlider::new(tl("Passo iniziale"), &mut p.base_step, 1..=4, start.base_step).decimals(0).suffix(" px").help(tl("Distanza tra i tap del primo livello")).show(ui);
}

/// The settings' overall response: how much each size of detail is amplified (1 = unchanged),
/// before the brakes on noise and edges, which only lower it.
fn wavelet_response_graph(ui: &mut Ui, p: &WaveletParams, cutoff: Option<f32>) {
    let freqs = ps_core::wavelet::display_frequencies(90);
    let gains = ps_core::wavelet::response_curve(p, &freqs);
    let width = ui.available_width() - 4.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 90.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, BG);
    let plot = rect.shrink2(Vec2::new(8.0, 12.0));
    // Periods from 64 px (left) to 2 px (right), as in the smart sharpening graph.
    let (lo, hi) = ((1.0f32 / 64.0).ln(), 0.5f32.ln());
    let x = |f: f32| plot.left() + (f.ln() - lo) / (hi - lo) * plot.width();
    let (peak, low) = gains.iter().zip(&freqs).filter(|(_, f)| **f >= 1.0 / 64.0).fold((1.0f32, 1.0f32), |(a, b), (g, _)| (a.max(*g), b.min(*g)));
    let top = (peak * 1.15).max(2.0);
    let bottom = low.clamp(-1.0, 0.0);
    let y = |g: f32| plot.bottom() - (g.clamp(bottom, top) - bottom) / (top - bottom) * plot.height();
    painter.line_segment([egui::pos2(plot.left(), y(1.0)), egui::pos2(plot.right(), y(1.0))], Stroke::new(1.0, BORDER));
    for px in [32.0f32, 16.0, 8.0, 4.0, 2.0] {
        painter.text(egui::pos2(x(1.0 / px), rect.bottom() - 1.0), egui::Align2::CENTER_BOTTOM, format!("{px:.0} px"), egui::FontId::proportional(theme::size::CHART), TEXT_WEAK);
    }
    let points: Vec<egui::Pos2> = freqs.iter().zip(&gains).filter(|(f, _)| **f >= 1.0 / 64.0).map(|(&f, &g)| egui::pos2(x(f), y(g))).collect();
    painter.add(egui::Shape::line(points, Stroke::new(1.8, ACCENT)));
    if let Some(c) = cutoff.filter(|c| *c > 1.0 / 64.0 && *c < 0.5) {
        let xc = x(c);
        painter.line_segment([egui::pos2(xc, plot.top()), egui::pos2(xc, plot.bottom())], Stroke::new(1.0, TEXT_WEAK));
        painter.text(egui::pos2(xc + 3.0, plot.top()), egui::Align2::LEFT_TOP, tl("limite del dettaglio"), egui::FontId::proportional(theme::size::CHART), TEXT_WEAK);
    }
    painter.text(egui::pos2(plot.left(), plot.top()), egui::Align2::LEFT_TOP, tr!("picco ×{peak:.1}", "peak ×{peak:.1}"), egui::FontId::proportional(theme::size::CHART), ACCENT);
}

// ---- colour ------------------------------------------------------------------------------

pub fn color_body(ui: &mut Ui, p: &mut ColorParams, mono: bool) {
    if mono {
        hint(ui, tl("Disponibile solo per immagini a colori."));
        return;
    }
    ParamSlider::new(tl("Saturazione"), &mut p.saturation, 0.0..=3.0, 1.0).help(tl("1 = invariata, 0 = bianco e nero")).show(ui);
    ParamSlider::new(tl("Vividezza"), &mut p.vibrance, -1.0..=1.0, 0.0).help(tl("Satura di più i colori tenui e meno quelli già vivaci")).show(ui);
    ui.add_space(theme::space::XS);
    ui.horizontal(|ui| {
        ui.label(subheading(tl("Bilanciamento")));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, ICON_RESTART_ALT, tl("Azzera")).clicked() {
                p.balance = [1.0; 3];
            }

        });
    });
    for (i, name) in [tl("Rosso"), tl("Verde"), tl("Blu")].into_iter().enumerate() {
        ParamSlider::new(name, &mut p.balance[i], 0.5..=2.0, 1.0).decimals(3).show(ui);
    }
}

/// "Colorazione solare": the palettes as swatches, then the strength.
pub fn suncolor_body(ui: &mut Ui, p: &mut ps_core::suncolor::SunColorParams, sun: bool) {
    use ps_core::suncolor::Palette;
    hint(ui, if sun { tl("Dà al Sole un colore artificiale, e ogni pixel prende un tono che dipende solo dalla sua luminosità.") } else { tl("Per le riprese solari, dà un colore artificiale che dipende solo dalla luminosità di ogni pixel.") });
    ui.add_space(theme::space::S);
    let columns = 2;
    let width = ((ui.available_width() - theme::space::S) / columns as f32).floor();
    for row in Palette::ALL.chunks(columns) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = theme::space::S;
            for &palette in row {
                let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 40.0), Sense::click());
                let painter = ui.painter_at(rect);
                let selected = p.palette == palette;
                painter.rect_filled(rect, CornerRadius::same(theme::radius::M), if selected { theme::SURFACE } else if response.hovered() { theme::SURFACE_HOVER } else { theme::PANEL });
                // The ramp from black to white through the palette's colours.
                let bar = egui::Rect::from_min_max(rect.min + Vec2::new(8.0, 7.0), egui::pos2(rect.right() - 8.0, rect.top() + 19.0));
                let steps = 48;
                for k in 0..steps {
                    let [r, g, b] = palette.map((k as f32 + 0.5) / steps as f32);
                    let x0 = bar.left() + bar.width() * k as f32 / steps as f32;
                    let x1 = bar.left() + bar.width() * (k + 1) as f32 / steps as f32 + 0.5;
                    let colour = Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8);
                    painter.rect_filled(egui::Rect::from_min_max(egui::pos2(x0, bar.top()), egui::pos2(x1, bar.bottom())), CornerRadius::ZERO, colour);
                }
                if selected {
                    painter.rect_stroke(rect, CornerRadius::same(theme::radius::M), egui::Stroke::new(1.5, ACCENT), egui::StrokeKind::Inside);
                }
                painter.text(egui::pos2(rect.left() + 8.0, rect.bottom() - 10.0), egui::Align2::LEFT_CENTER, palette.label(), egui::FontId::proportional(theme::size::SMALL), if selected { TEXT } else { TEXT_WEAK });
                if response.on_hover_text(palette.description()).clicked() {
                    p.palette = palette;
                    if p.strength <= 0.0 {
                        p.strength = 1.0;
                    }
                }
            }
        });
        ui.add_space(theme::space::S);
    }
    ParamSlider::new(tl("Intensità"), &mut p.strength, 0.0..=1.0, 1.0).help(tl("0 = immagine com'è, 1 = colore pieno della tavolozza")).show(ui);
}

/// "Disco e protuberanze": the limb found, then the prominences' tone and the inverted disk.
/// `show`: whether the limb is shown over the picture.
pub fn prominence_body(ui: &mut Ui, p: &mut ps_core::prominence::ProminenceParams, source: &std::sync::Arc<ps_core::Image>, source_gen: u64, show: &mut bool) {
    use ps_core::prominence::{Limb, ProminenceParams, find_limb};
    hint(ui, tl("Fa emergere le protuberanze, molto più deboli del disco, con un tono a parte fuori dal lembo; dentro il disco il tono resta quello delle altre schede."));
    ui.add_space(theme::space::S);
    // The limb, found once per image (the worker finds it again on its own thread).
    let id = egui::Id::unique("prominence-limb");
    let cached = ui.ctx().data(|d| d.get_temp::<(u64, Option<Limb>)>(id)).filter(|(g, _)| *g == source_gen);
    let limb = match cached {
        Some((_, limb)) => limb,
        None => {
            let limb = find_limb(source);
            ui.ctx().data_mut(|d| d.insert_temp(id, (source_gen, limb)));
            limb
        }
    };
    match limb {
        Some(l) => {
            ui.horizontal(|ui| {
                ui.label(ICON_CHECK_CIRCLE.rich_text().color(SUCCESS));
                note(ui, &tr!("Lembo trovato: centro {:.0}, {:.0} · raggio {:.0} px", "Limb found: centre {:.0}, {:.0} · radius {:.0} px", l.cx, l.cy, l.radius));
            });
            if l.visible < 0.9 {
                note(ui, &tr!("Disco parziale: bordo misurato sul {:.0} % del cerchio.", "Partial disk: edge measured on {:.0} % of the circle.", 100.0 * l.visible));
            }
        }
        None => {
            ui.horizontal(|ui| {
                ui.label(ICON_WARNING.rich_text().color(WARNING));
                note(ui, tl("Lembo non trovato: serve il bordo del disco netto contro il cielo."));
            });
        }
    }
    if limb.is_some() {
        if *show {
            // Like the masks' tools: the overlay stays only while its switch is in view.
            ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique(MASK_TOOLS_SHOWN), true));
        }
        toggle_row(ui, show, tl("Mostra il lembo")).on_hover_text(tl("In rosso il lembo trovato e, velata, la zona dove si schiariscono le protuberanze"));
    }
    ui.add_space(theme::space::S);
    let d = ProminenceParams::default();
    ParamSlider::new(tl("Schiarimento"), &mut p.boost, 0.0..=40.0, d.boost).decimals(1).help(tl("Quanto si schiarisce la luce debole fuori dal disco: 0 = come il disco")).show(ui);
    ParamSlider::new(tl("Gamma"), &mut p.gamma, 0.3..=2.0, d.gamma).decimals(2).help(tl("Sotto 1 schiarisce di più le parti più deboli delle protuberanze")).show(ui);
    ParamSlider::new(tl("Nero del cielo"), &mut p.black, 0.0..=0.2, d.black).decimals(3).help(tl("Quello che resta nero fuori dal disco, in frazione del salto fra cielo e lembo: alzalo se il rumore del cielo diventa grigio")).show(ui);
    let mut feather = p.feather * 100.0;
    ParamSlider::new(tl("Sfumatura sul lembo"), &mut feather, 0.2..=5.0, d.feather * 100.0).decimals(1).suffix(" %").help(tl("Larghezza del raccordo fra i due toni, in percentuale del raggio")).show(ui);
    p.feather = feather / 100.0;
    ui.add_space(theme::space::XS);
    toggle_row(ui, &mut p.invert_disk, tl("Disco invertito")).on_hover_text(tl("Il disco in negativo e le protuberanze in positivo: il bordo del disco diventa la parte più chiara e i filamenti risaltano chiari"));
}

/// "Colore fotometrico": Jupiter's band colours carried onto a NASA map's.
/// `body`: the picture's subject, whose references are offered.
pub fn photocolor_body(ui: &mut Ui, p: &mut ps_core::photocolor::PhotoColorParams, body: Option<ps_core::capture::Body>) {
    use ps_core::capture::Body;
    use ps_core::photocolor::Reference;
    let body = body.unwrap_or(Body::Jupiter);
    let references = Reference::for_body(body);
    // A reference of another subject (the picture's subject changed): its own first one.
    if p.reference.body() != body
        && let Some(first) = references.first()
    {
        p.reference = *first;
    }
    hint(
        ui,
        match body {
            Body::Saturn => tl("Porta il colore delle fasce di Saturno e dei suoi anelli verso quello di un'immagine di Hubble o di Cassini: misuro il colore di ogni fascia di latitudine sul globo (dove gli anelli non lo coprono) e dell'anello B, lo confronto con il riferimento e correggo i colori, senza toccare la luminosità."),
            Body::Mars => tl("Porta il colore di Marte verso quello di un'immagine di Hubble: misuro il colore delle zone scure, dei deserti chiari e delle calotte (il disco diviso per livelli di luminosità), lo confronto con il riferimento e correggo i colori, senza toccare la luminosità."),
            _ => tl("Porta il colore di fasce e zone di Giove verso quello di una mappa della NASA: misuro il colore medio di ogni fascia di latitudine nella foto, lo confronto con la mappa e correggo i colori, senza toccare la luminosità. Come i colori delle stelle usati per calibrare una foto del cielo."),
        },
    );
    ui.add_space(theme::space::S);
    ui.label(subheading(tl("Riferimento")));
    let options: Vec<(Reference, Option<egui_material_icons::MaterialIcon>, &str)> = references.iter().map(|&r| (r, None, r.label())).collect();
    crate::widgets::segmented(ui, &mut p.reference, &options);
    hint(
        ui,
        match p.reference {
            Reference::Hubble2019 => tl("Mappa Hubble OPAL 2019 rifatta con i filtri rosso, verde e blu (631, 547, 467 nm) calibrati in riflettanza: colori fisici, ma pallidi, con cinture poco sature."),
            Reference::Hubble2021 => tl("Come Hubble 2019 ma dalla mappa del 2021 (filtri 631, 502, 467 nm): un altro anno, quindi cinture e Macchia Rossa com'erano allora."),
            Reference::Cassini2000 => tl("Mappa Cassini del dicembre 2000 (NASA/JPL/SSI): colori vicini a quelli visti dall'occhio, più vivaci, con zone chiare quasi neutre e cinture arancio."),
            Reference::SaturnHubble2019 => tl("Saturno visto da Hubble nel 2019: globo color crema e ocra, anelli chiari e quasi neutri."),
            Reference::SaturnHubble2022 => tl("Saturno visto da Hubble (OPAL) nel 2022: colori un po' più freddi, anelli grigio chiaro."),
            Reference::SaturnCassini2004 => tl("Mosaico a colori naturali della sonda Cassini (2004): globo più neutro, anelli beige scuro."),
            Reference::JupiterSpectra => tl("Colori di Giove calcolati dagli spettri di riflettanza: zone crema quasi neutre, cinture e Macchia Rossa più assorbenti nel blu. Il colore medio è quello misurato dalla spettrofotometria (Karkoschka 1998; Mallama et al. 2017). Non dipende da come è stata elaborata una mappa."),
            Reference::SaturnSpectra => tl("Colori di Saturno calcolati dagli spettri di riflettanza: globo giallo pallido con fasce più scure e arancio, anelli quasi neutri. Il colore medio è quello misurato dalla spettrofotometria (Karkoschka 1998; Mallama et al. 2017). Non dipende da come è stata elaborata una mappa."),
            Reference::MarsSpectra => tl("Il vero colore di Marte calcolato dagli spettri di riflettanza misurati da telescopi e sonde: deserti color caramello, zone scure brune meno rosse. Non dipende da come è stata elaborata una foto."),
            Reference::MarsHubble2016 => tl("Marte visto da Hubble nel 2016: arancio caldo, zone scure brune, calotta bianca."),
            Reference::MarsHubble2003 => tl("Marte visto da Hubble nel 2003, alla grande opposizione: arancio più saturo."),
            Reference::MarsHubble2024 => tl("Marte visto da Hubble nel 2024: colori più chiari e rosati. Sulle prove a volte allontana i colori invece di avvicinarli: preferisci 2016 o 2003."),
        },
    );
    ui.add_space(theme::space::S);
    ParamSlider::new(tl("Intensità"), &mut p.strength, 0.0..=1.0, 1.0).help(tl("0 = colori com'erano, 1 = fino al riferimento")).show(ui);
    hint(
        ui,
        match body {
            Body::Saturn => tl("Serve una ripresa a colori di Saturno con il globo e gli anelli. L'inclinazione degli anelli viene dall'ora della ripresa o, senza, dalla loro forma; lavoro in luce lineare. Se non trovo abbastanza fasce, i colori restano com'erano."),
            Body::Mars => tl("Serve una ripresa a colori di Marte con il disco intero. Lavoro in luce lineare; se il disco è troppo piccolo, i colori restano com'erano."),
            _ => tl("Serve una ripresa a colori di Giove con le fasce visibili. Uso l'inclinazione di Giove dall'ora della ripresa, la Macchia Rossa se si vede, e lavoro in luce lineare. Se non trovo le fasce, i colori restano com'erano."),
        },
    );
}

// ---- layers ------------------------------------------------------------------------------

/// What dragging on the image does while a layer is selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerTool {
    None,
    /// Move/resize the hand-drawn shape.
    Shape,
    Brush,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushSettings {
    /// Radius in image pixels.
    pub radius: f32,
    pub hardness: f32,
    pub erase: bool,
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self { radius: 20.0, hardness: 0.5, erase: false }
    }
}

/// UI state of the layers card that lives in the app.
pub struct LayerUi<'a> {
    pub selected: &'a mut Option<u64>,
    pub show_mask: &'a mut bool,
    pub tool: &'a mut LayerTool,
    pub brush: &'a mut BrushSettings,
    pub collapsed: &'a mut std::collections::HashSet<String>,
    pub kind: ImageKind,
    /// Offer only the regions that make sense for the image.
    pub adapt: bool,
    pub mono: bool,
    /// The image's starting wavelet settings, for the controls' reset.
    pub wavelet_start: &'a WaveletParams,
    /// The image's automatic final sharpening, for the controls' reset.
    pub smart_start: &'a SmartParams,
    /// Miniatures of the masks, by layer id.
    pub thumbs: &'a HashMap<u64, MaskThumbView>,
    /// The «Annotazione» entry: whether the names are on the image (listed only while they are).
    pub annotation: Option<&'a mut bool>,
}

/// A layer mask in miniature, for the list of masks.
pub struct MaskThumbView {
    pub texture: TextureHandle,
    /// The worker's mask generation it was made from.
    pub generation: u64,
    /// Selects (almost) nothing.
    pub empty: bool,
}

/// What a mask can adjust on its own, by key, with its short name.
const LAYER_SECTIONS: [(&str, &str); 6] = [("smart", "Nitidezza"), ("wavelet", "Wavelet"), ("contrast", "Contrasto"), ("noise", "Rumore"), ("tone", "Toni"), ("color", "Colore")];

/// Icon and full title of a mask's adjustment.
fn section_title(key: &str) -> (MaterialIcon, &'static str) {
    match key {
        "smart" => (stage_icon(Stage::Smart), tl("Nitidezza intelligente")),
        "wavelet" => (ICON_WAVES, "Wavelet"),
        "contrast" => (ICON_CONTRAST, tl("Contrasto")),
        "noise" => (ICON_GRAIN, tl("Rumore")),
        "tone" => (ICON_SHOW_CHART, tl("Curve e livelli")),
        _ => (ICON_PALETTE, tl("Colore")),
    }
}

/// Whether the mask has its own settings for an adjustment (otherwise it follows the image).
fn own_settings<'a>(layer: &'a mut Layer, key: &str) -> &'a mut bool {
    match key {
        "smart" => &mut layer.smart.enabled,
        "wavelet" => &mut layer.wavelet.enabled,
        "contrast" => &mut layer.contrast.enabled,
        "noise" => &mut layer.denoise.enabled,
        "tone" => &mut layer.tone.enabled,
        _ => &mut layer.color.enabled,
    }
}

/// The adjustments a mask offers for this image (no colour for mono).
fn sections(mono: bool) -> Vec<(&'static str, &'static str)> {
    LAYER_SECTIONS.iter().filter(|(k, _)| !(mono && *k == "color")).map(|(k, label)| (*k, tl(label))).collect()
}

fn shape_icon(shape: &MaskShape) -> MaterialIcon {
    match shape {
        MaskShape::Auto(AutoRegion::SaturnGlobe) => ICON_PLANET,
        MaskShape::Auto(AutoRegion::SaturnRings) => ICON_ORBIT,
        MaskShape::Auto(AutoRegion::Moons) => ICON_BUBBLE_CHART,
        MaskShape::Auto(AutoRegion::Background) => ICON_GRADIENT,
        MaskShape::Auto(_) => ICON_AUTO_AWESOME,
        MaskShape::Ellipse { .. } => ICON_PANORAMA_FISH_EYE,
        MaskShape::Rectangle { .. } => ICON_CROP_SQUARE,
        MaskShape::Empty => ICON_BRUSH,
    }
}

/// Small capitals heading of a group of controls, with an optional note on the right.
fn section_heading(ui: &mut Ui, text: &str, note: &str) {
    ui.horizontal(|ui| {
        ui.label(caps(text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(note).size(theme::size::SMALL).color(TEXT_WEAK));
        });
    });
}

/// Why a switched-on mask changes nothing, if it doesn't.
fn mask_problem(layer: &Layer, thumbs: &HashMap<u64, MaskThumbView>) -> Option<&'static str> {
    let painted_nothing = layer.mask.shape == MaskShape::Empty && layer.mask.strokes.is_empty() && !layer.mask.invert;
    if painted_nothing || thumbs.get(&layer.id).is_some_and(|t| t.empty) {
        Some(tl("Zona vuota"))
    } else if !layer.overrides_any() {
        Some(tl("Non cambia nulla: accendi una regolazione"))
    } else {
        None
    }
}

/// The "Maschere" area: the list of masks, then the selected one's editor.
pub fn masks_area(ui: &mut Ui, layers: &mut Vec<Layer>, mut state: LayerUi, actions: &mut Vec<PanelAction>) {
    let mut delete = None;
    let mut moved: Option<(usize, usize)> = None;
    theme::card().inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let on = layers.iter().filter(|l| l.enabled).count() + usize::from(state.annotation.as_deref().is_some_and(|a| *a));
        let total = layers.len() + usize::from(state.annotation.as_deref().is_some_and(|a| *a));
        ui.horizontal(|ui| {
            ui.label(ICON_LAYERS.rich_text().size(theme::size::ICON).color(if on > 0 { ACCENT } else { TEXT_WEAK }));
            ui.label(RichText::new(tl("Maschere")).size(theme::size::TITLE).strong().color(TEXT));
            if total > 0 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(tr!("{on} di {} accese", "{on} of {} on", total)).size(theme::size::SMALL).color(TEXT_WEAK));
                });
            }
        });
        if total == 0 {
            hint(ui, tl("Una maschera elabora una parte dell'immagine (anelli, lune, una zona dipinta…) con impostazioni proprie."));
        }
        ui.add_space(theme::space::S);
        let dragging = egui::DragAndDrop::has_payload_of_type::<usize>(ui.ctx());
        for (index, layer) in layers.iter_mut().enumerate() {
            mask_row(ui, index, layer, &mut state, dragging, &mut delete, &mut moved);
        }
        if let Some(on) = state.annotation.as_deref_mut().filter(|on| **on) {
            annotation_row(ui, on, actions);
        }
        ui.add_space(theme::space::S);
        add_mask_menu(ui, layers, &state, actions);
        if layers.len() > 1 {
            hint(ui, tl("Dove le zone si sovrappongono vince quella più in basso; trascina la maniglia per cambiare l'ordine."));
        }
    });
    if let Some((from, target)) = moved {
        let layer = layers.remove(from);
        layers.insert(if target > from { target - 1 } else { target }, layer);
    }

    ui.add_space(theme::space::M);
    let (selected, any) = (*state.selected, !layers.is_empty());
    match layers.iter_mut().find(|l| Some(l.id) == selected) {
        Some(layer) => layer_editor(ui, layer, &mut state, actions, &mut delete),
        None if any => hint(ui, tl("Seleziona una maschera per modificarla.")),
        None => {}
    }

    if let Some(id) = delete {
        layers.retain(|l| l.id != id);
        if *state.selected == Some(id) {
            (*state.selected, *state.tool, *state.show_mask) = (None, LayerTool::None, false);
        }
    }
}

/// The «Annotazione» entry: the text laid over the image, a mask of its own that comes with the
/// switch in the Identifica tab.
fn annotation_row(ui: &mut Ui, on: &mut bool, actions: &mut Vec<PanelAction>) {
    egui::Frame::new().inner_margin(egui::Margin::symmetric(4, 4)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(ICON_DRAG_INDICATOR.rich_text().size(theme::size::ICON).color(Color32::TRANSPARENT));
            toggle(ui, on).on_hover_text(tl("Accesa: spegni (toglie il testo dall'immagine)"));
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
            ui.painter().rect_filled(rect, CornerRadius::same(theme::radius::S), BG);
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, ICON_EDIT_NOTE.codepoint, egui::FontId::proportional(18.0), ACCENT);
            ui.painter().rect_stroke(rect, CornerRadius::same(theme::radius::S), Stroke::new(1.0, BORDER), egui::StrokeKind::Inside);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.add(egui::Label::new(RichText::new(tl("Annotazione")).strong().color(TEXT)).selectable(false));
                ui.add(egui::Label::new(RichText::new(tl("Nomi e didascalia sull'immagine")).size(theme::size::SMALL).color(TEXT_WEAK)).truncate().selectable(false));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, ICON_EDIT, tl("Modifica il testo (scheda Identifica e annota)")).clicked() {
                    actions.push(PanelAction::OpenAnnotation);
                }
            });
        });
    });
}

/// One mask in the list: drag handle, switch, miniature, name, what it changes, eye.
fn mask_row(ui: &mut Ui, index: usize, layer: &mut Layer, state: &mut LayerUi, dragging: bool, delete: &mut Option<u64>, moved: &mut Option<(usize, usize)>) {
    let id = layer.id;
    let selected = *state.selected == Some(id);
    let shown = selected && *state.show_mask;
    let frame = egui::Frame::new()
        .fill(if selected { SURFACE_HOVER } else { Color32::TRANSPARENT })
        .corner_radius(CornerRadius::same(theme::radius::L))
        .stroke(Stroke::new(1.0, if selected { ACCENT } else { Color32::TRANSPARENT }))
        .inner_margin(egui::Margin::symmetric(4, 4));
    // The row is clickable where its controls are not.
    let row = ui.push_id(("mask-row", id), |ui| {
        ui.scope_builder(egui::UiBuilder::new().sense(Sense::click()), |ui| {
            frame.show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let handle = ui.add(egui::Label::new(ICON_DRAG_INDICATOR.rich_text().size(theme::size::ICON).color(TEXT_WEAK)).sense(Sense::drag()));
                    handle.dnd_set_drag_payload(index);
                    handle.on_hover_cursor(egui::CursorIcon::Grab).on_hover_text(tl("Trascina per cambiare l'ordine"));
                    toggle(ui, &mut layer.enabled).on_hover_text(if layer.enabled { tl("Accesa: spegni") } else { tl("Spenta: accendi") });
                    if !layer.enabled {
                        ui.multiply_opacity(0.5);
                    }
                    thumbnail(ui, layer, state.thumbs);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.horizontal(|ui| {
                            ui.add(egui::Label::new(RichText::new(&layer.name).strong().color(TEXT)).truncate().selectable(false));
                            if layer.role.is_some() {
                                ui.label(RichText::new("auto").size(theme::size::SMALL).color(ACCENT_DIM)).on_hover_text(tl("Preconfigurata per questo soggetto; la zona si trova da sola"));
                            }
                        });
                        let own: Vec<&str> = sections(state.mono).into_iter().filter(|(k, _)| *own_settings(layer, k)).map(|(_, name)| name).collect();
                        let (text, colour) = match mask_problem(layer, state.thumbs) {
                            Some(problem) if layer.enabled => (format!("⚠ {problem}"), WARNING),
                            _ if own.is_empty() && layer.additive => (tl("Nessuna regolazione").to_string(), TEXT_WEAK),
                            _ if own.is_empty() => (tl("Come l'immagine intera").to_string(), TEXT_WEAK),
                            _ => (own.join(" · "), TEXT_WEAK),
                        };
                        ui.add(egui::Label::new(RichText::new(text).size(theme::size::SMALL).color(colour)).truncate().selectable(false));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (icon, tip) = if shown { (ICON_VISIBILITY, tl("Nascondi la zona sull'immagine")) } else { (ICON_VISIBILITY_OFF, tl("Mostra la zona sull'immagine")) };
                        if icon_button(ui, icon, tip).clicked() {
                            if shown {
                                *state.show_mask = false;
                            } else {
                                if !selected {
                                    *state.tool = LayerTool::None;
                                }
                                (*state.selected, *state.show_mask) = (Some(id), true);
                            }
                        }
                    });
                });
            });
        })
        .response
    });
    let row = row.inner;
    if row.clicked() && !selected {
        // Selecting shows on the image what the mask covers.
        (*state.selected, *state.show_mask, *state.tool) = (Some(id), true, LayerTool::None);
    }
    let row = row.on_hover_cursor(egui::CursorIcon::PointingHand);
    row.context_menu(|ui| {
        if ui.button((ICON_DELETE.rich_text(), tl("Elimina"))).clicked() {
            *delete = Some(id);
            ui.close();
        }
    });
    // Reordering: a line where the dragged mask would land.
    if dragging && let Some(pointer) = ui.ctx().pointer_interact_pos() && row.contains_pointer() {
        let above = pointer.y < row.rect.center().y;
        let y = if above { row.rect.top() - 1.0 } else { row.rect.bottom() + 1.0 };
        ui.painter().hline(row.rect.x_range(), y, Stroke::new(2.0, ACCENT));
        if let Some(from) = row.dnd_release_payload::<usize>() {
            *moved = Some((*from, if above { index } else { index + 1 }));
        }
    }
}

/// The mask's miniature (white = where it applies), or the icon of its shape until there is one.
fn thumbnail(ui: &mut Ui, layer: &Layer, thumbs: &HashMap<u64, MaskThumbView>) {
    let side = 30.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(theme::radius::S), BG);
    match thumbs.get(&layer.id) {
        Some(t) => {
            let size = t.texture.size_vec2();
            let fitted = egui::Rect::from_center_size(rect.center(), size * (side / size.x.max(size.y)));
            egui::Image::new((t.texture.id(), fitted.size())).corner_radius(CornerRadius::same(theme::radius::S)).paint_at(ui, fitted);
        }
        None => {
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, shape_icon(&layer.mask.shape).codepoint, egui::FontId::proportional(18.0), TEXT_WEAK);
        }
    }
    ui.painter().rect_stroke(rect, CornerRadius::same(theme::radius::S), Stroke::new(1.0, BORDER), egui::StrokeKind::Inside);
}

/// "Aggiungi maschera": first the ones made for this subject, then automatic regions and shapes.
fn add_mask_menu(ui: &mut Ui, layers: &[Layer], state: &LayerUi, actions: &mut Vec<PanelAction>) {
    let saturn = state.kind == ImageKind::Saturn || !state.adapt;
    let planet = matches!(state.kind, ImageKind::Planet | ImageKind::Saturn) || !state.adapt;
    let disk = state.kind != ImageKind::Surface || !state.adapt;
    let label = (ICON_ADD.rich_text().color(ACCENT), RichText::new(tl("Aggiungi maschera")).color(ACCENT));
    ui.menu_button(label, |ui| {
        let heading = |ui: &mut Ui, text: &str| {
            ui.label(caps(text));
        };
        let entry = |ui: &mut Ui, icon: MaterialIcon, text: &str, t: LayerTemplate, actions: &mut Vec<PanelAction>| {
            if ui.button((icon.rich_text(), text)).clicked() {
                actions.push(PanelAction::AddLayer(t));
            }
        };
        let roles: Vec<(LayerRole, MaterialIcon, &str, &str)> = [
            (saturn, LayerRole::Rings, ICON_ORBIT, tl("Anelli di Saturno"), tl("Dettaglio fine sulle divisioni e un po' di contrasto")),
            (planet, LayerRole::Moons, ICON_BUBBLE_CHART, tl("Lune"), tl("Schiarisce le lune, di solito più deboli del pianeta")),
        ]
        .into_iter()
        .filter(|r| r.0)
        .map(|(_, role, icon, name, tip)| (role, icon, name, tip))
        .collect();
        if !roles.is_empty() {
            heading(ui, tl("CONSIGLIATE"));
            for (role, icon, name, tip) in roles {
                let exists = layers.iter().any(|l| l.role == Some(role));
                let button = ui.add_enabled(!exists, egui::Button::new((icon.rich_text().color(ACCENT), RichText::new(name).strong())));
                if button.on_hover_text(tip).on_disabled_hover_text(tl("Già nell'elenco")).clicked() {
                    actions.push(PanelAction::CreateRole(role));
                }
            }
            ui.separator();
        }
        if disk {
            heading(ui, tl("ZONE AUTOMATICHE"));
            if saturn {
                entry(ui, ICON_PLANET, tl("Globo di Saturno"), LayerTemplate::Auto(AutoRegion::SaturnGlobe), actions);
            }
            entry(ui, ICON_AUTO_AWESOME, if planet { tl("Pianeta") } else { tl("Disco") }, LayerTemplate::Auto(AutoRegion::Subject), actions);
            entry(ui, ICON_GRADIENT, tl("Sfondo"), LayerTemplate::Auto(AutoRegion::Background), actions);
            ui.separator();
        }
        heading(ui, tl("DA DISEGNARE"));
        entry(ui, ICON_BRUSH, tl("Pennello"), LayerTemplate::Brush, actions);
        entry(ui, ICON_PANORAMA_FISH_EYE, tl("Ellisse"), LayerTemplate::Ellipse, actions);
        entry(ui, ICON_CROP_SQUARE, tl("Rettangolo"), LayerTemplate::Rectangle, actions);
    });
}

/// The selected mask: its name, what it selects, then its adjustments, each following the
/// whole image or with the mask's own settings; one open at a time.
fn layer_editor(ui: &mut Ui, layer: &mut Layer, state: &mut LayerUi, actions: &mut Vec<PanelAction>, delete: &mut Option<u64>) {
    let LayerUi { selected, show_mask, tool, brush, collapsed, mono, wavelet_start, smart_start, .. } = state;
    let (mono, id) = (*mono, layer.id);
    // Show on the image what the mask covers whenever its editor comes into view.
    let frame_nr = ui.ctx().cumulative_frame_nr();
    let seen = egui::Id::unique(("layer-editor-seen", id));
    let last: Option<u64> = ui.data(|d| d.get_temp(seen));
    ui.data_mut(|d| d.insert_temp(seen, frame_nr));
    if last.is_none_or(|f| f + 1 < frame_nr) {
        **show_mask = true;
    }
    theme::card().stroke(Stroke::new(1.0, ACCENT_DIM)).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(shape_icon(&layer.mask.shape).rich_text().size(theme::size::ICON).color(ACCENT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, ICON_DELETE, tl("Elimina maschera")).clicked() {
                    *delete = Some(id);
                }
                if layer.role.is_some() && icon_button(ui, ICON_RESTART_ALT, tl("Valori consigliati: rimette le regolazioni preconfigurate")).clicked() {
                    actions.push(PanelAction::RestoreRole(id));
                }
                ui.add(egui::TextEdit::singleline(&mut layer.name).desired_width(ui.available_width() - 4.0).font(egui::TextStyle::Heading)).on_hover_text(tl("Nome della maschera"));
            });
        });
        ui.add_space(theme::space::S);
        if layer.additive {
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl("Fusione")).color(TEXT_WEAK));
                crate::widgets::help_icon(ui, layer.blend.description());
                egui::ComboBox::from_id_salt(("blend", id)).width(150.0).selected_text(layer.blend.label()).show_ui(ui, |ui| {
                    for mode in ps_core::blend::BlendMode::ALL {
                        ui.selectable_value(&mut layer.blend, mode, mode.label()).on_hover_text(mode.description());
                    }
                });
            });
            ui.add_space(theme::space::S);
        }

        section_heading(ui, tl("ZONA"), layer.mask.shape.label());
        ui.add_space(theme::space::XS);
        mask_editor(ui, &mut layer.mask, id, selected, show_mask, tool, brush);
        ui.add_space(theme::space::M);
        ui.separator();
        ui.add_space(theme::space::S);

        let sections = sections(mono);
        let inserted: Vec<&str> = sections.iter().map(|(k, _)| *k).filter(|k| *own_settings(layer, k)).collect();
        ui.horizontal(|ui| {
            section_heading(ui, tl("REGOLAZIONI"), &match inserted.len() {
                0 if layer.additive => tl("nessuna").to_string(),
                0 => tl("come l'immagine").to_string(),
                n => tr!("{n} inserit{}", "{n} inserted{}", if ps_core::i18n::is_en() { "" } else if n == 1 { "a" } else { "e" }),
            });
        });
        // One open at a time, remembered between sessions.
        let key_of = |k: &str| format!("layer-open:{k}");
        let mut open = sections.iter().map(|(k, _)| *k).find(|k| collapsed.contains(&key_of(k)));
        for key in &inserted {
            ui.push_id(key, |ui| adjustment(ui, layer, key, &mut open, mono, wavelet_start, smart_start, actions));
        }
        let missing: Vec<&str> = sections.iter().map(|(k, _)| *k).filter(|k| !inserted.contains(k)).collect();
        if !missing.is_empty() {
            ui.add_space(theme::space::XS);
            ui.menu_button((ICON_ADD.rich_text(), tl("Inserisci regolazione")), |ui| {
                for key in &missing {
                    let (icon, title) = section_title(key);
                    if ui.button((icon.rich_text(), title)).clicked() {
                        *own_settings(layer, key) = true;
                        open = Some(key);
                        ui.close();
                    }
                }
            });
        }
        if inserted.is_empty() {
            hint(ui, tl("Senza regolazioni la maschera non cambia nulla: inseriscine una."));
        }
        for (k, _) in &sections {
            collapsed.remove(&key_of(k));
        }
        if let Some(k) = open {
            collapsed.insert(key_of(k));
        }
    });
}

/// One of the mask's adjustments: a row (open/close, own settings or the image's) and, when
/// open, its controls.
#[allow(clippy::too_many_arguments)]
fn adjustment<'k>(
    ui: &mut Ui,
    layer: &mut Layer,
    key: &'k str,
    open: &mut Option<&'k str>,
    mono: bool,
    wavelet_start: &WaveletParams,
    smart_start: &SmartParams,
    actions: &mut Vec<PanelAction>,
) {
    let (icon, title) = section_title(key);
    let is_open = *open == Some(key);
    let id = layer.id;
    let row = ui
        .scope_builder(egui::UiBuilder::new().sense(Sense::click()), |ui| {
            ui.horizontal(|ui| {
                ui.set_width(ui.available_width());
                let mine = *own_settings(layer, key);
                let chevron = if is_open { ICON_KEYBOARD_ARROW_DOWN } else { ICON_KEYBOARD_ARROW_RIGHT };
                // Not selectable: a text label would take the click that opens the adjustment.
                ui.add(egui::Label::new(chevron.rich_text().color(TEXT_WEAK)).selectable(false));
                ui.add(egui::Label::new(icon.rich_text().size(theme::size::BODY + 3.0).color(if mine { ACCENT } else { TEXT_WEAK })).selectable(false));
                ui.add(egui::Label::new(RichText::new(title).color(if mine { TEXT } else { TEXT_WEAK })).selectable(false));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tip = if layer.additive { tl("Togli questa regolazione dalla maschera") } else { tl("Togli questa regolazione dalla maschera (torna a quella dell'immagine)") };
                    if icon_button(ui, ICON_CLOSE, tip).clicked() {
                        *own_settings(layer, key) = false;
                        if *open == Some(key) {
                            *open = None;
                        }
                    }
                });
            });
        })
        .response
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if row.clicked() {
        *open = if is_open { None } else { Some(key) };
    }
    if *open != Some(key) {
        return;
    }
    let body = egui::Frame::new().inner_margin(egui::Margin { left: 14, right: 0, top: 4, bottom: 8 }).show(ui, |ui| {
        ui.set_width(ui.available_width());
        match key {
            "smart" => {
                smart_controls(ui, &mut layer.smart.params, smart_start, None);
                hint(ui, tl("Agisce su questa zona dopo le altre regolazioni di nitidezza, come la Nitidezza intelligente dell'immagine intera."));
            }
            "wavelet" => wavelet_body(ui, &mut layer.wavelet.params, WaveletView { start: wavelet_start, why: None, cutoff: None }),
            "contrast" => contrast_body(ui, &mut layer.contrast.params),
            "noise" => denoise_body(ui, &mut layer.denoise.params, mono, None, None),
            "tone" => tone_body(ui, &mut layer.tone.params, ToneParts::Both, Some(id), None, &mut HistogramMode::default(), mono, actions),
            _ => color_body(ui, &mut layer.color.params, mono),
        }
    });
    let rect = body.response.rect;
    ui.painter().vline(rect.left() + 5.0, rect.y_range(), Stroke::new(1.5, ACCENT_DIM));
}

/// Mask tools. The overlay and the drag tool belong to the selected layer: using them here
/// selects this one.
#[allow(clippy::too_many_arguments)]
fn mask_editor(
    ui: &mut Ui,
    mask: &mut ps_core::mask::MaskSpec,
    id: u64,
    selected: &mut Option<u64>,
    show_mask: &mut bool,
    tool: &mut LayerTool,
    brush: &mut BrushSettings,
) {
    let manual = matches!(mask.shape, MaskShape::Ellipse { .. } | MaskShape::Rectangle { .. });
    mask_tools(ui, id, manual, &mut mask.strokes, selected, show_mask, tool, brush);
    ui.add_space(theme::space::S);
    if let MaskShape::Ellipse { angle, .. } = &mut mask.shape {
        ParamSlider::new(tl("Rotazione"), angle, -90.0..=90.0, 0.0).decimals(0).suffix("°").show(ui);
    }
    if mask.shape != MaskShape::Empty {
        ParamSlider::new(tl("Sfumatura"), &mut mask.feather, 0.0..=40.0, 4.0).decimals(1).suffix(" px").help(tl("Morbidezza del bordo della forma")).show(ui);
    }
    toggle_row(ui, &mut mask.invert, tl("Inverti"));
}

/// Temporary memory flag: the selected mask's tools were on screen this frame.
pub const MASK_TOOLS_SHOWN: &str = "mask-tools-shown";

/// Show-on-image switch, what dragging on the image does (pan, move the shape, paint) and the
/// brush and its strokes, for the mask with id `id`. Using them selects that mask.
#[allow(clippy::too_many_arguments)]
fn mask_tools(
    ui: &mut Ui,
    id: u64,
    has_shape: bool,
    strokes: &mut Vec<ps_core::mask::Stroke>,
    selected: &mut Option<u64>,
    show_mask: &mut bool,
    tool: &mut LayerTool,
    brush: &mut BrushSettings,
) {
    let is_selected = *selected == Some(id);
    if is_selected {
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique(MASK_TOOLS_SHOWN), true));
    }
    let mut show = is_selected && *show_mask;
    let mut current_tool = if is_selected { *tool } else { LayerTool::None };
    toggle_row(ui, &mut show, tl("Mostra sull'immagine"));
    ui.add_space(theme::space::XS);
    let mut options = vec![(LayerTool::None, Some(ICON_PAN_TOOL), tl("Sposta vista"))];
    if has_shape {
        options.push((LayerTool::Shape, Some(ICON_OPEN_WITH), tl("Forma")));
    }
    options.push((LayerTool::Brush, Some(ICON_BRUSH), tl("Pennello")));
    segmented(ui, &mut current_tool, &options);
    if show != (is_selected && *show_mask) || current_tool != (if is_selected { *tool } else { LayerTool::None }) {
        (*selected, *show_mask, *tool) = (Some(id), show, current_tool);
    }

    if current_tool == LayerTool::Brush {
        ui.add_space(theme::space::S);
        segmented(ui, &mut brush.erase, &[(false, Some(ICON_BRUSH), tl("Aggiungi")), (true, Some(ICON_INK_ERASER), tl("Togli"))]);
        ParamSlider::new(tl("Dimensione"), &mut brush.radius, 1.0..=300.0, 20.0).decimals(0).logarithmic().suffix(" px").help(tl("Tasti [ e ] per cambiarla")).show(ui);
        ParamSlider::new(tl("Durezza"), &mut brush.hardness, 0.0..=1.0, 0.5).show(ui);
        hint(ui, &tr!("Tieni premuto {} per togliere al volo.", "Hold {} to erase on the fly.", theme::alt_key()));
    }
    if !strokes.is_empty() {
        ui.horizontal(|ui| {
            hint(ui, &tr!("{} pennellate", "{} strokes", strokes.len()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new((ICON_DELETE.rich_text(), tl("Cancella"))).frame(false)).clicked() {
                    strokes.clear();
                }
                if ui.add(egui::Button::new((ICON_UNDO.rich_text(), tl("Ultima"))).frame(false)).on_hover_text(tl("Togli l'ultima pennellata")).clicked() {
                    strokes.pop();
                }
            });
        });
    }
}

// ---- noise, contrast, tone -----------------------------------------------------------------

/// `network_name`: which noise network the image gets (see [`ps_core::noise_net::network_label`]).
pub fn denoise_body(ui: &mut Ui, p: &mut NoiseParams, mono: bool, why: Option<&[String]>, network_name: Option<&str>) {
    // The noise network is the method; the two filters below it are for when it can't be used.
    // The older learned method is gone from the choices: a project that had it uses the network.
    if p.method == NoiseMethod::Learned {
        p.method = NoiseMethod::Guided;
    }
    let network = p.method == NoiseMethod::Guided;
    egui::Frame::new()
        .fill(if network { theme::lerp_color(theme::SURFACE, ACCENT, 0.10) } else { BG })
        .stroke(Stroke::new(1.0, if network { ACCENT_DIM } else { BORDER }))
        .corner_radius(CornerRadius::same(theme::radius::L))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let response = ui.add(egui::Button::selectable(network, (ICON_AUTO_AWESOME.rich_text().color(ACCENT), RichText::new(network_name.map_or_else(|| tl("Rete del rumore").to_string(), |n| tr!("Rete del rumore · {}", "Noise network · {}", n))).strong().color(TEXT))).frame(false).min_size(egui::vec2(ui.available_width(), 24.0)));
            if response.clicked() {
                p.method = NoiseMethod::Guided;
            }
            note(ui, tl("Una rete addestrata sul rumore vero di stack simulati del soggetto (Giove, Saturno, primi piani della Luna) stima quanto rumore c'è nella grana fine e media e nel colore, e toglie solo quella parte. Le strutture più grandi non le tocca: lì c'è la deformazione del seeing, non rumore. Se non trova né un disco né una superficie da misurare, usa il metodo Pianeti."));
        });
    ui.add_space(theme::space::S);
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl("Altri metodi")).size(theme::size::SMALL).color(TEXT_WEAK));
        crate::widgets::help_icon(ui, tl("Filtri più semplici, per quando la rete non si può usare (per esempio senza un disco intero)."));
        segmented(ui, &mut p.method, &[(NoiseMethod::Guided, None, tl("Rete")), (NoiseMethod::Planetary, Some(ICON_PUBLIC), tl("Pianeti")), (NoiseMethod::Lunar, Some(ICON_NIGHTLIGHT), tl("Luna e Sole"))]);
    });
    match p.method {
        NoiseMethod::Planetary => hint(ui, tl("Wavelet multiscala: toglie la grana fine senza intaccare bande e dettagli morbidi.")),
        NoiseMethod::Lunar => hint(ui, tl("Filtro che rispetta i bordi: pulisce le zone piatte e lascia netti crateri e granulazione.")),
        _ => {}
    }
    ui.add_space(theme::space::S);
    ParamSlider::new(tl("Intensità"), &mut p.strength, 0.0..=3.0, 0.0).help(tl("In multipli del rumore misurato sull'immagine (1 = standard). Oltre 1 la pulizia cresce più in fretta (a 3 è 9 volte il rumore stimato), arriva anche a dettagli un po' più grandi e restituisce meno trama fine: utile quando la rete stima poco rumore ma la grana si vede ancora.")).show(ui);
    if p.method != NoiseMethod::Planetary {
        ParamSlider::new(tl("Dettaglio"), &mut p.detail, 0.0..=1.0, 0.3).help(tl("Quanta trama fine restituire dopo la pulizia")).show(ui);
    }
    if !mono && p.method != NoiseMethod::Guided {
        ParamSlider::new(tl("Rumore colore"), &mut p.chroma, 0..=4, 0).decimals(0).help(tl("Pulisce le macchie di colore senza toccare la luminosità")).show(ui);
    }
    ParamSlider::new(tl("Cielo"), &mut p.sky, 0.0..=1.0, 0.0).help(tl("Pulizia extra dello sfondo nero intorno al soggetto")).show(ui);
    if let Some(why) = why {
        advanced(ui, "denoise-why", tl("AVANZATE"), false, |ui| why_box(ui, why));
    }
}

pub fn contrast_body(ui: &mut Ui, p: &mut ContrastParams) {
    ui.label(subheading(tl("Maschera di contrasto")));
    ParamSlider::new(tl("Intensità"), &mut p.amount, 0.0..=3.0, 0.0).show(ui);
    ParamSlider::new(tl("Raggio"), &mut p.radius, 0.3..=10.0, 1.5).suffix(" px").show(ui);
    ParamSlider::new(tl("Soglia"), &mut p.threshold, 0.0..=0.05, 0.0).decimals(3).help(tl("Le differenze più piccole non vengono accentuate (protegge dal rumore)")).show(ui);
    ui.add_space(theme::space::XS);
    ui.label(subheading(tl("Contrasto locale")));
    ParamSlider::new(tl("Intensità"), &mut p.local_amount, 0.0..=1.0, 0.0).show(ui);
    ParamSlider::new(tl("Raggio"), &mut p.local_radius, 5.0..=200.0, 40.0).decimals(0).logarithmic().suffix(" px").show(ui);
}

/// Temporary memory flag: the switch of the ringing map was on screen this frame.
pub const RINGING_SWITCH_SHOWN: &str = "ringing-switch-shown";

/// `state`: the mask tools' shared state (the brush paints over the ring). `show_ringing`:
/// draw the ring found under the strokes.
pub fn dering_body(ui: &mut Ui, p: &mut DeringParams, why: &[String], show_ringing: &mut bool, state: LayerUi) {
    let painted = p.strokes.iter().any(|s| !s.erase);
    // Nothing happens until the ring has been painted: say it first, in a box that can't be missed.
    egui::Frame::new()
        .fill(if painted { BG } else { theme::lerp_color(theme::SURFACE, ACCENT, 0.10) })
        .stroke(Stroke::new(1.0, if painted { BORDER } else { ACCENT_DIM }))
        .corner_radius(CornerRadius::same(theme::radius::L))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label((if painted { ICON_CHECK_CIRCLE } else { ICON_BRUSH }).rich_text().size(theme::size::ICON).color(if painted { theme::SUCCESS } else { ACCENT }));
                ui.label(RichText::new(if painted { tl("Area dipinta: l'anello viene schiarito lì") } else { tl("Dipingi l'anello con il pennello") }).strong().color(TEXT));
            });
            if !painted {
                note(ui, tl("Questa correzione agisce solo dove passi il pennello: l'area dipinta è proprio quella corretta."));
            }
            ui.add_space(theme::space::XS);
            let LayerUi { selected, show_mask, tool, brush, .. } = state;
            mask_tools(ui, ps_core::pipeline::RING_MASK, false, &mut p.strokes, selected, show_mask, tool, brush);
        });
    hint(
        ui,
        tl("Passa sopra l'anello scuro (appena dentro il bordo del pianeta, nel cielo attorno, accanto a un cratere), un po' più largo di lui. Sotto la pennellata ogni avvallamento scuro più stretto della pennellata viene riempito fino al livello di ciò che ha accanto; il bordo netto resta. Spegni \"Mostra sull'immagine\" per vedere il risultato."),
    );
    ui.add_space(theme::space::S);
    ui.add_enabled_ui(painted, |ui| {
        ParamSlider::new(tl("Intensità"), &mut p.strength, 0.0..=1.0, 1.0).help(tl("0 = spento, 1 = anello schiarito del tutto")).show(ui);
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique(RINGING_SWITCH_SHOWN), true));
        toggle_row(ui, show_ringing, tl("Mostra quanto viene schiarito")).on_hover_text(tl("In magenta, quanto viene schiarito ogni punto"));
    });
    advanced(ui, "dering-advanced", tl("AVANZATE"), false, |ui| {
        ParamSlider::new(tl("Larghezza anello"), &mut p.width, 0.0..=16.0, 0.0)
            .decimals(0)
            .suffix(" px")
            .help(tl("0 = misurata da sola. Se resta una parte dell'anello, aumentala; se schiarisce anche ciò che ha accanto, diminuiscila"))
            .show(ui);
        why_box(ui, why);
    });
}

/// Temporary memory flag: a levels slider or a curve point is being dragged this frame, so the
/// burnt pixels are shown until it is released.
pub const TONE_DRAGGING: &str = "tone-dragging";

/// Which parts of a tone step an editor shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ToneParts {
    Levels,
    Curve,
    /// Both, as in a layer's section.
    Both,
}

/// `histogram`: of what the current step works on; `mode`: how the large histogram is drawn
/// (shared by every tone card).
#[allow(clippy::too_many_arguments)]
pub fn tone_body(ui: &mut Ui, p: &mut ToneParams, parts: ToneParts, layer: Option<u64>, histogram: Option<&Histogram>, mode: &mut HistogramMode, mono: bool, actions: &mut Vec<PanelAction>) {
    let (levels, curve) = (parts != ToneParts::Curve, parts != ToneParts::Levels);
    let top = ui.cursor().top();
    // Steps already applied, newest last; each can be taken back.
    if !p.applied.is_empty() {
        ui.horizontal(|ui| {
            ui.label(ICON_CHECK_CIRCLE.rich_text().size(theme::size::ICON_SMALL).color(theme::SUCCESS));
            let n = p.applied.len();
            ui.label(RichText::new(if n == 1 { tl("1 regolazione applicata").to_string() } else { tr!("{n} regolazioni applicate", "{n} adjustments applied") }).size(theme::size::SMALL).color(TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new((ICON_DELETE.rich_text(), tl("Tutte"))).frame(false)).on_hover_text(tl("Togli tutte le regolazioni applicate")).clicked() {
                    p.applied.clear();
                }
                if ui.add(egui::Button::new((ICON_UNDO.rich_text(), tl("Indietro"))).frame(false)).on_hover_text(tl("Riprendi l'ultima regolazione applicata per modificarla")).clicked()
                    && let Some(last) = p.applied.pop()
                {
                    p.current = last;
                }
            });
        });
        ui.add_space(theme::space::XS);
    }
    // Which channel the levels and curve edit: all of them, or red, green or blue.
    let channel_id = ui.scope_id().with("tone-channel");
    let mut channel: Option<usize> = ui.data(|d| d.get_temp(channel_id)).unwrap_or(None);
    if mono {
        channel = None;
    }
    ui.horizontal(|ui| {
        if !mono {
            segmented(ui, &mut channel, &[(None, None, "RGB"), (Some(0), None, "R"), (Some(1), None, "G"), (Some(2), None, "B")]);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if histogram.is_some() && !mono && channel.is_none() {
                segmented(ui, mode, &[(HistogramMode::Luminance, None, "B/N"), (HistogramMode::Rgb, None, tl("Colori"))]);
            }
        });
    });
    ui.add_space(theme::space::XS);

    // One histogram, as the image will look with the current adjustment (the input's counts
    // redistributed through it as you drag, the input itself faint behind): above the levels,
    // or behind the curve.
    let after = histogram.map(|h| {
        let mut step = p.current.clone();
        if !curve {
            step.curve = ps_core::enhance::straight();
            step.channel_curves = std::array::from_fn(|_| ps_core::enhance::straight());
        }
        h.mapped(step.value_map())
    });
    if levels {
        if let (Some(h), Some(after)) = (histogram, &after) {
            after.show_large(ui, *mode, Some(h), channel);
            ui.add_space(theme::space::S);
        }
        levels_editor(ui, p, channel, layer, actions);
    }
    if curve {
        ui.add_space(theme::space::S);
        ui.horizontal(|ui| {
            ui.label(subheading(tl("Curva")));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let target = match channel {
                    Some(c) => &mut p.current.channel_curves[c],
                    None => &mut p.current.curve,
                };
                if icon_button(ui, ICON_RESTART_ALT, tl("Rendi lineare questa curva")).clicked() {
                    *target = ps_core::enhance::straight();
                }
            });
        });
        let (points, colour) = match channel {
            Some(c) => (&mut p.current.channel_curves[c], [theme::CHANNEL_R, theme::CHANNEL_G, theme::CHANNEL_B][c]),
            None => (&mut p.current.curve, ACCENT),
        };
        // With the levels above, their histogram is enough.
        let backdrop = match (histogram, &after) {
            (Some(before), Some(now)) if !levels => Some(Backdrop { now, before, mode: *mode, channel }),
            _ => None,
        };
        curve_editor(ui, points, backdrop, colour);
        hint(ui, tl("Clic per aggiungere un punto, trascina per spostarlo, doppio clic per toglierlo."));
    }
    ui.data_mut(|d| d.insert_temp(channel_id, channel));
    // A drag that started on the levels or the curve: show what it burns while it lasts.
    let editor = egui::Rect::from_x_y_ranges(ui.max_rect().x_range(), top..=ui.cursor().top());
    let dragging = ui.input(|i| i.pointer.primary_down() && i.pointer.press_origin().is_some_and(|p| editor.contains(p))) && ui.ctx().dragged_id().is_some();
    if dragging {
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique(TONE_DRAGGING), true));
    }
    ui.add_space(theme::space::S);
    let can_apply = !p.current.is_neutral();
    let apply = egui::Button::new((ICON_CHECK.rich_text(), tl("Applica e continua"))).min_size(Vec2::new(ui.available_width(), 26.0));
    if ui.add_enabled(can_apply, apply).on_hover_text(tl("Fissa questa regolazione e iniziane un'altra sopra")).clicked() {
        p.commit();
    }
}

/// Black and white points (with pickers on the whole image) and midtones, of every channel
/// or of one (`channel`).
fn levels_editor(ui: &mut Ui, p: &mut ToneParams, channel: Option<usize>, layer: Option<u64>, actions: &mut Vec<PanelAction>) {
    if let Some(c) = channel {
        let [black, white, gamma] = &mut p.current.channel_levels[c];
        ui.horizontal(|ui| {
            ui.label(subheading(tr!("Livelli · {}", "Levels · {}", [tl("rosso"), tl("verde"), "blu"][c])));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, ICON_RESTART_ALT, tl("Azzera i livelli di questo canale")).clicked() {
                    (*black, *white, *gamma) = (0.0, 1.0, 1.0);
                }
            });
        });
        ParamSlider::new(tl("Nero"), black, 0.0..=0.5, 0.0).decimals(3).show(ui);
        ParamSlider::new(tl("Bianco"), white, 0.5..=1.0, 1.0).decimals(3).show(ui);
        ParamSlider::new(tl("Toni medi"), gamma, 0.3..=3.0, 1.0).help(tl("Gamma del canale: più alto lo schiarisce")).show(ui);
        return;
    }
    ui.horizontal(|ui| {
        ui.label(subheading(tl("Livelli")));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, ICON_RESTART_ALT, tl("Azzera nero, bianco e toni medi")).clicked() {
                (p.current.black, p.current.white, p.current.gamma) = (0.0, 1.0, 1.0);
            }
            // The whole image has the button in the card header.
            if layer.is_some() && ui.button((ICON_AUTO_FIX_HIGH.rich_text(), tl("Automatico"))).on_hover_text(tl("Nero sul cielo, bianco sulle luci più forti")).clicked() {
                actions.push(PanelAction::AutoLevels(layer));
            }
        });
    });
    let picker = |ui: &mut Ui, target: PickTarget, actions: &mut Vec<PanelAction>| {
        let tip = match target {
            PickTarget::Black => tl("Clicca sull'immagine un punto che deve diventare nero"),
            PickTarget::White => tl("Clicca sull'immagine un punto che deve diventare bianco"),
            PickTarget::Psf => tl("Disegna un riquadro attorno a una stella o a una piccola luna"),
        };
        if layer.is_none() && icon_button(ui, ICON_COLORIZE, tip).clicked() {
            actions.push(PanelAction::Pick(target));
        }
    };
    ui.horizontal(|ui| {
        picker(ui, PickTarget::Black, actions);
        ParamSlider::new(tl("Nero"), &mut p.current.black, 0.0..=0.5, 0.0).decimals(3).show(ui);
    });
    ui.horizontal(|ui| {
        picker(ui, PickTarget::White, actions);
        ParamSlider::new(tl("Bianco"), &mut p.current.white, 0.5..=1.0, 1.0).decimals(3).show(ui);
    });
    ParamSlider::new(tl("Toni medi"), &mut p.current.gamma, 0.3..=3.0, 1.0).help(tl("Gamma: più alto schiarisce i toni medi")).show(ui);
}

// ---- export ------------------------------------------------------------------------------

/// In che formato si esporta: l'estensione e, per il TIFF, la profondità.
pub struct ExportFormat<'a> {
    pub extension: &'a mut String,
    pub float_tiff: &'a mut bool,
}

/// What the exported file is called: an editable base name, keywords added after it, the
/// user's suffix (or instead the WinJUPOS style, which needs the capture's time), and the
/// resulting name (`stem`, without extension).
pub struct ExportName<'a> {
    pub base: &'a mut String,
    pub keywords: &'a mut Vec<NameKeyword>,
    pub suffix: &'a mut String,
    pub winjupos: &'a mut bool,
    pub time_known: bool,
    pub observer_known: bool,
    pub stem: &'a str,
}

fn keyword_help(k: NameKeyword) -> &'static str {
    match k {
        NameKeyword::Object => tl("Luna, Saturno, Giove…: dal nome del file di ripresa, o dal tipo d'immagine"),
        NameKeyword::Date => tl("Data di ripresa dal nome del file (SharpCap, FireCapture), o del file"),
        NameKeyword::Time => tl("Ora di ripresa (hhmm), allo stesso modo"),
        NameKeyword::Modules => tl("Le elaborazioni che cambiano l'immagine: deconv, wav, dering, livelli…"),
        NameKeyword::Suffix => tl("Un testo fisso, per riconoscere i file elaborati"),
    }
}

/// A numbered step of the export tab: a card with its own title, so the order reads at a glance.
fn export_card(ui: &mut Ui, step: &str, icon: MaterialIcon, title: &str, body: impl FnOnce(&mut Ui)) {
    egui::Frame::new().fill(theme::SURFACE).stroke(Stroke::new(1.0, BORDER)).corner_radius(CornerRadius::same(theme::radius::L)).inner_margin(egui::Margin::same(10)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(step).size(theme::size::SMALL).strong().color(ACCENT));
            ui.label(icon.rich_text().size(theme::size::ICON).color(TEXT_WEAK));
            ui.label(RichText::new(title).size(theme::size::TITLE).strong().color(TEXT));
        });
        ui.add_space(theme::space::S);
        body(ui);
    });
    ui.add_space(theme::space::M);
}

/// The "Esporta" tab: format, name and place, then the export buttons and the processing
/// settings' file. `source`: the original file; `last`: the last file exported; `size`: the
/// "Dimensione" card's content (resize on export), drawn between format and name.
#[allow(clippy::too_many_arguments)]
pub fn export_body(ui: &mut Ui, format: ExportFormat, name: &mut ExportName, source: &std::path::Path, mono: bool, last: Option<&std::path::Path>, actions: &mut Vec<PanelAction>, size: impl FnOnce(&mut Ui)) {
    export_card(ui, "1", ICON_IMAGE, tl("Formato"), |ui| {
        let current = match format.extension.as_str() {
            "png" => "png",
            "jpg" | "jpeg" => "jpg",
            "fit" | "fits" | "fts" => "fits",
            _ if *format.float_tiff => "tif32",
            _ => "tif",
        };
        let mut picked = current;
        // Due righe di una stessa scelta: in una sola non starebbero nel pannello.
        segmented(ui, &mut picked, &[("tif", None, tl("TIFF 16 bit")), ("tif32", None, tl("TIFF 32 bit float"))]);
        segmented(ui, &mut picked, &[("fits", None, tl("FITS 32 bit")), ("png", None, tl("PNG 16 bit")), ("jpg", None, "JPEG")]);
        if picked != current {
            if picked.starts_with("tif") {
                *format.float_tiff = picked == "tif32";
                *format.extension = "tif".to_string();
            } else {
                *format.extension = picked.to_string();
            }
        }
        hint(
            ui,
            match picked {
                "jpg" => tl("8 bit, compresso: per condividere. Perde dettaglio nelle ombre."),
                "png" => tl("16 bit senza perdite. Va bene per il web e per altri programmi."),
                "fits" => tl("32 bit in virgola mobile, con data, strumento e filtro nell'intestazione: per l'archivio e i programmi di astronomia."),
                "tif32" => tl("32 bit in virgola mobile, senza arrotondamenti. File grande il doppio, che non tutti i programmi aprono."),
                _ => tl("16 bit senza perdite. Il formato da usare per ulteriori elaborazioni."),
            },
        );
        if mono && picked == "jpg" {
            hint(ui, tl("L'immagine è in bianco e nero: il JPEG sarà in scala di grigi."));
        }
    });
    export_card(ui, "2", ICON_PHOTO_SIZE_SELECT_LARGE, tl("Dimensione"), size);
    export_card(ui, "3", ICON_EDIT, tl("Nome del file"), |ui| {
        let original = source.file_stem().and_then(|s| s.to_str()).unwrap_or(tl("immagine"));
        toggle_row(ui, name.winjupos, tl("Nome nello stile WinJUPOS"));
        let winjupos = *name.winjupos && name.time_known;
        if winjupos {
            note(ui, tl("Data e ora UT con i decimi di minuto, osservatore e filtro: AAAA-MM-GG-hhmm_d-Osservatore-Filtro."));
            if !name.observer_known {
                note(ui, tl("Scrivi il tuo nome in Impostazioni → I tuoi dati per averlo nel nome."));
            }
        } else if *name.winjupos {
            note(ui, tl("Manca l'ora della ripresa (log, intestazione, nome del file o «Identifica e annota»): si usa il nome qui sotto."));
        }
        ui.add_space(theme::space::XS);
        ui.add_enabled_ui(!winjupos, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(name.base).desired_width(ui.available_width() - 30.0).hint_text(original));
                if icon_button(ui, ICON_RESTART_ALT, tl("Torna al nome dell'originale")).clicked() {
                    *name.base = original.to_string();
                }
            });
        });
        ui.add_space(theme::space::XS);
        ui.add_enabled_ui(!winjupos, |ui| {
            ui.label(RichText::new(tl("Aggiungi al nome")).size(theme::size::SMALL).color(TEXT_WEAK));
            ui.horizontal_wrapped(|ui| {
                for k in NameKeyword::ALL {
                    let mut on = name.keywords.contains(&k);
                    if ui.toggle_value(&mut on, k.label()).on_hover_text(keyword_help(k)).changed() {
                        if on {
                            name.keywords.push(k);
                        } else {
                            name.keywords.retain(|x| *x != k);
                        }
                    }
                }
            });
            if name.keywords.contains(&NameKeyword::Suffix) {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tl("Suffisso")).size(theme::size::SMALL).color(TEXT_WEAK));
                    ui.add(egui::TextEdit::singleline(name.suffix).desired_width(90.0));
                });
            }
        });
        ui.add_space(theme::space::XS);
        // The resulting name, wrapped rather than widening the panel.
        ui.add(egui::Label::new(RichText::new(format!("→ {}.{}", name.stem, format.extension)).size(theme::size::BODY).color(TEXT).monospace()).wrap());
        hint(ui, &tr!("Nella cartella dell'originale, {}. Se il file esiste, si aggiunge un numero: niente viene sovrascritto.", "In the original's folder, {}. If the file exists, a number is added: nothing is overwritten.", source.parent().map(|p| p.display().to_string()).unwrap_or_default()));
    });
    export_card(ui, "4", ICON_IOS_SHARE, tl("Esporta"), |ui| {
        let export = primary_button(Some(ICON_IOS_SHARE), tl("Esporta")).min_size(Vec2::new(ui.available_width(), 32.0));
        if ui.add(export).on_hover_text(ui.ctx().format_shortcut(&crate::app::QUICK_EXPORT)).clicked() {
            actions.push(PanelAction::Export);
        }
        ui.add_space(theme::space::S);
        if ui.add(egui::Button::new((ICON_SAVE_AS.rich_text(), tl("Esporta come…"))).min_size(Vec2::new(ui.available_width(), 28.0))).on_hover_text(tr!("Scegli cartella e nome ({})", "Choose folder and name ({})", ui.ctx().format_shortcut(&crate::app::EXPORT))).clicked() {
            actions.push(PanelAction::ExportAs);
        }
        if let Some(path) = last {
            ui.add_space(theme::space::S);
            ui.horizontal_wrapped(|ui| {
                ui.label(ICON_CHECK_CIRCLE.rich_text().size(theme::size::ICON_SMALL).color(theme::SUCCESS));
                ui.label(RichText::new(tr!("Ultima esportazione: {}", "Last export: {}", path.display())).size(theme::size::SMALL).color(TEXT_WEAK));
            });
        }
    });
    ui.add_space(theme::space::S);
    export_card(ui, "", ICON_SAVE, tl("Impostazioni di elaborazione"), |ui| {
        hint(ui, tl("Salva tutte le regolazioni in un file per riusarle su altre immagini."));
        ui.horizontal(|ui| {
            if ui.button((ICON_SAVE.rich_text(), tl("Salva…"))).clicked() {
                actions.push(PanelAction::SavePreset);
            }
            if ui.button((ICON_UPLOAD_FILE.rich_text(), tl("Carica…"))).clicked() {
                actions.push(PanelAction::LoadPreset);
            }
        });
    });
}

// ---- Mineral Moon ------------------------------------------------------------------------

pub fn mineral_body(ui: &mut Ui, p: &mut MineralParams, mono: bool, luminance: Option<&str>, actions: &mut Vec<PanelAction>) {
    if mono {
        hint(ui, tl("Mineral Moon richiede un'immagine a colori; qui si applica solo la curva."));
    } else {
        hint(ui, tl("Esalta i colori dei minerali lunari. Il bilanciamento è nella scheda Colore."));
        ParamSlider::new(tl("Saturazione"), &mut p.saturation, 1.0..=12.0, 1.0).decimals(1).suffix("×").show(ui);
        ParamSlider::new(tl("Pulizia colore"), &mut p.chroma_smoothing, 0..=6, 0)
            .decimals(0)
            .help(tl("Riduce il rumore cromatico, che la saturazione forte rende evidente (scale wavelet sfumate)"))
            .show(ui);
        ParamSlider::new(tl("Tonalità"), &mut p.hue, -180.0..=180.0, 0.0).decimals(0).suffix("°").show(ui);
    }
    ui.add_space(theme::space::S);
    ui.horizontal(|ui| {
        ui.label(subheading(tl("Curva")));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_button(ui, ICON_RESTART_ALT, tl("Curva lineare")).clicked() {
                p.curve = MineralParams::default().curve;
            }
        });
    });
    curve_editor(ui, &mut p.curve, None, ACCENT);
    hint(ui, tl("Clic per aggiungere un punto, trascina per spostarlo, doppio clic per toglierlo."));

    if !mono {
        ui.add_space(theme::space::M);
        ui.label(caps(tl("LUMINANZA (LRGB)")));
        match luminance {
            Some(name) => {
                ui.horizontal(|ui| {
                    ui.label(ICON_IMAGE.rich_text().color(ACCENT));
                    ui.add(egui::Label::new(RichText::new(name).size(theme::size::SMALL)).truncate());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if icon_button(ui, ICON_CLOSE, tl("Rimuovi luminanza")).clicked() {
                            actions.push(PanelAction::ClearLuminance);
                        }
                    });
                });
                ParamSlider::new(tl("Intensità"), &mut p.lrgb_amount, 0.0..=1.0, 1.0).show(ui);
            }
            None => {
                hint(ui, tl("Combina il colore con un'immagine mono più nitida della stessa ripresa."));
                if ui.button((ICON_ADD_PHOTO_ALTERNATE.rich_text(), tl("Carica immagine mono…"))).clicked() {
                    actions.push(PanelAction::LoadLuminance);
                }
            }
        }
    }
}
