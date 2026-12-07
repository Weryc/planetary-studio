//! The brush: one bar floating over the image, the same for the dering's ring and for the masks.
//! Size, softness, eraser, the painted zone shown or hidden, the last stroke undone or all of
//! them cleared, and "Fatto" to put it away; the keys do the same ([`shortcuts`]). The circle
//! under the pointer is drawn by the viewer ([`crate::viewer::BrushView`]).

use crate::theme::{self, ACCENT, TEXT, TEXT_WEAK};
use crate::widgets::segmented;
use eframe::egui::{self, Key, Modifiers, RichText, Ui};
use egui_material_icons::icons::*;
use ps_core::i18n::tl;
use ps_core::mask::Stroke;
use ps_core::tr;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushSettings {
    /// Radius in image pixels.
    pub radius: f32,
    /// 0 = soft edge across the whole radius, 1 = hard edge. Shown as "Morbidezza" (1 − this).
    pub hardness: f32,
    pub erase: bool,
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self { radius: 20.0, hardness: 0.5, erase: false }
    }
}

pub const MIN_RADIUS: f32 = 1.0;
pub const MAX_RADIUS: f32 = 300.0;

/// What the bar or the keys asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarOutcome {
    /// Put the brush away.
    pub done: bool,
}

/// The keys while the brush is out: `[` `]` size, ⇧`[` ⇧`]` softness, E eraser, H the zone
/// shown or hidden, Esc done. Not while a text field has the keyboard.
pub fn shortcuts(ctx: &egui::Context, brush: &mut BrushSettings, show_zone: &mut bool) -> BarOutcome {
    if ctx.egui_wants_keyboard_input() {
        return BarOutcome::default();
    }
    let (bigger, smaller, shift) = ctx.input(|i| (i.key_pressed(Key::CloseBracket), i.key_pressed(Key::OpenBracket), i.modifiers.shift));
    if shift {
        if bigger {
            brush.hardness = (brush.hardness - 0.1).max(0.0);
        }
        if smaller {
            brush.hardness = (brush.hardness + 0.1).min(1.0);
        }
    } else {
        if bigger {
            brush.radius = (brush.radius * 1.25).min(MAX_RADIUS);
        }
        if smaller {
            brush.radius = (brush.radius / 1.25).max(MIN_RADIUS);
        }
    }
    ctx.input_mut(|i| {
        if i.consume_key(Modifiers::NONE, Key::E) {
            brush.erase = !brush.erase;
        }
        if i.consume_key(Modifiers::NONE, Key::H) {
            *show_zone = !*show_zone;
        }
        BarOutcome { done: i.consume_key(Modifiers::NONE, Key::Escape) }
    })
}

/// The brush bar. `what`: what is being painted ("l'anello", the mask's name); `strokes`: its
/// strokes, for undoing the last one or clearing them.
pub fn bar(ui: &mut Ui, what: &str, brush: &mut BrushSettings, show_zone: &mut bool, strokes: &mut Vec<Stroke>) -> BarOutcome {
    let mut out = BarOutcome::default();
    ui.spacing_mut().item_spacing.x = 6.0;
    ui.label(ICON_BRUSH.rich_text().color(ACCENT));
    ui.label(RichText::new(what).strong().color(TEXT));
    ui.add(egui::Separator::default().vertical().spacing(8.0));
    segmented(ui, &mut brush.erase, &[(false, Some(ICON_BRUSH), tl("Dipingi")), (true, Some(ICON_INK_ERASER), tl("Gomma"))]);
    ui.label(RichText::new("E").monospace().size(theme::size::SMALL).color(TEXT_WEAK)).on_hover_text(tr!("E cambia, {} tenuto cancella al volo", "E switches, hold {} to erase on the fly", theme::alt_key()));
    ui.add(egui::Separator::default().vertical().spacing(8.0));
    ui.label(ICON_LINE_WEIGHT.rich_text().color(TEXT_WEAK)).on_hover_text(tl("Dimensione (tasti [ e ])"));
    ui.spacing_mut().slider_width = 90.0;
    ui.add(egui::Slider::new(&mut brush.radius, MIN_RADIUS..=MAX_RADIUS).logarithmic(true).max_decimals(0).suffix(" px")).on_hover_text(tl("Dimensione (tasti [ e ])"));
    ui.label(ICON_BLUR_ON.rich_text().color(TEXT_WEAK)).on_hover_text(tl("Morbidezza del bordo (⇧[ e ⇧])"));
    let mut softness = 1.0 - brush.hardness;
    ui.spacing_mut().slider_width = 60.0;
    if ui.add(egui::Slider::new(&mut softness, 0.0..=1.0).show_value(false)).on_hover_text(tl("Morbidezza del bordo (⇧[ e ⇧])")).changed() {
        brush.hardness = 1.0 - softness;
    }
    ui.add(egui::Separator::default().vertical().spacing(8.0));
    let (eye, tip) = if *show_zone { (ICON_VISIBILITY, tl("Nascondi la zona dipinta (H)")) } else { (ICON_VISIBILITY_OFF, tl("Mostra la zona dipinta (H)")) };
    if ui.add(egui::Button::new(eye.rich_text().color(if *show_zone { ACCENT } else { TEXT })).frame(false)).on_hover_text(tip).clicked() {
        *show_zone = !*show_zone;
    }
    let any = !strokes.is_empty();
    if ui.add_enabled(any, egui::Button::new(ICON_UNDO.rich_text()).frame(false)).on_hover_text(tl("Togli l'ultima pennellata")).clicked() {
        strokes.pop();
    }
    if ui.add_enabled(any, egui::Button::new(ICON_DELETE.rich_text()).frame(false)).on_hover_text(tl("Cancella tutte le pennellate")).clicked() {
        strokes.clear();
    }
    ui.add(egui::Separator::default().vertical().spacing(8.0));
    let done = egui::Button::new((ICON_CHECK.rich_text().color(egui::Color32::BLACK), RichText::new(tl("Fatto")).strong().color(egui::Color32::BLACK))).fill(ACCENT);
    if ui.add(done).on_hover_text(tl("Metti via il pennello (Esc)")).clicked() {
        out.done = true;
    }
    out
}

/// One line for the panel while the brush is out: where its controls are.
pub fn panel_hint(ui: &mut Ui) {
    crate::widgets::note(ui, tl("Dipingi sull'immagine: dimensione, morbidezza e gomma sono nella barra sopra l'immagine."));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys pressed in one frame, through [`shortcuts`].
    fn press(keys: &[(Key, Modifiers)], brush: &mut BrushSettings, zone: &mut bool) -> BarOutcome {
        let ctx = egui::Context::default();
        let held = keys.first().map_or(Modifiers::NONE, |k| k.1);
        let events = std::iter::once(egui::Event::ModifiersChanged(held)).chain(keys.iter().map(|&(key, modifiers)| egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers })).collect();
        let mut out = BarOutcome::default();
        ctx.run_ui(egui::RawInput { events, ..Default::default() }, |ui| out = shortcuts(ui.ctx(), brush, zone)).textures_delta.clear();
        out
    }

    #[test]
    fn keys_change_the_brush() {
        let (mut brush, mut zone) = (BrushSettings::default(), false);
        press(&[(Key::CloseBracket, Modifiers::NONE)], &mut brush, &mut zone);
        assert!(brush.radius > 20.0, "] enlarges: {}", brush.radius);
        press(&[(Key::OpenBracket, Modifiers::NONE)], &mut brush, &mut zone);
        press(&[(Key::OpenBracket, Modifiers::NONE)], &mut brush, &mut zone);
        assert!(brush.radius < 20.0, "[ shrinks: {}", brush.radius);
        press(&[(Key::CloseBracket, Modifiers::SHIFT)], &mut brush, &mut zone);
        assert!(brush.hardness < 0.5, "⇧] softens: {}", brush.hardness);
        press(&[(Key::E, Modifiers::NONE)], &mut brush, &mut zone);
        assert!(brush.erase, "E: eraser");
        press(&[(Key::H, Modifiers::NONE)], &mut brush, &mut zone);
        assert!(zone, "H: zone shown");
        assert!(!press(&[(Key::E, Modifiers::NONE)], &mut brush, &mut zone).done);
        assert!(press(&[(Key::Escape, Modifiers::NONE)], &mut brush, &mut zone).done, "Esc: done");
        // Never below or above the limits.
        for _ in 0..60 {
            press(&[(Key::CloseBracket, Modifiers::NONE)], &mut brush, &mut zone);
        }
        assert_eq!(brush.radius, MAX_RADIUS);
    }

    #[test]
    fn the_bar_draws() {
        let ctx = egui::Context::default();
        let (mut brush, mut zone, mut strokes) = (BrushSettings::default(), true, vec![Stroke { points: vec![[1.0, 1.0]], radius: 3.0, hardness: 0.5, erase: false }]);
        ctx.run_ui(egui::RawInput::default(), |ui| {
            ui.horizontal(|ui| bar(ui, "anello", &mut brush, &mut zone, &mut strokes));
        })
        .textures_delta
        .clear();
        assert_eq!(strokes.len(), 1, "drawing alone changes nothing");
    }
}
