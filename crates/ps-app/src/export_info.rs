//! Quel che accompagna un file esportato: i metadati scritti dentro e il nome nello stile di
//! WinJUPOS, da log di ripresa, analisi, strumento e preferenze.

use crate::instrument::CaptureState;
use crate::prefs::Preferences;
use ps_core::capture::{Body, Moment};
use ps_core::equipment::{self, Setup};
use ps_core::i18n::tl_dyn;
use ps_io::{Metadata, SaveOptions};

/// La ripresa di un'immagine, per come l'app la conosce.
pub struct Shot<'a> {
    pub capture: &'a CaptureState,
    pub setup: &'a Setup,
    /// L'ora (UT) e il soggetto scelti a mano in «Identifica e annota», se ci sono.
    pub chosen_time: Option<Moment>,
    pub chosen_body: Option<Body>,
    /// L'immagine esportata è in bianco e nero.
    pub mono: bool,
}

/// Chi ha ripreso: il nome scritto in «Identifica e annota», altrimenti quello delle impostazioni.
pub fn observer(prefs: &Preferences) -> &str {
    [&prefs.identify.author, &prefs.profile.author].into_iter().map(|s| s.trim()).find(|s| !s.is_empty()).unwrap_or("")
}

/// Il formato d'esportazione scelto, detto in breve (`tif 32 bit`, `fits`…).
pub fn format_label(prefs: &Preferences) -> String {
    match prefs.export_format.as_str() {
        "tif" | "tiff" if prefs.export_tiff_float => format!("{} 32 bit", prefs.export_format),
        "tif" | "tiff" => format!("{} 16 bit", prefs.export_format),
        other => other.to_string(),
    }
}

/// Come scrivere il file esportato secondo le preferenze.
pub fn save_options(prefs: &Preferences, metadata: Metadata) -> SaveOptions {
    SaveOptions { float_tiff: prefs.export_tiff_float, metadata: Some(metadata) }
}

/// Il nome inglese, quello dei file astronomici (e che l'app riconosce riaprendoli).
fn object_name(body: Body) -> &'static str {
    match body {
        Body::Moon => "Moon",
        Body::Sun => "Sun",
        Body::Mercury => "Mercury",
        Body::Venus => "Venus",
        Body::Mars => "Mars",
        Body::Jupiter => "Jupiter",
        Body::Saturn => "Saturn",
        Body::Uranus => "Uranus",
        Body::Neptune => "Neptune",
    }
}

/// La sigla di un filtro del catalogo, come si scrive nei nomi dei file.
fn filter_code(name: &str, mono: bool) -> Option<String> {
    let code = match name {
        n if n.starts_with("Nessuno") => if mono { "L" } else { "RGB" },
        "L" | "R" | "G" | "B" => name,
        n if n.starts_with("IR ") => return n.split_whitespace().nth(1).map(|nm| format!("IR{nm}")),
        n if n.starts_with("Metano") => "CH4",
        n if n.starts_with("UV") => "UV",
        n if n.starts_with("H-alpha") => "Ha",
        n if n.starts_with("Continuum") => "Cont",
        n if n.starts_with("Calcio") => "CaK",
        "Baader Contrast Booster" => "CB",
        "Neodimio" => "ND",
        _ => return None,
    };
    Some(code.to_string())
}

impl Shot<'_> {
    /// L'ora della ripresa abbastanza precisa per un nome di WinJUPOS: scelta a mano, o trovata
    /// con l'ora del giorno (la mezzanotte esatta di un nome senza ora non vale).
    pub fn precise_time(&self) -> Option<Moment> {
        self.chosen_time.or(self.capture.info.time.filter(|t| t.hour != 0 || t.minute != 0 || t.second != 0.0))
    }

    /// Il filtro della ripresa: quello scritto nel log o nel nome, a meno che nella scheda
    /// Strumento ne sia stato scelto un altro.
    pub fn filter(&self) -> Option<String> {
        let written = self.capture.info.filter.as_deref();
        let chosen = self.setup.filter.as_ref();
        let name = match (written, chosen) {
            (Some(w), Some(c)) if equipment::filter_named(w).is_some_and(|f| f != *c) => filter_code(&c.name, self.mono),
            (Some(w), _) => Some(w.to_string()),
            (None, Some(c)) => filter_code(&c.name, self.mono),
            (None, None) => None,
        }?;
        // Un'immagine a colori composta da riprese mono porta il filtro di uno dei canali.
        let one_channel = ["L", "R", "G", "B"].iter().any(|f| f.eq_ignore_ascii_case(&name));
        Some(if !self.mono && one_channel { "RGB".to_string() } else { name })
    }

    pub fn metadata(&self, observer: &str) -> Metadata {
        let (info, setup) = (&self.capture.info, self.setup);
        let text = |s: &str| Some(s.trim().to_string()).filter(|s| !s.is_empty());
        let telescope = setup.telescope.as_ref().filter(|t| t.name != "Personalizzato").map(|t| tl_dyn(&t.name).to_string());
        let camera = setup.camera.as_ref().filter(|c| c.name != "Personalizzata").map(|c| c.name.clone());
        let (focal, pixel) = (setup.focal(), setup.pixel());
        // Dallo strumento; altrimenti misurata sul soggetto, o quella del log (prima del drizzle).
        let scale = focal.zip(pixel).map(|(f, p)| 206.264_8 * p / f).or(self.capture.scale).or(info.arcsec_per_px.map(|s| s / setup.drizzle.max(0.1)));
        Metadata {
            time: self.chosen_time.or(info.time),
            object: self.chosen_body.or(self.capture.body).map(|b| object_name(b).to_string()),
            telescope: telescope.or_else(|| info.telescope.clone()),
            instrument: camera.or_else(|| info.camera.clone()),
            filter: self.filter(),
            observer: text(observer),
            focal_mm: focal,
            aperture_mm: setup.telescope.as_ref().map(|t| t.aperture_mm),
            pixel_um: pixel,
            arcsec_per_px: scale,
        }
    }

    /// `AAAA-MM-GG-hhmm_d-Osservatore-Filtro`, se l'ora della ripresa è nota.
    pub fn winjupos_name(&self, observer: &str) -> Option<String> {
        let filter = self.filter().or_else(|| (!self.mono).then(|| "RGB".to_string())).unwrap_or_default();
        self.precise_time().map(|t| crate::naming::winjupos_stem(&t, observer, &filter))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps_core::capture::{self, CaptureInfo};
    use ps_core::equipment::{Barlow, Camera, Telescope};

    fn state(name: &str) -> CaptureState {
        let info: CaptureInfo = capture::from_name(name);
        CaptureState { body: info.body, info, ..Default::default() }
    }

    fn setup() -> Setup {
        Setup {
            telescope: Some(Telescope { name: "Celestron C8 / NexStar 8SE".into(), aperture_mm: 203.0, focal_mm: 2032.0, obstruction: 0.34 }),
            camera: Some(Camera { name: "ZWO ASI462MC".into(), pixel_um: 2.9, colour: true }),
            barlow: Some(Barlow { name: "Barlow 2×".into(), factor: 2.0 }),
            ..Default::default()
        }
    }

    fn shot<'a>(capture: &'a CaptureState, setup: &'a Setup, mono: bool) -> Shot<'a> {
        Shot { capture, setup, chosen_time: None, chosen_body: None, mono }
    }

    #[test]
    fn metadata_come_from_the_capture_and_the_equipment() {
        let capture = state("2026-09-19-2215_4-Mario-IR685-Jup_AS_P15");
        let mut setup = setup();
        setup.filter = equipment::filter_named("IR685");
        let m = shot(&capture, &setup, true).metadata(" Mario ");
        assert_eq!(m.date_obs().as_deref(), Some("2026-09-19T22:15:24"));
        assert_eq!(m.object.as_deref(), Some("Jupiter"));
        assert_eq!(m.telescope.as_deref(), Some("Celestron C8 / NexStar 8SE"));
        assert_eq!(m.instrument.as_deref(), Some("ZWO ASI462MC"));
        assert_eq!(m.filter.as_deref(), Some("IR685"));
        assert_eq!(m.observer.as_deref(), Some("Mario"));
        assert_eq!((m.focal_mm, m.aperture_mm, m.pixel_um), (Some(4064.0), Some(203.0), Some(2.9)));
        assert!((m.arcsec_per_px.unwrap() - 0.1472).abs() < 1e-3);
    }

    #[test]
    fn nothing_known_gives_empty_metadata() {
        let (capture, setup) = (state("giove"), Setup::default());
        // Il soggetto del nome, e nient'altro.
        assert_eq!(shot(&capture, &setup, false).metadata(""), Metadata { object: Some("Jupiter".into()), ..Default::default() });
    }

    #[test]
    fn winjupos_name_needs_the_time_of_the_capture() {
        let setup = Setup::default();
        let capture = state("2026-09-19-2215_4-Mario-RGB-Jup");
        assert_eq!(shot(&capture, &setup, false).winjupos_name("Mario").as_deref(), Some("2026-09-19-2215_4-Mario-RGB"));
        // Senza filtro noto: RGB per un'immagine a colori, niente per una mono.
        let plain = state("2026-09-19-2215_Jup");
        assert_eq!(shot(&plain, &setup, false).winjupos_name("").as_deref(), Some("2026-09-19-2215_0-RGB"));
        assert_eq!(shot(&plain, &setup, true).winjupos_name("").as_deref(), Some("2026-09-19-2215_0"));
        // Solo la data, o nessuna: si torna al nome normale…
        for name in ["2026-09-19-giove", "giove"] {
            assert_eq!(shot(&state(name), &setup, false).winjupos_name("Mario"), None, "{name}");
        }
        // …a meno che l'ora sia stata scritta a mano.
        let when = Moment { year: 2026, month: 9, day: 20, hour: 0, minute: 0, second: 0.0 };
        let manual = Shot { chosen_time: Some(when), ..shot(&plain, &setup, false) };
        assert_eq!(manual.winjupos_name("Mario").as_deref(), Some("2026-09-20-0000_0-Mario-RGB"));
    }

    #[test]
    fn filter_follows_the_choice_and_the_image() {
        let capture = state("2026-09-19-2215_4-Mario-R-Jup");
        let mut setup = Setup { filter: equipment::filter_named("R"), ..Default::default() };
        assert_eq!(shot(&capture, &setup, true).filter().as_deref(), Some("R"));
        // Composta in RGB dai canali.
        assert_eq!(shot(&capture, &setup, false).filter().as_deref(), Some("RGB"));
        // Cambiato nella scheda Strumento.
        setup.filter = equipment::filter_named("CH4");
        assert_eq!(shot(&capture, &setup, true).filter().as_deref(), Some("CH4"));
        // Ogni filtro del catalogo ha una sigla senza spazi.
        for f in equipment::filters() {
            let code = filter_code(&f.name, true).unwrap_or_else(|| panic!("{}", f.name));
            assert!(code.chars().all(|c| c.is_ascii_alphanumeric()), "{code}");
        }
    }
}
