//! Aprire ed elaborare un'immagine come fa l'applicazione, senza finestra: lo usano la serie
//! dell'app e il comando `ps-cli`, così a parità di impostazioni il risultato è lo stesso.
//!
//! [`Opened`] è ciò che l'app sa di un file appena aperto (analisi, soggetto, ora, strumento,
//! rete della nitidezza); [`develop`] elabora con le impostazioni automatiche, come
//! «Apri preelaborate» seguito dall'esportazione, o con impostazioni salvate (`.pspipe`),
//! come «Carica impostazioni» seguito dall'esportazione.

use crate::Image;
use crate::analysis::{Analysis, ImageKind, analyze};
use crate::capture::{Body, CaptureState, Moment};
use crate::equipment::Setup;
use crate::geometry::{self, Geometry};
use crate::pipeline::{Aux, Pipeline, Processor, RunOutput, Stage, masks_for, next_generation};
use crate::preset::AutoStrength;
use crate::wavelet::ScaleMode;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Le scale delle wavelet con cui l'app parte (si cambiano nelle sue Impostazioni).
pub const DEFAULT_SCALES: ScaleMode = ScaleMode::Free;

/// I moduli che hanno senso per un'immagine: gli altri l'app li nasconde (se si adatta
/// all'immagine, come di serie) e quindi non li applica.
pub fn relevant(stage: Stage, kind: ImageKind, mono: bool) -> bool {
    match stage {
        Stage::Align | Stage::Color => !mono,
        // Jupiter's or Mars's disk, Saturn: needs the subject to be known too (see [`subject_allows`]).
        Stage::PhotoColor => !mono && matches!(kind, ImageKind::Planet | ImageKind::Saturn),
        Stage::Mineral => !mono && matches!(kind, ImageKind::FullDisk | ImageKind::Surface),
        // Solar frames are full disks or close-ups.
        Stage::SunColor => matches!(kind, ImageKind::FullDisk | ImageKind::Surface),
        // A whole disk, or one running off the frame (taken for a close-up).
        Stage::Prominence => matches!(kind, ImageKind::FullDisk | ImageKind::Surface),
        Stage::Rings => kind == ImageKind::Saturn,
        Stage::Moons => matches!(kind, ImageKind::Planet | ImageKind::Saturn),
        _ => true,
    }
}

/// I moduli legati a un soggetto, qualunque sia l'adattamento all'immagine: il colore
/// fotometrico esiste solo per l'immagine a colori di un soggetto con riferimenti (Giove,
/// Saturno, Marte).
pub fn subject_allows(stage: Stage, mono: bool, body: Option<Body>) -> bool {
    match stage {
        Stage::PhotoColor => !mono && body.is_some_and(|b| !crate::photocolor::Reference::for_body(b).is_empty()),
        _ => true,
    }
}

/// Spegne il modulo `stage` di `p`, anche nelle maschere a livelli.
pub fn switch_off(p: &mut Pipeline, stage: Stage) {
    match stage {
        Stage::Align => p.align.enabled = false,
        Stage::Bxt => p.bxt.enabled = false,
        Stage::Deconv => p.deconv.enabled = false,
        Stage::Denoise => {
            p.denoise.enabled = false;
            p.layers.iter_mut().for_each(|l| l.denoise.enabled = false);
        }
        Stage::Wavelet => {
            p.wavelet.enabled = false;
            p.layers.iter_mut().for_each(|l| l.wavelet.enabled = false);
        }
        Stage::Smart => p.smart.enabled = false,
        Stage::Contrast => {
            p.contrast.enabled = false;
            p.layers.iter_mut().for_each(|l| l.contrast.enabled = false);
        }
        Stage::Tone => {
            p.tone.enabled = false;
            p.layers.iter_mut().for_each(|l| l.tone.enabled = false);
        }
        Stage::Curves => p.curves.enabled = false,
        Stage::Color => {
            p.color.enabled = false;
            p.layers.iter_mut().for_each(|l| l.color.enabled = false);
        }
        Stage::Layers => p.layers.iter_mut().for_each(|l| l.enabled = false),
        Stage::PhotoColor => p.photocolor.enabled = false,
        Stage::Mineral => p.mineral.enabled = false,
        Stage::SunColor => p.suncolor.enabled = false,
        Stage::Prominence => p.prominence.enabled = false,
        Stage::Dering => p.dering.enabled = false,
        // Listed among the masks, not as modules.
        Stage::Rings | Stage::Moons => {}
    }
}

/// Completa le impostazioni con ciò che sa solo la ripresa: i riferimenti del colore
/// fotometrico del soggetto e l'inclinazione verso di noi all'istante `when` (quella di Saturno
/// altrimenti si misura sugli anelli).
pub fn fill_from_capture(p: &mut Pipeline, body: Option<Body>, when: Option<Moment>) {
    if let Some(b) = body
        && p.photocolor.params.reference.body() != b
        && let Some(first) = crate::photocolor::Reference::for_body(b).first()
    {
        p.photocolor.params.reference = *first;
    }
    p.photocolor.params.tilt = match body {
        Some(Body::Saturn) => when.and_then(|t| crate::identify::saturn_ring_tilt(&t)).unwrap_or(0.0) as f32,
        _ => when.map_or(0.0, |t| crate::moons::jupiter_tilt(&t)) as f32,
    };
}

/// Le impostazioni che l'app elabora davvero, con le sue preferenze di serie: spenti i moduli
/// che per l'immagine non hanno senso, completato ciò che sa la ripresa. BlurXTerminator resta
/// com'è nelle impostazioni (chi le ha salvate con BXT acceso lo usa).
pub fn as_processed(p: &Pipeline, kind: ImageKind, mono: bool, body: Option<Body>, when: Option<Moment>) -> Pipeline {
    let mut p = p.clone();
    for stage in Stage::ALL {
        if !relevant(stage, kind, mono) || !subject_allows(stage, mono, body) {
            switch_off(&mut p, stage);
        }
    }
    fill_from_capture(&mut p, body, when);
    p
}

/// Il tipo d'immagine con cui si elabora un soggetto scelto a mano: Luna e Sole restano disco
/// intero o dettaglio com'erano (altrimenti disco intero).
pub fn kind_for(body: Body, current: ImageKind) -> ImageKind {
    match body {
        Body::Moon | Body::Sun => {
            if matches!(current, ImageKind::FullDisk | ImageKind::Surface) { current } else { ImageKind::FullDisk }
        }
        Body::Saturn => ImageKind::Saturn,
        _ => ImageKind::Planet,
    }
}

/// Un file appena aperto: i pixel e tutto ciò che l'app ne ricava prima di elaborare.
pub struct Opened {
    pub image: Arc<Image>,
    pub analysis: Analysis,
    /// Il tipo con cui si elabora (quello dell'analisi, o del soggetto scelto).
    pub kind: ImageKind,
    /// Soggetto, ora, filtro e log: dal log accanto, dall'intestazione, dal nome, dai pixel.
    pub capture: CaptureState,
    /// La strumentazione: quella del log sopra `base`.
    pub setup: Setup,
}

impl Opened {
    /// Analizza `image`, letta da `path`. `base` è la strumentazione di partenza (quella
    /// preferita dell'utente), `subject` il soggetto indicato a mano.
    pub fn new(path: &Path, image: Image, base: &Setup, subject: Option<Body>) -> Opened {
        let mut analysis = analyze(&image);
        let mut capture = CaptureState::read(path);
        // No subject named: what the pixels suggest (Saturn, Mars, Jupiter).
        capture.body = subject.or(capture.body).or(analysis.planet);
        let kind = subject.map_or(analysis.kind, |b| kind_for(b, analysis.kind));
        capture.measure(&image, &analysis);
        let setup = Setup::from_capture(&capture.info, base);
        analysis.optics = setup.optics();
        // The sharpening curve of the subject's network, when there is one for it.
        analysis.curve_net = capture.body.and_then(|b| crate::curve_net::suggestion(&image, &analysis, b).ok());
        Opened { image: Arc::new(image), analysis, kind, capture, setup }
    }

    /// Le impostazioni preelaborate per questa immagine (vedi [`crate::preset::preprocessed`]).
    pub fn preprocessed(&self, strength: AutoStrength, scales: ScaleMode) -> Pipeline {
        crate::preset::preprocessed(self.kind, &self.analysis, &self.image, self.capture.body, strength, scales)
    }
}

/// Con quali impostazioni elaborare.
#[derive(Clone, Debug)]
pub enum Settings {
    /// La preelaborazione automatica dell'apertura; `upright` raddrizza Giove e Saturno con il
    /// nord in alto quando le lune lo permettono.
    Auto { strength: AutoStrength, scales: ScaleMode, upright: bool },
    /// Impostazioni salvate, uguali per ogni immagine.
    Fixed(Box<Pipeline>),
}

/// Un'immagine elaborata.
pub struct Developed {
    pub image: Arc<Image>,
    /// Le impostazioni applicate.
    pub pipeline: Pipeline,
    /// Fasi saltate, e perché.
    pub warnings: Vec<(Stage, String)>,
    /// La rotazione (specchiata, gradi in senso orario) che ha messo il nord in alto.
    pub turned: Option<(bool, f32)>,
}

/// Elabora `source` con `p` così com'è, maschere comprese. `None` se annullata.
pub fn run(source: Arc<Image>, p: &Pipeline, bxt: Option<&Path>, cancel: &dyn Fn() -> bool) -> Option<RunOutput> {
    let masks = masks_for(p, &source);
    let aux = Aux { masks: &masks, bxt_executable: bxt, ..Default::default() };
    Processor::default().run(source, next_generation(), p, &aux, cancel, &|_, _| {})
}

/// Elabora un'immagine aperta come fa l'app. `bxt` è l'eseguibile di rc-astro, usato solo se
/// le impostazioni accendono BlurXTerminator. `None` se annullata.
pub fn develop(opened: &Opened, settings: &Settings, bxt: Option<&Path>, cancel: &dyn Fn() -> bool) -> Option<Developed> {
    let (kind, body, time) = (opened.kind, opened.capture.body, opened.capture.info.time);
    let mono = opened.image.is_mono();
    match settings {
        Settings::Fixed(saved) => {
            let pipeline = as_processed(saved, kind, mono, body, time);
            let out = run(Arc::clone(&opened.image), &pipeline, bxt, cancel)?;
            Some(Developed { image: out.image, pipeline, warnings: out.warnings, turned: None })
        }
        Settings::Auto { strength, scales, upright } => {
            let mut preset = opened.preprocessed(*strength, *scales);
            let mut processor = Processor::default();
            let mut source = Arc::clone(&opened.image);
            let mut generation = next_generation();
            let pipeline = as_processed(&preset, kind, mono, body, time);
            let mut masks = masks_for(&pipeline, &source);
            // As on opening: the levels are fitted again on what the first full result gives
            // them to work on (the sharpened image, not the raw one).
            if preset.tone.enabled && preset.tone.params.applied.is_empty() {
                let aux = Aux { masks: &masks, bxt_executable: bxt, ..Default::default() };
                let first = processor.run(Arc::clone(&source), generation, &pipeline, &aux, cancel, &|_, _| {})?;
                let (black, white) = crate::enhance::gentle_levels(&first.tone_input);
                (preset.tone.params.current.black, preset.tone.params.current.white) = (black, white);
            }
            // Jupiter and Saturn: time and orientation fitted to the moons, then north up.
            let (mut when, mut turned) = (time, None);
            if let (Some(body), Some(time)) = (body, time)
                && let Some(fit) = crate::identify::auto_fit(&opened.image, body, &time)
            {
                when = Some(fit.when);
                if *upright && let Some((mirror, degrees)) = crate::identify::upright_turn(fit.orientation) {
                    source = Arc::new(geometry::apply(&opened.image, &Geometry::default().then(mirror, degrees)));
                    generation = next_generation();
                    masks = masks_for(&pipeline, &source);
                    turned = Some((mirror, degrees));
                }
            }
            // The same source and masks as the first run: only what changed is computed again.
            let pipeline = as_processed(&preset, kind, mono, body, when);
            let aux = Aux { masks: &masks, bxt_executable: bxt, ..Default::default() };
            let out = processor.run(source, generation, &pipeline, &aux, cancel, &|_, _| {})?;
            Some(Developed { image: out.image, pipeline, warnings: out.warnings, turned })
        }
    }
}

/// Le impostazioni di un'immagine applicate a un'altra, come nella serie: restano fuori le
/// maschere a livelli e le pennellate, che appartengono a quella su cui sono state fatte.
pub fn without_masks(p: &Pipeline) -> Pipeline {
    let mut p = Pipeline { layers: Vec::new(), ..p.clone() };
    p.dering.params.strokes.clear();
    p
}

/// Ciò che «Copia impostazioni» lascia sull'immagine da cui copia, perché legato ai suoi pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeftBehind {
    /// Maschere a forma disegnata (ellisse, rettangolo) o fatte solo di pennellate.
    pub drawn_masks: usize,
    /// Pennellate: sulle maschere automatiche e del dering a pennello.
    pub strokes: usize,
}

impl LeftBehind {
    pub fn is_empty(&self) -> bool {
        *self == LeftBehind::default()
    }
}

/// Le impostazioni da copiare su un'altra immagine (della stessa sera, dello stesso soggetto):
/// tutti i moduli con i loro parametri e le maschere a zona automatica (soggetto, sfondo,
/// globo e anelli di Saturno, lune), che sull'altra immagine si ricalcolano. Restano fuori le
/// maschere disegnate e le pennellate, legate ai pixel di questa; ritaglio e rotazione non
/// fanno parte delle impostazioni. Lo spostamento dei canali lo rimisura [`pasted`].
pub fn copyable(p: &Pipeline) -> (Pipeline, LeftBehind) {
    let mut out = p.clone();
    let mut left = LeftBehind { drawn_masks: 0, strokes: out.dering.params.strokes.len() };
    out.dering.params.strokes.clear();
    out.layers.retain_mut(|l| {
        if matches!(l.mask.shape, crate::mask::MaskShape::Auto(_)) {
            left.strokes += l.mask.strokes.len();
            l.mask.strokes.clear();
            true
        } else {
            left.drawn_masks += 1;
            false
        }
    });
    (out, left)
}

/// Le impostazioni copiate ([`copyable`]) pronte per l'immagine con `analysis`: lo spostamento
/// dei canali R e B (dispersione dell'atmosfera, diverso per ogni ripresa) è quello misurato
/// su di lei; acceso o spento resta come nelle impostazioni copiate.
pub fn pasted(copied: &Pipeline, analysis: &Analysis) -> Pipeline {
    let mut p = copied.clone();
    p.align.params = analysis.rgb_shift.unwrap_or_default();
    p
}

/// Il primo nome libero `stem{suffix}.ext` (poi `-2`, `-3`…) in `dir`, saltando quelli che
/// `taken` dichiara occupati.
pub fn free_name_where(dir: &Path, stem: &str, suffix: &str, extension: &str, taken: impl Fn(&Path) -> bool) -> PathBuf {
    (1..)
        .map(|k| dir.join(if k == 1 { format!("{stem}{suffix}.{extension}") } else { format!("{stem}{suffix}-{k}.{extension}") }))
        .find(|p| !taken(p))
        .expect("some name is free")
}

/// Il primo nome libero in `dir`: nessun file esistente viene sovrascritto.
pub fn free_name(dir: &Path, stem: &str, suffix: &str, extension: &str) -> PathBuf {
    free_name_where(dir, stem, suffix, extension, Path::exists)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un disco con qualche fascia su cielo nero.
    fn planet() -> Image {
        let side = 160;
        let plane: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32 - 80.0, (i / side) as f32 - 80.0);
                if x.hypot(y) < 50.0 { 0.55 + 0.12 * (y * 0.35).sin() + 0.03 * (x * 0.9).sin() } else { 0.02 }
            })
            .collect();
        Image::new(side, side, vec![plane.clone(), plane.iter().map(|v| v * 0.9).collect(), plane.iter().map(|v| v * 0.75).collect()], 16)
    }

    #[test]
    fn subject_chosen_by_hand_sets_the_kind() {
        let opened = Opened::new(Path::new("nowhere/image.tif"), planet(), &Setup::default(), Some(Body::Saturn));
        assert_eq!((opened.capture.body, opened.kind), (Some(Body::Saturn), ImageKind::Saturn));
        assert_eq!(kind_for(Body::Moon, ImageKind::Surface), ImageKind::Surface);
        assert_eq!(kind_for(Body::Sun, ImageKind::Planet), ImageKind::FullDisk);
    }

    #[test]
    fn automatic_development_is_the_preprocessing_with_levels_fitted_on_the_result() {
        let opened = Opened::new(Path::new("nowhere/Jup.tif"), planet(), &Setup::default(), None);
        let settings = Settings::Auto { strength: AutoStrength::Normal, scales: DEFAULT_SCALES, upright: true };
        let out = develop(&opened, &settings, None, &|| false).unwrap();
        let preset = opened.preprocessed(AutoStrength::Normal, DEFAULT_SCALES);
        let first = run(Arc::clone(&opened.image), &as_processed(&preset, opened.kind, false, opened.capture.body, None), None, &|| false).unwrap();
        let (black, white) = crate::enhance::gentle_levels(&first.tone_input);
        assert_eq!((out.pipeline.tone.params.current.black, out.pipeline.tone.params.current.white), (black, white));
        assert!(out.turned.is_none(), "senza ora non si raddrizza");
        // Riapplicando le impostazioni risultanti si ottengono gli stessi pixel.
        let again = develop(&opened, &Settings::Fixed(Box::new(out.pipeline.clone())), None, &|| false).unwrap();
        assert_eq!(again.image.channels(), out.image.channels());
    }

    /// Un Giove schiacciato e inclinato, con le lune dove le effemeridi le vogliono.
    fn jupiter_with_moons(when: &Moment) -> Image {
        let side = 480;
        let (sin, cos) = 25.0f32.to_radians().sin_cos();
        let mut plane: Vec<f32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32 - 240.0, (i / side) as f32 - 240.0);
                let (u, v) = (x * cos + y * sin, -x * sin + y * cos);
                if (u / 34.0).hypot(v / 31.7) < 1.0 { 0.55 + 0.15 * (v * 0.4).sin() } else { 0.02 }
            })
            .collect();
        let disk_only = Image::new(side, side, vec![plane.clone(), plane.clone(), plane.clone()], 16);
        let found = crate::identify::identify(&disk_only, Body::Jupiter, when, None);
        for moon in found.labels.iter().filter(|l| l.kind == crate::identify::LabelKind::MoonPredicted) {
            for (i, v) in plane.iter_mut().enumerate() {
                let d = ((i % side) as f32 - moon.x).hypot((i / side) as f32 - moon.y);
                *v = v.max(0.8 * (-(d / 2.0).powi(2)).exp());
            }
        }
        Image::new(side, side, vec![plane.clone(), plane.clone(), plane], 16)
    }

    #[test]
    fn jupiter_with_its_moons_is_turned_north_up() {
        let name = "2026-08-29-2009_9-U-RGB-Jup.tif";
        let when = crate::capture::from_name(name).time.unwrap();
        let opened = Opened::new(Path::new(name), jupiter_with_moons(&when), &Setup::default(), None);
        let settings = |upright| Settings::Auto { strength: AutoStrength::Normal, scales: DEFAULT_SCALES, upright };
        let turned = develop(&opened, &settings(true), None, &|| false).unwrap();
        let (mirror, degrees) = turned.turned.expect("le lune combaciano");
        assert_eq!(turned.image.channels().len(), 3);
        assert_eq!((turned.image.width(), turned.image.height()), {
            let g = geometry::apply(&opened.image, &Geometry::default().then(mirror, degrees));
            (g.width(), g.height())
        });
        let kept = develop(&opened, &settings(false), None, &|| false).unwrap();
        assert!(kept.turned.is_none());
        assert_eq!((kept.image.width(), kept.image.height()), (480, 480));
        // L'inclinazione del colore fotometrico segue l'ora adattata in entrambi i casi.
        assert_eq!(kept.pipeline.photocolor.params.tilt, turned.pipeline.photocolor.params.tilt);
    }

    #[test]
    fn irrelevant_modules_are_not_applied() {
        let mut p = Pipeline::default();
        p.mineral.enabled = true;
        p.photocolor.enabled = true;
        let planet = as_processed(&p, ImageKind::Planet, false, None, None);
        assert!(!planet.mineral.enabled && !planet.photocolor.enabled);
        assert!(as_processed(&p, ImageKind::Surface, false, Some(Body::Moon), None).mineral.enabled);
    }

    #[test]
    fn masks_stay_with_their_image() {
        let mut p = Pipeline::default();
        p.add_layer("cielo", crate::mask::MaskSpec::new(crate::mask::MaskShape::Auto(crate::mask::AutoRegion::Background), 2.0));
        assert!(without_masks(&p).layers.is_empty());
        assert_eq!(without_masks(&p).wavelet, p.wavelet);
    }
    #[test]
    fn copied_settings_keep_the_automatic_masks_and_leave_the_drawn_ones() {
        use crate::mask::{AutoRegion, MaskShape, MaskSpec, Stroke};
        let stroke = || Stroke { points: vec![[3.0, 4.0]], radius: 2.0, hardness: 0.5, erase: false };
        let mut p = Pipeline::default();
        p.wavelet.params.amplify = 1.7;
        p.align.enabled = true;
        p.align.params.red = [1.5, -0.5];
        p.dering.params.strokes.push(stroke());
        p.add_layer("cielo", MaskSpec::new(MaskShape::Auto(AutoRegion::Background), 2.0));
        p.layers[0].mask.strokes.push(stroke());
        p.add_layer("ovale", MaskSpec::new(MaskShape::Ellipse { cx: 5.0, cy: 5.0, rx: 3.0, ry: 2.0, angle: 0.0 }, 1.0));
        p.add_layer("pennello", MaskSpec::new(MaskShape::Empty, 1.0));
        let (copied, left) = copyable(&p);
        assert_eq!(left, LeftBehind { drawn_masks: 2, strokes: 2 });
        assert_eq!(copied.layers.len(), 1);
        assert_eq!(copied.layers[0].name, "cielo");
        assert!(copied.layers[0].mask.strokes.is_empty() && copied.dering.params.strokes.is_empty());
        assert_eq!(copied.wavelet, p.wavelet);
        // On another image the channels' shift is that image's own; the switch stays.
        let other = Opened::new(Path::new("nowhere/other.tif"), planet(), &Setup::default(), None);
        let onto = pasted(&copied, &other.analysis);
        assert!(onto.align.enabled);
        assert_eq!(onto.align.params, other.analysis.rgb_shift.unwrap_or_default());
        assert!(copyable(&Pipeline::default()).1.is_empty());
    }
}
