//! Il comando vero, su un'immagine sintetica piccola: `--auto`, un `.pspipe`, i nomi d'uscita
//! e i codici d'errore. Il risultato si confronta con quello della libreria che usa l'app.

use ps_core::Image;
use ps_core::develop::{self, DEFAULT_SCALES, Opened, Settings};
use ps_core::equipment::Setup;
use ps_core::pipeline::Pipeline;
use ps_core::preset::AutoStrength;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Un disco a fasce su cielo nero.
fn planet() -> Image {
    let side = 128;
    let plane: Vec<f32> = (0..side * side)
        .map(|i| {
            let (x, y) = ((i % side) as f32 - 64.0, (i / side) as f32 - 64.0);
            if x.hypot(y) < 40.0 { 0.55 + 0.12 * (y * 0.4).sin() + 0.03 * (x * 0.9).sin() } else { 0.02 }
        })
        .collect();
    Image::new(side, side, vec![plane.clone(), plane.iter().map(|v| v * 0.9).collect(), plane.iter().map(|v| v * 0.75).collect()], 16)
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ps_cli_it_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ps_cli(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ps-cli")).args(args.iter().map(|a| a.as_ref())).output().unwrap()
}

/// Le stesse impostazioni attraverso la libreria, salvate allo stesso modo.
fn expected(source: &Path, settings: &Settings) -> Image {
    // Il comando lavora su CPU: anche qui, altrimenti sotto carico la prova di velocità può
    // scegliere la GPU, che arrotonda diversamente.
    ps_core::gpu::set_enabled(false);
    let opened = Opened::new(source, ps_io::load(source).unwrap(), &Setup::default(), None);
    let out = develop::develop(&opened, settings, None, &|| false).unwrap();
    let path = source.with_file_name("atteso.tif");
    ps_io::save(&path, &out.image).unwrap();
    let image = ps_io::load(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    image
}

fn assert_same(a: &Image, b: &Image) {
    assert_eq!((a.width(), a.height(), a.channels().len()), (b.width(), b.height(), b.channels().len()));
    assert!(a.channels() == b.channels(), "pixel diversi");
}

#[test]
fn automatic_processing_matches_the_application_and_never_overwrites() {
    let dir = folder("auto");
    let source = dir.join("Jup.tif");
    ps_io::save(&source, &planet()).unwrap();
    let first = ps_cli(&[&"process", &source]);
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));
    let out = dir.join("elaborate/Jup_ps.tif");
    let settings = Settings::Auto { strength: AutoStrength::Normal, scales: DEFAULT_SCALES, upright: true };
    assert_same(&ps_io::load(&out).unwrap(), &expected(&source, &settings));
    // Di nuovo, sulla cartella: un nome nuovo, il primo file intatto.
    let before = std::fs::read(&out).unwrap();
    assert!(ps_cli(&[&"process", &dir]).status.success());
    assert!(dir.join("elaborate/Jup_ps-2.tif").is_file());
    assert_eq!(std::fs::read(&out).unwrap(), before);
    assert!(ps_cli(&[&"process", &dir, &"--overwrite"]).status.success());
    assert!(!dir.join("elaborate/Jup_ps-3.tif").exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn saved_settings_resize_and_format() {
    let dir = folder("settings");
    let source = dir.join("immagine.tif");
    ps_io::save(&source, &planet()).unwrap();
    let mut saved = Pipeline::default();
    saved.tone.params.current.white = 0.8;
    let preset = dir.join("prova.pspipe");
    std::fs::write(&preset, serde_json::to_string_pretty(&saved).unwrap()).unwrap();
    let out = dir.join("uscita");
    let done = ps_cli(&[&"process", &source, &"--settings", &preset, &"--out", &out, &"--format", &"png"]);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    let written = ps_io::load(&out.join("immagine_ps.png")).unwrap();
    assert_same(&written, &expected(&source, &Settings::Fixed(Box::new(saved))));
    assert!(written.channels() != planet().channels());
    assert!(ps_cli(&[&"process", &source, &"--settings", &preset, &"-o", &out, &"--resize", &"200%", &"--suffix", &"_x2"]).status.success());
    assert_eq!(ps_io::load(&out.join("immagine_x2.tif")).unwrap().width(), 256);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn failures_set_the_exit_code_and_do_not_stop_the_others() {
    let dir = folder("failures");
    ps_io::save(&dir.join("buona.tif"), &planet()).unwrap();
    std::fs::write(dir.join("rotta.tif"), b"non un TIFF").unwrap();
    let done = ps_cli(&[&"process", &dir, &"--jobs", &"2"]);
    assert_eq!(done.status.code(), Some(1));
    let log = String::from_utf8_lossy(&done.stderr);
    assert!(log.contains("Riusciti: 1. Falliti: 1."), "{log}");
    assert!(dir.join("elaborate/buona_ps.tif").is_file());
    let wrong = dir.join("sbagliato.pspipe");
    std::fs::write(&wrong, "{").unwrap();
    assert_eq!(ps_cli(&[&"process", &dir.join("buona.tif"), &"--settings", &wrong]).status.code(), Some(1));
    assert_eq!(ps_cli(&[&"process", &"--boh"]).status.code(), Some(2));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn info_tells_size_subject_and_capture() {
    let dir = folder("info");
    let source = dir.join("2026-08-29-2009_9-U-RGB-Jup_prova.tif");
    ps_io::save(&source, &planet()).unwrap();
    let done = ps_cli(&[&"info", &source]);
    assert!(done.status.success());
    let text = String::from_utf8_lossy(&done.stdout);
    for part in ["128 × 128", "16 bit", "Giove", "29/08/2026 20:09 UT", "RGB"] {
        assert!(text.contains(part), "manca {part}:\n{text}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
