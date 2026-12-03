//! `ps-cli process`: le immagini una dopo l'altra (o `--jobs` alla volta) attraverso la stessa
//! elaborazione dell'app, con l'avanzamento su stderr e il riepilogo finale.

use crate::args::{ProcessArgs, Resize, Source};
use ps_core::capture::Body;
use ps_core::develop::{self, DEFAULT_SCALES, Opened, Settings};
use ps_core::equipment::Setup;
use ps_core::pipeline::Pipeline;
use ps_core::resample;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// I file indicati: quelli dati per nome così come sono, delle cartelle quelli con
/// un'estensione che si sa leggere (non nascosti, in ordine di nome). Il secondo elenco dice
/// che cosa non si è potuto prendere.
pub fn expand(inputs: &[PathBuf]) -> (Vec<PathBuf>, Vec<String>) {
    let (mut files, mut problems) = (Vec::new(), Vec::new());
    for input in inputs {
        if input.is_dir() {
            match std::fs::read_dir(input) {
                Ok(entries) => {
                    let mut found: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && readable(p)).collect();
                    found.sort();
                    if found.is_empty() {
                        problems.push(format!("{}: nessuna immagine nella cartella", input.display()));
                    }
                    files.extend(found);
                }
                Err(e) => problems.push(format!("{}: {e}", input.display())),
            }
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            problems.push(format!("{}: file non trovato", input.display()));
        }
    }
    (files, problems)
}

fn readable(path: &Path) -> bool {
    let hidden = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'));
    !hidden && path.extension().and_then(|e| e.to_str()).is_some_and(|e| ps_io::READ_EXTENSIONS.iter().any(|r| r.eq_ignore_ascii_case(e)))
}

/// I nomi dei file da scrivere: mai un originale, mai due volte lo stesso nella stessa
/// esecuzione, e senza `--overwrite` mai un file che esiste già.
pub struct Namer {
    originals: HashSet<PathBuf>,
    taken: Mutex<HashSet<String>>,
    overwrite: bool,
}

impl Namer {
    pub fn new(originals: &[PathBuf], overwrite: bool) -> Namer {
        let originals = originals.iter().filter_map(|p| p.canonicalize().ok()).collect();
        Namer { originals, taken: Mutex::new(HashSet::new()), overwrite }
    }

    /// La cartella di uscita di `file`: `out`, altrimenti `elaborate/` accanto, come l'app.
    pub fn folder(file: &Path, out: Option<&Path>) -> PathBuf {
        out.map_or_else(|| file.parent().unwrap_or(Path::new("")).join("elaborate"), Path::to_path_buf)
    }

    /// Prenota il nome dell'uscita di `file` in `dir`.
    pub fn reserve(&self, file: &Path, dir: &Path, suffix: &str, extension: &str) -> PathBuf {
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("immagine");
        // Maiuscole e minuscole non bastano a distinguere due file su macOS e Windows.
        let key = |p: &Path| p.to_string_lossy().to_lowercase();
        let mut taken = self.taken.lock().unwrap_or_else(|e| e.into_inner());
        let target = develop::free_name_where(dir, stem, suffix, extension, |p| {
            taken.contains(&key(p)) || (p.exists() && (!self.overwrite || p.canonicalize().is_ok_and(|c| self.originals.contains(&c))))
        });
        taken.insert(key(&target));
        target
    }
}

/// Le impostazioni indicate sulla riga di comando.
fn settings(source: &Source) -> Result<Settings, String> {
    match source {
        Source::Auto { strength, upright } => Ok(Settings::Auto { strength: *strength, scales: DEFAULT_SCALES, upright: *upright }),
        Source::File { path, masks } => {
            let wrong = |e: String| format!("file di impostazioni non valido ({}): {e}", path.display());
            let text = std::fs::read_to_string(path).map_err(|e| wrong(e.to_string()))?;
            let saved: Pipeline = serde_json::from_str(&text).map_err(|e| wrong(e.to_string()))?;
            Ok(Settings::Fixed(Box::new(if *masks { saved } else { develop::without_masks(&saved) })))
        }
    }
}

/// Com'è andata un'immagine riuscita.
struct Done {
    target: PathBuf,
    /// Soggetto, rotazione e avvisi, da dire all'utente.
    notes: Vec<String>,
}

/// Un'immagine: aperta, elaborata, ingrandita se chiesto, salvata in `target`.
fn one(path: &Path, target: &Path, args: &ProcessArgs, settings: &Settings, bxt: Option<&Path>) -> Result<Vec<String>, String> {
    let image = ps_io::load(path).map_err(|e| e.to_string())?;
    let opened = Opened::new(path, image, &Setup::default(), args.subject);
    let mut notes = vec![match opened.capture.body {
        Some(body) => body.label().to_string(),
        None => format!("soggetto non riconosciuto, elaborata come «{}» (si indica con --subject)", opened.kind.label()),
    }];
    let developed = develop::develop(&opened, settings, bxt, &|| false).expect("never cancelled");
    if let Some((mirror, degrees)) = developed.turned {
        notes.push(format!("nord in alto ({:.0}°{})", degrees, if mirror { ", specchiata" } else { "" }));
    }
    notes.extend(developed.warnings.iter().map(|(stage, why)| format!("avviso, {}: {why}", stage.name())));
    let mut result = developed.image;
    if let Some(resize) = args.resize {
        let (w, h) = (result.width(), result.height());
        let asked = match resize {
            Resize::Factor(f) => f,
            Resize::Width(px) => px as f32 / w as f32,
        };
        let scale = resample::clamp_scale(asked, w, h);
        if scale != asked {
            notes.push(format!("avviso: ingrandimento limitato a {:.0} %", scale * 100.0));
        }
        let sun = opened.capture.body == Some(Body::Sun);
        if let Some(p) = resample::params_for_scale(w, h, scale, opened.kind, sun, None, None) {
            result = std::sync::Arc::new(resample::resize(&result, &p));
        }
    }
    if let Some(dir) = target.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    ps_io::save(target, &result).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(notes)
}

pub fn process(args: &ProcessArgs) -> ExitCode {
    let start = Instant::now();
    let settings = match settings(&args.source) {
        Ok(s) => s,
        Err(why) => {
            eprintln!("ps-cli: {why}");
            return ExitCode::FAILURE;
        }
    };
    let bxt = match &settings {
        Settings::Fixed(p) if p.bxt.enabled => ps_core::bxt::find_executable(),
        _ => None,
    };
    let (files, problems) = expand(&args.inputs);
    for why in &problems {
        eprintln!("ERRORE {why}");
    }
    let namer = Namer::new(&files, args.overwrite);
    // Prenotati tutti prima di cominciare: i nomi non dipendono da chi finisce per primo.
    let targets: Vec<PathBuf> = files.iter().map(|f| namer.reserve(f, &Namer::folder(f, args.out.as_deref()), &args.suffix, args.format)).collect();
    let total = files.len();
    let (next, ok) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let failed = Mutex::new(problems);
    std::thread::scope(|scope| {
        for _ in 0..args.jobs.min(total) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = files.get(i) else { break };
                    let tag = format!("[{}/{total}] {}", i + 1, path.display());
                    eprintln!("{tag}: elaboro…");
                    let began = Instant::now();
                    let mut target = targets[i].clone();
                    // Comparso nel frattempo: senza --overwrite non lo si tocca.
                    if !args.overwrite && target.exists() {
                        target = namer.reserve(path, &Namer::folder(path, args.out.as_deref()), &args.suffix, args.format);
                    }
                    // Un errore interno su un file non ferma gli altri.
                    let outcome = std::panic::catch_unwind(|| one(path, &target, args, &settings, bxt.as_deref()))
                        .unwrap_or_else(|_| Err("errore interno durante l'elaborazione".into()))
                        .map(|notes| Done { target, notes });
                    match outcome {
                        Ok(done) => {
                            ok.fetch_add(1, Ordering::Relaxed);
                            eprintln!("{tag} → {} ({:.1} s; {})", done.target.display(), began.elapsed().as_secs_f32(), done.notes.join("; "));
                        }
                        Err(why) => {
                            eprintln!("{tag}: ERRORE: {why}");
                            failed.lock().unwrap_or_else(|e| e.into_inner()).push(format!("{}: {why}", path.display()));
                        }
                    }
                }
            });
        }
    });
    let (ok, failed) = (ok.into_inner(), failed.into_inner().unwrap_or_else(|e| e.into_inner()));
    eprintln!("Fatto in {:.1} s. Riusciti: {ok}. Falliti: {}.", start.elapsed().as_secs_f32(), failed.len());
    for why in &failed {
        eprintln!("  {why}");
    }
    if failed.is_empty() && ok > 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ps_cli_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn folders_give_their_readable_files_in_order() {
        let dir = temp("expand");
        for name in ["b.TIF", "a.png", "c.fits", "note.txt", "._a.png"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        std::fs::create_dir(dir.join("elaborate")).unwrap();
        let (files, problems) = expand(&[dir.clone(), dir.join("manca.tif")]);
        let names: Vec<_> = files.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect();
        assert_eq!(names, ["a.png", "b.TIF", "c.fits"]);
        assert_eq!(problems.len(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nothing_is_overwritten_without_asking() {
        let dir = temp("names");
        let out = dir.join("elaborate");
        std::fs::create_dir(&out).unwrap();
        std::fs::write(out.join("a_ps.tif"), b"vecchio").unwrap();
        let files = [dir.join("a.tif"), dir.join("a.png"), dir.join("A.fits")];
        let namer = Namer::new(&files, false);
        assert_eq!(Namer::folder(&files[0], None), out);
        let names: Vec<_> = files.iter().map(|f| namer.reserve(f, &out, "_ps", "tif")).collect();
        assert_eq!(names, [out.join("a_ps-2.tif"), out.join("a_ps-3.tif"), out.join("A_ps-4.tif")]);
        // Con --overwrite il file esistente si riusa, ma due ingressi non finiscono in uno.
        let namer = Namer::new(&files, true);
        let names: Vec<_> = files[..2].iter().map(|f| namer.reserve(f, &out, "_ps", "tif")).collect();
        assert_eq!(names, [out.join("a_ps.tif"), out.join("a_ps-2.tif")]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn originals_are_never_a_target() {
        let dir = temp("originals");
        let original = dir.join("a.tif");
        std::fs::write(&original, b"originale").unwrap();
        let namer = Namer::new(std::slice::from_ref(&original), true);
        assert_eq!(namer.reserve(&original, &dir, "", "tif"), dir.join("a-2.tif"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
