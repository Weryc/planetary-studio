//! `ps-cli info`: che cosa l'app capisce di un file, senza elaborarlo.

use ps_core::develop::Opened;
use ps_core::equipment::Setup;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn describe(path: &Path) -> Result<String, String> {
    let image = ps_io::load(path).map_err(|e| e.to_string())?;
    let (w, h, bits) = (image.width(), image.height(), image.source_bit_depth);
    let channels = if image.is_mono() { "mono (1 canale)" } else { "colore (3 canali)" };
    let opened = Opened::new(path, image, &Setup::default(), None);
    let capture = &opened.capture;
    let mut out = format!("{}\n", path.display());
    let mut line = |name: &str, value: String| {
        let _ = writeln!(out, "  {name:<12}{value}");
    };
    line("dimensioni", format!("{w} × {h}, {channels}, {bits} bit"));
    let subject = match capture.body {
        Some(body) if capture.info.body == Some(body) => format!("{} (dal log, dall'intestazione, dal nome o dalla cartella)", body.label()),
        Some(body) => format!("{} (dall'aspetto)", body.label()),
        None => "non riconosciuto".into(),
    };
    line("soggetto", format!("{subject}, tipo «{}»", opened.kind.label()));
    line(
        "ripresa",
        capture.info.time.map_or("data e ora non indicate".into(), |t| format!("{:02}/{:02}/{} {:02}:{:02} UT ({})", t.day, t.month, t.year, t.hour, t.minute, capture.time_from)),
    );
    if let Some(filter) = &capture.info.filter {
        line("filtro", filter.clone());
    }
    let mut instrument: Vec<String> = [&capture.info.telescope, &capture.info.camera].into_iter().flatten().cloned().collect();
    instrument.extend(capture.info.focal_mm.map(|f| format!("focale {f:.0} mm")));
    line("strumento", if instrument.is_empty() { "non indicato".into() } else { instrument.join(" · ") });
    if let Some(log) = &capture.log {
        line("log", log.display().to_string());
    }
    Ok(out)
}

pub fn info(inputs: &[PathBuf]) -> ExitCode {
    let (files, mut problems) = crate::process::expand(inputs);
    let mut stdout = std::io::stdout().lock();
    for path in &files {
        match describe(path) {
            // Un'uscita chiusa (`| head`) non è un errore.
            Ok(text) => {
                if stdout.write_all(text.as_bytes()).is_err() {
                    break;
                }
            }
            Err(why) => problems.push(format!("{}: {why}", path.display())),
        }
    }
    for why in &problems {
        eprintln!("ERRORE {why}");
    }
    if problems.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
