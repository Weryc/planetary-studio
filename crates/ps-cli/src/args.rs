//! La riga di comando: un parser minimo, per non portarsi dietro dipendenze.

use ps_core::capture::Body;
use ps_core::preset::AutoStrength;
use std::ffi::OsString;
use std::path::PathBuf;

pub const HELP: &str = "\
ps-cli: elabora immagini planetarie già impilate senza aprire la finestra di Planetary Studio.

USO
  ps-cli process <file o cartelle…> [opzioni]
  ps-cli info <file o cartelle…>
  ps-cli --help | --version

Di una cartella si prendono i file TIFF, PNG, JPEG e FITS (non le sottocartelle).

IMPOSTAZIONI (process)
  --auto                    la preelaborazione automatica dell'app all'apertura (predefinito):
                            soggetto, nitidezza, rumore, colore, livelli, nord in alto
  --strength <forza>        con --auto: delicato, normale (predefinito) o forte
  --no-rotate               con --auto: non raddrizzare Giove e Saturno con il nord in alto
  --settings <file.pspipe>  applica le impostazioni salvate dall'app
  --no-masks                con --settings: senza maschere a livelli e pennellate, come la
                            serie dell'app
  --subject <soggetto>      indica il soggetto invece di riconoscerlo: giove, saturno, marte,
                            luna, sole, venere, mercurio, urano, nettuno (anche in inglese:
                            jupiter, saturn, mars, moon, sun, venus, mercury, uranus, neptune)

USCITA (process)
  -o, --out <cartella>      dove salvare (predefinito: sottocartella elaborate/ accanto a
                            ogni originale)
  --format <tif|png|jpg>    formato (predefinito tif; TIFF e PNG a 16 bit, JPEG a 8)
  --suffix <testo>          aggiunto al nome (predefinito _ps)
  --resize <misura>         ingrandisce o riduce: 150%, 2x, oppure 1600px (larghezza)
  --overwrite               sovrascrive i file di uscita esistenti (senza, il nome diventa
                            -2, -3…); gli originali non vengono mai sovrascritti
  -j, --jobs <N>            immagini elaborate insieme (predefinito 1; ognuna usa già tutti
                            i core, e più immagini chiedono più memoria)

L'avanzamento va su stderr. Codice d'uscita: 0 tutto riuscito, 1 qualcosa è fallito,
2 riga di comando errata.

La strumentazione è quella del log di ripresa accanto al file, se c'è; le preferenze salvate
dall'app (strumento preferito, moduli nascosti) non vengono lette.

ESEMPI
  ps-cli process serata/ --out pronte --format png
  ps-cli process *.tif --settings giove.pspipe --resize 150%
  ps-cli process stack.tif --subject saturno --strength delicato
  ps-cli info serata/*.tif
";

#[derive(Debug, PartialEq)]
pub enum Command {
    Process(ProcessArgs),
    Info(Vec<PathBuf>),
    Help,
    Version,
}

/// Con quali impostazioni elaborare.
#[derive(Debug, PartialEq)]
pub enum Source {
    Auto { strength: AutoStrength, upright: bool },
    File { path: PathBuf, masks: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Resize {
    Factor(f32),
    Width(u32),
}

#[derive(Debug, PartialEq)]
pub struct ProcessArgs {
    pub inputs: Vec<PathBuf>,
    pub source: Source,
    pub out: Option<PathBuf>,
    /// Estensione dei file scritti.
    pub format: &'static str,
    pub suffix: String,
    pub subject: Option<Body>,
    pub resize: Option<Resize>,
    pub overwrite: bool,
    pub jobs: usize,
}

pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let Some(first) = args.next() else { return Ok(Command::Help) };
    match first.to_str() {
        Some("process") => parse_process(args),
        Some("info") => {
            let mut files = Vec::new();
            let mut options = true;
            for a in args {
                match a.to_str() {
                    Some("-h" | "--help") if options => return Ok(Command::Help),
                    Some("--") if options => options = false,
                    Some(s) if options && s.starts_with('-') && s.len() > 1 => return Err(format!("opzione sconosciuta per info: {s}")),
                    _ => files.push(PathBuf::from(a)),
                }
            }
            if files.is_empty() {
                return Err("info: nessun file indicato".into());
            }
            Ok(Command::Info(files))
        }
        Some("help" | "-h" | "--help") => Ok(Command::Help),
        Some("-V" | "--version") => Ok(Command::Version),
        _ => Err(format!("comando sconosciuto: {} (usa process o info)", first.to_string_lossy())),
    }
}

fn parse_process(mut args: impl Iterator<Item = OsString>) -> Result<Command, String> {
    let mut inputs = Vec::new();
    let (mut auto, mut settings, mut strength) = (false, None, None);
    let (mut no_rotate, mut no_masks, mut overwrite) = (false, false, false);
    let (mut out, mut format, mut suffix) = (None, "tif", "_ps".to_string());
    let (mut subject, mut resize, mut jobs) = (None, None, 1);
    let mut options = true;
    while let Some(arg) = args.next() {
        let text = match arg.to_str() {
            Some(s) if options && s.starts_with('-') && s.len() > 1 => s.to_string(),
            _ => {
                inputs.push(PathBuf::from(arg));
                continue;
            }
        };
        // `--opzione valore` oppure `--opzione=valore`.
        let (name, inline) = match text.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(OsString::from(v))),
            _ => (text, None),
        };
        let flag = matches!(name.as_str(), "--" | "-h" | "--help" | "--auto" | "--no-rotate" | "--no-masks" | "--overwrite");
        if flag && inline.is_some() {
            return Err(format!("{name} non vuole un valore"));
        }
        let mut value = || inline.clone().or_else(|| args.next()).ok_or_else(|| format!("manca il valore di {name}"));
        let word = |v: OsString| v.into_string().map_err(|v| format!("valore non leggibile: {}", v.to_string_lossy()));
        match name.as_str() {
            "--" => options = false,
            "-h" | "--help" => return Ok(Command::Help),
            "--auto" => auto = true,
            "--no-rotate" => no_rotate = true,
            "--no-masks" => no_masks = true,
            "--overwrite" => overwrite = true,
            "--settings" => settings = Some(PathBuf::from(value()?)),
            "-o" | "--out" => out = Some(PathBuf::from(value()?)),
            "--strength" => strength = Some(parse_strength(&word(value()?)?)?),
            "--format" => format = parse_format(&word(value()?)?)?,
            "--suffix" => {
                suffix = word(value()?)?;
                if suffix.contains(['/', '\\']) {
                    return Err("il suffisso non può contenere / o \\".into());
                }
            }
            "--subject" => {
                let v = word(value()?)?;
                subject = Some(Body::from_word(&v).ok_or_else(|| format!("soggetto sconosciuto: {v} (giove, saturno, marte, luna, sole… anche in inglese)"))?);
            }
            "--resize" => resize = Some(parse_resize(&word(value()?)?)?),
            "-j" | "--jobs" => {
                let v = word(value()?)?;
                jobs = v.parse().ok().filter(|&n: &usize| n >= 1).ok_or_else(|| format!("--jobs vuole un numero da 1 in su, non {v}"))?;
            }
            _ => return Err(format!("opzione sconosciuta: {name}")),
        }
    }
    if inputs.is_empty() {
        return Err("process: nessun file o cartella indicati".into());
    }
    let source = match settings {
        Some(path) => {
            if auto {
                return Err("--auto e --settings si escludono".into());
            }
            if strength.is_some() || no_rotate {
                return Err("--strength e --no-rotate valgono solo con --auto".into());
            }
            Source::File { path, masks: !no_masks }
        }
        None => {
            if no_masks {
                return Err("--no-masks vale solo con --settings".into());
            }
            Source::Auto { strength: strength.unwrap_or_default(), upright: !no_rotate }
        }
    };
    Ok(Command::Process(ProcessArgs { inputs, source, out, format, suffix, subject, resize, overwrite, jobs }))
}

fn parse_strength(v: &str) -> Result<AutoStrength, String> {
    match v.to_ascii_lowercase().as_str() {
        "delicato" | "gentle" => Ok(AutoStrength::Gentle),
        "normale" | "normal" => Ok(AutoStrength::Normal),
        "forte" | "strong" => Ok(AutoStrength::Strong),
        _ => Err(format!("forza sconosciuta: {v} (delicato, normale, forte)")),
    }
}

fn parse_format(v: &str) -> Result<&'static str, String> {
    match v.to_ascii_lowercase().as_str() {
        "tif" | "tiff" => Ok("tif"),
        "png" => Ok("png"),
        "jpg" | "jpeg" => Ok("jpg"),
        _ => Err(format!("formato sconosciuto: {v} (tif, png, jpg)")),
    }
}

fn parse_resize(v: &str) -> Result<Resize, String> {
    let wrong = || format!("misura non valida: {v} (150%, 2x o 1600px)");
    let t = v.trim().to_ascii_lowercase().replace(',', ".");
    if let Some(px) = t.strip_suffix("px") {
        return px.trim().parse().ok().filter(|&n: &u32| n > 0).map(Resize::Width).ok_or_else(wrong);
    }
    let (number, scale) = match (t.strip_suffix('%'), t.strip_suffix('x')) {
        (Some(n), _) => (n, 0.01),
        (_, Some(n)) => (n, 1.0),
        _ => (t.as_str(), 1.0),
    };
    number.trim().parse::<f32>().ok().map(|n| n * scale).filter(|f| f.is_finite() && *f > 0.0).map(Resize::Factor).ok_or_else(wrong)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(line: &[&str]) -> Result<Command, String> {
        parse(line.iter().map(OsString::from))
    }

    fn process_args(line: &[&str]) -> ProcessArgs {
        match run(line) {
            Ok(Command::Process(a)) => a,
            other => panic!("{line:?}: {other:?}"),
        }
    }

    #[test]
    fn defaults_are_the_automatic_preprocessing() {
        let a = process_args(&["process", "a.tif", "cartella"]);
        assert_eq!(a.inputs, [PathBuf::from("a.tif"), PathBuf::from("cartella")]);
        assert_eq!(a.source, Source::Auto { strength: AutoStrength::Normal, upright: true });
        assert_eq!((a.format, a.suffix.as_str(), a.jobs, a.overwrite), ("tif", "_ps", 1, false));
        assert!(a.out.is_none() && a.subject.is_none() && a.resize.is_none());
    }

    #[test]
    fn every_option_is_read_in_both_forms() {
        let a = process_args(&["process", "--settings=g.pspipe", "--no-masks", "-o", "out", "--format", "JPEG", "--suffix=_x", "--subject", "Jupiter", "--resize", "150%", "--overwrite", "-j", "3", "--", "-strano.tif"]);
        assert_eq!(a.source, Source::File { path: "g.pspipe".into(), masks: false });
        assert_eq!(a.out, Some("out".into()));
        assert_eq!((a.format, a.suffix.as_str(), a.jobs, a.overwrite), ("jpg", "_x", 3, true));
        assert_eq!((a.subject, a.resize), (Some(Body::Jupiter), Some(Resize::Factor(1.5))));
        assert_eq!(a.inputs, [PathBuf::from("-strano.tif")]);
        let b = process_args(&["process", "a.tif", "--strength", "forte", "--no-rotate", "--subject=saturno"]);
        assert_eq!(b.source, Source::Auto { strength: AutoStrength::Strong, upright: false });
        assert_eq!(b.subject, Some(Body::Saturn));
    }

    #[test]
    fn subjects_in_italian_and_english() {
        for (word, body) in [("giove", Body::Jupiter), ("saturn", Body::Saturn), ("marte", Body::Mars), ("moon", Body::Moon), ("sole", Body::Sun)] {
            assert_eq!(process_args(&["process", "a.tif", "--subject", word]).subject, Some(body), "{word}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_resize("2x"), Ok(Resize::Factor(2.0)));
        assert_eq!(parse_resize("1,5"), Ok(Resize::Factor(1.5)));
        assert_eq!(parse_resize("1600px"), Ok(Resize::Width(1600)));
        for wrong in ["0", "-2x", "grande", "0px", "inf"] {
            assert!(parse_resize(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn wrong_lines_are_refused() {
        for line in [
            &["elabora", "a.tif"][..],
            &["process"],
            &["info"],
            &["process", "a.tif", "--boh"],
            &["process", "a.tif", "--format", "bmp"],
            &["process", "a.tif", "--jobs", "0"],
            &["process", "a.tif", "--out"],
            &["process", "a.tif", "--auto", "--settings", "x.pspipe"],
            &["process", "a.tif", "--settings", "x.pspipe", "--strength", "forte"],
            &["process", "a.tif", "--no-masks"],
            &["process", "a.tif", "--overwrite=no"],
            &["process", "a.tif", "--suffix", "../x"],
            &["process", "a.tif", "--subject", "plutone"],
        ] {
            assert!(run(line).is_err(), "{line:?}");
        }
    }

    #[test]
    fn help_and_version() {
        assert_eq!(run(&[]), Ok(Command::Help));
        assert_eq!(run(&["--help"]), Ok(Command::Help));
        assert_eq!(run(&["process", "--help"]), Ok(Command::Help));
        assert_eq!(run(&["--version"]), Ok(Command::Version));
        assert_eq!(run(&["info", "a.tif"]), Ok(Command::Info(vec!["a.tif".into()])));
    }
}
