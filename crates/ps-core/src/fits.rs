//! Minimal FITS primary-HDU reader: 2-D mono or 3-plane RGB cubes (any BITPIX), and writer of
//! 32-bit float files with a few header cards.
//! Written in-house to avoid a C dependency (cfitsio) on Windows. Lives in the core because
//! the external-tool bridge (BlurXTerminator) exchanges float FITS files.

use crate::Image;

/// How sample values are mapped to the working range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// Map into 0‥1 (integer formats by their range, out-of-range floats by min/max).
    Normalise,
    /// Keep float samples as stored (used to read back our own processing results).
    KeepFloat,
}

const BLOCK: usize = 2880;
const CARD: usize = 80;

struct Header {
    bitpix: i32,
    axes: Vec<usize>,
    bzero: f64,
    bscale: f64,
    data_offset: usize,
}

/// Il valore di una scheda dell'intestazione, in scrittura.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Text(String),
    Int(i64),
    Real(f64),
    Logical(bool),
}

/// Una scheda `CHIAVE  = valore / commento` da aggiungere dopo quelle obbligatorie.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    /// Al più 8 caratteri maiuscoli, cifre, `-` o `_`.
    pub key: &'static str,
    pub value: Value,
    /// Tagliato se non sta nella riga; può essere vuoto.
    pub comment: &'static str,
}

impl Card {
    pub fn new(key: &'static str, value: Value, comment: &'static str) -> Card {
        Card { key, value, comment }
    }

    /// La riga di 80 caratteri ASCII.
    fn line(&self) -> String {
        let value = match &self.value {
            // Fra apici (raddoppiati dentro), almeno 8 caratteri, al più quanto sta nella riga.
            Value::Text(t) => {
                let mut inside = String::new();
                for c in ascii(t).chars() {
                    let width = if c == '\'' { 2 } else { 1 };
                    if inside.len() + width > CARD - 12 {
                        break;
                    }
                    inside.push(c);
                    if c == '\'' {
                        inside.push(c);
                    }
                }
                format!("{:<20}", format!("'{inside:<8}'"))
            }
            Value::Int(v) => format!("{v:>20}"),
            // Sempre con il punto o l'esponente, per non essere scambiato per un intero.
            Value::Real(v) => format!("{:>20}", format!("{v:?}").replace('e', "E")),
            Value::Logical(v) => format!("{:>20}", if *v { "T" } else { "F" }),
        };
        let mut line = format!("{:<8}= {value}", self.key);
        if !self.comment.is_empty() && line.len() + 3 < CARD {
            line.push_str(" / ");
            line.push_str(&ascii(self.comment));
        }
        line.truncate(CARD);
        format!("{line:<CARD$}")
    }
}

/// `text` in solo ASCII stampabile, come vogliono le intestazioni FITS e i campi di testo del
/// TIFF: le lettere accentate perdono l'accento, i simboli comuni hanno un equivalente, il resto
/// diventa `?`.
pub fn ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let plain = match c {
            ' '..='~' => {
                out.push(c);
                continue;
            }
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => "a",
            'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => "A",
            'è' | 'é' | 'ê' | 'ë' => "e",
            'È' | 'É' | 'Ê' | 'Ë' => "E",
            'ì' | 'í' | 'î' | 'ï' => "i",
            'Ì' | 'Í' | 'Î' | 'Ï' => "I",
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' => "o",
            'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => "O",
            'ù' | 'ú' | 'û' | 'ü' => "u",
            'Ù' | 'Ú' | 'Û' | 'Ü' => "U",
            'ç' | 'č' | 'ć' => "c",
            'Ç' | 'Č' | 'Ć' => "C",
            'ñ' | 'ń' => "n",
            'Ñ' | 'Ń' => "N",
            'š' | 'ś' => "s",
            'Š' | 'Ś' => "S",
            'ž' | 'ź' | 'ż' => "z",
            'Ž' | 'Ź' | 'Ż' => "Z",
            'ý' | 'ÿ' => "y",
            'ł' => "l",
            'Ł' => "L",
            'ß' => "ss",
            '×' => "x",
            '–' | '—' | '−' => "-",
            '‘' | '’' | '′' => "'",
            '“' | '”' | '″' => "\"",
            'µ' | 'μ' => "u",
            '°' => "deg",
            '·' => ".",
            '…' => "...",
            '©' => "(c)",
            c if c.is_whitespace() => " ",
            _ => "?",
        };
        out.push_str(plain);
    }
    out
}

/// Il testo di un campo valore così com'è nella scheda (dopo `= `): fra apici, con gli apici
/// raddoppiati e le `/` che ne fanno parte; senza apici, fino al commento.
pub fn string_value(field: &str) -> String {
    let field = field.trim_start();
    let Some(quoted) = field.strip_prefix('\'') else {
        return field.split('/').next().unwrap_or("").trim().to_string();
    };
    let mut out = String::new();
    let mut chars = quoted.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' && chars.next_if_eq(&'\'').is_none() {
            break;
        }
        out.push(c);
    }
    out.trim().to_string()
}

/// Un FITS in virgola mobile a 32 bit (BITPIX −32): mono con due assi, a colori un cubo di tre
/// piani. I campioni sono in 0‥1 (fuori campo tagliati, non finiti a 0, come negli altri
/// formati d'esportazione) e le righe vanno dal basso verso l'alto, come vuole il FITS.
pub fn write(img: &Image, cards: &[Card]) -> Vec<u8> {
    let (width, height, planes) = (img.width(), img.height(), img.channels().len());
    let mut all = vec![
        Card::new("SIMPLE", Value::Logical(true), "standard FITS"),
        Card::new("BITPIX", Value::Int(-32), "32-bit floating point"),
        Card::new("NAXIS", Value::Int(if planes == 1 { 2 } else { 3 }), ""),
        Card::new("NAXIS1", Value::Int(width as i64), "width"),
        Card::new("NAXIS2", Value::Int(height as i64), "height"),
    ];
    if planes > 1 {
        all.push(Card::new("NAXIS3", Value::Int(planes as i64), "colour planes: R, G, B"));
    }
    all.extend_from_slice(cards);
    let mut out: Vec<u8> = all.iter().flat_map(|c| c.line().into_bytes()).collect();
    out.extend(format!("{:<CARD$}", "END").into_bytes());
    out.resize(out.len().div_ceil(BLOCK) * BLOCK, b' ');
    let data_start = out.len();
    out.reserve((width * height * planes * 4).div_ceil(BLOCK) * BLOCK);
    for plane in img.channels() {
        for row in plane.chunks_exact(width.max(1)).rev() {
            for &v in row {
                let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    out.resize(data_start + (out.len() - data_start).div_ceil(BLOCK) * BLOCK, 0);
    out
}

pub fn read(bytes: &[u8], scaling: Scaling) -> Result<Image, String> {
    let h = parse_header(bytes)?;
    let (width, height, planes) = match h.axes.as_slice() {
        [w, h] => (*w, *h, 1),
        [w, h, 1] => (*w, *h, 1),
        [w, h, 3] => (*w, *h, 3),
        other => return Err(format!("unsupported FITS axes {other:?}")),
    };
    // Prima di tutto: con BITPIX 0 i campioni avrebbero 0 byte (e `chunks_exact(0)` va in panico).
    if !matches!(h.bitpix, 8 | 16 | 32 | 64 | -32 | -64) {
        return Err(format!("unsupported BITPIX {}", h.bitpix));
    }
    if width == 0 || height == 0 {
        return Err(format!("FITS image is empty ({width}×{height})"));
    }
    let bytes_per_sample = (h.bitpix.unsigned_abs() / 8) as usize;
    // Dimensioni assurde nell'intestazione non devono traboccare (e poi far leggere fuori).
    let end = width.checked_mul(height).and_then(|n| n.checked_mul(planes * bytes_per_sample)).and_then(|len| len.checked_add(h.data_offset));
    let data = end.and_then(|end| bytes.get(h.data_offset..end)).ok_or_else(|| "FITS data shorter than header declares".to_string())?;

    let raw: Vec<f64> = data.chunks_exact(bytes_per_sample).map(|b| decode_be(h.bitpix, b)).collect::<Result<_, _>>()?;
    let physical: Vec<f32> = raw.iter().map(|&v| (h.bzero + h.bscale * v) as f32).collect();
    let physical = match scaling {
        Scaling::KeepFloat if h.bitpix < 0 => physical.into_iter().map(|v| if v.is_finite() { v } else { 0.0 }).collect(),
        _ => normalise(physical, h.bitpix, h.bzero, h.bscale),
    };

    let plane_len = width * height;
    let channels = physical.chunks_exact(plane_len).map(|plane| flip_vertical(plane, width, height)).collect();
    let depth = if h.bitpix < 0 { 32 } else { h.bitpix as u8 };
    Ok(Image::new(width, height, channels, depth))
}

fn parse_header(bytes: &[u8]) -> Result<Header, String> {
    let mut bitpix = None;
    let mut naxis = 0usize;
    let mut axes = [0usize; 3];
    let mut bzero = 0.0;
    let mut bscale = 1.0;

    for (i, card) in bytes.as_chunks::<CARD>().0.iter().enumerate() {
        // Solo ASCII (lo standard lo impone): con UTF-8 multibyte i tagli per byte qui sotto
        // potrebbero cadere a metà di un carattere.
        if !card.is_ascii() {
            return Err("non-ASCII FITS header".into());
        }
        let text = std::str::from_utf8(card).map_err(|_| "non-ASCII FITS header".to_string())?;
        if i == 0 && !text.starts_with("SIMPLE") {
            return Err("missing SIMPLE card".into());
        }
        let key = text[..8].trim_end();
        if key == "END" {
            let header_len = (i + 1) * CARD;
            let data_offset = header_len.div_ceil(BLOCK) * BLOCK;
            let bitpix = bitpix.ok_or("missing BITPIX")?;
            return Ok(Header { bitpix, axes: axes[..naxis.min(3)].to_vec(), bzero, bscale, data_offset });
        }
        let Some(value) = card_value(text) else {
            continue;
        };
        match key {
            "BITPIX" => bitpix = value.parse().ok(),
            "NAXIS" => naxis = value.parse().unwrap_or(0),
            "NAXIS1" => axes[0] = value.parse().unwrap_or(0),
            "NAXIS2" => axes[1] = value.parse().unwrap_or(0),
            "NAXIS3" => axes[2] = value.parse().unwrap_or(0),
            "BZERO" => bzero = value.parse().unwrap_or(0.0),
            "BSCALE" => bscale = value.parse().unwrap_or(1.0),
            _ => {}
        }
    }
    Err("FITS header has no END card".into())
}

/// Value field of a `KEY     = value / comment` card.
fn card_value(card: &str) -> Option<&str> {
    if card.get(8..10) != Some("= ") {
        return None;
    }
    let v = &card[10..];
    Some(v.split('/').next().unwrap_or(v).trim())
}

fn decode_be(bitpix: i32, b: &[u8]) -> Result<f64, String> {
    Ok(match bitpix {
        8 => b[0] as f64,
        16 => i16::from_be_bytes([b[0], b[1]]) as f64,
        32 => i32::from_be_bytes(b.try_into().unwrap()) as f64,
        64 => i64::from_be_bytes(b.try_into().unwrap()) as f64,
        -32 => f32::from_be_bytes(b.try_into().unwrap()) as f64,
        -64 => f64::from_be_bytes(b.try_into().unwrap()),
        other => return Err(format!("unsupported BITPIX {other}")),
    })
}

/// Campioni in virgola mobile (di qualunque formato) portati nel campo di lavoro come fa
/// [`Scaling::Normalise`] per un FITS a 32 bit: quelli già in 0‥1 restano come sono, gli altri
/// sono stirati fra minimo e massimo; i non finiti (NaN, ∞) diventano 0. Tutti i piani insieme,
/// così i colori restano bilanciati.
pub fn normalise_float_planes(planes: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let len = planes.first().map_or(0, Vec::len);
    let joined: Vec<f32> = planes.into_iter().flatten().collect();
    let joined = normalise(joined, -32, 0.0, 1.0);
    if len == 0 {
        return vec![joined];
    }
    joined.chunks(len).map(<[f32]>::to_vec).collect()
}

/// Map physical values into [0, 1]. Unsigned-integer conventions map onto their full range
/// so faint images stay faint; anything else is stretched min..max.
fn normalise(mut v: Vec<f32>, bitpix: i32, bzero: f64, bscale: f64) -> Vec<f32> {
    let unsigned_max = match (bitpix, bzero, bscale) {
        (8, 0.0, 1.0) => Some(255.0),
        (16, 32768.0, 1.0) => Some(65535.0),
        (32, 2147483648.0, 1.0) => Some(4294967295.0),
        _ => None,
    };
    let (lo, hi) = match unsigned_max {
        Some(max) => (0.0, max),
        None => {
            let (lo, hi) = v.iter().filter(|x| x.is_finite()).fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            // Float data already in [0, 1] (Siril, AutoStakkert) is kept as-is.
            if bitpix < 0 && lo >= 0.0 && hi <= 1.0 { (0.0, 1.0) } else { (lo, hi) }
        }
    };
    let span = (hi - lo).max(f32::EPSILON);
    for x in &mut v {
        *x = if x.is_finite() { ((*x - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
    }
    v
}

/// FITS stores the first row at the bottom of the image.
fn flip_vertical(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    plane.chunks_exact(width).rev().take(height).flatten().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(width: usize, height: usize, planes: usize) -> Image {
        let n = width * height;
        let channels = (0..planes).map(|c| (0..n).map(|i| (i * planes + c) as f32 / (n * planes) as f32).collect()).collect();
        Image::new(width, height, channels, 32)
    }

    #[test]
    fn write_then_read_gives_the_same_samples() {
        for planes in [1, 3] {
            // Più di un blocco di dati, righe diverse fra loro (l'ordine verticale conta).
            let img = ramp(37, 29, planes);
            let bytes = write(&img, &[]);
            assert_eq!(bytes.len() % BLOCK, 0);
            for scaling in [Scaling::Normalise, Scaling::KeepFloat] {
                let back = read(&bytes, scaling).unwrap();
                assert_eq!((back.width(), back.height(), back.source_bit_depth), (37, 29, 32));
                assert_eq!(back.channels(), img.channels());
            }
        }
    }

    #[test]
    fn header_declares_axes_and_first_row_is_at_the_bottom() {
        let img = Image::new(2, 2, vec![vec![0.0, 0.25, 0.5, 1.0]], 16);
        let bytes = write(&img, &[]);
        let header = std::str::from_utf8(&bytes[..BLOCK]).unwrap();
        assert!(header.starts_with("SIMPLE  =                    T"));
        assert!(header.contains("BITPIX  =                  -32"));
        assert!(header.contains("NAXIS   =                    2"));
        assert!(!header.contains("NAXIS3"));
        assert_eq!(bytes[BLOCK..BLOCK + 4], 0.5f32.to_be_bytes());
        assert!(std::str::from_utf8(&write(&ramp(2, 2, 3), &[])[..BLOCK]).unwrap().contains("NAXIS3  =                    3"));
    }

    #[test]
    fn out_of_range_samples_are_clipped() {
        let img = Image::new(4, 1, vec![vec![-0.5, 1.5, f32::NAN, 0.5]], 16);
        let back = read(&write(&img, &[]), Scaling::KeepFloat).unwrap();
        assert_eq!(back.channels()[0], vec![0.0, 1.0, 0.0, 0.5]);
    }

    #[test]
    fn cards_are_80_ascii_characters() {
        let long = "x".repeat(200);
        let cards = [
            Card::new("TELESCOP", Value::Text("Newton 150/750 d'epoca".into()), "telescope"),
            Card::new("OBSERVER", Value::Text("Niccolò Łukasz".into()), ""),
            Card::new("OBJECT", Value::Text(long), "too long"),
            Card::new("QUOTES", Value::Text("'".repeat(80)), ""),
            Card::new("FOCALLEN", Value::Real(2032.0), "[mm]"),
            Card::new("SCALE", Value::Real(1.5e-7), "[arcsec/px]"),
        ];
        for card in &cards {
            let line = card.line();
            assert_eq!(line.len(), CARD, "{line}");
            assert!(line.is_ascii());
        }
        assert_eq!(string_value(&cards[0].line()[10..]), "Newton 150/750 d'epoca");
        assert_eq!(string_value(&cards[1].line()[10..]), "Niccolo Lukasz");
        assert_eq!(string_value(&cards[2].line()[10..]).len(), 68);
        assert_eq!(string_value(&cards[3].line()[10..]), "'".repeat(34));
        assert!(cards[4].line().starts_with("FOCALLEN=               2032.0 / [mm]"));
        assert!(cards[5].line().contains("1.5E-7"));
        // Il lettore accetta tutto (rifiuta le intestazioni non ASCII).
        assert!(read(&write(&ramp(3, 3, 1), &cards), Scaling::Normalise).is_ok());
    }
}
