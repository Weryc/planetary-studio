//! I metadati scritti nei file esportati: schede FITS, campi TIFF e blocchi di testo PNG.

use ps_core::capture::Moment;
use ps_core::fits::{Card, Value, ascii};

/// Il programma come firma i file, con la versione.
pub const SOFTWARE: &str = concat!("Planetary Studio ", env!("CARGO_PKG_VERSION"));

/// Quel che si sa di un'immagine esportata; ogni campo ignoto non viene scritto.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    /// Istante della ripresa, UT. La mezzanotte esatta vale «solo la data» (è così che
    /// [`ps_core::capture`] legge un nome senza ora).
    pub time: Option<Moment>,
    /// Il soggetto, col nome inglese usato nei file astronomici (`Jupiter`, `Moon`…).
    pub object: Option<String>,
    pub telescope: Option<String>,
    /// La camera.
    pub instrument: Option<String>,
    pub filter: Option<String>,
    pub observer: Option<String>,
    /// Focale effettiva (con la Barlow), mm.
    pub focal_mm: Option<f32>,
    pub aperture_mm: Option<f32>,
    /// Lato di un pixel dell'immagine sul sensore (con binning e drizzle), µm.
    pub pixel_um: Option<f32>,
    /// Scala dell'immagine, secondi d'arco per pixel.
    pub arcsec_per_px: Option<f32>,
}

impl Metadata {
    /// Per un'immagine ingrandita (o ridotta) di `factor` volte: ogni pixel copre meno (più)
    /// cielo e sensore.
    pub fn enlarged(mut self, factor: f32) -> Metadata {
        if factor.is_finite() && factor > 0.0 {
            self.pixel_um = self.pixel_um.map(|p| p / factor);
            self.arcsec_per_px = self.arcsec_per_px.map(|s| s / factor);
        }
        self
    }

    fn has_time_of_day(t: &Moment) -> bool {
        t.hour != 0 || t.minute != 0 || t.second != 0.0
    }

    /// L'istante diviso in campi interi (secondi arrotondati, con il riporto su minuti, ore e
    /// giorni).
    fn whole_seconds(&self) -> Option<Moment> {
        self.time.map(|t| if t.second.fract() == 0.0 { t } else { Moment::from_julian(t.julian()) })
    }

    /// `2026-09-19T22:15:24` (UT, ISO 8601), o la sola data.
    pub fn date_obs(&self) -> Option<String> {
        let t = self.whole_seconds()?;
        let date = format!("{:04}-{:02}-{:02}", t.year, t.month, t.day);
        Some(if Self::has_time_of_day(&t) { format!("{date}T{:02}:{:02}:{:02}", t.hour, t.minute, t.second as u32) } else { date })
    }

    /// `2026:09:19 22:15:24`, la forma del campo DateTime del TIFF.
    pub(crate) fn tiff_date_time(&self) -> Option<String> {
        let t = self.whole_seconds()?;
        Some(format!("{:04}:{:02}:{:02} {:02}:{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second as u32))
    }

    /// Una riga che riassume: oggetto, data UT, strumento, filtro.
    pub fn description(&self) -> Option<String> {
        let date = self.date_obs().map(|d| {
            match d.split_once('T') {
                Some((day, time)) => format!("{day} {time} UT"),
                None => d,
            }
        });
        let gear: Vec<&str> = [&self.telescope, &self.instrument].into_iter().filter_map(|v| v.as_deref()).collect();
        let parts: Vec<String> = [self.object.clone(), date, (!gear.is_empty()).then(|| gear.join(" + ")), self.filter.as_ref().map(|f| format!("filter {f}"))].into_iter().flatten().collect();
        (!parts.is_empty()).then(|| parts.join(", "))
    }

    /// Le schede dell'intestazione FITS.
    pub(crate) fn fits_cards(&self) -> Vec<Card> {
        let text = |key, value: Option<&str>, comment| value.map(|v| Card::new(key, Value::Text(v.into()), comment));
        // Arrotondati: un f32 scritto per intero mostrerebbe cifre inventate (2.9000000953…).
        let real = |key, value: Option<f32>, comment| value.filter(|v| v.is_finite() && *v > 0.0).map(|v| Card::new(key, Value::Real((v as f64 * 1e5).round() / 1e5), comment));
        let date = self.date_obs();
        [
            text("DATE-OBS", date.as_deref(), "time of observation, UT"),
            date.as_ref().map(|_| Card::new("TIMESYS", Value::Text("UTC".into()), "")),
            text("OBJECT", self.object.as_deref(), ""),
            text("TELESCOP", self.telescope.as_deref(), ""),
            text("INSTRUME", self.instrument.as_deref(), "camera"),
            text("FILTER", self.filter.as_deref(), ""),
            text("OBSERVER", self.observer.as_deref(), ""),
            real("FOCALLEN", self.focal_mm, "[mm] effective focal length"),
            real("APERTURE", self.aperture_mm, "[mm]"),
            real("XPIXSZ", self.pixel_um, "[um] pixel width, binning included"),
            real("YPIXSZ", self.pixel_um, "[um] pixel height, binning included"),
            real("SCALE", self.arcsec_per_px, "[arcsec/px] image scale"),
            text("SWCREATE", Some(SOFTWARE), ""),
            text("CREATOR", Some(SOFTWARE), ""),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// I campi di testo del TIFF, in ASCII.
    pub(crate) fn tiff_tags(&self) -> Vec<(tiff::tags::Tag, String)> {
        use tiff::tags::Tag;
        [(Tag::Software, Some(SOFTWARE.to_string())), (Tag::DateTime, self.tiff_date_time()), (Tag::ImageDescription, self.description()), (Tag::Artist, self.observer.clone())]
            .into_iter()
            .filter_map(|(tag, value)| value.map(|v| (tag, ascii(&v))))
            .collect()
    }

    /// Le coppie chiave e testo dei blocchi di testo del PNG (chiavi previste dallo standard).
    fn png_texts(&self) -> Vec<(&'static str, String)> {
        [("Software", Some(SOFTWARE.to_string())), ("Title", self.object.clone()), ("Description", self.description()), ("Author", self.observer.clone()), ("Creation Time", self.date_obs())]
            .into_iter()
            .filter_map(|(key, value)| value.map(|v| (key, v)))
            .collect()
    }

    /// `png` (un file già codificato) con i blocchi `tEXt` subito dopo l'intestazione `IHDR`.
    pub(crate) fn add_to_png(&self, png: &[u8]) -> Vec<u8> {
        // Firma (8 byte) e IHDR (lunghezza, tipo, 13 byte di dati, CRC).
        const AFTER_IHDR: usize = 8 + 4 + 4 + 13 + 4;
        let mut out = png[..AFTER_IHDR].to_vec();
        for (key, text) in self.png_texts() {
            // tEXt è in Latin-1: quel che non ci sta viene reso in ASCII.
            let text: Vec<u8> = if text.chars().all(|c| (c as u32) < 256 && c != '\0') { text.chars().map(|c| c as u8).collect() } else { ascii(&text).into_bytes() };
            let mut chunk = b"tEXt".to_vec();
            chunk.extend_from_slice(key.as_bytes());
            chunk.push(0);
            chunk.extend(text);
            out.extend((chunk.len() as u32 - 4).to_be_bytes());
            let crc = crc32(&chunk);
            out.extend(chunk);
            out.extend(crc.to_be_bytes());
        }
        out.extend_from_slice(&png[AFTER_IHDR..]);
        out
    }
}

/// Il CRC-32 dei blocchi PNG (ISO 3309). Bit per bit: i testi sono di poche decine di byte.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &b| (0..8).fold(crc ^ b as u32, |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        // Il CRC del blocco IEND, noto.
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn dates_carry_over_and_midnight_means_date_only() {
        let at = |hour, minute, second| Metadata { time: Some(Moment { year: 2026, month: 12, day: 31, hour, minute, second }), ..Default::default() };
        assert_eq!(at(22, 15, 24.0).date_obs().unwrap(), "2026-12-31T22:15:24");
        assert_eq!(at(23, 59, 59.7).date_obs().unwrap(), "2027-01-01");
        assert_eq!(at(0, 0, 0.0).date_obs().unwrap(), "2026-12-31");
        assert_eq!(at(0, 0, 0.0).tiff_date_time().unwrap(), "2026:12:31 00:00:00");
        assert_eq!(Metadata::default().date_obs(), None);
        assert_eq!(Metadata::default().description(), None);
    }

    #[test]
    fn enlarging_shrinks_the_pixels() {
        let m = Metadata { pixel_um: Some(2.9), arcsec_per_px: Some(0.3), focal_mm: Some(2000.0), ..Default::default() }.enlarged(2.0);
        assert_eq!((m.pixel_um, m.arcsec_per_px, m.focal_mm), (Some(1.45), Some(0.15), Some(2000.0)));
    }
}
