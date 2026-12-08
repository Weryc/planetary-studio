//! Canali monocromatici (R, G, B ed eventualmente L o altri filtri) ripresi uno dopo l'altro e
//! portati allo stesso istante **sul globo**, ognuno per conto suo, per farne un'immagine a
//! colori.
//!
//! È la derotazione automatica ([`super`]) usata canale per canale invece che per sommare:
//! - il **lembo** di ogni canale è misurato a sé (la dispersione dell'atmosfera sposta il disco
//!   rosso e quello blu di qualche pixel; con una montatura altazimutale il campo ruota);
//! - la **luce** (scurimento al bordo, orli della nitidezza) è tolta da ogni canale prima di
//!   derotare e rimessa, *la sua*, sulla geometria comune: il bordo di tutti i canali cade
//!   esattamente sullo stesso ellisse e non nascono frange colorate al lembo;
//! - il **dettaglio** (immagine / luce) è proiettato sul globo, girato all'istante comune e
//!   riproiettato; dove al momento della ripresa un punto era dietro il bordo (una falce sottile
//!   dal lato da cui entrano i dettagli) il canale prende il dettaglio degli altri canali, che
//!   lo vedevano, invece di lasciare l'immagine non ruotata (una cucitura).
//!
//! Le ore, quando ci sono, danno la rotazione (fra filtri diversi il dettaglio si somiglia meno
//! che fra riprese uguali, e la misura sulle immagini è meno sicura); le immagini servono per il
//! verso di rotazione, il centro e la rotazione di campo, e per le ore mancanti.

use super::*;

/// I canali portati allo stesso istante, sulla griglia del canale di riferimento.
#[derive(Clone, Debug)]
pub struct Channels {
    pub width: usize,
    pub height: usize,
    /// Un piano per ripresa, nello stesso ordine.
    pub planes: Vec<Vec<f32>>,
    pub solution: Solution,
}

/// Porta i canali (`captures`, immagini monocromatiche della stessa dimensione) all'istante
/// medio, sulla geometria della ripresa `grid` (il canale di riferimento: L o G).
pub fn derotate_channels(captures: &[Capture], settings: &Settings, grid: usize) -> Result<Channels, Error> {
    if captures.is_empty() {
        return Err(Error::Empty);
    }
    let grid = grid.min(captures.len() - 1);
    // The instant is the plain mean: a filter's sharpness says nothing about which of them
    // matters more.
    // The edges of all channels must fall on the same outline: the limb holds the geometry.
    let settings = Settings { weigh_sharpness: false, pin_limb: true, ..*settings };
    let prepared = prepare_all(captures, &settings, &|_| {})?;
    let mut solution = solve(captures, &prepared, &settings)?;
    solution.grid = grid;
    for f in &mut solution.frames {
        // Every channel is used whatever its sharpness (each makes its own plane).
        f.weight = 1.0;
    }
    let base = captures[grid].image;
    let (w, h) = (base.width(), base.height());
    // The satellites move on their orbits, not with the planet: each channel shows them where
    // they are at the instant, not where they were at its own time.
    let satellites = satellites::track(captures, &prepared, &solution);
    let planes = (0..captures.len()).into_par_iter().map(|i| render_channel(captures, &prepared, &solution, &satellites, i)).collect();
    Ok(Channels { width: w, height: h, planes, solution })
}

/// Il canale `index` all'istante della soluzione, sulla griglia di `solution.grid`, con i
/// `satellites` al loro posto a quell'istante.
pub fn render_channel(captures: &[Capture], prepared: &[Prepared], solution: &Solution, satellites: &Satellites, index: usize) -> Vec<f32> {
    let grid = solution.grid;
    let base = captures[grid].image;
    let (w, h) = (base.width(), base.height());
    let params = &solution.params;
    let proj = Projection::new(params.tilt_deg, params.oblateness);
    let out_globe = solution.frames[grid].globe;
    let own = &prepared[index];
    let fit = &solution.frames[index];
    let img = captures[index].image;
    let plane = &img.channels()[0];
    let mask = globe_mask(w, h, &out_globe, &proj, solution.body == Body::Saturn);
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
        for (i, slot) in row.iter_mut().enumerate() {
            let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
            let (u, v) = out_globe.to_plane(x, y);
            let on_globe = mask[j * w + i];
            let mut globe_value = None;
            if on_globe > 0.0
                && let Some(p) = proj.to_globe(u, v.clamp(-proj.kp * 0.999_999, proj.kp * 0.999_999))
            {
                let (_, lat) = lon_lat(p, proj.k);
                let mu_ref = proj.to_plane(p).1.max(0.0);
                // The channel's own detail, where it saw the point well enough.
                let (own_detail, seen) = match locate(p, lat, fit, &proj, params, solution.zonal) {
                    Some(s) => (detail_at(img, own, 0, &s), smoothstep(s.mu / 0.08)),
                    None => (1.0, 0.0),
                };
                let detail = if seen >= 1.0 {
                    own_detail
                } else {
                    // Hidden at this channel's time: the others' detail, relative to their level.
                    let (mut sw, mut sv) = (0.0f32, 0.0f32);
                    for (k, ((cap, prep), f)) in captures.iter().zip(prepared).zip(&solution.frames).enumerate() {
                        if k == index {
                            continue;
                        }
                        let Some(s) = locate(p, lat, f, &proj, params, solution.zonal) else { continue };
                        let wt = smoothstep(s.mu / 0.08) * (s.mu * s.mu) as f32 + 1e-6;
                        sw += wt;
                        sv += wt * detail_at(cap.image, prep, 0, &s);
                    }
                    let other = if sw > 0.0 { sv / sw } else { 1.0 };
                    seen * own_detail + (1.0 - seen) * other
                };
                globe_value = Some(detail * own.shading.at(0, mu_ref, u, v));
            }
            // Off the globe (and on Saturn's rings): the channel's own image, aligned, with the
            // satellites moved to the instant.
            let rigid = if on_globe < 1.0 || globe_value.is_none() {
                let (px, py) = fit.globe.to_pixel(u, v);
                satellites.read(index, 0, u, v, fit, img, catmull_rom(plane, img.width(), img.height(), px, py))
            } else {
                0.0
            };
            *slot = match globe_value {
                Some(g) => on_globe * g + (1.0 - on_globe) * rigid,
                None => rigid,
            };
        }
    });
    out
}
