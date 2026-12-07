//! Testo semplice disegnato sui pixel (l'ora sui fotogrammi di un'animazione, longitudini e
//! meridiano centrale su una mappa): un carattere 5×7 ingrandito di un fattore intero, con un
//! contorno scuro che lo fa leggere su qualsiasi fondo. Maiuscole, cifre e i pochi simboli che
//! servono; le minuscole diventano maiuscole, il resto spazi.

/// 5×7 glyph (each row's five low bits, the leftmost the highest).
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' | '−' => [0, 0, 0, 0x1F, 0, 0, 0],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        ':' => [0, 0x04, 0, 0, 0, 0x04, 0],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        '°' => [0x0C, 0x12, 0x12, 0x0C, 0, 0, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        _ => [0; 7],
    }
}

/// Width in pixels of `text` at size `k` (a glyph is 6·k wide with its gap).
pub fn text_width(text: &str, k: usize) -> usize {
    text.chars().count() * 6 * k.max(1)
}

/// Height in pixels of a line of text at size `k`.
pub fn text_height(k: usize) -> usize {
    7 * k.max(1)
}

/// Draws `text` with its top left at (`x0`, `y0`), each glyph pixel `k`×`k`: `put(x, y, ink)` is
/// called for every pixel, first for the outline (`ink` false: one step around each stroke),
/// then for the strokes (`ink` true). Pixels outside are the caller's to skip.
pub fn draw_text(text: &str, x0: isize, y0: isize, k: usize, put: &mut dyn FnMut(isize, isize, bool)) {
    let k = k.max(1) as isize;
    for pass in [false, true] {
        for (n, c) in text.chars().enumerate() {
            let g = glyph(c);
            for (row, bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 0 {
                        continue;
                    }
                    let (px, py) = (x0 + n as isize * 6 * k + col * k, y0 + row as isize * k);
                    for dy in 0..k {
                        for dx in 0..k {
                            if pass {
                                put(px + dx, py + dy, true);
                            } else {
                                for oy in -k..=k {
                                    for ox in -k..=k {
                                        put(px + dx + ox, py + dy + oy, false);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `text` on 8-bit RGB pixels (`w`×`h`): light grey on a black outline.
pub fn draw_text_rgb8(rgb: &mut [u8], w: usize, h: usize, text: &str, x0: isize, y0: isize, k: usize) {
    draw_text(text, x0, y0, k, &mut |x, y, ink| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            let i = (y as usize * w + x as usize) * 3;
            rgb[i..i + 3].fill(if ink { 235 } else { 0 });
        }
    });
}

/// `text` on floating-point planes (`w`×`h`): `ink` on an outline of `dark`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_planes(planes: &mut [Vec<f32>], w: usize, h: usize, text: &str, x0: isize, y0: isize, k: usize, ink: f32, dark: f32) {
    draw_text(text, x0, y0, k, &mut |x, y, stroke| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            for p in planes.iter_mut() {
                p[y as usize * w + x as usize] = if stroke { ink } else { dark };
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_drawn_inside_and_measured() {
        let (w, h) = (80, 20);
        let mut rgb = vec![128u8; w * h * 3];
        draw_text_rgb8(&mut rgb, w, h, "MC 12°", 2, 2, 1);
        assert_eq!(text_width("MC 12°", 2), 72);
        assert!(rgb.chunks(3).any(|p| p[0] == 235) && rgb.chunks(3).any(|p| p[0] == 0));
        // Off the edges nothing panics.
        draw_text_rgb8(&mut rgb, w, h, "WXYZ", 70, 15, 2);
        let mut planes = vec![vec![0.5f32; w * h]];
        draw_text_planes(&mut planes, w, h, "+30", -3, -3, 1, 1.0, 0.0);
        assert!(planes[0].contains(&1.0));
    }
}
