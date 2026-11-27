//! Statistiche d'ordine (mediane, percentili) su campioni grandi, in parallelo.
//!
//! [`kth`] dà esattamente il valore che `select_nth_unstable_by(k, f32::total_cmp)` lascerebbe
//! in posizione `k`, ma senza riordinare i dati e su tutti i core: una selezione per radice
//! (radix select) sui bit di ogni valore, in tre passate di istogrammi. Su un milione di
//! campioni la selezione seriale costa qualche millisecondo sul thread che elabora; questa
//! una frazione.

use rayon::prelude::*;

/// Sotto questa dimensione la selezione seriale è più rapida dell'avvio dei thread.
const SERIAL_BELOW: usize = 1 << 15;

/// Chiave intera con lo stesso ordine di [`f32::total_cmp`].
#[inline]
fn key(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 == 1 { !b } else { b | 0x8000_0000 }
}

/// L'inverso di [`key`].
#[inline]
fn value(k: u32) -> f32 {
    f32::from_bits(if k >> 31 == 1 { k & 0x7fff_ffff } else { !k })
}

/// Il `k`-esimo valore (da 0) di `values` nell'ordine di [`f32::total_cmp`]: lo stesso di
/// `*values.to_vec().select_nth_unstable_by(k, f32::total_cmp).1`. `values` non deve essere
/// vuoto e `k < values.len()`.
pub fn kth(values: &[f32], k: usize) -> f32 {
    assert!(k < values.len(), "kth: indice {k} fuori da {} valori", values.len());
    if values.len() < SERIAL_BELOW {
        let mut v = values.to_vec();
        return *v.select_nth_unstable_by(k, f32::total_cmp).1;
    }
    // Tre passate: 11, 11 e 10 bit, dai più significativi.
    const PASSES: [(u32, u32); 3] = [(21, 11), (10, 11), (0, 10)];
    let chunk = values.len().div_ceil(rayon::current_num_threads().max(1) * 4).max(4096);
    let (mut prefix, mut prefix_mask, mut rank) = (0u32, 0u32, k);
    for (shift, bits) in PASSES {
        let bins = 1usize << bits;
        let digit_mask = (bins - 1) as u32;
        let hist = values
            .par_chunks(chunk)
            .map(|part| {
                let mut h = vec![0u32; bins];
                for &v in part {
                    let kv = key(v);
                    if kv & prefix_mask == prefix {
                        h[((kv >> shift) & digit_mask) as usize] += 1;
                    }
                }
                h
            })
            .reduce(
                || vec![0u32; bins],
                |mut a, b| {
                    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        let mut digit = 0;
        for (d, &count) in hist.iter().enumerate() {
            if rank < count as usize {
                digit = d;
                break;
            }
            rank -= count as usize;
        }
        prefix |= (digit as u32) << shift;
        prefix_mask |= digit_mask << shift;
    }
    value(prefix)
}

/// [`kth`] di un campione preso ogni `stride` valori (`values.iter().step_by(stride)`), senza
/// copiarlo quando `stride` è 1.
pub fn kth_strided(values: &[f32], stride: usize, k: usize) -> f32 {
    if stride <= 1 {
        kth(values, k)
    } else {
        kth(&strided(values, stride), k)
    }
}

/// `values.iter().step_by(stride).copied().collect()`, in parallelo.
pub fn strided(values: &[f32], stride: usize) -> Vec<f32> {
    let stride = stride.max(1);
    (0..values.len().div_ceil(stride)).into_par_iter().map(|i| values[i * stride]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serial(values: &[f32], k: usize) -> f32 {
        let mut v = values.to_vec();
        *v.select_nth_unstable_by(k, f32::total_cmp).1
    }

    #[test]
    fn same_as_select_nth() {
        let mut s = 12345u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // Valori con segno, ripetuti, zeri con segno, infiniti.
        let mut values: Vec<f32> = (0..200_003).map(|_| ((next() % 2001) as f32 - 1000.0) * 0.37).collect();
        values.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-40, -1e-40]);
        for k in [0, 1, 17, values.len() / 5, values.len() / 2, values.len() * 99 / 100, values.len() - 1] {
            assert_eq!(kth(&values, k).to_bits(), serial(&values, k).to_bits(), "k = {k}");
        }
        let small: Vec<f32> = values[..1000].to_vec();
        assert_eq!(kth(&small, 500).to_bits(), serial(&small, 500).to_bits());
        let picked = strided(&values, 7);
        assert_eq!(picked, values.iter().step_by(7).copied().collect::<Vec<_>>());
        assert_eq!(kth_strided(&values, 7, 1000).to_bits(), serial(&picked, 1000).to_bits());
    }
}
