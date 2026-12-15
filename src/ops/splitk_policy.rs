const MIN_SPLITK_CONTEXT_TOKENS: usize = 512;

/// Select the number of KV-axis splits for the M19 GQA-4 vectorized LDG.128
/// paged decode attention kernel.
///
/// Dispatch boundaries come directly from cold-L2 paired GPU sweeps on the
/// target RTX 5060 Laptop GPU (SM120, 26 SMs) across B=1..32 and C=128..32768.
/// The policy guarantees `batch * splits <= max(batch * 8, 32)` so the
/// persistent split-K partial workspace remains bounded within 4.3 MiB.
pub(crate) fn splitk_decode_splits(
    num_tokens: usize,
    maximum_context_tokens: usize,
    page_size: usize,
) -> usize {
    if num_tokens == 0 || !matches!(page_size, 16 | 32) {
        return 1;
    }
    if maximum_context_tokens < MIN_SPLITK_CONTEXT_TOKENS {
        return 1;
    }

    match num_tokens {
        // B=1: 8 KV heads -> 4 splits at C=512..2048, 16 splits at C=4096,
        // 32 splits at C>=8192 (256 CTAs saturating 26 SMs -> 93-97% of roofline).
        1 => {
            if maximum_context_tokens < 4096 {
                4
            } else if maximum_context_tokens < 8192 {
                16
            } else {
                32
            }
        }
        // B=2: 16 KV heads -> 8 splits through C=2048, 16 splits at C>=4096.
        2 => {
            if maximum_context_tokens < 4096 {
                8
            } else {
                16
            }
        }
        // B=3..4: 24..32 KV heads -> unsplit wins at C=512, 8 splits at C>=1024.
        3..=4 => {
            if maximum_context_tokens < 1024 {
                1
            } else {
                8
            }
        }
        // B=5..8: 40..64 KV heads -> unsplit wins at C=512, 4 splits at C>=1024
        // (also splits heterogeneous long stragglers cleanly).
        5..=8 => {
            if maximum_context_tokens < 1024 {
                1
            } else {
                4
            }
        }
        // B=9..16: 72..128 KV heads -> unsplit wins at C<2048 and C>=8192;
        // 4 splits gives a modest win across C=2048..4096.
        9..=16 if (2048..8192).contains(&maximum_context_tokens) => 4,
        // B>=17 (and B=9..16 outside 2048..8192): enough CTAs natively saturate
        // 26 SMs; unsplit wins without merge kernel overhead.
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::splitk_decode_splits;

    #[test]
    fn m19_gqa4_dispatch_matches_measured_buckets() {
        for page_size in [16usize, 32] {
            assert_eq!(splitk_decode_splits(1, 511, page_size), 1);
            assert_eq!(splitk_decode_splits(1, 512, page_size), 4);
            assert_eq!(splitk_decode_splits(1, 2048, page_size), 4);
            assert_eq!(splitk_decode_splits(1, 4096, page_size), 16);
            assert_eq!(splitk_decode_splits(1, 8192, page_size), 32);
            assert_eq!(splitk_decode_splits(1, 16384, page_size), 32);

            assert_eq!(splitk_decode_splits(2, 2048, page_size), 8);
            assert_eq!(splitk_decode_splits(2, 8192, page_size), 16);

            assert_eq!(splitk_decode_splits(4, 512, page_size), 1);
            assert_eq!(splitk_decode_splits(4, 2048, page_size), 8);
            assert_eq!(splitk_decode_splits(4, 16384, page_size), 8);

            assert_eq!(splitk_decode_splits(8, 512, page_size), 1);
            assert_eq!(splitk_decode_splits(8, 2048, page_size), 4);
            assert_eq!(splitk_decode_splits(8, 16384, page_size), 4);

            assert_eq!(splitk_decode_splits(16, 512, page_size), 1);
            assert_eq!(splitk_decode_splits(16, 4096, page_size), 4);
            assert_eq!(splitk_decode_splits(16, 8192, page_size), 1);

            assert_eq!(splitk_decode_splits(32, 2048, page_size), 1);
            assert_eq!(splitk_decode_splits(64, 2048, page_size), 1);
        }
    }

    #[test]
    fn unsupported_or_empty_inputs_stay_unsplit() {
        assert_eq!(splitk_decode_splits(0, 2048, 16), 1);
        assert_eq!(splitk_decode_splits(1, 2048, 8), 1);
    }
}
