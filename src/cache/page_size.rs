#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvPageSize {
    P16,
    P32,
}

impl KvPageSize {
    pub fn value(self) -> usize {
        match self {
            Self::P16 => 16,
            Self::P32 => 32,
        }
    }
}

/// Physical storage precision for paged K/V caches.
///
/// - `Bf16`: exact BF16 reference storage (`2,048` bytes/token/layer for LFM2.5).
/// - `Fp8E4M3`: opt-in E4M3 quantized K/V storage with per-(token, KV-head)
///   dynamic FP32 scales (`1,088` bytes/token/layer = `1.882x` KV capacity,
///   zero requantization on incremental append, immutable published prefix pages).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvPrecision {
    #[default]
    Bf16,
    Fp8E4M3,
}

impl KvPrecision {
    pub fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8E4M3)
    }

    pub fn from_env() -> Self {
        std::env::var("LFM25_KV_FP8")
            .map(|v| {
                if matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                ) {
                    Self::Fp8E4M3
                } else {
                    Self::Bf16
                }
            })
            .unwrap_or(Self::Bf16)
    }

    /// Bytes required for one physical page across all `attention_layers` (K + V + scales).
    pub fn bytes_per_page(
        self,
        attention_layers: usize,
        num_kv_heads: usize,
        page_size: usize,
        head_dim: usize,
    ) -> Option<usize> {
        let vectors = attention_layers
            .checked_mul(2)?
            .checked_mul(num_kv_heads)?
            .checked_mul(page_size)?;
        let bytes_per_vector = match self {
            Self::Bf16 => head_dim.checked_mul(2)?,
            Self::Fp8E4M3 => head_dim.checked_add(std::mem::size_of::<f32>())?,
        };
        vectors.checked_mul(bytes_per_vector)
    }
}
