use anyhow::{Result, ensure};
use half::bf16;

use crate::{
    cuda::{CudaRuntime, KvCacheWriteFp8Launch, KvCacheWriteLaunch},
    tensor::{Shape, Tensor},
};

use super::{KvPageSize, KvPrecision};

pub(crate) type Fp8KvParts<'a> = (
    &'a Tensor<u8>,
    &'a Tensor<u8>,
    &'a Tensor<f32>,
    &'a Tensor<f32>,
);
pub(crate) type Fp8KvPartsMut<'a> = (
    &'a mut Tensor<u8>,
    &'a mut Tensor<u8>,
    &'a mut Tensor<f32>,
    &'a mut Tensor<f32>,
);

enum KvArenaStorage {
    Bf16 {
        key: Tensor<bf16>,
        value: Tensor<bf16>,
    },
    Fp8E4M3 {
        key: Tensor<u8>,
        value: Tensor<u8>,
        key_scales: Tensor<f32>,
        value_scales: Tensor<f32>,
    },
}

/// Physical KV storage shared by every live sequence on one attention layer.
/// Logical ownership lives in the allocator/block tables, never in this arena.
pub struct PagedKvArena {
    page_size: KvPageSize,
    precision: KvPrecision,
    num_pages: usize,
    storage: KvArenaStorage,
}

impl PagedKvArena {
    pub fn new(runtime: &CudaRuntime, num_pages: usize, page_size: KvPageSize) -> Result<Self> {
        Self::new_with_precision(runtime, num_pages, page_size, KvPrecision::Bf16)
    }

    pub fn new_with_precision(
        runtime: &CudaRuntime,
        num_pages: usize,
        page_size: KvPageSize,
        precision: KvPrecision,
    ) -> Result<Self> {
        ensure!(num_pages > 0, "KV arena requires at least one page");
        let kv_shape = Shape::new([num_pages, 8, page_size.value(), 64]);
        let storage = match precision {
            KvPrecision::Bf16 => KvArenaStorage::Bf16 {
                key: runtime.zeros::<bf16>(kv_shape.clone())?,
                value: runtime.zeros::<bf16>(kv_shape)?,
            },
            KvPrecision::Fp8E4M3 => {
                let scale_shape = Shape::new([num_pages, 8, page_size.value()]);
                KvArenaStorage::Fp8E4M3 {
                    key: runtime.zeros::<u8>(kv_shape.clone())?,
                    value: runtime.zeros::<u8>(kv_shape)?,
                    key_scales: runtime.zeros::<f32>(scale_shape.clone())?,
                    value_scales: runtime.zeros::<f32>(scale_shape)?,
                }
            }
        };
        Ok(Self {
            page_size,
            precision,
            num_pages,
            storage,
        })
    }

    pub fn page_size(&self) -> KvPageSize {
        self.page_size
    }

    pub fn precision(&self) -> KvPrecision {
        self.precision
    }

    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    pub fn key(&self) -> &Tensor<bf16> {
        match &self.storage {
            KvArenaStorage::Bf16 { key, .. } => key,
            KvArenaStorage::Fp8E4M3 { .. } => {
                panic!("BF16 key() called on FP8 E4M3 PagedKvArena")
            }
        }
    }

    pub fn value(&self) -> &Tensor<bf16> {
        match &self.storage {
            KvArenaStorage::Bf16 { value, .. } => value,
            KvArenaStorage::Fp8E4M3 { .. } => {
                panic!("BF16 value() called on FP8 E4M3 PagedKvArena")
            }
        }
    }

    pub(crate) fn kv_mut(&mut self) -> (&mut Tensor<bf16>, &mut Tensor<bf16>) {
        match &mut self.storage {
            KvArenaStorage::Bf16 { key, value } => (key, value),
            KvArenaStorage::Fp8E4M3 { .. } => {
                panic!("BF16 kv_mut() called on FP8 E4M3 PagedKvArena")
            }
        }
    }

    pub(crate) fn fp8_parts(&self) -> Option<Fp8KvParts<'_>> {
        match &self.storage {
            KvArenaStorage::Fp8E4M3 {
                key,
                value,
                key_scales,
                value_scales,
            } => Some((key, value, key_scales, value_scales)),
            KvArenaStorage::Bf16 { .. } => None,
        }
    }

    pub(crate) fn fp8_parts_mut(&mut self) -> Option<Fp8KvPartsMut<'_>> {
        match &mut self.storage {
            KvArenaStorage::Fp8E4M3 {
                key,
                value,
                key_scales,
                value_scales,
            } => Some((key, value, key_scales, value_scales)),
            KvArenaStorage::Bf16 { .. } => None,
        }
    }

    pub fn write_lfm2(
        &mut self,
        runtime: &CudaRuntime,
        key: &Tensor<bf16>,
        value: &Tensor<bf16>,
        physical_slots: &Tensor<i64>,
    ) -> Result<()> {
        ensure!(
            key.rank() == 3 && key.dims()[1..] == [8, 64],
            "LFM2 K must have shape [N,8,64], got {:?}",
            key.dims()
        );
        ensure!(value.shape() == key.shape(), "LFM2 K/V shape mismatch");
        let num_tokens = key.dims()[0];
        ensure!(
            physical_slots.numel() == num_tokens,
            "physical slot count mismatch"
        );
        match &mut self.storage {
            KvArenaStorage::Bf16 {
                key: key_cache,
                value: value_cache,
            } => unsafe {
                runtime.kernels().kv_cache().launch_write_lfm2_bf16(
                    runtime.stream(),
                    KvCacheWriteLaunch {
                        page_size: self.page_size.value(),
                        key: key.storage(),
                        value: value.storage(),
                        key_cache: key_cache.storage_mut(),
                        value_cache: value_cache.storage_mut(),
                        slot_mapping: physical_slots.storage(),
                        num_tokens,
                        num_pages: self.num_pages,
                    },
                )?;
            },
            KvArenaStorage::Fp8E4M3 {
                key: key_cache,
                value: value_cache,
                key_scales,
                value_scales,
            } => unsafe {
                runtime.kernels().kv_cache().launch_write_lfm2_fp8_e4m3(
                    runtime.stream(),
                    KvCacheWriteFp8Launch {
                        page_size: self.page_size.value(),
                        key: key.storage(),
                        value: value.storage(),
                        key_cache: key_cache.storage_mut(),
                        value_cache: value_cache.storage_mut(),
                        key_scales: key_scales.storage_mut(),
                        value_scales: value_scales.storage_mut(),
                        slot_mapping: physical_slots.storage(),
                        num_tokens,
                        num_pages: self.num_pages,
                    },
                )?;
            },
        }
        Ok(())
    }
}
