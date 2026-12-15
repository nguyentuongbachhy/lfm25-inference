use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest as _, Sha256};

use crate::{
    cuda::CudaRuntime,
    tensor::{Shape, Tensor},
};

pub struct WeightStore {
    tensors: HashMap<String, Tensor<bf16>>,
    model_sha256: String,
}

impl WeightStore {
    pub fn load(runtime: &CudaRuntime, model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("model.safetensors");
        let file =
            File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("failed to map {}", path.display()))?;
        let archive = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        let mut entries = archive.tensors();
        entries.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        let total = entries.len();

        // Compute the full-file SHA-256 of `model.safetensors` concurrently with
        // BF16 weight conversion and PCIe upload so provenance verification adds
        // minimal startup latency without reading the file twice.
        let mmap_bytes: &[u8] = &mmap;
        let (tensors, model_sha256) = std::thread::scope(|scope| -> Result<_> {
            let hash_handle = scope.spawn(|| {
                let digest = Sha256::digest(mmap_bytes);
                let mut hex = String::with_capacity(64);
                for byte in digest {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                hex
            });

            let mut tensors = HashMap::with_capacity(total);
            for (index, (name, view)) in entries.into_iter().enumerate() {
                ensure!(
                    view.dtype() == Dtype::BF16,
                    "unsupported dtype {:?} for tensor {name}",
                    view.dtype()
                );
                let bytes = view.data();
                ensure!(bytes.len() % 2 == 0, "invalid BF16 byte length for {name}");
                let host: Vec<bf16> = bytes
                    .chunks_exact(2)
                    .map(|pair| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])))
                    .collect();
                let tensor = runtime
                    .upload(&host, Shape::new(view.shape().iter().copied()))
                    .with_context(|| format!("failed to upload weight {name}"))?;
                tensors.insert(name, tensor);

                if (index + 1) % 16 == 0 || index + 1 == total {
                    eprintln!("loaded {}/{} weight tensors", index + 1, total);
                }
            }

            let model_sha256 = hash_handle
                .join()
                .map_err(|_| anyhow::anyhow!("model.safetensors SHA-256 thread panicked"))?;
            Ok((tensors, model_sha256))
        })?;

        Ok(Self {
            tensors,
            model_sha256,
        })
    }

    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    pub fn take(&mut self, name: &str) -> Result<Tensor<bf16>> {
        self.tensors
            .remove(name)
            .with_context(|| format!("missing model weight {name}"))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}
