use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const W4_ARTIFACT_MAGIC: &[u8; 8] = b"LFM2W4V1";
const W4_ARTIFACT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W4ArtifactSiteHeader {
    pub site: String,
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub packed_offset: u64,
    pub packed_u32_len: usize,
    pub scale_zeros_offset: u64,
    pub scale_zeros_u32_len: usize,
    pub applied_damp_percent: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W4ArtifactHeader {
    pub schema_version: u32,
    pub policy_name: String,
    pub quantization_recipe: String,
    pub model_weights_sha256_prefix: String,
    pub config_sha256_prefix: String,
    pub tokenizer_sha256_prefix: String,
    pub calibration_corpus_sha256: String,
    pub calibration_sequences: usize,
    pub calibration_tokens: usize,
    pub damp_percent: f32,
    pub clip_steps: usize,
    pub sites: Vec<W4ArtifactSiteHeader>,
}

pub struct W4PrecalibratedSite {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub packed: Vec<u32>,
    pub scale_zeros: Vec<u32>,
}

pub struct W4SiteBlob {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub applied_damp_percent: f32,
    pub packed: Vec<u32>,
    pub scale_zeros: Vec<u32>,
}

pub struct W4WeightArtifact {
    pub header: W4ArtifactHeader,
    pub sha256: String,
    pub sites: BTreeMap<String, W4PrecalibratedSite>,
}

impl W4WeightArtifact {
    pub fn save(
        path: &Path,
        mut header: W4ArtifactHeader,
        site_blobs: &BTreeMap<String, W4SiteBlob>,
    ) -> Result<String> {
        header.schema_version = W4_ARTIFACT_VERSION;
        header.sites.clear();
        let mut cursor = 0u64;
        for (site, blob) in site_blobs {
            let (n, k, g, damp, packed, sz) = (
                blob.n,
                blob.k,
                blob.group_size,
                blob.applied_damp_percent,
                &blob.packed,
                &blob.scale_zeros,
            );
            ensure!(
                packed.len() == n * (k / 8),
                "site '{site}' packed len {} != {}",
                packed.len(),
                n * (k / 8)
            );
            ensure!(
                sz.len() == n * (k / g),
                "site '{site}' scale_zeros len {} != {}",
                sz.len(),
                n * (k / g)
            );
            let packed_bytes = (packed.len() * std::mem::size_of::<u32>()) as u64;
            let sz_bytes = (sz.len() * std::mem::size_of::<u32>()) as u64;
            let packed_offset = cursor;
            cursor += packed_bytes;
            let scale_zeros_offset = cursor;
            cursor += sz_bytes;
            header.sites.push(W4ArtifactSiteHeader {
                site: site.clone(),
                n,
                k,
                group_size: g,
                packed_offset,
                packed_u32_len: packed.len(),
                scale_zeros_offset,
                scale_zeros_u32_len: sz.len(),
                applied_damp_percent: damp,
            });
        }

        let header_json = serde_json::to_vec(&header)?;
        let header_len = u32::try_from(header_json.len())
            .context("W4 artifact header JSON exceeds u32 length")?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create directory for W4 artifact {}",
                    path.display()
                )
            })?;
        }
        let file = File::create_new(path)
            .with_context(|| format!("failed to create W4 artifact {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut hasher = Sha256::new();

        let mut write_hashed = |bytes: &[u8]| -> Result<()> {
            writer.write_all(bytes)?;
            hasher.update(bytes);
            Ok(())
        };

        write_hashed(W4_ARTIFACT_MAGIC)?;
        write_hashed(&W4_ARTIFACT_VERSION.to_le_bytes())?;
        write_hashed(&header_len.to_le_bytes())?;
        write_hashed(&header_json)?;

        for entry in &header.sites {
            let blob = &site_blobs[&entry.site];
            let mut raw = Vec::with_capacity((blob.packed.len() + blob.scale_zeros.len()) * 4);
            for &v in &blob.packed {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &blob.scale_zeros {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            write_hashed(&raw)?;
        }
        writer.flush()?;
        Ok(format!("{:x}", hasher.finalize()))
    }

    pub fn load(path: &Path, expected_sha256: Option<&str>) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open W4 weight artifact {}", path.display()))?;
        let size = file.metadata()?.len();
        // At 5 bits per parameter even the entire 1.2B model fits below 1 GiB.
        ensure!(
            (16..=1 << 30).contains(&size),
            "invalid W4 artifact size {size}"
        );
        if let Some(digest) = expected_sha256 {
            ensure!(
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
                "expected full W4 SHA-256 digest"
            );
        }
        let mut reader = BufReader::new(file);
        let mut hasher = Sha256::new();

        let mut read_exact_hashed = |buf: &mut [u8]| -> Result<()> {
            reader.read_exact(buf)?;
            hasher.update(&*buf);
            Ok(())
        };

        let mut magic = [0u8; 8];
        read_exact_hashed(&mut magic)?;
        ensure!(
            &magic == W4_ARTIFACT_MAGIC,
            "invalid W4 artifact magic in {}",
            path.display()
        );
        let mut ver_bytes = [0u8; 4];
        read_exact_hashed(&mut ver_bytes)?;
        let version = u32::from_le_bytes(ver_bytes);
        ensure!(
            version == W4_ARTIFACT_VERSION,
            "unsupported W4 artifact version {version} (expected {W4_ARTIFACT_VERSION})"
        );
        let mut hdr_len_bytes = [0u8; 4];
        read_exact_hashed(&mut hdr_len_bytes)?;
        let hdr_len = u32::from_le_bytes(hdr_len_bytes) as usize;
        ensure!(
            hdr_len <= 1 << 20 && hdr_len as u64 <= size - 16,
            "invalid W4 header length"
        );
        let mut hdr_bytes = vec![0u8; hdr_len];
        read_exact_hashed(&mut hdr_bytes)?;
        let header: W4ArtifactHeader = serde_json::from_slice(&hdr_bytes)
            .context("failed to parse W4 artifact JSON header")?;

        ensure!(
            header.schema_version == W4_ARTIFACT_VERSION
                && header.damp_percent.is_finite()
                && header.damp_percent >= 0.0
                && !header.sites.is_empty()
                && header.sites.len() <= 77,
            "invalid W4 header version, damping or site count"
        );
        let payload_len = size - 16 - hdr_len as u64;
        let mut cursor = 0u64;
        let mut sites = BTreeMap::new();
        // Only the canonical contiguous writer layout is supported. Read in chunks
        // so the payload never coexists with a second complete decoded copy.
        let mut read_words = |offset: u64, count: usize| -> Result<Vec<u32>> {
            ensure!(offset == cursor, "noncanonical W4 offset");
            let bytes = count.checked_mul(4).context("W4 byte length overflow")?;
            cursor = cursor
                .checked_add(u64::try_from(bytes)?)
                .context("W4 offset overflow")?;
            ensure!(cursor <= payload_len, "truncated W4 payload");
            let mut words = Vec::new();
            words.try_reserve_exact(count)?;
            let mut buf = [0u8; 16384];
            let mut left = bytes;
            while left > 0 {
                let n = left.min(buf.len());
                read_exact_hashed(&mut buf[..n])?;
                words.extend(
                    buf[..n]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
                left -= n;
            }
            Ok(words)
        };
        for entry in &header.sites {
            let (n, k, group_size) = (entry.n, entry.k, entry.group_size);
            ensure!(
                n > 0
                    && k > 0
                    && matches!(group_size, 32 | 64)
                    && k.is_multiple_of(group_size)
                    && entry.applied_damp_percent.is_finite()
                    && entry.applied_damp_percent >= 0.0
                    && !sites.contains_key(&entry.site)
                    && !entry.site.is_empty(),
                "invalid or duplicate W4 site"
            );
            let params = n.checked_mul(k).context("W4 shape overflow")?;
            ensure!(
                entry.packed_u32_len == params / 8
                    && entry.scale_zeros_u32_len == params / group_size,
                "incorrect W4 site length"
            );
            let packed = read_words(entry.packed_offset, entry.packed_u32_len)?;
            let scale_zeros = read_words(entry.scale_zeros_offset, entry.scale_zeros_u32_len)?;
            ensure!(
                scale_zeros.iter().all(|&v| {
                    // FP16 fused dequantization rounds q * scale + offset once.
                    // The extrema on the entire nibble interval are at 0 and 15.
                    let scale = half::f16::from_bits(v as u16).to_f32();
                    let offset = half::f16::from_bits((v >> 16) as u16).to_f32();
                    scale.is_finite()
                        && offset.is_finite()
                        && (15.0 * scale + offset).abs() <= 65504.0
                }),
                "nonfinite or overflowing W4 metadata"
            );
            sites.insert(
                entry.site.clone(),
                W4PrecalibratedSite {
                    n,
                    k,
                    group_size,
                    packed,
                    scale_zeros,
                },
            );
        }
        ensure!(
            cursor == payload_len && reader.read(&mut [0])? == 0,
            "unexpected trailing W4 data"
        );
        let sha256 = format!("{:x}", hasher.finalize());
        if let Some(expected) = expected_sha256 {
            ensure!(
                sha256 == expected,
                "W4 artifact SHA-256 mismatch for {}: expected {expected}, got {sha256}",
                path.display()
            );
        }
        Ok(Self {
            header,
            sha256,
            sites,
        })
    }

    pub(crate) fn validate_policy(
        &self,
        policy: &crate::precision::W4CompressionPolicy,
        config: &crate::config::Lfm2Config,
    ) -> Result<()> {
        let h = &self.header;
        ensure!(
            h.policy_name == policy.name
                && h.quantization_recipe == policy.quantization_recipe
                && h.clip_steps == policy.mse_clip_grid
                && h.calibration_sequences > 0
                && h.calibration_tokens > 0
                && h.calibration_corpus_sha256.len() == 64
                && h.calibration_corpus_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit())
                && policy.calibration_corpus_sha256.as_ref() == Some(&h.calibration_corpus_sha256)
                && h.model_weights_sha256_prefix == policy.model_weights_sha256_prefix
                && h.config_sha256_prefix == policy.config_sha256_prefix
                && h.tokenizer_sha256_prefix == policy.tokenizer_sha256_prefix
                && self.sites.len() == policy.count_w4_sites(),
            "W4 artifact recipe, provenance or site count mismatch"
        );
        let d = config.hidden_size;
        let f = config.effective_intermediate_size();
        for (name, site) in &self.sites {
            let group = policy
                .site_assignments
                .get(name)
                .and_then(|p| p.w4_group_size());
            ensure!(
                group == Some(site.group_size),
                "W4 artifact assignment mismatch at {name}"
            );
            // The policy's layer names have already been checked against the model.
            let shape = match name.splitn(3, '.').last() {
                Some("mlp.gate_up") => (2 * f, d),
                Some("mlp.down") => (d, f),
                Some("conv.input") => (3 * d, d),
                Some("attention.key" | "attention.value") => {
                    (config.num_key_value_heads * config.head_dim(), d)
                }
                Some("attention.query" | "attention.output" | "conv.output") => (d, d),
                Some("lm_head") => (config.vocab_size, d),
                _ => anyhow::bail!("unknown W4 site {name}"),
            };
            ensure!(
                shape == (site.n, site.k),
                "W4 artifact shape mismatch at {name}"
            );
        }
        Ok(())
    }

    pub fn validate_provenance(
        &self,
        expected_model_sha256: Option<&str>,
        expected_config_sha256: Option<&str>,
        expected_tokenizer_sha256: Option<&str>,
    ) -> Result<()> {
        let check = |label: &str, prefix: &str, actual_opt: Option<&str>| -> Result<()> {
            ensure!(
                (8..=64).contains(&prefix.len()) && prefix.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid artifact provenance prefix"
            );
            if let Some(actual) = actual_opt {
                ensure!(
                    actual.starts_with(prefix),
                    "W4 artifact {label} mismatch: artifact expects '{prefix}', loaded model has '{}'",
                    &actual[..actual.len().min(12)]
                );
            }
            Ok(())
        };
        check(
            "model_weights_sha256",
            &self.header.model_weights_sha256_prefix,
            expected_model_sha256,
        )?;
        check(
            "config_sha256",
            &self.header.config_sha256_prefix,
            expected_config_sha256,
        )?;
        check(
            "tokenizer_sha256",
            &self.header.tokenizer_sha256_prefix,
            expected_tokenizer_sha256,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m59_reject_malformed_artifacts() -> Result<()> {
        let dir = Path::new("target/campaign_vii/tmp");
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("test-{}.w4bin", std::process::id()));
        let mut header = serde_json::json!({
            "schema_version":1,"policy_name":"unit","quantization_recipe":"test",
            "model_weights_sha256_prefix":"abcdabcd","config_sha256_prefix":"abcdabcd",
            "tokenizer_sha256_prefix":"abcdabcd","calibration_corpus_sha256":"a".repeat(64),
            "calibration_sequences":1,"calibration_tokens":32,"damp_percent":0.05,"clip_steps":16,
            "sites":[{"site":"lm_head","n":1,"k":32,"group_size":32,
            "packed_offset":0,"packed_u32_len":4,"scale_zeros_offset":16,"scale_zeros_u32_len":1,
            "applied_damp_percent":0.05}]
        });
        let write = |header: &serde_json::Value, payload: &[u8]| -> Result<()> {
            let json = serde_json::to_vec(header)?;
            std::fs::write(
                &path,
                [
                    &W4_ARTIFACT_MAGIC[..],
                    &1u32.to_le_bytes(),
                    &(json.len() as u32).to_le_bytes(),
                    &json,
                    payload,
                ]
                .concat(),
            )?;
            Ok(())
        };
        write(&header, &[0; 20])?;
        let digest = W4WeightArtifact::load(&path, None)?.sha256;
        W4WeightArtifact::load(&path, Some(&digest))?;
        for bad in ["", &digest[..8], &"f".repeat(64)] {
            assert!(W4WeightArtifact::load(&path, Some(bad)).is_err());
        }
        for size in [0, 19, 21] {
            write(&header, &vec![0; size])?;
            assert!(W4WeightArtifact::load(&path, None).is_err());
        }
        let mut overflow = [0u8; 20];
        overflow[16..18].copy_from_slice(&half::f16::MAX.to_bits().to_le_bytes());
        write(&header, &overflow)?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        write(&header, &[255; 20])?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        for (field, value) in [
            ("k", u64::MAX),
            ("n", u64::MAX),
            ("packed_offset", u64::MAX),
            ("packed_u32_len", u64::MAX),
            ("group_size", 0),
            ("scale_zeros_offset", 12),
        ] {
            let mut invalid = header.clone();
            invalid["sites"][0][field] = value.into();
            write(&invalid, &[0; 20])?;
            assert!(W4WeightArtifact::load(&path, None).is_err(), "{field}");
        }
        let mut neg_damp = header.clone();
        neg_damp["damp_percent"] = (-0.01).into();
        write(&neg_damp, &[0; 20])?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        let mut neg_site_damp = header.clone();
        neg_site_damp["sites"][0]["applied_damp_percent"] = (-0.01).into();
        write(&neg_site_damp, &[0; 20])?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        let mut duplicate = header["sites"][0].clone();
        duplicate["packed_offset"] = 20.into();
        duplicate["scale_zeros_offset"] = 36.into();
        header["sites"]
            .as_array_mut()
            .expect("sites must be a JSON array")
            .push(duplicate);
        write(&header, &[0; 40])?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        std::fs::write(
            &path,
            [
                &W4_ARTIFACT_MAGIC[..],
                &1u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
                &[0; 20],
            ]
            .concat(),
        )?;
        assert!(W4WeightArtifact::load(&path, None).is_err());
        std::fs::remove_file(path)?;
        Ok(())
    }
}
