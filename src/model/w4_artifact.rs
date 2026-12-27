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
        let file = File::create(path)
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
        let mut hdr_bytes = vec![0u8; hdr_len];
        read_exact_hashed(&mut hdr_bytes)?;
        let header: W4ArtifactHeader = serde_json::from_slice(&hdr_bytes)
            .context("failed to parse W4 artifact JSON header")?;

        let mut payload = Vec::new();
        reader.read_to_end(&mut payload)?;
        hasher.update(&payload);
        let sha256 = format!("{:x}", hasher.finalize());

        if let Some(expected) = expected_sha256 {
            ensure!(
                sha256 == expected || sha256.starts_with(expected),
                "W4 artifact SHA-256 mismatch for {}: expected '{expected}', got '{sha256}'",
                path.display()
            );
        }

        let mut sites = BTreeMap::new();
        for entry in &header.sites {
            let p_start = usize::try_from(entry.packed_offset)?;
            let p_end = p_start + entry.packed_u32_len * 4;
            let s_start = usize::try_from(entry.scale_zeros_offset)?;
            let s_end = s_start + entry.scale_zeros_u32_len * 4;
            ensure!(
                p_end <= payload.len() && s_end <= payload.len(),
                "W4 artifact payload truncated for site '{}'",
                entry.site
            );
            let packed: Vec<u32> = payload[p_start..p_end]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let scale_zeros: Vec<u32> = payload[s_start..s_end]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            sites.insert(
                entry.site.clone(),
                W4PrecalibratedSite {
                    n: entry.n,
                    k: entry.k,
                    group_size: entry.group_size,
                    packed,
                    scale_zeros,
                },
            );
        }

        Ok(Self {
            header,
            sha256,
            sites,
        })
    }

    pub fn validate_provenance(
        &self,
        expected_model_sha256: Option<&str>,
        expected_config_sha256: Option<&str>,
        expected_tokenizer_sha256: Option<&str>,
    ) -> Result<()> {
        let check = |label: &str, prefix: &str, actual_opt: Option<&str>| -> Result<()> {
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
