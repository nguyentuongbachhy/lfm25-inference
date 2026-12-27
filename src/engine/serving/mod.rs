mod radix_owner;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};

use crate::{
    generation::SamplingConfig,
    model::RaggedBatchInput,
    ops,
    scheduler::{HardwareCostModel, RequestSlotId, RequestSlots, SchedulerConfig},
};

use super::{Engine, GenerationMetrics};

pub(crate) const DEFAULT_CONV_CHECKPOINT_CAPACITY: usize = 64;
const CUDA_GRAPH_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct GpuMemoryBudget {
    pub total_vram_bytes: usize,
    pub free_vram_before_serving_alloc_bytes: usize,
    pub resident_weight_bytes: usize,
    pub cublaslt_workspace_bytes: usize,
    pub conv_state_bytes: usize,
    pub conv_checkpoint_bytes: usize,
    pub decode_executor_bytes: usize,
    pub prefill_workspace_bytes: usize,
    pub sampling_workspace_bytes: usize,
    pub gpu_batch_metadata_bytes: usize,
    pub temp_pool_budget_bytes: usize,
    pub cuda_graph_headroom_bytes: usize,
    pub safety_headroom_bytes: usize,
    pub kv_arena_bytes: usize,
    pub kv_physical_pages: usize,
}

#[derive(Debug, Clone)]
pub struct ContinuousEngineConfig {
    pub maximum_request_slots: usize,
    pub maximum_sequence_tokens: usize,
    pub maximum_batch_tokens: usize,
    pub physical_kv_pages: usize,
    pub conv_checkpoint_capacity: usize,
    pub queue_capacity: usize,
    pub scheduler: SchedulerConfig,
    pub cost_model: HardwareCostModel,
    pub memory_budget: Option<GpuMemoryBudget>,
    pub prefix_cache_enabled: bool,
    pub trace_steps: bool,
    pub diagnostics: Option<Arc<AdmissionDiagnostics>>,
}

#[derive(Debug)]
pub struct AdmissionDiagnostics {
    pub admitted_total: AtomicU64,
    pub completed_total: AtomicU64,
    pub cancelled_total: AtomicU64,
    pub rejected_queue_full: AtomicU64,
    pub rejected_bad_request: AtomicU64,
    pub rejected_context_limit: AtomicU64,
    pub rejected_tpot_slo: AtomicU64,
    pub rejected_ttft_slo: AtomicU64,
    pub rejected_slots_exhausted: AtomicU64,
    pub rejected_kv_exhausted: AtomicU64,
    pub rejected_expired_deadline: AtomicU64,
    pub rejected_prefix_attach: AtomicU64,
    pub active_slots: AtomicU64,
    pub kv_allocated_pages: AtomicU64,
    pub kv_reserved_pages: AtomicU64,
    pub kv_total_pages: AtomicU64,
    pub radix_cached_pages: AtomicU64,
    pub regime_scale_bits: [AtomicU64; crate::scheduler::DecodeRegime::COUNT],
    pub regime_samples: [AtomicU64; crate::scheduler::DecodeRegime::COUNT],
    pub regime_mean_err_bits: [AtomicU64; crate::scheduler::DecodeRegime::COUNT],
    pub prefill_regime_scale_bits: [AtomicU64; crate::scheduler::PrefillRegime::COUNT],
    pub prefill_regime_samples: [AtomicU64; crate::scheduler::PrefillRegime::COUNT],
    pub prefill_regime_mean_err_bits: [AtomicU64; crate::scheduler::PrefillRegime::COUNT],
}

#[derive(Debug, Clone, Serialize)]
pub struct RegimeCalibrationSnapshot {
    pub regime: &'static str,
    pub scale: f64,
    pub samples: u64,
    pub mean_abs_err_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdmissionDiagnosticsSnapshot {
    pub admitted_total: u64,
    pub completed_total: u64,
    pub cancelled_total: u64,
    pub rejected_total: u64,
    pub rejected_queue_full: u64,
    pub rejected_bad_request: u64,
    pub rejected_context_limit: u64,
    pub rejected_tpot_slo: u64,
    pub rejected_ttft_slo: u64,
    pub rejected_slots_exhausted: u64,
    pub rejected_kv_exhausted: u64,
    pub rejected_expired_deadline: u64,
    pub rejected_prefix_attach: u64,
    pub active_slots: u64,
    pub kv_allocated_pages: u64,
    pub kv_reserved_pages: u64,
    pub kv_total_pages: u64,
    pub radix_cached_pages: u64,
    pub regime_calibration: Vec<RegimeCalibrationSnapshot>,
}

impl Default for AdmissionDiagnostics {
    fn default() -> Self {
        Self::new()
    }
}

impl AdmissionDiagnostics {
    pub fn new() -> Self {
        let one_bits = 1.0f64.to_bits();
        Self {
            admitted_total: AtomicU64::new(0),
            completed_total: AtomicU64::new(0),
            cancelled_total: AtomicU64::new(0),
            rejected_queue_full: AtomicU64::new(0),
            rejected_bad_request: AtomicU64::new(0),
            rejected_context_limit: AtomicU64::new(0),
            rejected_tpot_slo: AtomicU64::new(0),
            rejected_ttft_slo: AtomicU64::new(0),
            rejected_slots_exhausted: AtomicU64::new(0),
            rejected_kv_exhausted: AtomicU64::new(0),
            rejected_expired_deadline: AtomicU64::new(0),
            rejected_prefix_attach: AtomicU64::new(0),
            active_slots: AtomicU64::new(0),
            kv_allocated_pages: AtomicU64::new(0),
            kv_reserved_pages: AtomicU64::new(0),
            kv_total_pages: AtomicU64::new(0),
            radix_cached_pages: AtomicU64::new(0),
            regime_scale_bits: std::array::from_fn(|_| AtomicU64::new(one_bits)),
            regime_samples: std::array::from_fn(|_| AtomicU64::new(0)),
            regime_mean_err_bits: std::array::from_fn(|_| AtomicU64::new(0)),
            prefill_regime_scale_bits: std::array::from_fn(|_| AtomicU64::new(one_bits)),
            prefill_regime_samples: std::array::from_fn(|_| AtomicU64::new(0)),
            prefill_regime_mean_err_bits: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    pub fn snapshot(&self) -> AdmissionDiagnosticsSnapshot {
        let qf = self.rejected_queue_full.load(Ordering::Relaxed);
        let br = self.rejected_bad_request.load(Ordering::Relaxed);
        let cl = self.rejected_context_limit.load(Ordering::Relaxed);
        let tpot = self.rejected_tpot_slo.load(Ordering::Relaxed);
        let ttft = self.rejected_ttft_slo.load(Ordering::Relaxed);
        let sl = self.rejected_slots_exhausted.load(Ordering::Relaxed);
        let kv = self.rejected_kv_exhausted.load(Ordering::Relaxed);
        let exp = self.rejected_expired_deadline.load(Ordering::Relaxed);
        let pa = self.rejected_prefix_attach.load(Ordering::Relaxed);
        let rejected_total = qf + br + cl + tpot + ttft + sl + kv + exp + pa;
        let names = [
            "short_interactive",
            "long_low_batch",
            "long_high_batch",
            "large_batch_short",
        ];
        let mut regime_calibration =
            Vec::with_capacity(names.len() + crate::scheduler::PrefillRegime::COUNT);
        for (i, name) in names.iter().enumerate() {
            let samples = self.regime_samples[i].load(Ordering::Relaxed);
            let scale = f64::from_bits(self.regime_scale_bits[i].load(Ordering::Relaxed));
            let err = f64::from_bits(self.regime_mean_err_bits[i].load(Ordering::Relaxed));
            regime_calibration.push(RegimeCalibrationSnapshot {
                regime: name,
                scale,
                samples,
                mean_abs_err_ms: (samples > 0).then_some(err),
            });
        }
        for regime in [
            crate::scheduler::PrefillRegime::PurePrefill,
            crate::scheduler::PrefillRegime::MixedPrefillDecode,
        ] {
            let i = regime as usize;
            let samples = self.prefill_regime_samples[i].load(Ordering::Relaxed);
            let scale = f64::from_bits(self.prefill_regime_scale_bits[i].load(Ordering::Relaxed));
            let err = f64::from_bits(self.prefill_regime_mean_err_bits[i].load(Ordering::Relaxed));
            regime_calibration.push(RegimeCalibrationSnapshot {
                regime: regime.name(),
                scale,
                samples,
                mean_abs_err_ms: (samples > 0).then_some(err),
            });
        }
        AdmissionDiagnosticsSnapshot {
            admitted_total: self.admitted_total.load(Ordering::Relaxed),
            completed_total: self.completed_total.load(Ordering::Relaxed),
            cancelled_total: self.cancelled_total.load(Ordering::Relaxed),
            rejected_total,
            rejected_queue_full: qf,
            rejected_bad_request: br,
            rejected_context_limit: cl,
            rejected_tpot_slo: tpot,
            rejected_ttft_slo: ttft,
            rejected_slots_exhausted: sl,
            rejected_kv_exhausted: kv,
            rejected_expired_deadline: exp,
            rejected_prefix_attach: pa,
            active_slots: self.active_slots.load(Ordering::Relaxed),
            kv_allocated_pages: self.kv_allocated_pages.load(Ordering::Relaxed),
            kv_reserved_pages: self.kv_reserved_pages.load(Ordering::Relaxed),
            kv_total_pages: self.kv_total_pages.load(Ordering::Relaxed),
            radix_cached_pages: self.radix_cached_pages.load(Ordering::Relaxed),
            regime_calibration,
        }
    }
}

fn prefix_cache_enabled_from_env() -> bool {
    std::env::var("LFM25_DISABLE_PREFIX_CACHE")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(true)
}

impl ContinuousEngineConfig {
    pub fn from_cost_model(cost_model: HardwareCostModel) -> Result<Self> {
        ensure!(
            cost_model.schema_version == 1,
            "unsupported hardware profile schema {}",
            cost_model.schema_version
        );
        Ok(Self {
            maximum_request_slots: 64,
            maximum_sequence_tokens: 32_768,
            maximum_batch_tokens: 64 + 512,
            physical_kv_pages: 1,
            conv_checkpoint_capacity: DEFAULT_CONV_CHECKPOINT_CAPACITY,
            queue_capacity: 128,
            scheduler: SchedulerConfig::default(),
            cost_model,
            memory_budget: None,
            prefix_cache_enabled: prefix_cache_enabled_from_env(),
            trace_steps: false,
            diagnostics: None,
        })
    }
}

pub struct PreparedRequest {
    pub request_id: u64,
    pub token_ids: Vec<u32>,
    pub maximum_new_tokens: usize,
    pub stop_on_eos: bool,
    pub sampling: SamplingConfig,
    /// `None` = unconstrained; `Some(root)` = RFC-8259 JSON constrained to `root`.
    pub structured_json: Option<crate::generation::JsonRootKind>,
    /// Prefix-cache isolation namespace (`0` = default single-tenant namespace).
    pub cache_namespace: u64,
    pub arrived: Instant,
    pub admitted: Option<oneshot::Sender<Result<(), ServingError>>>,
    pub response: oneshot::Sender<Result<ServingCompletion, ServingError>>,
    pub token_stream: Option<mpsc::Sender<u32>>,
}

#[derive(Debug, Clone)]
pub struct ServingError {
    pub status: &'static str,
    pub message: String,
}

impl ServingError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: "400 Bad Request",
            message: message.into(),
        }
    }

    fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: "503 Service Unavailable",
            message: message.into(),
        }
    }
}

#[derive(Debug)]
pub struct ServingCompletion {
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: &'static str,
    pub metrics: GenerationMetrics,
}

#[derive(Debug, Serialize)]
pub struct ServingOwnerReport {
    pub wall_ms: f64,
    pub engine_steps: u64,
    pub completed_requests: u64,
    pub generated_tokens: u64,
    pub model_input_tokens: u64,
    pub maximum_active_requests: usize,
    pub transfers: crate::scheduler::TransferCounters,
    pub kv_total_pages: usize,
    pub kv_peak_allocated_pages: usize,
    pub bf16_pool_hits: u64,
    pub bf16_pool_misses: u64,
    pub bf16_pool_available_elements: usize,
    pub bf16_pool_dropped_elements: u64,
    pub fp8_pool_hits: u64,
    pub fp8_pool_misses: u64,
    pub fp8_pool_available_elements: usize,
    pub fp8_pool_dropped_elements: u64,
    pub free_vram_bytes_before_cache_drop: usize,
    pub total_vram_bytes: usize,
    pub resident_weight_bytes: usize,
    pub kv_arena_bytes: usize,
    pub temp_pool_retained_bytes: usize,
    pub cublaslt_workspace_bytes: usize,
}

pub enum SubmitError {
    QueueFull(Box<PreparedRequest>),
    EngineStopped(Box<PreparedRequest>),
}

#[derive(Clone)]
pub struct ServingHandle {
    sender: mpsc::Sender<PreparedRequest>,
    diagnostics: Arc<AdmissionDiagnostics>,
}

impl ServingHandle {
    pub fn try_submit(&self, request: PreparedRequest) -> Result<(), SubmitError> {
        self.sender.try_send(request).map_err(|error| match error {
            mpsc::error::TrySendError::Full(req) => {
                self.diagnostics
                    .rejected_queue_full
                    .fetch_add(1, Ordering::Relaxed);
                SubmitError::QueueFull(Box::new(req))
            }
            mpsc::error::TrySendError::Closed(req) => SubmitError::EngineStopped(Box::new(req)),
        })
    }

    pub fn is_closed(&self) -> bool {
        self.sender.is_closed()
    }

    pub fn diagnostics_arc(&self) -> Arc<AdmissionDiagnostics> {
        Arc::clone(&self.diagnostics)
    }

    pub fn diagnostics_snapshot(&self) -> AdmissionDiagnosticsSnapshot {
        self.diagnostics.snapshot()
    }

    pub fn channel(capacity: usize) -> (Self, mpsc::Receiver<PreparedRequest>) {
        let (sender, receiver) = mpsc::channel(capacity);
        (
            Self {
                sender,
                diagnostics: Arc::new(AdmissionDiagnostics::new()),
            },
            receiver,
        )
    }
}

struct ResponseState {
    response: Option<oneshot::Sender<Result<ServingCompletion, ServingError>>>,
    token_stream: Option<mpsc::Sender<u32>>,
    sampling: SamplingConfig,
    rng_state: u64,
    grammar: Option<crate::generation::JsonGrammarState>,
    cache_namespace: u64,
    arrived: Instant,
    first_token_ready: Option<Instant>,
    last_token_ready: Option<Instant>,
    inter_token_ms: Vec<f64>,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    maximum_new_tokens: usize,
    generated_tokens: usize,
    stop_on_eos: bool,
    first_scheduled: Option<Instant>,
    prefill_step_ms: f64,
    decode_step_ms: f64,
    prefill_submit_cpu_ms: f64,
    prefill_d2h_ms: f64,
    decode_submit_cpu_ms: f64,
    decode_d2h_ms: f64,
    bf16_pool_hits: u64,
    bf16_pool_misses: u64,
    fp8_pool_hits: u64,
    fp8_pool_misses: u64,
    scheduler_cpu_ms: f64,
}

impl ResponseState {
    fn vacant(maximum_tokens: usize) -> Self {
        Self {
            response: None,
            token_stream: None,
            sampling: SamplingConfig::default(),
            rng_state: crate::generation::DEFAULT_SAMPLING_SEED,
            grammar: None,
            cache_namespace: crate::cache::DEFAULT_CACHE_NAMESPACE,
            arrived: Instant::now(),
            first_token_ready: None,
            last_token_ready: None,
            inter_token_ms: Vec::with_capacity(maximum_tokens),
            prompt_tokens: 0,
            cached_prefix_tokens: 0,
            maximum_new_tokens: 0,
            generated_tokens: 0,
            stop_on_eos: true,
            first_scheduled: None,
            prefill_step_ms: 0.0,
            decode_step_ms: 0.0,
            prefill_submit_cpu_ms: 0.0,
            prefill_d2h_ms: 0.0,
            decode_submit_cpu_ms: 0.0,
            decode_d2h_ms: 0.0,
            bf16_pool_hits: 0,
            bf16_pool_misses: 0,
            fp8_pool_hits: 0,
            fp8_pool_misses: 0,
            scheduler_cpu_ms: 0.0,
        }
    }
}

impl Engine {
    pub fn tokenizer_clone(&self) -> crate::tokenizer::Lfm2Tokenizer {
        self.tokenizer.clone()
    }

    pub fn continuous_config(
        &self,
        cost_model: HardwareCostModel,
    ) -> Result<ContinuousEngineConfig> {
        let actual_gpu = self.runtime.device_name()?;
        ensure!(
            actual_gpu == cost_model.gpu_name,
            "hardware profile targets {:?}, active GPU is {:?}",
            cost_model.gpu_name,
            actual_gpu
        );
        ensure!(
            cost_model.page_size == self.config.kv_page_size.value(),
            "hardware profile page size {} does not match engine page size {}",
            cost_model.page_size,
            self.config.kv_page_size.value(),
        );
        let model_cfg = self.model.config();
        let mut config = ContinuousEngineConfig::from_cost_model(cost_model)?;
        config.scheduler.prefill_precision = self.prefill_precision_mode();
        config.scheduler.w4_cost = self.model.w4_cost_profile();
        config.maximum_sequence_tokens = config
            .maximum_sequence_tokens
            .min(model_cfg.max_position_embeddings);
        let (free_bytes, total_bytes) = self.runtime.memory_info()?;
        let safety_headroom_bytes = (total_bytes / 10).max(512 * 1024 * 1024);
        let temp_pool_budget_bytes =
            (64usize * 1024 * 1024 * std::mem::size_of::<bf16>()).saturating_add(32 * 1024 * 1024);

        let attention_layers = model_cfg
            .layer_types
            .iter()
            .filter(|kind| kind.as_str() == "full_attention")
            .count();
        let conv_layers = model_cfg.num_hidden_layers.saturating_sub(attention_layers);
        let conv_state_width = model_cfg.conv_l_cache.saturating_sub(1);
        let conv_state_bytes = conv_layers
            .checked_mul(config.maximum_request_slots)
            .and_then(|v| v.checked_mul(model_cfg.hidden_size))
            .and_then(|v| v.checked_mul(conv_state_width))
            .and_then(|v| v.checked_mul(std::mem::size_of::<bf16>()))
            .context("convolution state byte size overflow")?;
        let conv_checkpoint_bytes = crate::model::ConvCheckpointPool::required_bytes(
            conv_layers,
            config.conv_checkpoint_capacity,
            model_cfg.hidden_size,
            conv_state_width,
        )?;
        let decode_executor_bytes =
            crate::model::DecodeExecutor::required_bytes(model_cfg, config.maximum_request_slots)?;
        let prefill_workspace_bytes =
            crate::model::PrefillWorkspace::required_bytes(model_cfg, config.maximum_batch_tokens)?
                .saturating_add(
                    if self
                        .model
                        .w4_compressed_requires_dequant_scratch(config.maximum_batch_tokens)
                    {
                        crate::model::PrefillWorkspace::w4_dequant_scratch_bytes(model_cfg)
                    } else {
                        0
                    },
                );
        let sampling_workspace_bytes = crate::ops::SamplingWorkspace::required_bytes(
            config.maximum_request_slots + 1,
            model_cfg.vocab_size,
        );
        let pages_per_slot = model_cfg
            .max_position_embeddings
            .div_ceil(self.config.kv_page_size.value());
        let gpu_batch_metadata_bytes = crate::scheduler::GpuBatch::required_bytes(
            config.maximum_batch_tokens,
            config.maximum_request_slots,
            pages_per_slot,
        )?;
        let cuda_graph_headroom_bytes = CUDA_GRAPH_BUDGET_BYTES;

        let reserved_non_kv_bytes = conv_state_bytes
            .saturating_add(conv_checkpoint_bytes)
            .saturating_add(decode_executor_bytes)
            .saturating_add(prefill_workspace_bytes)
            .saturating_add(sampling_workspace_bytes)
            .saturating_add(gpu_batch_metadata_bytes)
            .saturating_add(temp_pool_budget_bytes)
            .saturating_add(cuda_graph_headroom_bytes)
            .saturating_add(safety_headroom_bytes);

        let bytes_per_page = self
            .config
            .kv_precision
            .bytes_per_page(
                attention_layers,
                model_cfg.num_key_value_heads,
                self.config.kv_page_size.value(),
                model_cfg.head_dim(),
            )
            .context("KV page byte size overflow")?;
        let minimum_warmup_pages = config
            .maximum_request_slots
            .saturating_sub(1)
            .saturating_add(
                config
                    .scheduler
                    .maximum_prefill_tokens
                    .div_ceil(self.config.kv_page_size.value()),
            )
            .max(1);
        let available_for_kv = free_bytes.saturating_sub(reserved_non_kv_bytes);
        let affordable_pages = available_for_kv / bytes_per_page;
        ensure!(
            affordable_pages >= minimum_warmup_pages,
            "insufficient GPU memory for serving KV cache: free={} MiB, required non-KV overhead={} MiB (conv_state={} MiB, checkpoints={} MiB, decode_executor={} MiB, prefill_workspace={} MiB, sampling={} MiB, batch_meta={} MiB, temp_pool={} MiB, graphs={} MiB, safety={} MiB), affordable_kv_pages={affordable_pages} < minimum_warmup_pages={minimum_warmup_pages}",
            free_bytes / (1024 * 1024),
            reserved_non_kv_bytes / (1024 * 1024),
            conv_state_bytes / (1024 * 1024),
            conv_checkpoint_bytes / (1024 * 1024),
            decode_executor_bytes / (1024 * 1024),
            prefill_workspace_bytes / (1024 * 1024),
            sampling_workspace_bytes / (1024 * 1024),
            gpu_batch_metadata_bytes / (1024 * 1024),
            temp_pool_budget_bytes / (1024 * 1024),
            cuda_graph_headroom_bytes / (1024 * 1024),
            safety_headroom_bytes / (1024 * 1024),
        );
        let maximum_useful_pages = config
            .maximum_request_slots
            .checked_mul(
                config
                    .maximum_sequence_tokens
                    .div_ceil(self.config.kv_page_size.value()),
            )
            .context("maximum KV page count overflow")?;
        config.physical_kv_pages = affordable_pages.min(maximum_useful_pages);
        config.memory_budget = Some(GpuMemoryBudget {
            total_vram_bytes: total_bytes,
            free_vram_before_serving_alloc_bytes: free_bytes,
            resident_weight_bytes: self.model.resident_weight_bytes(),
            cublaslt_workspace_bytes: self.runtime.blaslt().workspace_size(),
            conv_state_bytes,
            conv_checkpoint_bytes,
            decode_executor_bytes,
            prefill_workspace_bytes,
            sampling_workspace_bytes,
            gpu_batch_metadata_bytes,
            temp_pool_budget_bytes,
            cuda_graph_headroom_bytes,
            safety_headroom_bytes,
            kv_arena_bytes: config.physical_kv_pages.saturating_mul(bytes_per_page),
            kv_physical_pages: config.physical_kv_pages,
        });
        Ok(config)
    }
}

fn warm_serving_path(
    engine: &Engine,
    config: &ContinuousEngineConfig,
    cache: &mut crate::model::BatchModelCache,
) -> Result<()> {
    let pool_started = engine.runtime.bf16_pool_stats();
    let fp8_pool_started = engine.runtime.fp8_pool_stats();
    let decode_slots = config.maximum_request_slots.saturating_sub(1);
    let prefill_tokens = config.scheduler.maximum_prefill_tokens;
    let total_tokens = decode_slots
        .checked_add(prefill_tokens)
        .context("serving warmup token count overflow")?;
    ensure!(
        total_tokens > 0 && total_tokens <= config.maximum_batch_tokens,
        "invalid serving warmup shape"
    );
    let mut token_ids = Vec::with_capacity(total_tokens);
    let mut positions = Vec::with_capacity(total_tokens);
    let mut request_slots = Vec::with_capacity(total_tokens);
    let mut segment_offsets = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut segment_slots = Vec::with_capacity(config.maximum_request_slots);
    let mut output_rows = Vec::with_capacity(config.maximum_request_slots);
    segment_offsets.push(0u32);
    for slot in 0..decode_slots {
        cache.reserve(slot, 1)?;
        token_ids.push(engine.model.config().bos_token_id);
        positions.push(0u32);
        request_slots.push(u32::try_from(slot)?);
        segment_offsets.push(u32::try_from(token_ids.len())?);
        segment_slots.push(u32::try_from(slot)?);
        output_rows.push(u32::try_from(token_ids.len() - 1)?);
    }
    let prefill_slot = decode_slots;
    cache.reserve(prefill_slot, prefill_tokens)?;
    for position in 0..prefill_tokens {
        token_ids.push(if position == 0 {
            engine.model.config().bos_token_id
        } else {
            42
        });
        positions.push(u32::try_from(position)?);
        request_slots.push(u32::try_from(prefill_slot)?);
    }
    segment_offsets.push(u32::try_from(token_ids.len())?);
    segment_slots.push(u32::try_from(prefill_slot)?);
    output_rows.push(u32::try_from(token_ids.len() - 1)?);
    let logits = engine.model.forward_ragged_batch(
        &engine.runtime,
        cache,
        RaggedBatchInput {
            token_ids: &token_ids,
            positions: &positions,
            request_slots: &request_slots,
            segment_offsets: &segment_offsets,
            segment_slots: &segment_slots,
            output_rows: &output_rows,
            execution_phase: crate::precision::ExecutionPhase::MixedPrefillDecode,
        },
    )?;
    let sampled = ops::argmax_rows_bf16(&engine.runtime, &logits)?;
    engine.runtime.synchronize()?;
    drop(sampled);
    drop(logits);
    for slot in 0..config.maximum_request_slots {
        cache.release(&engine.runtime, slot)?;
    }
    if matches!(
        engine.prefill_precision_mode(),
        crate::precision::PrefillPrecisionMode::Mxfp8Mlp
            | crate::precision::PrefillPrecisionMode::Mxfp8All
    ) {
        // Pre-warm standard 128-aligned MXFP8 prefill shapes before /health becomes ready so
        // the first live request never pays inline cuBLASLt autotuning latency.
        for &warm_m in &[128usize, 256, 384, 512] {
            if warm_m > config.maximum_batch_tokens {
                continue;
            }
            cache.reserve(0, warm_m)?;
            let w_toks = vec![42u32; warm_m];
            let w_pos: Vec<u32> = (0..warm_m as u32).collect();
            let w_slots = vec![0u32; warm_m];
            engine.model.forward_ragged_batch_no_logits(
                &engine.runtime,
                cache,
                RaggedBatchInput {
                    token_ids: &w_toks,
                    positions: &w_pos,
                    request_slots: &w_slots,
                    segment_offsets: &[0, warm_m as u32],
                    segment_slots: &[0],
                    output_rows: &[(warm_m - 1) as u32],
                    execution_phase: crate::precision::ExecutionPhase::PurePrefill,
                },
            )?;
            engine.runtime.synchronize()?;
            cache.release(&engine.runtime, 0)?;
        }
    }
    if engine.model.decode_fp8_enabled() || engine.model.w4_enabled() {
        cache.reserve(0, 1)?;
        let logits = engine.model.forward_decode_batch(
            &engine.runtime,
            cache,
            &[engine.model.config().bos_token_id],
            &[0u32],
            &[0u32],
        )?;
        let sampled = ops::argmax_rows_bf16(&engine.runtime, &logits)?;
        engine.runtime.synchronize()?;
        drop(sampled);
        drop(logits);
        cache.release(&engine.runtime, 0)?;
    }
    engine.runtime.synchronize()?;
    let pool_finished = engine.runtime.bf16_pool_stats();
    let fp8_pool_finished = engine.runtime.fp8_pool_stats();
    let dropped = pool_finished
        .dropped_elements
        .saturating_sub(pool_started.dropped_elements);
    ensure!(
        dropped == 0,
        "BF16 temp arena dropped {dropped} elements during serving warmup"
    );
    let fp8_dropped = fp8_pool_finished
        .dropped_elements
        .saturating_sub(fp8_pool_started.dropped_elements);
    ensure!(
        fp8_dropped == 0,
        "FP8 temp arena dropped {fp8_dropped} elements during serving warmup"
    );
    eprintln!(
        "serving warmup: tokens={} output_rows={} bf16_pool_elements={} bf16_pool_misses={} fp8_pool_elements={} fp8_pool_misses={}",
        total_tokens,
        output_rows.len(),
        pool_finished.available_elements,
        pool_finished.misses.saturating_sub(pool_started.misses),
        fp8_pool_finished.available_elements,
        fp8_pool_finished
            .misses
            .saturating_sub(fp8_pool_started.misses),
    );
    Ok(())
}

fn finish_request(
    engine: &Engine,
    cache: &mut crate::model::BatchModelCache,
    slots: &mut RequestSlots,
    responses: &mut [ResponseState],
    slot: RequestSlotId,
    finish_reason: &'static str,
) -> Result<()> {
    let request = slots.get(slot)?;
    let state = &mut responses[slot.0 as usize];
    let generated_start = state.prompt_tokens;
    let generated = request.tokens()[generated_start..].to_vec();
    let ttft_ms = state
        .first_token_ready
        .map(|time| time.duration_since(state.arrived).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let tpot_mean = if state.inter_token_ms.is_empty() {
        None
    } else {
        Some(state.inter_token_ms.iter().sum::<f64>() / state.inter_token_ms.len() as f64)
    };
    let total_ms = state
        .last_token_ready
        .map(|time| time.duration_since(state.arrived).as_secs_f64() * 1000.0)
        .unwrap_or(ttft_ms);
    let metrics = GenerationMetrics {
        tokenization_ms: 0.0,
        queue_delay_ms: state
            .first_scheduled
            .map(|time| time.duration_since(state.arrived).as_secs_f64() * 1000.0)
            .unwrap_or(0.0),
        scheduler_cpu_ms: state.scheduler_cpu_ms,
        cache_allocation_cpu_ms: 0.0,
        cache_initialization_gpu_ms: 0.0,
        prefill_gpu_ms: state.prefill_step_ms,
        prefill_submit_cpu_ms: state.prefill_submit_cpu_ms,
        prefill_d2h_ms: state.prefill_d2h_ms,
        first_token_gpu_wait_and_sampling_ms: 0.0,
        ttft_ms,
        decode_gpu_ms: state.decode_step_ms,
        decode_submit_cpu_ms: state.decode_submit_cpu_ms,
        decode_d2h_ms: state.decode_d2h_ms,
        decode_total_ms: (total_ms - ttft_ms).max(0.0),
        tpot_mean_ms: tpot_mean,
        tpot_p50_ms: percentile(&state.inter_token_ms, 0.50),
        tpot_p95_ms: percentile(&state.inter_token_ms, 0.95),
        decode_tokens_per_second: tpot_mean.map(|value| 1000.0 / value),
        gpu_wait_and_sampling_total_ms: 0.0,
        bf16_pool_hits: state.bf16_pool_hits,
        bf16_pool_misses: state.bf16_pool_misses,
        fp8_pool_hits: state.fp8_pool_hits,
        fp8_pool_misses: state.fp8_pool_misses,
        decode_bf16_pool_hits: 0,
        decode_bf16_pool_misses: 0,
        decode_fp8_pool_hits: 0,
        decode_fp8_pool_misses: 0,
        bf16_pool_available_elements: engine.runtime.bf16_pool_stats().available_elements,
        bf16_pool_dropped_elements: engine.runtime.bf16_pool_stats().dropped_elements,
        fp8_pool_available_elements: engine.runtime.fp8_pool_stats().available_elements,
        fp8_pool_dropped_elements: engine.runtime.fp8_pool_stats().dropped_elements,
        bf16_pool_internal_fragment_elements: engine
            .runtime
            .bf16_pool_stats()
            .internal_fragment_elements,
        fp8_pool_internal_fragment_elements: engine
            .runtime
            .fp8_pool_stats()
            .internal_fragment_elements,
        detokenization_ms: 0.0,
        total_ms,
        speculative_draft_tokens: 0,
        speculative_accepted_tokens: 0,
    };
    if let Some(sender) = state.response.take() {
        let _ = sender.send(Ok(ServingCompletion {
            token_ids: generated,
            prompt_tokens: state.prompt_tokens,
            cached_prefix_tokens: state.cached_prefix_tokens,
            generated_tokens: state.generated_tokens,
            finish_reason,
            metrics,
        }));
    }
    state.grammar = None;
    drop(state.token_stream.take());
    cache.release(&engine.runtime, slot.0 as usize)?;
    slots.release(slot)?;
    Ok(())
}

fn percentile(samples: &[f64], quantile: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut values = samples.to_vec();
    values.sort_unstable_by(f64::total_cmp);
    values
        .get(((values.len() - 1) as f64 * quantile).round() as usize)
        .copied()
}

fn monotonic_us() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_micros()).unwrap_or(u64::MAX)
}

impl Engine {
    /// Continuous serving with page-granular radix prefix reuse and matching
    /// GPU-resident recurrent convolution checkpoints.
    pub fn run_continuous_owner_radix(
        self,
        config: ContinuousEngineConfig,
        receiver: mpsc::Receiver<PreparedRequest>,
        ready: std::sync::mpsc::SyncSender<()>,
    ) -> Result<ServingOwnerReport> {
        ensure!(
            config.maximum_request_slots > 0,
            "continuous engine needs request slots"
        );
        ensure!(
            config
                .maximum_request_slots
                .checked_add(config.scheduler.maximum_prefill_tokens)
                .is_some_and(|required| required <= config.maximum_batch_tokens),
            "maximum batch tokens cannot cover decode slots plus prefill chunk"
        );
        radix_owner::run_owner_radix(self, config, receiver, ready)
    }
}

#[cfg(test)]
mod tests {
    use super::AdmissionDiagnostics;

    #[test]
    fn admission_diagnostics_default_initializes_unit_regime_scales() {
        let snap = AdmissionDiagnostics::default().snapshot();
        assert_eq!(
            snap.regime_calibration.len(),
            crate::scheduler::DecodeRegime::COUNT + crate::scheduler::PrefillRegime::COUNT
        );
        for entry in &snap.regime_calibration {
            assert_eq!(entry.scale, 1.0);
            assert_eq!(entry.samples, 0);
            assert_eq!(entry.mean_abs_err_ms, None);
        }
    }
}
