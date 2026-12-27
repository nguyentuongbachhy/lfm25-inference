use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaEvent;
use half::bf16;

use crate::{
    config::Lfm2Config,
    cuda::{CudaRuntime, Fp8LinearConfig, Fp8ScaleMode},
    ops,
    precision::{ActivationQuantization, ActiveFp8Bank},
    tensor::{Shape, Tensor},
};

use super::{
    BatchLayerCache, BatchModelCache, Fp8LinearWeight, Lfm2Model, LinearWeight, OperatorWeights,
    RaggedBatchInput,
};

const CUDA_GRAPH_MIN_CONTEXT_TOKENS: usize = 128;
const CUDA_GRAPH_MAX_CONTEXT_TOKENS_EXCLUSIVE: usize = 4117;
const EXPANDED_GRAPH_MAX_CONTEXT_TOKENS_EXCLUSIVE: usize = 32_769;
const EXPANDED_GRAPH_MAX_BATCH: usize = 32;
const MAX_CACHED_DECODE_GRAPHS: usize = 64;
const MAX_DEFERRED_RETIRED_GRAPHS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecodeGraphBucket {
    MokOneKernel,
    Unsplit,
    Split4,
    Split8,
    Split16,
    Split32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DecodeGraphKey {
    runtime_id: u64,
    model_id: u64,
    cache_id: u64,
    fp8_generation: u64,
    w4_generation: u64,
    batch: usize,
    bucket: DecodeGraphBucket,
    fp8_bank: ActiveFp8Bank,
    w4_enabled: bool,
    kv_fp8: bool,
    logits_only: bool,
}

struct StreamCaptureGuard<'a> {
    stream: &'a std::sync::Arc<cudarc::driver::CudaStream>,
    active: bool,
}

impl<'a> StreamCaptureGuard<'a> {
    fn begin(stream: &'a std::sync::Arc<cudarc::driver::CudaStream>) -> Result<Self> {
        stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .context("failed to begin bounded CUDA Graph decode capture")?;
        Ok(Self {
            stream,
            active: true,
        })
    }

    fn end(mut self) -> Result<Option<cudarc::driver::CudaGraph>> {
        self.active = false;
        self.stream
            .end_capture(
                cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
            )
            .context("failed to end bounded CUDA Graph decode capture")
    }
}

impl Drop for StreamCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.stream.end_capture(
                cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
            );
        }
    }
}

struct DecodeGraphCache {
    enabled: bool,
    expanded: bool,
    clock: u64,
    graphs: HashMap<DecodeGraphKey, (cudarc::driver::CudaGraph, u64)>,
    retired: VecDeque<(CudaEvent, cudarc::driver::CudaGraph)>,
}

fn expanded_cuda_graphs_from_env() -> bool {
    std::env::var("LFM25_EXPANDED_CUDA_GRAPHS")
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true)
}

impl DecodeGraphCache {
    fn new(runtime: &CudaRuntime) -> Self {
        Self {
            enabled: runtime.graph_capture_compatible(),
            expanded: expanded_cuda_graphs_from_env(),
            clock: 0,
            graphs: HashMap::new(),
            retired: VecDeque::new(),
        }
    }

    fn reclaim_completed(&mut self) {
        while let Some((event, _)) = self.retired.front() {
            if event.is_complete() {
                self.retired.pop_front();
            } else {
                break;
            }
        }
    }

    fn get(&mut self, key: DecodeGraphKey) -> Option<&cudarc::driver::CudaGraph> {
        self.reclaim_completed();
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        self.graphs.get_mut(&key).map(|(graph, last_used)| {
            *last_used = tick;
            &*graph
        })
    }

    fn insert(
        &mut self,
        runtime: &CudaRuntime,
        key: DecodeGraphKey,
        graph: cudarc::driver::CudaGraph,
    ) {
        self.reclaim_completed();
        if self.graphs.len() >= MAX_CACHED_DECODE_GRAPHS
            && !self.graphs.contains_key(&key)
            && let Some(victim) = self
                .graphs
                .iter()
                .min_by_key(|(_, (_, last_used))| *last_used)
                .map(|(k, _)| *k)
            && let Some((evicted_graph, _)) = self.graphs.remove(&victim)
        {
            if let Ok(ev) = runtime.record_completion_event() {
                self.retired.push_back((ev, evicted_graph));
                if self.retired.len() > MAX_DEFERRED_RETIRED_GRAPHS
                    && let Some((oldest_ev, _)) = self.retired.pop_front()
                {
                    let _ = oldest_ev.synchronize();
                }
            } else {
                let _ = runtime.synchronize();
                drop(evicted_graph);
            }
        }
        self.clock = self.clock.saturating_add(1);
        self.graphs.insert(key, (graph, self.clock));
    }
}

/// Persistent fixed-address scratch for the single-token-per-segment serving
/// topology. All transformer layers reuse the same buffers sequentially; no
/// workspace is allocated per layer or per decode step. Selective FP8 sites
/// reuse one E4M3 activation scratch buffer across every linear projection.
/// Long-context low-batch attention reuses one bounded FP32 split-K workspace.
pub(crate) struct DecodeExecutor {
    maximum_tokens: usize,
    hidden: Tensor<bf16>,
    normalized: Tensor<bf16>,
    post_operator: Tensor<bf16>,
    operator_output: Tensor<bf16>,
    query: Tensor<bf16>,
    key: Tensor<bf16>,
    value: Tensor<bf16>,
    wide: Tensor<bf16>,
    activated: Tensor<bf16>,
    logits: Tensor<bf16>,
    fp8_input: Tensor<u8>,
    attention_splitk_partials: Tensor<f32>,
    pub(super) sampled: Tensor<u32>,
    splitk_attention_enabled: bool,
    cuda_graphs: DecodeGraphCache,
}

fn splitk_attention_enabled_from_env() -> bool {
    std::env::var("LFM25_SPLITK_ATTENTION")
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true)
}

fn linear_decode_prequantized_fp8_into(
    runtime: &CudaRuntime,
    input: &Tensor<u8>,
    fp8: &Fp8LinearWeight,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(
        input.rank() == 2,
        "persistent prequantized FP8 linear requires rank-2 input, got {:?}",
        input.dims()
    );
    ensure!(
        fp8.data.rank() == 2,
        "persistent prequantized FP8 weight must be rank 2"
    );
    let m = input.dims()[0];
    let k = input.dims()[1];
    let n = fp8.data.dims()[0];
    ensure!(m > 0 && k > 0 && n > 0, "persistent FP8 linear is empty");
    ensure!(
        fp8.data.dims()[1] == k,
        "persistent prequantized FP8 K mismatch: input K={k}, weight={:?}",
        fp8.data.dims()
    );
    output.set_logical_shape(Shape::new([m, n]))?;
    unsafe {
        runtime.blaslt().linear_fp8_scaled(
            input.storage(),
            fp8.data.storage(),
            output.storage_mut(),
            crate::cuda::Fp8LinearConfig {
                m,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: fp8.activation_scale.dequantize_multiplier
                    * fp8.weight_scale.dequantize_multiplier,
            },
        )?;
    }
    Ok(())
}

fn linear_decode_into(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    weight: &LinearWeight,
    fp8_bank: ActiveFp8Bank,
    w4_enabled: bool,
    fp8_input: &mut Tensor<u8>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    if w4_enabled && let Some(w4) = weight.w4_asym.as_ref() {
        return ops::linear_w4_asym_into(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
            output,
        );
    }
    let Some(fp8) = weight.fp8_for_bank(fp8_bank) else {
        if let Some(bf16_w) = weight.bf16.as_ref() {
            return ops::linear_bf16_into(runtime, input, bf16_w, output);
        }
        if let Some(w4) = weight.w4_asym.as_ref() {
            return ops::linear_w4_asym_into(
                runtime,
                input,
                &w4.packed,
                &w4.scale_zeros,
                w4.n,
                w4.k,
                w4.group_size,
                output,
            );
        }
        anyhow::bail!("LinearWeight has neither BF16 nor W4 storage in DecodeExecutor");
    };

    ensure!(
        input.rank() == 2,
        "persistent FP8 decode linear requires rank-2 input, got {:?}",
        input.dims()
    );
    ensure!(
        fp8.data.rank() == 2,
        "persistent FP8 decode weight must be rank 2"
    );
    let m = input.dims()[0];
    let k = input.dims()[1];
    let n = fp8.data.dims()[0];
    ensure!(
        m > 0 && k > 0 && n > 0,
        "persistent FP8 decode linear is empty"
    );
    ensure!(
        fp8.data.dims()[1] == k,
        "persistent FP8 decode K mismatch: input K={k}, weight={:?}",
        fp8.data.dims()
    );

    fp8_input.set_logical_shape(Shape::new([m, k]))?;
    output.set_logical_shape(Shape::new([m, n]))?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_e4m3(
            runtime.stream(),
            input.storage(),
            fp8_input.storage_mut(),
            input.numel(),
            fp8.activation_scale.quantize_multiplier,
        )?;
    }
    linear_decode_prequantized_fp8_into(runtime, fp8_input, fp8, output)
}

impl DecodeExecutor {
    pub(crate) fn required_bytes(config: &Lfm2Config, maximum_tokens: usize) -> Result<usize> {
        let hidden = config.hidden_size;
        let intermediate = config.effective_intermediate_size();
        let kv_width = config.num_key_value_heads * config.head_dim();
        let wide_width = (intermediate * 2).max(hidden * 3);
        let fp8_input_width = intermediate.max(hidden);
        let splitk_workspace = ops::splitk_workspace_elements(maximum_tokens)?;

        let bf16_cols = hidden
            .checked_mul(5)
            .and_then(|v| v.checked_add(kv_width * 2))
            .and_then(|v| v.checked_add(wide_width))
            .and_then(|v| v.checked_add(intermediate))
            .and_then(|v| v.checked_add(config.vocab_size))
            .context("decode executor bf16 workspace width overflow")?;
        let bf16_bytes = maximum_tokens
            .checked_mul(bf16_cols)
            .and_then(|v| v.checked_mul(std::mem::size_of::<bf16>()))
            .context("decode executor bf16 byte overflow")?;
        let fp8_bytes = maximum_tokens
            .checked_mul(fp8_input_width)
            .context("decode executor fp8 byte overflow")?;
        let splitk_bytes = splitk_workspace
            .checked_mul(std::mem::size_of::<f32>())
            .context("decode executor split-K byte overflow")?;
        let sampled_bytes = maximum_tokens
            .checked_mul(std::mem::size_of::<u32>())
            .context("decode executor sampled byte overflow")?;
        bf16_bytes
            .checked_add(fp8_bytes)
            .and_then(|v| v.checked_add(splitk_bytes))
            .and_then(|v| v.checked_add(sampled_bytes))
            .context("decode executor total byte overflow")
    }

    fn new(runtime: &CudaRuntime, config: &Lfm2Config, maximum_tokens: usize) -> Result<Self> {
        ensure!(
            maximum_tokens > 0,
            "decode executor requires token capacity"
        );
        let hidden = config.hidden_size;
        let intermediate = config.effective_intermediate_size();
        let kv_width = config.num_key_value_heads * config.head_dim();
        let wide_width = (intermediate * 2).max(hidden * 3);
        let fp8_input_width = intermediate.max(hidden);
        let splitk_workspace = ops::splitk_workspace_elements(maximum_tokens)?;

        Ok(Self {
            maximum_tokens,
            hidden: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, hidden]))?,
            normalized: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, hidden]))?,
            post_operator: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, hidden]))?,
            operator_output: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, hidden]))?,
            query: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, hidden]))?,
            key: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, kv_width]))?,
            value: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, kv_width]))?,
            wide: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, wide_width]))?,
            activated: runtime.alloc_uninit::<bf16>(Shape::new([maximum_tokens, intermediate]))?,
            logits: runtime
                .alloc_uninit::<bf16>(Shape::new([maximum_tokens, config.vocab_size]))?,
            fp8_input: runtime.alloc_fp8(Shape::new([maximum_tokens, fp8_input_width]))?,
            attention_splitk_partials: runtime
                .alloc_uninit::<f32>(Shape::new([splitk_workspace]))?,
            sampled: runtime.alloc_uninit::<u32>(Shape::new([maximum_tokens]))?,
            splitk_attention_enabled: splitk_attention_enabled_from_env(),
            cuda_graphs: DecodeGraphCache::new(runtime),
        })
    }

    #[inline]
    pub(super) fn eligible(&self, input: &RaggedBatchInput<'_>) -> bool {
        let tokens = input.token_ids.len();
        if tokens == 0 || tokens > self.maximum_tokens {
            return false;
        }
        if input.positions.len() != tokens
            || input.request_slots.len() != tokens
            || input.segment_slots.len() != tokens
            || input.segment_offsets.len() != tokens + 1
            || input.output_rows.len() != tokens
        {
            return false;
        }
        input
            .segment_offsets
            .iter()
            .enumerate()
            .all(|(index, &offset)| usize::try_from(offset).ok() == Some(index))
            && input
                .output_rows
                .iter()
                .enumerate()
                .all(|(index, &row)| usize::try_from(row).ok() == Some(index))
    }

    fn cuda_graph_key(
        &self,
        runtime: &CudaRuntime,
        model: &Lfm2Model,
        cache: &BatchModelCache,
        logits_only: bool,
    ) -> Option<DecodeGraphKey> {
        if !self.cuda_graphs.enabled || !self.splitk_attention_enabled {
            return None;
        }
        let metadata = &cache.gpu_batch;
        let num_tokens = metadata.token_ids().numel();
        let context_tokens = metadata.max_context_tokens();
        let page_size = cache.page_size.value();
        if page_size != 16 || context_tokens == 0 {
            return None;
        }
        if self.cuda_graphs.expanded {
            if num_tokens == 0
                || num_tokens > EXPANDED_GRAPH_MAX_BATCH
                || context_tokens >= EXPANDED_GRAPH_MAX_CONTEXT_TOKENS_EXCLUSIVE
            {
                return None;
            }
            let bucket = if !cache.kv_precision().is_fp8()
                && ops::should_use_mok_one_kernel(page_size, context_tokens, num_tokens)
            {
                DecodeGraphBucket::MokOneKernel
            } else {
                match ops::splitk_decode_splits(num_tokens, context_tokens, page_size) {
                    1 => DecodeGraphBucket::Unsplit,
                    4 => DecodeGraphBucket::Split4,
                    8 => DecodeGraphBucket::Split8,
                    16 => DecodeGraphBucket::Split16,
                    32 => DecodeGraphBucket::Split32,
                    _ => return None,
                }
            };
            let precision = model.resolve_step_precision(cache.execution_phase, num_tokens);
            let fp8_bank = if precision.activation_quantization
                == ActivationQuantization::StaticTensorwideE4M3
            {
                precision.fp8_bank
            } else {
                ActiveFp8Bank::None
            };
            return Some(DecodeGraphKey {
                runtime_id: runtime.id(),
                model_id: model.id,
                cache_id: cache.id,
                fp8_generation: model.fp8_generation,
                w4_generation: model.w4_generation,
                batch: num_tokens,
                bucket,
                fp8_bank,
                w4_enabled: precision.w4_enabled,
                kv_fp8: cache.kv_precision().is_fp8(),
                logits_only,
            });
        }

        if logits_only
            || num_tokens != 1
            || !(CUDA_GRAPH_MIN_CONTEXT_TOKENS..CUDA_GRAPH_MAX_CONTEXT_TOKENS_EXCLUSIVE)
                .contains(&context_tokens)
            || (!cache.kv_precision().is_fp8()
                && ops::should_use_mok_one_kernel(page_size, context_tokens, num_tokens))
        {
            return None;
        }
        let bucket = match ops::splitk_decode_splits(num_tokens, context_tokens, page_size) {
            1 => DecodeGraphBucket::Unsplit,
            4 => DecodeGraphBucket::Split4,
            8 => DecodeGraphBucket::Split8,
            16 => DecodeGraphBucket::Split16,
            32 => DecodeGraphBucket::Split32,
            _ => return None,
        };
        let precision = model.resolve_step_precision(cache.execution_phase, num_tokens);
        let fp8_bank =
            if precision.activation_quantization == ActivationQuantization::StaticTensorwideE4M3 {
                precision.fp8_bank
            } else {
                ActiveFp8Bank::None
            };
        Some(DecodeGraphKey {
            runtime_id: runtime.id(),
            model_id: model.id,
            cache_id: cache.id,
            fp8_generation: model.fp8_generation,
            w4_generation: model.w4_generation,
            batch: 1,
            bucket,
            fp8_bank,
            w4_enabled: precision.w4_enabled,
            kv_fp8: cache.kv_precision().is_fp8(),
            logits_only: false,
        })
    }

    /// Pre-tunes every active unique BF16 and FP8 `(batch, N, K)` cuBLASLt plan
    /// on `DecodeExecutor`'s own scratch buffers right before CUDA Graph capture.
    /// This ensures captured CUDA Graphs permanently use the SM120-optimal cuBLASLt
    /// algorithm (fixing untuned heuristic #0 collapses such as `attn_kv 512x2048`
    /// at `M=16/32`) without touching KV cache or ShortConv state.
    fn pre_tune_for_capture(
        &mut self,
        model: &Lfm2Model,
        runtime: &CudaRuntime,
        batch: usize,
        fp8_bank: ActiveFp8Bank,
        w4_enabled: bool,
    ) -> Result<()> {
        let mut seen_bf16: HashSet<(usize, usize)> = HashSet::new();
        let mut seen_fp8: HashSet<(usize, usize)> = HashSet::new();

        let mut tune_weight = |weight: &LinearWeight,
                               input_bf16: &Tensor<bf16>,
                               input_fp8: &Tensor<u8>,
                               out_buf: &mut Tensor<bf16>|
         -> Result<()> {
            if w4_enabled && weight.w4_asym.is_some() {
                return Ok(());
            }
            if let Some(fp8) = weight.fp8_for_bank(fp8_bank) {
                if seen_fp8.insert((weight.n, weight.k)) {
                    unsafe {
                        runtime.blaslt().tune_linear_fp8(
                            input_fp8.storage(),
                            fp8.data.storage(),
                            out_buf.storage_mut(),
                            Fp8LinearConfig {
                                m: batch,
                                n: weight.n,
                                k: weight.k,
                                scale_mode: Fp8ScaleMode::Tensorwide,
                                output_scale: fp8.activation_scale.dequantize_multiplier
                                    * fp8.weight_scale.dequantize_multiplier,
                            },
                        )?;
                    }
                }
            } else if let Some(bf16_w) = weight.bf16.as_ref()
                && seen_bf16.insert((weight.n, weight.k))
            {
                unsafe {
                    runtime.blaslt().tune_linear_bf16(
                        input_bf16.storage(),
                        bf16_w.storage(),
                        out_buf.storage_mut(),
                        batch,
                        weight.n,
                        weight.k,
                    )?;
                }
            }
            Ok(())
        };

        for layer in &model.weights.layers {
            match &layer.operator {
                OperatorWeights::Conv(conv) => {
                    tune_weight(
                        &conv.input,
                        &self.normalized,
                        &self.fp8_input,
                        &mut self.wide,
                    )?;
                    tune_weight(
                        &conv.output,
                        &self.post_operator,
                        &self.fp8_input,
                        &mut self.operator_output,
                    )?;
                }
                OperatorWeights::Attention(attn) => {
                    tune_weight(
                        &attn.query,
                        &self.normalized,
                        &self.fp8_input,
                        &mut self.query,
                    )?;
                    tune_weight(&attn.key, &self.normalized, &self.fp8_input, &mut self.key)?;
                    tune_weight(
                        &attn.value,
                        &self.normalized,
                        &self.fp8_input,
                        &mut self.value,
                    )?;
                    tune_weight(
                        &attn.output,
                        &self.post_operator,
                        &self.fp8_input,
                        &mut self.operator_output,
                    )?;
                }
            }
            tune_weight(
                &layer.feed_forward.gate_up,
                &self.normalized,
                &self.fp8_input,
                &mut self.wide,
            )?;
            tune_weight(
                &layer.feed_forward.down,
                &self.activated,
                &self.fp8_input,
                &mut self.operator_output,
            )?;
        }
        // LM head
        let vocab = model.weights.embedding.dims()[0];
        let hidden = model.weights.embedding.dims()[1];
        if !(w4_enabled && model.weights.lm_head_w4_asym.is_some()) {
            if let Some(fp8) = model.weights.lm_head_fp8_for_bank(fp8_bank) {
                if seen_fp8.insert((vocab, hidden)) {
                    unsafe {
                        runtime.blaslt().tune_linear_fp8(
                            self.fp8_input.storage(),
                            fp8.data.storage(),
                            self.logits.storage_mut(),
                            Fp8LinearConfig {
                                m: batch,
                                n: vocab,
                                k: hidden,
                                scale_mode: Fp8ScaleMode::Tensorwide,
                                output_scale: fp8.activation_scale.dequantize_multiplier
                                    * fp8.weight_scale.dequantize_multiplier,
                            },
                        )?;
                    }
                }
            } else if seen_bf16.insert((vocab, hidden)) {
                unsafe {
                    runtime.blaslt().tune_linear_bf16(
                        self.normalized.storage(),
                        model.weights.embedding.storage(),
                        self.logits.storage_mut(),
                        batch,
                        vocab,
                        hidden,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn forward_prepared_dispatch(
        &mut self,
        model: &Lfm2Model,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<()> {
        let Some(key) = self.cuda_graph_key(runtime, model, cache, false) else {
            return self.forward_prepared(model, runtime, cache);
        };

        self.sampled.set_logical_shape(Shape::new([key.batch]))?;
        if let Some(graph) = self.cuda_graphs.get(key) {
            graph
                .launch()
                .context("bounded CUDA Graph decode replay failed")?;
            return Ok(());
        }

        self.pre_tune_for_capture(model, runtime, key.batch, key.fp8_bank, key.w4_enabled)?;
        runtime.synchronize()?;
        let capture_and_upload = (|| -> Result<cudarc::driver::CudaGraph> {
            let guard = StreamCaptureGuard::begin(runtime.stream())?;
            let capture_result = self.forward_prepared(model, runtime, cache);
            let ended = guard.end();
            capture_result?;
            let graph = ended?.context("bounded CUDA Graph decode capture returned no graph")?;
            graph
                .upload()
                .context("failed to upload bounded CUDA Graph decode")?;
            Ok(graph)
        })();

        let graph = match capture_and_upload {
            Ok(graph) => graph,
            Err(err) => {
                eprintln!(
                    "warning: CUDA Graph capture/upload failed ({err:#}); disabling graphs for executor and falling back to eager decode"
                );
                self.cuda_graphs.enabled = false;
                return self.forward_prepared(model, runtime, cache);
            }
        };

        runtime.synchronize()?;
        graph
            .launch()
            .context("failed to execute newly captured CUDA Graph decode")?;
        self.cuda_graphs.insert(runtime, key, graph);
        Ok(())
    }

    fn forward_prepared_logits_dispatch(
        &mut self,
        model: &Lfm2Model,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<()> {
        let Some(key) = self.cuda_graph_key(runtime, model, cache, true) else {
            return self.forward_prepared_logits_only(model, runtime, cache);
        };

        self.logits
            .set_logical_shape(Shape::new([key.batch, model.config.vocab_size]))?;
        self.sampled.set_logical_shape(Shape::new([key.batch]))?;
        if let Some(graph) = self.cuda_graphs.get(key) {
            graph
                .launch()
                .context("bounded CUDA Graph logits-only decode replay failed")?;
            return Ok(());
        }

        self.pre_tune_for_capture(model, runtime, key.batch, key.fp8_bank, key.w4_enabled)?;
        runtime.synchronize()?;
        let capture_and_upload = (|| -> Result<cudarc::driver::CudaGraph> {
            let guard = StreamCaptureGuard::begin(runtime.stream())?;
            let capture_result = self.forward_prepared_logits_only(model, runtime, cache);
            let ended = guard.end();
            capture_result?;
            let graph =
                ended?.context("bounded CUDA Graph logits-only capture returned no graph")?;
            graph
                .upload()
                .context("failed to upload bounded CUDA Graph logits-only decode")?;
            Ok(graph)
        })();

        let graph = match capture_and_upload {
            Ok(graph) => graph,
            Err(err) => {
                eprintln!(
                    "warning: CUDA Graph logits-only capture/upload failed ({err:#}); falling back to eager decode"
                );
                self.cuda_graphs.enabled = false;
                return self.forward_prepared_logits_only(model, runtime, cache);
            }
        };

        runtime.synchronize()?;
        graph
            .launch()
            .context("failed to execute newly captured CUDA Graph logits-only decode")?;
        self.cuda_graphs.insert(runtime, key, graph);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn set_cuda_graphs_enabled_for_test(&mut self, enabled: bool) {
        self.cuda_graphs.enabled = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_expanded_cuda_graphs_for_test(&mut self, expanded: bool) {
        self.cuda_graphs.expanded = expanded;
    }

    pub(super) fn forward_prepared(
        &mut self,
        model: &Lfm2Model,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<()> {
        self.forward_prepared_logits_only(model, runtime, cache)?;
        ops::argmax_rows_bf16_into(runtime, &self.logits, &mut self.sampled)
    }

    fn forward_prepared_logits_only(
        &mut self,
        model: &Lfm2Model,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<()> {
        let BatchModelCache {
            layers,
            gpu_batch,
            execution_phase,
            ..
        } = cache;
        let metadata = &*gpu_batch;
        let num_tokens = metadata.token_ids().numel();
        ensure!(
            num_tokens > 0 && num_tokens <= self.maximum_tokens,
            "decode executor token count exceeds workspace"
        );
        let precision = model.resolve_step_precision(*execution_phase, num_tokens);
        // DecodeExecutor uses static calibrated tensorwide FP8 scales; fall back to exact BF16
        // if a non-decode batch resolved DynamicTensorwideE4M3 or DynamicMxfp8Block32.
        let fp8_bank =
            if precision.activation_quantization == ActivationQuantization::StaticTensorwideE4M3 {
                precision.fp8_bank
            } else {
                ActiveFp8Bank::None
            };
        let w4_enabled = precision.w4_enabled;
        let splitk_attention_enabled = self.splitk_attention_enabled;

        let Self {
            hidden,
            normalized,
            post_operator,
            operator_output,
            query,
            key,
            value,
            wide,
            activated,
            logits,
            fp8_input,
            attention_splitk_partials,
            sampled,
            ..
        } = self;

        ops::embedding_bf16_into(
            runtime,
            metadata.token_ids(),
            &model.weights.embedding,
            hidden,
        )?;
        ops::rms_norm_bf16_into(
            runtime,
            hidden,
            &model.weights.layers[0].operator_norm,
            model.config.norm_eps,
            normalized,
        )?;

        for (layer, layer_cache) in layers.iter_mut().enumerate() {
            let weights = &model.weights.layers[layer];
            match (&weights.operator, layer_cache) {
                (OperatorWeights::Conv(conv), BatchLayerCache::Conv(states)) => {
                    linear_decode_into(
                        runtime,
                        normalized,
                        &conv.input,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        wide,
                    )?;
                    ops::short_conv_segmented_lfm2_bf16_into(
                        runtime,
                        wide,
                        &conv.convolution,
                        states,
                        metadata.segment_offsets(),
                        metadata.segment_slots(),
                        post_operator,
                    )?;
                    linear_decode_into(
                        runtime,
                        post_operator,
                        &conv.output,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        operator_output,
                    )?;
                }
                (OperatorWeights::Attention(attention), BatchLayerCache::Attention(arena)) => {
                    linear_decode_into(
                        runtime,
                        normalized,
                        &attention.query,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        query,
                    )?;
                    query.set_logical_shape(Shape::new([num_tokens, 32, 64]))?;
                    linear_decode_into(
                        runtime,
                        normalized,
                        &attention.key,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        key,
                    )?;
                    key.set_logical_shape(Shape::new([num_tokens, 8, 64]))?;
                    linear_decode_into(
                        runtime,
                        normalized,
                        &attention.value,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        value,
                    )?;
                    value.set_logical_shape(Shape::new([num_tokens, 8, 64]))?;

                    if !arena.precision().is_fp8()
                        && ops::should_use_mok_one_kernel(
                            arena.page_size().value(),
                            metadata.max_context_tokens(),
                            num_tokens,
                        )
                    {
                        ops::fused_ragged_paged_attention_decode_lfm2_bf16_into(
                            runtime,
                            ops::FusedRaggedAttentionInput {
                                attention: ops::FusedAttentionInput {
                                    query_raw: query,
                                    key_raw: key,
                                    value_raw: value,
                                    query_norm: &attention.query_norm,
                                    key_norm: &attention.key_norm,
                                    inv_freq: &model.inv_freq,
                                    position_ids: metadata.positions(),
                                    slot_mapping: metadata.physical_slots(),
                                    eps: model.config.norm_eps,
                                },
                                arena,
                                block_tables: metadata.block_tables(),
                                block_table_stride: metadata.block_table_stride(),
                                request_slots: metadata.request_slots(),
                            },
                            post_operator,
                        )?;
                    } else {
                        ops::qk_norm_rope_kv_write_arena_decode_bf16(
                            runtime,
                            ops::QkPostprocessInput {
                                query,
                                key,
                                value,
                                query_norm: &attention.query_norm,
                                key_norm: &attention.key_norm,
                                inv_freq: &model.inv_freq,
                                position_ids: metadata.positions(),
                                slot_mapping: metadata.physical_slots(),
                                eps: model.config.norm_eps,
                            },
                            arena,
                        )?;
                        let input = ops::FastRaggedAttentionInput {
                            query,
                            arena,
                            block_tables: metadata.block_tables(),
                            block_table_stride: metadata.block_table_stride(),
                            request_slots: metadata.request_slots(),
                            position_ids: metadata.positions(),
                        };
                        let splits = if splitk_attention_enabled {
                            ops::splitk_decode_splits(
                                num_tokens,
                                metadata.max_context_tokens(),
                                arena.page_size().value(),
                            )
                        } else {
                            1
                        };
                        if splits > 1 {
                            ops::paged_ragged_attention_splitk_lfm2_bf16_into(
                                runtime,
                                input,
                                attention_splitk_partials,
                                splits,
                                post_operator,
                            )?;
                        } else {
                            ops::paged_ragged_attention_fast_lfm2_bf16_into(
                                runtime,
                                input,
                                post_operator,
                            )?;
                        }
                    }
                    post_operator
                        .set_logical_shape(Shape::new([num_tokens, model.config.hidden_size]))?;
                    linear_decode_into(
                        runtime,
                        post_operator,
                        &attention.output,
                        fp8_bank,
                        w4_enabled,
                        fp8_input,
                        operator_output,
                    )?;
                }
                _ => anyhow::bail!("model/batch cache layer type mismatch at layer {layer}"),
            }

            ops::residual_rms_norm_bf16_into(
                runtime,
                hidden,
                operator_output,
                &weights.ffn_norm,
                model.config.norm_eps,
                post_operator,
                normalized,
            )?;

            linear_decode_into(
                runtime,
                normalized,
                &weights.feed_forward.gate_up,
                fp8_bank,
                w4_enabled,
                fp8_input,
                wide,
            )?;
            if w4_enabled && let Some(w4) = weights.feed_forward.down.w4_asym.as_ref() {
                ops::silu_mul_packed_bf16_into(runtime, wide, activated)?;
                ops::linear_w4_asym_into(
                    runtime,
                    activated,
                    &w4.packed,
                    &w4.scale_zeros,
                    w4.n,
                    w4.k,
                    w4.group_size,
                    operator_output,
                )?;
            } else if let Some(fp8) = weights.feed_forward.down.fp8_for_bank(fp8_bank) {
                ops::silu_mul_packed_bf16_to_e4m3_into(
                    runtime,
                    wide,
                    fp8_input,
                    fp8.activation_scale.quantize_multiplier,
                )?;
                linear_decode_prequantized_fp8_into(runtime, fp8_input, fp8, operator_output)?;
            } else {
                ops::silu_mul_packed_bf16_into(runtime, wide, activated)?;
                linear_decode_into(
                    runtime,
                    activated,
                    &weights.feed_forward.down,
                    ActiveFp8Bank::None,
                    w4_enabled,
                    fp8_input,
                    operator_output,
                )?;
            }

            let next_norm = if layer + 1 < model.config.num_hidden_layers {
                &model.weights.layers[layer + 1].operator_norm
            } else {
                &model.weights.final_norm
            };
            ops::residual_rms_norm_bf16_into(
                runtime,
                post_operator,
                operator_output,
                next_norm,
                model.config.norm_eps,
                hidden,
                normalized,
            )?;
        }

        // Pure decode has exactly one output row per token, in row order, so
        // the gather stage used by ragged prefill is unnecessary here.
        if w4_enabled && let Some(w4) = model.weights.lm_head_w4_asym.as_ref() {
            ops::linear_w4_asym_into(
                runtime,
                normalized,
                &w4.packed,
                &w4.scale_zeros,
                w4.n,
                w4.k,
                w4.group_size,
                logits,
            )?;
        } else if let Some(fp8) = model.weights.lm_head_fp8_for_bank(fp8_bank) {
            ensure!(
                fp8.data.dims() == model.weights.embedding.dims(),
                "FP8 LM head shape must match tied embedding"
            );
            fp8_input.set_logical_shape(Shape::new([num_tokens, model.config.hidden_size]))?;
            logits.set_logical_shape(Shape::new([num_tokens, model.config.vocab_size]))?;
            unsafe {
                runtime.kernels().fp8_quantize().launch_bf16_e4m3(
                    runtime.stream(),
                    normalized.storage(),
                    fp8_input.storage_mut(),
                    normalized.numel(),
                    fp8.activation_scale.quantize_multiplier,
                )?;
            }
            linear_decode_prequantized_fp8_into(runtime, fp8_input, fp8, logits)?;
        } else {
            ops::linear_bf16_into(runtime, normalized, &model.weights.embedding, logits)?;
        }
        let _ = sampled;
        Ok(())
    }
}

impl Lfm2Model {
    fn prepare_decode_executor_fp8(
        &self,
        runtime: &CudaRuntime,
        maximum_batch: usize,
    ) -> Result<()> {
        if !self.decode_fp8_enabled {
            return Ok(());
        }
        for batch in 1..=maximum_batch {
            for layer in &self.weights.layers {
                for weight in [&layer.feed_forward.gate_up, &layer.feed_forward.down] {
                    if weight.decode_fp8.is_some() {
                        runtime.blaslt().prepare_linear_fp8(
                            batch,
                            weight.dims()[0],
                            weight.dims()[1],
                            Fp8ScaleMode::Tensorwide,
                        )?;
                    }
                }
                match &layer.operator {
                    OperatorWeights::Conv(conv) => {
                        for weight in [&conv.input, &conv.output] {
                            if weight.decode_fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.dims()[0],
                                    weight.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                    OperatorWeights::Attention(attention) => {
                        for weight in [
                            &attention.query,
                            &attention.key,
                            &attention.value,
                            &attention.output,
                        ] {
                            if weight.decode_fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.dims()[0],
                                    weight.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                }
            }
            if self.weights.lm_head_decode_fp8.is_some() {
                runtime.blaslt().prepare_linear_fp8(
                    batch,
                    self.weights.embedding.dims()[0],
                    self.weights.embedding.dims()[1],
                    Fp8ScaleMode::Tensorwide,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn new_decode_executor(
        &self,
        runtime: &CudaRuntime,
        maximum_tokens: usize,
    ) -> Result<DecodeExecutor> {
        self.prepare_decode_executor_fp8(runtime, maximum_tokens)?;
        DecodeExecutor::new(runtime, &self.config, maximum_tokens)
    }

    pub(crate) fn try_forward_ragged_decode<'a>(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        executor: &'a mut DecodeExecutor,
        input: &RaggedBatchInput<'_>,
    ) -> Result<Option<&'a Tensor<u32>>> {
        if !executor.eligible(input) {
            return Ok(None);
        }
        cache.prepare_ragged(runtime, input)?;
        executor.forward_prepared_dispatch(self, runtime, cache)?;
        Ok(Some(&executor.sampled))
    }

    pub(crate) fn try_forward_ragged_decode_logits<'a>(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        executor: &'a mut DecodeExecutor,
        input: &RaggedBatchInput<'_>,
    ) -> Result<Option<(&'a mut Tensor<bf16>, &'a mut Tensor<u32>)>> {
        if !executor.eligible(input) {
            return Ok(None);
        }
        cache.prepare_ragged(runtime, input)?;
        executor.forward_prepared_logits_dispatch(self, runtime, cache)?;
        Ok(Some((&mut executor.logits, &mut executor.sampled)))
    }
}
