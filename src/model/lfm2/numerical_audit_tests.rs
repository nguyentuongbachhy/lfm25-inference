use super::*;
use crate::cache::KvPageSize;
use std::path::PathBuf;


    fn max_abs_diff_bf16(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn m14_speculative_layerwise_differential_trace_bf16() -> Result<()> {
        let model_dir = PathBuf::from("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, &model_dir)?;
        let prompt: Vec<u32> = (100..132).collect();
        let verify_tokens: [u32; 4] = [200, 201, 202, 203];

        // Prefill two identical caches with the same prompt.
        let mut cache_m1 = ModelCache::new(&runtime, model.config(), 128, KvPageSize::P16)?;
        let mut cache_m4 = ModelCache::new(&runtime, model.config(), 128, KvPageSize::P16)?;
        let _ = model.forward_logits(&runtime, &mut cache_m1, &prompt)?;
        let _ = model.forward_logits(&runtime, &mut cache_m4, &prompt)?;

        // 1. Compare M=4 `forward_logits_speculative` vs 4 sequential M=1 `forward_logits` calls on BF16!
        let mut ref_rows_logits: Vec<Vec<bf16>> = Vec::with_capacity(4);
        let mut ref_conv_after_1: Vec<(usize, Vec<u16>)> = Vec::new();
        for (idx, &tok) in verify_tokens.iter().enumerate() {
            let logits = model.forward_logits(&runtime, &mut cache_m1, &[tok])?;
            ref_rows_logits.push(runtime.download(&logits)?);
            if idx == 0 {
                for (l, layer_cache) in cache_m1.layers.iter().enumerate() {
                    if let LayerCache::Conv(state) = layer_cache {
                        let bits = runtime
                            .download(state)?
                            .into_iter()
                            .map(bf16::to_bits)
                            .collect();
                        ref_conv_after_1.push((l, bits));
                    }
                }
            }
        }

        let (spec_logits_t, ckpt) =
            model.forward_logits_speculative(&runtime, &mut cache_m4, &verify_tokens)?;
        let spec_logits_all = runtime.download(&spec_logits_t)?;
        let vocab = model.config().vocab_size;

        for pos in 0..4 {
            let spec_row = &spec_logits_all[pos * vocab..(pos + 1) * vocab];
            let ref_row = &ref_rows_logits[pos];
            let diff = max_abs_diff_bf16(spec_row, ref_row);
            let mut ref_top: Vec<(usize, f32)> = ref_row
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.to_f32()))
                .collect();
            ref_top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut spec_top: Vec<(usize, f32)> = spec_row
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.to_f32()))
                .collect();
            spec_top.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!(
                "M14_BF16_SPEC pos={pos} max_abs_logit_diff={diff:.6} ref_top1=({},{:.4}) spec_top1=({},{:.4}) ref_margin={:.4} agree={}",
                ref_top[0].0,
                ref_top[0].1,
                spec_top[0].0,
                spec_top[0].1,
                ref_top[0].1 - ref_top[1].1,
                ref_top[0].0 == spec_top[0].0,
            );
        }

        // 2. Test rollback_speculative conv state bit-equality after accepting 0 draft tokens (valid=1)!
        model.rollback_speculative(&runtime, &mut cache_m4, ckpt, 0)?;
        assert_eq!(cache_m4.sequence_length, prompt.len() + 1);
        for (l, ref_bits) in &ref_conv_after_1 {
            if let LayerCache::Conv(state) = &cache_m4.layers[*l] {
                let got_bits: Vec<u16> = runtime
                    .download(state)?
                    .into_iter()
                    .map(bf16::to_bits)
                    .collect();
                let bit_mismatches = got_bits
                    .iter()
                    .zip(ref_bits.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                let max_d = max_abs_diff_bf16(
                    &got_bits
                        .iter()
                        .copied()
                        .map(bf16::from_bits)
                        .collect::<Vec<_>>(),
                    &ref_bits
                        .iter()
                        .copied()
                        .map(bf16::from_bits)
                        .collect::<Vec<_>>(),
                );
                if bit_mismatches > 0 {
                    eprintln!(
                        "M14_CONV_ROLLBACK_DIFF layer={l} bit_mismatches={bit_mismatches}/{} max_abs_diff={max_d:.6}",
                        ref_bits.len()
                    );
                }
            }
        }

        // 3. Isolate Layer-0 GEMM (M=4 vs M=1) directly to prove whether cuBLASLt BF16 GEMM itself differs!
        let emb_m4 = ops::embedding_bf16(
            &runtime,
            &runtime.upload(&verify_tokens, Shape::new([4]))?,
            &model.weights.embedding,
        )?;
        let norm_m4 = ops::rms_norm_bf16(
            &runtime,
            &emb_m4,
            &model.weights.layers[0].operator_norm,
            model.config().norm_eps,
        )?;
        let emb_m1 = ops::embedding_bf16(
            &runtime,
            &runtime.upload(&[verify_tokens[0]], Shape::new([1]))?,
            &model.weights.embedding,
        )?;
        let norm_m1 = ops::rms_norm_bf16(
            &runtime,
            &emb_m1,
            &model.weights.layers[0].operator_norm,
            model.config().norm_eps,
        )?;
        let norm_m4_host = runtime.download(&norm_m4)?;
        let norm_m1_host = runtime.download(&norm_m1)?;
        let h = model.config().hidden_size;
        let rms_diff = max_abs_diff_bf16(&norm_m4_host[..h], &norm_m1_host);

        let OperatorWeights::Conv(conv0) = &model.weights.layers[0].operator else {
            anyhow::bail!("expected layer 0 to be conv");
        };
        let proj_m4 = ops::linear_bf16(&runtime, &norm_m4, &conv0.input.bf16)?;
        let proj_m1 = ops::linear_bf16(&runtime, &norm_m1, &conv0.input.bf16)?;
        let proj_m4_host = runtime.download(&proj_m4)?;
        let proj_m1_host = runtime.download(&proj_m1)?;
        let out_dim = conv0.input.bf16.dims()[0];
        let gemm_diff = max_abs_diff_bf16(&proj_m4_host[..out_dim], &proj_m1_host);
        let gemm_bit_diff = proj_m4_host[..out_dim]
            .iter()
            .zip(proj_m1_host.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "M14_LAYER0_ISOLATION rms_diff={rms_diff:.6} linear_bf16_m4_vs_m1_max_diff={gemm_diff:.6} bit_mismatches={gemm_bit_diff}/{out_dim}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M20 FP8 KV held-out numerical and long-context retrieval gate"]
    fn m20_fp8_kv_heldout_numerical_and_long_context_retrieval_gate() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        let heldout_texts = [
            "In distributed systems, consensus protocols like Raft separate leader election from log replication so fault tolerance remains analyzable under network partitions and crash-recovery failures.",
            "fn binary_search(nums: &[i32], target: i32) -> Option<usize> { let (mut lo, mut hi) = (0, nums.len()); while lo < hi { let mid = lo + (hi - lo) / 2; if nums[mid] < target { lo = mid + 1; } else { hi = mid; } } (lo < nums.len() && nums[lo] == target).then_some(lo) }",
            "By Noether's theorem, every differentiable symmetry of the action of a physical system has a corresponding conservation law: time translation invariance implies energy conservation, and spatial translation invariance implies momentum conservation.",
            "Hà Nội là thủ đô của Việt Nam, nổi tiếng với Hồ Hoàn Kiếm, Văn Miếu - Quốc Tử Giám và ẩm thực truyền thống phong phú qua nhiều thế kỷ lịch sử.",
            "{\"service\":\"inference-engine\",\"metrics\":{\"ttft_ms\":17.4,\"tpot_ms\":5.8,\"kv_precision\":\"fp8_e4m3\",\"evicted_pages\":1764,\"status\":\"healthy\"}}",
        ];

        fn log_softmax_and_topk(logits: &[bf16]) -> (Vec<f64>, usize, [usize; 5], bool) {
            let mut max_v = f64::NEG_INFINITY;
            let mut any_nonfinite = false;
            for &x in logits {
                let f = f64::from(x.to_f32());
                if !f.is_finite() {
                    any_nonfinite = true;
                } else if f > max_v {
                    max_v = f;
                }
            }
            let mut sum_exp = 0.0f64;
            for &x in logits {
                sum_exp += (f64::from(x.to_f32()) - max_v).exp();
            }
            let log_z = max_v + sum_exp.ln();
            let mut log_probs = Vec::with_capacity(logits.len());
            let mut top5: [(usize, f64); 5] = [(0, f64::NEG_INFINITY); 5];
            for (idx, &x) in logits.iter().enumerate() {
                let lp = f64::from(x.to_f32()) - log_z;
                log_probs.push(lp);
                if lp > top5[4].1 {
                    top5[4] = (idx, lp);
                    for j in (0..4).rev() {
                        if top5[j + 1].1 > top5[j].1 {
                            top5.swap(j, j + 1);
                        }
                    }
                }
            }
            (
                log_probs,
                top5[0].0,
                [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0],
                any_nonfinite,
            )
        }

        let mut total_eval_tokens = 0usize;
        let mut nll_bf16 = 0.0f64;
        let mut nll_fp8 = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut top1_matches = 0usize;
        let mut top5_matches = 0usize;
        let mut non_finite_count = 0usize;

        for text in &heldout_texts {
            let enc = tokenizer
                .encode(*text, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
            let ids = enc.get_ids();
            ensure!(ids.len() >= 16, "held-out sequence too short");
            // Prefill prefix of half the sequence, then step token-by-token through the rest
            // so EVERY evaluated token actively reads from cached BF16 vs FP8 E4M3 KV pages!
            let split = (ids.len() / 2).max(8);
            let mut cache_bf16 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Bf16,
            )?;
            let mut cache_fp8 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Fp8E4M3,
            )?;

            let mut logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &ids[..split])?;
            let mut logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &ids[..split])?;

            for pos in split..ids.len() {
                let target = ids[pos] as usize;
                let lb = runtime.download(&logits_bf16)?;
                let lf = runtime.download(&logits_fp8)?;
                let (lp_b, top1_b, top5_b, nf_b) = log_softmax_and_topk(&lb);
                let (lp_f, top1_f, top5_f, nf_f) = log_softmax_and_topk(&lf);
                if nf_b || nf_f {
                    non_finite_count += 1;
                }
                nll_bf16 += -lp_b[target];
                nll_fp8 += -lp_f[target];
                let kl: f64 = lp_b
                    .iter()
                    .zip(&lp_f)
                    .map(|(&pb, &pf)| pb.exp() * (pb - pf))
                    .sum();
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                if top1_b == top1_f {
                    top1_matches += 1;
                }
                if top5_b.contains(&top1_f) || top5_f.contains(&top1_b) {
                    top5_matches += 1;
                }
                total_eval_tokens += 1;

                if pos + 1 < ids.len() {
                    logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &[ids[pos]])?;
                    logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &[ids[pos]])?;
                }
            }
        }

        let mean_nll_bf16 = nll_bf16 / total_eval_tokens as f64;
        let mean_nll_fp8 = nll_fp8 / total_eval_tokens as f64;
        let nll_delta = mean_nll_fp8 - mean_nll_bf16;
        let ppl_bf16 = mean_nll_bf16.exp();
        let ppl_fp8 = mean_nll_fp8.exp();
        let ppl_delta_pct = 100.0 * (ppl_fp8 - ppl_bf16) / ppl_bf16;
        let mean_kl = kl_sum / total_eval_tokens as f64;
        let top1_pct = 100.0 * top1_matches as f64 / total_eval_tokens as f64;
        let top5_pct = 100.0 * top5_matches as f64 / total_eval_tokens as f64;

        eprintln!(
            "M20_HELDOUT_QUALITY tokens={total_eval_tokens} non_finite={non_finite_count} nll_bf16={mean_nll_bf16:.5} nll_fp8={mean_nll_fp8:.5} nll_delta={nll_delta:+.5} ppl_bf16={ppl_bf16:.4} ppl_fp8={ppl_fp8:.4} ppl_delta={ppl_delta_pct:+.3}% kl_mean={mean_kl:.6} kl_max={kl_max:.6} top1={top1_pct:.2}% top5={top5_pct:.2}%"
        );

        // Long-context (~4,096 tok) needle-in-a-haystack retrieval check (BF16 vs FP8 KV)
        let filler = "The regional climate archive records seasonal rainfall, barometric pressure, and coastal wind patterns across twenty observation stations every quarter. ";
        let needle = "CRITICAL PASSCODE: The vault authorization code is ZEBRA-7491-OMEGA. ";
        let mut long_prompt = String::new();
        for i in 0..165 {
            if i == 60 {
                long_prompt.push_str(needle);
            }
            long_prompt.push_str(filler);
        }
        long_prompt.push_str(
            "\nQuestion: What is the exact vault authorization code mentioned above? Answer with ONLY the code: ",
        );
        let long_ids = tokenizer
            .encode(long_prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
            .get_ids()
            .to_vec();

        let run_greedy = |precision: KvPrecision| -> Result<String> {
            let mut cache = model.new_cache_with_precision(
                &runtime,
                long_ids.len() + 24,
                KvPageSize::P16,
                precision,
            )?;
            let mut logits = model.forward_logits(&runtime, &mut cache, &long_ids)?;
            let mut out_ids = Vec::new();
            for _ in 0..16 {
                let host = runtime.download(&logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                out_ids.push(next);
                if next == model.config().eos_token_id {
                    break;
                }
                logits = model.forward_logits(&runtime, &mut cache, &[next])?;
            }
            tokenizer
                .decode(&out_ids, true)
                .map_err(|e| anyhow::anyhow!("decode failed: {e}"))
        };

        let bf16_ans = run_greedy(KvPrecision::Bf16)?;
        let fp8_ans = run_greedy(KvPrecision::Fp8E4M3)?;
        eprintln!(
            "M20_LONG_CTX_RETRIEVAL prompt_tokens={} bf16_ans={bf16_ans:?} fp8_ans={fp8_ans:?} contains_needle_bf16={} contains_needle_fp8={}",
            long_ids.len(),
            bf16_ans.contains("ZEBRA-7491-OMEGA"),
            fp8_ans.contains("ZEBRA-7491-OMEGA")
        );

        // Verify CUDA Graph replay exact parity on BatchModelCache with KvPrecision::Fp8E4M3
        let mut graph_cache = model.new_batch_cache_with_precision(
            &runtime,
            2,
            128,
            32,
            KvPageSize::P16,
            KvPrecision::Fp8E4M3,
        )?;
        graph_cache.reserve(0, 64)?;
        let init_tokens = &long_ids[..40];
        let positions: Vec<u32> = (0..init_tokens.len() as u32).collect();
        let slots = vec![0u32; init_tokens.len()];
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut graph_cache,
            RaggedBatchInput {
                token_ids: init_tokens,
                positions: &positions,
                request_slots: &slots,
                segment_offsets: &[0, init_tokens.len() as u32],
                segment_slots: &[0],
                output_rows: &[(init_tokens.len() - 1) as u32],
             execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
        )?;
        let mut exec_graph = model.new_decode_executor(&runtime, 2)?;
        let mut exec_eager = model.new_decode_executor(&runtime, 2)?;
        exec_eager.set_cuda_graphs_enabled_for_test(false);
        let step_in = RaggedBatchInput {
            token_ids: &[long_ids[40]],
            positions: &[40],
            request_slots: &[0],
            segment_offsets: &[0, 1],
            segment_slots: &[0],
            output_rows: &[0],
         execution_phase: crate::precision::ExecutionPhase::PureDecode, };
        let g_tok = runtime.download(
            model
                .try_forward_ragged_decode(&runtime, &mut graph_cache, &mut exec_graph, &step_in)?
                .context("FP8 KV decode executor should handle B=1 decode")?,
        )?[0];
        // Second cache copy for eager comparison
        let mut eager_cache = model.new_batch_cache_with_precision(
            &runtime,
            2,
            128,
            32,
            KvPageSize::P16,
            KvPrecision::Fp8E4M3,
        )?;
        eager_cache.reserve(0, 64)?;
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut eager_cache,
            RaggedBatchInput {
                token_ids: init_tokens,
                positions: &positions,
                request_slots: &slots,
                segment_offsets: &[0, init_tokens.len() as u32],
                segment_slots: &[0],
                output_rows: &[(init_tokens.len() - 1) as u32],
             execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
        )?;
        let e_tok = runtime.download(
            model
                .try_forward_ragged_decode(&runtime, &mut eager_cache, &mut exec_eager, &step_in)?
                .context("FP8 KV eager decode executor should handle B=1 decode")?,
        )?[0];
        assert_eq!(
            g_tok, e_tok,
            "FP8 KV CUDA Graph replay token mismatch vs eager"
        );
        eprintln!("M20_FP8_KV_CUDA_GRAPH_PARITY PASS (token={g_tok})");

        assert_eq!(non_finite_count, 0, "FP8 KV produced non-finite logits");
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M28 expanded independent FP8 KV quality, multi-depth retrieval, multilingual & autoregressive gate"]
    fn m28_fp8_kv_expanded_quality_and_retrieval_gate() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        // Independent 10-domain held-out corpus (completely disjoint from M20 5-domain set),
        // sized to evaluate >= 600 autoregressive decode tokens reading from FP8 vs BF16 KV cache.
        let heldout_corpus = [
            (
                "systems_en",
                "Modern operating systems isolate virtual address spaces using multi-level page tables backed by translation lookaside buffers. When a page fault occurs on a copy-on-write mapping, the kernel allocates a fresh physical frame, copies the contents atomically, updates the page table entry with write permission, and invalidates stale TLB entries across sibling cores via inter-processor interrupts.",
            ),
            (
                "rust_cuda",
                "pub fn plan_chunked_prefill(budget_ms: f64, queued_tokens: usize, chunk_limit: usize) -> Vec<usize> { let mut out = Vec::new(); let mut rem = queued_tokens; while rem > 0 && budget_ms > 0.0 { let step = rem.min(chunk_limit.max(1)); out.push(step); rem -= step; } out }",
            ),
            (
                "python_num",
                "def online_softmax_merge(m_a, l_a, acc_a, m_b, l_b, acc_b): m_new = max(m_a, m_b); w_a = math.exp(m_a - m_new) * l_a; w_b = math.exp(m_b - m_new) * l_b; l_new = w_a + w_b; return m_new, l_new, [(w_a * x + w_b * y) / max(l_new, 1e-12) for x, y in zip(acc_a, acc_b)]",
            ),
            (
                "json_telemetry",
                "{\"cluster\":\"edge-sm120\",\"node_id\":7,\"scheduler\":{\"ttft_slo_ms\":400.0,\"tpot_slo_ms\":50.0,\"active_slots\":12,\"kv_pages\":{\"allocated\":1840,\"total\":25463,\"precision\":\"fp8_e4m3\"}},\"regimes\":[{\"name\":\"short_interactive\",\"scale\":0.968,\"mae_ms\":0.41},{\"name\":\"long_low_batch\",\"scale\":0.840,\"mae_ms\":0.50}]}",
            ),
            (
                "math_stats",
                "Consider an order-balanced ABBA paired experiment comparing latency vectors X and Y across N independent workloads. The paired difference D_i = Y_i - X_i eliminates linear thermal drift and slow clock-frequency trends, reducing variance whenever Cov(X, Y) > 0. Under approximate normality, the 95% confidence interval is mean(D) +/- t_{0.975, N-1} * s_D / sqrt(N).",
            ),
            (
                "vietnamese",
                "Thành phố Đà Nẵng nằm ở miền Trung Việt Nam, được biết đến với cầu Rồng bắc qua sông Hàn, bán đảo Sơn Trà xanh mát và bãi biển Mỹ Khê trải dài. Nhờ vị trí địa lý thuận lợi nối liền cố đô Huế và phố cổ Hội An, Đà Nẵng trở thành trung tâm kinh tế và du lịch năng động của khu vực.",
            ),
            (
                "japanese",
                "大規模言語モデルの推論エンジンでは、長文コンテキストにおけるKVキャッシュのメモリ帯域幅が主要なボトルネックになります。ページ化KVキャッシュとFP8量子化を組み合わせることで、精度低下を最小限に抑えながら同時実行可能なシーケンス数を大幅に増やすことができます。",
            ),
            (
                "french",
                "Dans un moteur d'inférence conçu pour les processeurs graphiques grand public, la gestion explicite de la mémoire vidéo évite les allocations dynamiques coûteuses pendant le décodage. La mise en cache des préfixes par arbre radix permet de réutiliser les états d'attention et de convolution entre plusieurs tours de conversation.",
            ),
            (
                "german",
                "Bei hybriden Sprachmodellen wechseln sich kurze Faltungsschichten mit globalen Aufmerksamkeitsköpfen ab, wodurch der Speicherbedarf für lange Sequenzen deutlich sinkt. Eine saubere Trennung zwischen Vorfüllung und schrittweiser Dekodierung ermöglicht sowohl niedrige Latenz als auch hohen Gesamtdurchsatz.",
            ),
            (
                "spanish",
                "La ingeniería de rendimiento empírica exige medir primero el techo de ancho de banda real de la memoria antes de diseñar nuevos núcleos de cómputo. Cuando una operación ya alcanza más del noventa por ciento del límite del hardware, las optimizaciones deben enfocarse en reducir el volumen de datos transferidos o eliminar pausas de sincronización.",
            ),
        ];

        fn log_softmax_and_topk(logits: &[bf16]) -> (Vec<f64>, usize, [usize; 5], bool) {
            let mut max_v = f64::NEG_INFINITY;
            let mut any_nonfinite = false;
            for &x in logits {
                let f = f64::from(x.to_f32());
                if !f.is_finite() {
                    any_nonfinite = true;
                } else if f > max_v {
                    max_v = f;
                }
            }
            let mut sum_exp = 0.0f64;
            for &x in logits {
                sum_exp += (f64::from(x.to_f32()) - max_v).exp();
            }
            let log_z = max_v + sum_exp.ln();
            let mut log_probs = Vec::with_capacity(logits.len());
            let mut top5: [(usize, f64); 5] = [(0, f64::NEG_INFINITY); 5];
            for (idx, &x) in logits.iter().enumerate() {
                let lp = f64::from(x.to_f32()) - log_z;
                log_probs.push(lp);
                if lp > top5[4].1 {
                    top5[4] = (idx, lp);
                    for j in (0..4).rev() {
                        if top5[j + 1].1 > top5[j].1 {
                            top5.swap(j, j + 1);
                        }
                    }
                }
            }
            (
                log_probs,
                top5[0].0,
                [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0],
                any_nonfinite,
            )
        }

        let mut total_eval_tokens = 0usize;
        let mut nll_bf16 = 0.0f64;
        let mut nll_fp8 = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut top1_matches = 0usize;
        let mut top5_matches = 0usize;
        let mut non_finite_count = 0usize;

        for (domain, text) in &heldout_corpus {
            let enc = tokenizer
                .encode(*text, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
            let ids = enc.get_ids();
            ensure!(ids.len() >= 24, "domain {domain} sequence too short");
            let split = (ids.len() / 3).max(8);
            let mut cache_bf16 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Bf16,
            )?;
            let mut cache_fp8 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Fp8E4M3,
            )?;
            let mut logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &ids[..split])?;
            let mut logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &ids[..split])?;
            let (mut d_tok, mut d_nll_b, mut d_nll_f, mut d_t1) = (0usize, 0.0f64, 0.0f64, 0usize);
            for pos in split..ids.len() {
                let target = ids[pos] as usize;
                let lb = runtime.download(&logits_bf16)?;
                let lf = runtime.download(&logits_fp8)?;
                let (lp_b, top1_b, top5_b, nf_b) = log_softmax_and_topk(&lb);
                let (lp_f, top1_f, top5_f, nf_f) = log_softmax_and_topk(&lf);
                if nf_b || nf_f {
                    non_finite_count += 1;
                }
                d_nll_b += -lp_b[target];
                d_nll_f += -lp_f[target];
                nll_bf16 += -lp_b[target];
                nll_fp8 += -lp_f[target];
                let kl: f64 = lp_b
                    .iter()
                    .zip(&lp_f)
                    .map(|(&pb, &pf)| pb.exp() * (pb - pf))
                    .sum();
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                if top1_b == top1_f {
                    top1_matches += 1;
                    d_t1 += 1;
                }
                if top5_b.contains(&top1_f) || top5_f.contains(&top1_b) {
                    top5_matches += 1;
                }
                total_eval_tokens += 1;
                d_tok += 1;
                if pos + 1 < ids.len() {
                    logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &[ids[pos]])?;
                    logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &[ids[pos]])?;
                }
            }
            eprintln!(
                "M28_DOMAIN {domain:16} tok={d_tok:3} nll_delta={:+.5} top1={:.1}%",
                (d_nll_f - d_nll_b) / d_tok as f64,
                100.0 * d_t1 as f64 / d_tok as f64
            );
        }

        let mean_nll_bf16 = nll_bf16 / total_eval_tokens as f64;
        let mean_nll_fp8 = nll_fp8 / total_eval_tokens as f64;
        let nll_delta = mean_nll_fp8 - mean_nll_bf16;
        let ppl_bf16 = mean_nll_bf16.exp();
        let ppl_fp8 = mean_nll_fp8.exp();
        let ppl_delta_pct = 100.0 * (ppl_fp8 - ppl_bf16) / ppl_bf16;
        let mean_kl = kl_sum / total_eval_tokens as f64;
        let top1_pct = 100.0 * top1_matches as f64 / total_eval_tokens as f64;
        let top5_pct = 100.0 * top5_matches as f64 / total_eval_tokens as f64;
        eprintln!(
            "M28_EXPANDED_QUALITY tokens={total_eval_tokens} non_finite={non_finite_count} nll_bf16={mean_nll_bf16:.5} nll_fp8={mean_nll_fp8:.5} nll_delta={nll_delta:+.5} ppl_bf16={ppl_bf16:.4} ppl_fp8={ppl_fp8:.4} ppl_delta={ppl_delta_pct:+.3}% kl_mean={mean_kl:.6} kl_max={kl_max:.6} top1={top1_pct:.2}% top5={top5_pct:.2}%"
        );

        // Multi-length (2K, 4K, 8K) x Multi-depth (10%, 50%, 90%) needle retrieval matrix
        let filler = "The maritime meteorological log documents hourly barometric pressure, sea-surface temperature, and wave height across twelve automated buoys in the Pacific basin. ";
        let needle_cases = [
            (85usize, 10usize, "COBALT-3184-DELTA"),
            (85usize, 50usize, "AMBER-6092-SIGMA"),
            (85usize, 90usize, "QUARTZ-9417-KAPPA"),
            (170usize, 10usize, "TITAN-2753-THETA"),
            (170usize, 50usize, "ORION-8841-GAMMA"),
            (170usize, 90usize, "PRISM-5306-LAMBDA"),
            (340usize, 10usize, "VEGA-1942-EPSILON"),
            (340usize, 50usize, "LYRA-7715-OMICRON"),
            (340usize, 90usize, "NOVA-4628-UPSILON"),
        ];
        let mut needle_bf16_pass = 0usize;
        let mut needle_fp8_pass = 0usize;
        for (chunks, depth_pct, code) in needle_cases {
            let insert_at = chunks * depth_pct / 100;
            let mut prompt = String::new();
            for i in 0..chunks {
                if i == insert_at {
                    prompt.push_str(&format!(
                        "CRITICAL RECORD: The secret beacon identifier is {code}. "
                    ));
                }
                prompt.push_str(filler);
            }
            prompt.push_str("\nQuestion: What is the exact secret beacon identifier mentioned above? Answer with ONLY the identifier: ");
            let ids = tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
                .get_ids()
                .to_vec();
            let run_greedy =
                |precision: KvPrecision, max_toks: usize| -> Result<(Vec<u32>, String)> {
                    let mut cache = model.new_cache_with_precision(
                        &runtime,
                        ids.len() + max_toks + 8,
                        KvPageSize::P16,
                        precision,
                    )?;
                    let mut logits = model.forward_logits(&runtime, &mut cache, &ids)?;
                    let mut out_ids = Vec::with_capacity(max_toks);
                    for _ in 0..max_toks {
                        let host = runtime.download(&logits)?;
                        assert!(
                            host.iter().all(|v| v.to_f32().is_finite()),
                            "non-finite logit during {precision:?} generation"
                        );
                        let next = host
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                            .map(|(i, _)| i as u32)
                            .unwrap_or(0);
                        out_ids.push(next);
                        if next == model.config().eos_token_id {
                            break;
                        }
                        logits = model.forward_logits(&runtime, &mut cache, &[next])?;
                    }
                    let txt = tokenizer
                        .decode(&out_ids, true)
                        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                    Ok((out_ids, txt))
                };
            let (_, ans_b) = run_greedy(KvPrecision::Bf16, 16)?;
            let (_, ans_f) = run_greedy(KvPrecision::Fp8E4M3, 16)?;
            let ok_b = ans_b.contains(code);
            let ok_f = ans_f.contains(code);
            if ok_b {
                needle_bf16_pass += 1;
            }
            if ok_f {
                needle_fp8_pass += 1;
            }
            eprintln!(
                "M28_NEEDLE ctx={} depth={}% code={} bf16_ok={} fp8_ok={} fp8_ans={:?}",
                ids.len(),
                depth_pct,
                code,
                ok_b,
                ok_f,
                ans_f.trim()
            );
            if ok_b {
                assert!(
                    ok_f,
                    "FP8 KV failed needle retrieval where BF16 passed (ctx={}, depth={}%, code={code}, fp8_ans={ans_f:?})",
                    ids.len(),
                    depth_pct
                );
            }
        }
        eprintln!("M28_NEEDLE_SUMMARY bf16={needle_bf16_pass}/9 fp8={needle_fp8_pass}/9");

        // 64-token cumulative free-running autoregressive parity check (EN + VI)
        for (label, prompt) in [
            (
                "ar64_en",
                "Explain step by step how paged KV caching eliminates memory fragmentation in GPU inference:",
            ),
            (
                "ar64_vi",
                "Hãy giải thích ngắn gọn cách hoạt động của bộ nhớ đệm tiền tố trong mô hình ngôn ngữ:",
            ),
        ] {
            let ids = tokenizer
                .encode(prompt, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
                .get_ids()
                .to_vec();
            let gen64 = |precision: KvPrecision| -> Result<(Vec<u32>, String)> {
                let mut cache = model.new_cache_with_precision(
                    &runtime,
                    ids.len() + 72,
                    KvPageSize::P16,
                    precision,
                )?;
                let mut logits = model.forward_logits(&runtime, &mut cache, &ids)?;
                let mut out_ids = Vec::with_capacity(64);
                for _ in 0..64 {
                    let host = runtime.download(&logits)?;
                    assert!(host.iter().all(|v| v.to_f32().is_finite()));
                    let next = host
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    out_ids.push(next);
                    if next == model.config().eos_token_id {
                        break;
                    }
                    logits = model.forward_logits(&runtime, &mut cache, &[next])?;
                }
                let txt = tokenizer
                    .decode(&out_ids, true)
                    .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                Ok((out_ids, txt))
            };
            let (b_ids, b_txt) = gen64(KvPrecision::Bf16)?;
            let (f_ids, f_txt) = gen64(KvPrecision::Fp8E4M3)?;
            let shared_prefix = b_ids.iter().zip(&f_ids).take_while(|(a, b)| a == b).count();
            let exact_match = b_ids.iter().zip(&f_ids).filter(|(a, b)| a == b).count();
            eprintln!(
                "M28_AR64 {label} len_b={} len_f={} shared_prefix={} pos_match={} fp8_preview={:?}",
                b_ids.len(),
                f_ids.len(),
                shared_prefix,
                exact_match,
                f_txt.chars().take(90).collect::<String>()
            );
            assert!(
                !f_txt.trim().is_empty() && b_txt.len() > 10,
                "autoregressive output empty for {label}"
            );
        }

        // Pre-defined M28.2 acceptance thresholds
        assert!(
            total_eval_tokens >= 600,
            "need >= 600 eval tokens, got {total_eval_tokens}"
        );
        assert_eq!(non_finite_count, 0, "FP8 KV produced non-finite logits");
        assert!(
            nll_delta <= 0.025,
            "NLL delta {nll_delta:+.5} exceeded +0.025"
        );
        assert!(
            ppl_delta_pct <= 2.5,
            "PPL delta {ppl_delta_pct:+.3}% exceeded +2.5%"
        );
        assert!(mean_kl <= 0.015, "mean KL {mean_kl:.6} exceeded 0.015");
        assert!(top1_pct >= 96.0, "Top-1 {top1_pct:.2}% below 96.0%");
        assert!(top5_pct >= 99.0, "Top-5 {top5_pct:.2}% below 99.0%");
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M22 batch-invariant numerical compatibility matrix"]
    fn m22_numerical_compatibility_matrix_audit() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        let text_a = "Explain how paged attention eliminates contiguous KV cache fragmentation on consumer GPUs when serving variable-length requests with shared system prompts. Include details on logical block tables, physical page allocators, reference counting, and prefix eviction under memory pressure. ".repeat(3);
        let text_b = "Write a concise summary of binary search trees, red-black balancing rotations, and B-tree cache locality for storage engines.".to_string();
        let text_c = "Describe the thermodynamic efficiency limits of Carnot heat engines and how entropy constrains real power plants.".to_string();

        let ids_a = tokenizer
            .encode(text_a.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..128]
            .to_vec();
        let ids_b = tokenizer
            .encode(text_b.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..16]
            .to_vec();
        let ids_c = tokenizer
            .encode(text_c.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..16]
            .to_vec();

        fn compare_logits(label: &str, a: &[bf16], b: &[bf16]) {
            assert_eq!(a.len(), b.len());
            let mut max_abs = 0.0f32;
            let mut bit_diffs = 0usize;
            let (mut top1_a, mut best_a, mut second_a) =
                (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let (mut top1_b, mut best_b) = (0usize, f32::NEG_INFINITY);
            for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
                if xa.to_bits() != xb.to_bits() {
                    bit_diffs += 1;
                }
                let fa = xa.to_f32();
                let fb = xb.to_f32();
                max_abs = max_abs.max((fa - fb).abs());
                if fa > best_a {
                    second_a = best_a;
                    best_a = fa;
                    top1_a = i;
                } else if fa > second_a {
                    second_a = fa;
                }
                if fb > best_b {
                    best_b = fb;
                    top1_b = i;
                }
            }
            let margin = best_a - second_a;
            eprintln!(
                "M22_MATRIX {label:32} | bit_diffs={bit_diffs:5}/{} | max_abs={max_abs:.6} | top1_match={} ({top1_a} vs {top1_b}, margin={margin:.4})",
                a.len(),
                top1_a == top1_b
            );
        }

        // Helper: run batch decode on a BatchModelCache and return row 0 logits for decode token
        let run_batch_decode_row0 =
            |seqs: &[&[u32]], next_toks: &[u32], use_graph: bool| -> Result<Vec<bf16>> {
                let batch = seqs.len();
                let total_pages = batch * 16;
                let mut cache =
                    model.new_batch_cache(&runtime, batch, 512, total_pages, KvPageSize::P16)?;
                let mut tok_ids = Vec::new();
                let mut pos = Vec::new();
                let mut rslots = Vec::new();
                let mut seg_off = vec![0u32];
                let mut seg_slots = Vec::new();
                let mut out_rows = Vec::new();
                for (slot, seq) in seqs.iter().enumerate() {
                    cache.reserve(slot, seq.len() + 8)?;
                    for (p, &t) in seq.iter().enumerate() {
                        tok_ids.push(t);
                        pos.push(p as u32);
                        rslots.push(slot as u32);
                    }
                    seg_off.push(tok_ids.len() as u32);
                    seg_slots.push(slot as u32);
                    out_rows.push((tok_ids.len() - 1) as u32);
                }
                let _ = model.forward_ragged_batch(
                    &runtime,
                    &mut cache,
                    RaggedBatchInput {
                        token_ids: &tok_ids,
                        positions: &pos,
                        request_slots: &rslots,
                        segment_offsets: &seg_off,
                        segment_slots: &seg_slots,
                        output_rows: &out_rows,
                     execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
                )?;
                let mut exec = model.new_decode_executor(&runtime, batch)?;
                exec.set_cuda_graphs_enabled_for_test(use_graph);
                let dec_pos: Vec<u32> = seqs.iter().map(|s| s.len() as u32).collect();
                let dec_slots: Vec<u32> = (0..batch as u32).collect();
                let dec_off: Vec<u32> = (0..=batch as u32).collect();
                let dec_out: Vec<u32> = (0..batch as u32).collect();
                let dec_in = RaggedBatchInput {
                    token_ids: next_toks,
                    positions: &dec_pos,
                    request_slots: &dec_slots,
                    segment_offsets: &dec_off,
                    segment_slots: &dec_slots,
                    output_rows: &dec_out,
                 execution_phase: crate::precision::ExecutionPhase::PureDecode, };
                let (logits_gpu, _) = model
                    .try_forward_ragged_decode_logits(&runtime, &mut cache, &mut exec, &dec_in)?
                    .context("decode logits path unavailable")?;
                let all = runtime.download(logits_gpu)?;
                Ok(all[..model.config().vocab_size].to_vec())
            };

        let next_a = ids_a[127];
        let prefix_a = &ids_a[..127];

        // 1. Single (B=1) vs Batched (B=4, B=8) decode
        let b1_eager = run_batch_decode_row0(&[prefix_a], &[next_a], false)?;
        let b1_graph = run_batch_decode_row0(&[prefix_a], &[next_a], true)?;
        let b4_eager = run_batch_decode_row0(
            &[prefix_a, &ids_b, &ids_c, &ids_b],
            &[next_a, ids_b[0], ids_c[0], ids_b[1]],
            false,
        )?;
        let b8_eager = run_batch_decode_row0(
            &[
                prefix_a, &ids_b, &ids_c, &ids_b, &ids_c, &ids_b, &ids_c, &ids_b,
            ],
            &[
                next_a, ids_b[0], ids_c[0], ids_b[1], ids_c[1], ids_b[2], ids_c[2], ids_b[3],
            ],
            false,
        )?;
        compare_logits("1a. B=1 vs B=4 decode (BF16)", &b1_eager, &b4_eager);
        compare_logits("1b. B=1 vs B=8 decode (BF16)", &b1_eager, &b8_eager);

        // 2. Different batch composition at fixed B=2: [A, B] vs [A, C]
        let b2_ab = run_batch_decode_row0(&[prefix_a, &ids_b], &[next_a, ids_b[0]], false)?;
        let b2_ac = run_batch_decode_row0(&[prefix_a, &ids_c], &[next_a, ids_c[0]], false)?;
        compare_logits("2.  Batch comp [A,B] vs [A,C]", &b2_ab, &b2_ac);

        // 3. Full vs Chunked prefill (128 single-shot vs 64 + 64)
        let mut cache_full = model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let l_full =
            runtime.download(&model.forward_logits(&runtime, &mut cache_full, &ids_a)?)?;
        let mut cache_chunk = model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let _ = model.forward_logits(&runtime, &mut cache_chunk, &ids_a[..64])?;
        let l_chunk =
            runtime.download(&model.forward_logits(&runtime, &mut cache_chunk, &ids_a[64..])?)?;
        compare_logits("3.  Full vs 2-chunk prefill", &l_full, &l_chunk);

        // 4. CUDA Graph vs Eager decode
        compare_logits("4.  CUDA Graph vs Eager (B=1)", &b1_graph, &b1_eager);

        // 5. Cold vs Warm prefix reuse (full 128 vs 64 cached prefix + conv checkpoint + 64 suffix)
        let mut bcache = model.new_batch_cache(&runtime, 2, 256, 32, KvPageSize::P16)?;
        let conv_layers = (0..model.config().num_hidden_layers)
            .filter(|&l| !model.config().is_attention_layer(l))
            .count();
        let mut ckpts = crate::model::ConvCheckpointPool::new(
            &runtime,
            conv_layers,
            4,
            model.config().hidden_size,
            model.config().conv_l_cache - 1,
        )?;
        let mut radix = crate::cache::PageRadixCache::new(KvPageSize::P16, 16)?;
        // Cold request on slot 0: prefill 64, publish prefix, then prefill 64..128
        bcache.reserve(0, 144)?;
        let p0: Vec<u32> = (0..64).collect();
        let s0 = vec![0u32; 64];
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[..64],
                positions: &p0,
                request_slots: &s0,
                segment_offsets: &[0, 64],
                segment_slots: &[0],
                output_rows: &[63],
             execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
        )?;
        let _ = bcache.publish_prefix_checkpoint(
            &runtime,
            0,
            crate::cache::DEFAULT_CACHE_NAMESPACE,
            &ids_a[..64],
            64,
            &mut radix,
            &mut ckpts,
        )?;
        let p1: Vec<u32> = (64..128).collect();
        let cold_logits = runtime.download(&model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[64..],
                positions: &p1,
                request_slots: &s0,
                segment_offsets: &[0, 64],
                segment_slots: &[0],
                output_rows: &[63],
             execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
        )?)?;
        // Warm request on slot 1: attach cached 64-tok prefix + restore conv checkpoint, then prefill 64..128
        let mut matched_pages = Vec::new();
        let m = radix
            .probe_checkpoint(&ids_a, ids_a.len() - 1, &mut matched_pages)
            .context("expected 64-tok prefix hit")?;
        ensure!(m.token_len == 64, "expected 64-tok prefix hit");
        bcache.reserve_private_pages(1, 8)?;
        bcache.attach_prefix(&runtime, 1, 64, &matched_pages, &ckpts, m.checkpoint_slot)?;
        let s1 = vec![1u32; 64];
        let warm_logits = runtime.download(&model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[64..],
                positions: &p1,
                request_slots: &s1,
                segment_offsets: &[0, 64],
                segment_slots: &[1],
                output_rows: &[63],
             execution_phase: crate::precision::ExecutionPhase::PurePrefill, },
        )?)?;
        compare_logits("5.  Cold vs Warm prefix reuse", &cold_logits, &warm_logits);

        // 6. Attention dispatch paths: Unsplit vs Split-K (4, 32) on same KV cache
        let q = runtime.upload(
            &(0..32 * 64)
                .map(|i| bf16::from_f32(((i * 17 % 113) as f32 - 56.0) / 96.0))
                .collect::<Vec<_>>(),
            Shape::new([1, 32, 64]),
        )?;
        let kv_pos = runtime.upload(&[127u32], Shape::new([1]))?;
        let LayerCache::Attention(kv0) = &cache_full.layers[2] else {
            anyhow::bail!("expected layer 2 to be attention");
        };
        let attn_s1 = runtime.download(&ops::paged_attention_fast_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos,
        )?)?;
        let attn_s4 = runtime.download(&ops::paged_attention_splitk_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos, 4,
        )?)?;
        let attn_s32 = runtime.download(&ops::paged_attention_splitk_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos, 32,
        )?)?;
        compare_logits("6a. Attn Unsplit vs SplitK-4", &attn_s1, &attn_s4);
        compare_logits("6b. Attn Unsplit vs SplitK-32", &attn_s1, &attn_s32);

        // 7. BF16 vs Verified FP8 policy (B=1 decode)
        let mut fp8_model = Lfm2Model::load(&runtime, model_dir)?;
        let policy_bytes = std::fs::read("docs/benchmarks/fp8/selected-policy.json")?;
        let policy: Fp8PrecisionPolicy = serde_json::from_slice(&policy_bytes)?;
        let _ = fp8_model.install_fp8_policy(&runtime, &policy)?;
        let mut cache_fp8_pol = fp8_model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let _ = fp8_model.forward_logits(&runtime, &mut cache_fp8_pol, prefix_a)?;
        let fp8_pol_logits = runtime.download(&fp8_model.forward_logits(
            &runtime,
            &mut cache_fp8_pol,
            &[next_a],
        )?)?;
        compare_logits(
            "7.  BF16 vs Verified FP8 policy",
            &b1_eager,
            &fp8_pol_logits,
        );

        Ok(())
    }

#[test]
fn m32_execution_and_precision_boundaries_verified_on_gpu() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let model_dir = PathBuf::from("models/LFM2.5-1.2B-Instruct");
    let policy_path = PathBuf::from("docs/benchmarks/fp8/selected-policy.json");
    if !model_dir.exists() || !policy_path.exists() {
        return Ok(());
    }
    let mut model = Lfm2Model::load(&runtime, &model_dir)?;
    let policy_bytes = std::fs::read(&policy_path)?;
    let policy: Fp8PrecisionPolicy = serde_json::from_slice(&policy_bytes)?;
    let enabled = model.install_fp8_policy_with_provenance_gate(&runtime, &policy, true)?;
    assert!(enabled > 0);
    model.prepare_batched_fp8(&runtime, 64)?;

    let mut cache = model.new_batch_cache(&runtime, 16, 256, 128, KvPageSize::P16)?;
    let mut decode_exec = model.new_decode_executor(&runtime, 16)?;
    let bos = model.config().bos_token_id;

    // 1. PurePrefill M=32 must be BIT-IDENTICAL to BF16 even when decode FP8 is enabled & max_fp8_batch=64.
    let toks32: Vec<u32> = (0..32)
        .map(|i| if i == 0 { bos } else { 100 + i as u32 })
        .collect();
    let pos32: Vec<u32> = (0..32).collect();
    let slots32 = vec![0u32; 32];

    cache.reserve(0, 64)?;
    model.set_decode_fp8_enabled(false)?;
    let bf16_prefill = crate::cuda::testing::readback(
        &runtime,
        &model.forward_ragged_batch(
            &runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &toks32,
                positions: &pos32,
                request_slots: &slots32,
                segment_offsets: &[0, 32],
                segment_slots: &[0],
                output_rows: &[31],
                execution_phase: crate::precision::ExecutionPhase::PurePrefill,
            },
        )?,
    )?;
    cache.release(&runtime, 0)?;

    cache.reserve(0, 64)?;
    model.set_decode_fp8_enabled(true)?;
    let fp8_on_prefill = crate::cuda::testing::readback(
        &runtime,
        &model.forward_ragged_batch(
            &runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &toks32,
                positions: &pos32,
                request_slots: &slots32,
                segment_offsets: &[0, 32],
                segment_slots: &[0],
                output_rows: &[31],
                execution_phase: crate::precision::ExecutionPhase::PurePrefill,
            },
        )?,
    )?;
    assert_eq!(
        bf16_prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        fp8_on_prefill
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "PurePrefill M=32 must not silently inherit decode FP8"
    );

    // 2. 1-token prefill tail routed through DecodeExecutor (decode-shaped topology) must STILL use BF16,
    //    whereas PureDecode at the next token uses decode FP8.
    let tail_bf16_ref = {
        let mut c2 = model.new_batch_cache(&runtime, 4, 256, 64, KvPageSize::P16)?;
        c2.reserve(0, 64)?;
        model.set_decode_fp8_enabled(false)?;
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut c2,
            RaggedBatchInput {
                token_ids: &toks32,
                positions: &pos32,
                request_slots: &slots32,
                segment_offsets: &[0, 32],
                segment_slots: &[0],
                output_rows: &[31],
                execution_phase: crate::precision::ExecutionPhase::PurePrefill,
            },
        )?;
        let (logits_mut, _) = model
            .try_forward_ragged_decode_logits(
                &runtime,
                &mut c2,
                &mut decode_exec,
                &RaggedBatchInput {
                    token_ids: &[200u32],
                    positions: &[32u32],
                    request_slots: &[0u32],
                    segment_offsets: &[0, 1],
                    segment_slots: &[0],
                    output_rows: &[0],
                    execution_phase: crate::precision::ExecutionPhase::PurePrefill,
                },
            )?
            .expect("1-token prefill tail is decode-shaped eligible");
        crate::cuda::testing::readback(&runtime, logits_mut)?
    };

    model.set_decode_fp8_enabled(true)?;
    let (tail_with_decode_fp8_on, _) = model
        .try_forward_ragged_decode_logits(
            &runtime,
            &mut cache,
            &mut decode_exec,
            &RaggedBatchInput {
                token_ids: &[200u32],
                positions: &[32u32],
                request_slots: &[0u32],
                segment_offsets: &[0, 1],
                segment_slots: &[0],
                output_rows: &[0],
                execution_phase: crate::precision::ExecutionPhase::PurePrefill,
            },
        )?
        .expect("1-token prefill tail is decode-shaped eligible");
    let tail_actual = crate::cuda::testing::readback(&runtime, tail_with_decode_fp8_on)?;
    assert_eq!(
        tail_bf16_ref
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        tail_actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "1-token PurePrefill tail in DecodeExecutor must stay BF16 when decode FP8 is enabled"
    );

    // 3. PureDecode at the next token MUST actively use decode FP8 (differs from BF16).
    let (dec_fp8_logits, _) = model
        .try_forward_ragged_decode_logits(
            &runtime,
            &mut cache,
            &mut decode_exec,
            &RaggedBatchInput {
                token_ids: &[201u32],
                positions: &[33u32],
                request_slots: &[0u32],
                segment_offsets: &[0, 1],
                segment_slots: &[0],
                output_rows: &[0],
                execution_phase: crate::precision::ExecutionPhase::PureDecode,
            },
        )?
        .expect("PureDecode is eligible");
    let dec_fp8_host = crate::cuda::testing::readback(&runtime, dec_fp8_logits)?;
    cache.release(&runtime, 0)?;

    // Compare PureDecode FP8 against BF16 at pos 33
    cache.reserve(0, 64)?;
    model.set_decode_fp8_enabled(false)?;
    let mut toks33 = toks32.clone();
    toks33.push(200);
    let pos33: Vec<u32> = (0..33).collect();
    let slots33 = vec![0u32; 33];
    let _ = model.forward_ragged_batch(
        &runtime,
        &mut cache,
        RaggedBatchInput {
            token_ids: &toks33,
            positions: &pos33,
            request_slots: &slots33,
            segment_offsets: &[0, 33],
            segment_slots: &[0],
            output_rows: &[32],
            execution_phase: crate::precision::ExecutionPhase::PurePrefill,
        },
    )?;
    let (dec_bf16_logits, _) = model
        .try_forward_ragged_decode_logits(
            &runtime,
            &mut cache,
            &mut decode_exec,
            &RaggedBatchInput {
                token_ids: &[201u32],
                positions: &[33u32],
                request_slots: &[0u32],
                segment_offsets: &[0, 1],
                segment_slots: &[0],
                output_rows: &[0],
                execution_phase: crate::precision::ExecutionPhase::PureDecode,
            },
        )?
        .expect("PureDecode is eligible");
    let dec_bf16_host = crate::cuda::testing::readback(&runtime, dec_bf16_logits)?;
    let dec_diffs = dec_fp8_host
        .iter()
        .zip(dec_bf16_host.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        dec_diffs > 1000,
        "PureDecode must still use installed decode FP8 weights (observed only {dec_diffs} diffs)"
    );
    Ok(())
}
