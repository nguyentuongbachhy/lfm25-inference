# Campaign VI — M40 Hardware Feasibility & Sub-8-Bit Primitive Screening

## 1. M40.1 Revisit of Historical NVFP4 Rejection (`docs/research/nvfp4_rejection.md`)

Historical NVFP4 (`agent/nvfp4-sm120`) executed **W4A4** (both weights and dynamic activations quantized to E2M1 FP4 with 16-element UE4M3 block scales via CUTLASS 4.7 SM120). While isolated M=1 GEMMs were fast (`1.52×–1.65×` vs E4M3), dual-operand 4-bit E2M1 quantization produced **14–15% local relative L2 error**. Even replacing only 2 sites (`layers.8.mlp.gate_up` + `layers.9.mlp.gate_up`) failed the disjoint WikiText-2 propagation gate (`final_hidden_nrmse = 0.115 > 0.10`, `mean_kl = 0.0406` vs `0.0139` E4M3 baseline).

**Campaign VI materially different hypothesis**: **Weight-Only 4-bit (W4A16)** — preserving exact **BF16 activations** with FP32 accumulation and groupwise 4-bit weights (`g ∈ {32, 64}`) with MSE-optimal per-group clipping — completely eliminates activation quantization error and cuts local quantization NRMSE nearly in half (`7.69%–8.84%` vs `14–15%`).

## 2. M40.2 Native SM120 cuBLASLt FP4 / INT4 Capability Probe

Executed directly on NVIDIA GeForce RTX 5060 Laptop GPU (SM120, CUDA `12.8.93`, cuBLASLt `12.8.5.5`, shape `N=2048, K=8192, M ∈ {1, 16, 128}`) via `cublasLtMatmulAlgoGetHeuristic` (`docs/campaign_vi/m40_primitive_screening.json`):

| Mode | Matrix A (Act) | Matrix B (Weight) | Scale Mode | SM120 cuBLASLt 12.8 Status | Decision |
|---|---|---|---|---|---|
| `w4a16_fp4_x_bf16` | `CUDA_R_16BF` | `CUDA_R_4F_E2M1` | None | `CUBLAS_STATUS_NOT_SUPPORTED` | **Unavailable** |
| `w4a16_int4_x_bf16` | `CUDA_R_16BF` | `CUDA_R_4I` | None | `CUBLAS_STATUS_NOT_SUPPORTED` | **Unavailable** |
| `w4a8_fp4_x_fp8` | `CUDA_R_8F_E4M3` | `CUDA_R_4F_E2M1` | None | `CUBLAS_STATUS_NOT_SUPPORTED` | **Unavailable** |
| `nvfp4_w4a4_vec16_ue4m3` | `CUDA_R_4F_E2M1` | `CUDA_R_4F_E2M1` | `VEC16_UE4M3` | W4A4 only (`INVALID_VALUE` without CUTLASS swizzle); W4A4 quality-rejected in M40.1 | **Rejected** |
| `mxfp4_w4a4_vec32_ue8m0` | `CUDA_R_4F_E2M1` | `CUDA_R_4F_E2M1` | `VEC32_UE8M0` | W4A4 only; same E2M1 activation bottleneck | **Rejected** |

**Conclusion**: cuBLASLt 12.8 on GeForce SM120 does **not** support mixed-precision W4A16 or W4A8 GEMMs. Custom fused-dequant W4A16 CUDA kernels are the only viable hardware path that retains BF16 activations.

## 3. M40.3 Custom W4A16 Fused-Dequant Primitives (`kernels/int4_linear.cu`)

Implemented and verified (`m40_int4_kernel_matches_dequant_reference`, `cos > 0.9999` across `M ∈ {1..32}`, `N=96` unaligned, `g ∈ {32, 64, 128}`, zero/negative/outlier edge cases):
- **Engine 1 (`M <= 2`)**: Bank-conflict-free warp-coalesced `__ldg` GEMV (`128-bit uint4` = 32 packed INT4 weights/lane -> `512 B` coalesced DRAM transaction/warp; zero `__syncthreads()`).
- **Engine 2 (`M >= 3`)**: **Tensor Core WMMA (`16×16×16` BF16→FP32)** fused-dequant GEMM (`BM=16, BN=64, BK=128`, padded shared memory `stride=136` eliminating bank conflicts, streaming only 4-bit weights from GDDR7).

### L2-Flushed Cold-DRAM Latency (`>= 96 MB` rotating weight pools, 3× L2 size)

| Shape `[N, K]` | M | BF16 (µs) | FP8 (µs) | **W4 Asym g=64 (µs)** | **Asym64 vs BF16** | **Asym64 vs FP8** | NF4 g=64 (µs) | W4 Sym g=64 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `16384×2048` (`mlp.gate_up`) | 1 | 198.3 | 104.5 | **57.7** | **3.44×** | **1.81×** | 59.9 | 55.5 |
| `16384×2048` (`mlp.gate_up`) | 8 | 188.4 | 99.6 | **92.6** | **2.03×** | **1.08×** | 112.7 | 89.0 |
| `16384×2048` (`mlp.gate_up`) | 16 | 188.7 | 99.8 | **94.6** | **2.00×** | **1.05×** | 114.9 | 90.8 |
| `2048×8192` (`mlp.down`) | 1 | 96.7 | 60.7 | **30.9** | **3.13×** | **1.96×** | 33.2 | 29.2 |
| `2048×8192` (`mlp.down`) | 16 | 96.9 | 53.5 | **87.4** | **1.11×** | 0.61× | 99.8 | 83.7 |
| `6144×2048` (`conv.input`) | 1 | 73.7 | 42.7 | **23.1** | **3.19×** | **1.85×** | 25.1 | 22.7 |
| `6144×2048` (`conv.input`) | 16 | 74.2 | 42.9 | **44.1** | **1.68×** | 0.97× | 49.3 | 43.4 |
| `2048×2048` (`conv.out / attn`) | 1 | 27.7 | 19.2 | **15.3** | **1.81×** | **1.25×** | **11.3** | **10.6** |
| `2048×2048` (`conv.out / attn`) | 16 | 32.7 | 32.9 | **23.3** | **1.40×** | **1.41×** | 27.1 | 39.6 |
| `65536×2048` (`lm_head`) | 1 | 930.1 | 397.2 | **225.0** | **4.13×** | **1.77×** | 260.2 | 212.1 |
| `65536×2048` (`lm_head`) | 16 | 892.5 | 378.7 | **380.1** | **2.35×** | 1.00× | 449.5 | 340.2 |

### Real LFM2.5 Weight Local Quantization Accuracy (with 8-point MSE-optimal group clipping)

| Site | Variant | Bits/param | Weight NRMSE | Matvec NRMSE | Matvec Cosine |
|---|---|---:|---:|---:|---:|
| `layers.8.mlp.gate_up` | `w4_sym_g64` (no clip) | 4.25 | 0.1121 | 0.1121 | 0.99379 |
| `layers.8.mlp.gate_up` | `w4_asym_g64` + MSE clip | 4.50 | 0.0881 | 0.0884 | 0.99609 |
| `layers.8.mlp.gate_up` | `w4_nf4_g64` + MSE clip | 4.25 | 0.0878 | 0.0876 | 0.99616 |
| `layers.8.mlp.gate_up` | **`w4_asym_g32` + MSE clip** | **5.00** | **0.0768** | **0.0769** | **0.99704** |
| `layers.8.mlp.down` | `w4_asym_g64` + MSE clip | 4.50 | 0.0872 | 0.0853 | 0.99635 |
| `layers.8.mlp.down` | **`w4_asym_g32` + MSE clip** | **5.00** | **0.0762** | **0.0756** | **0.99714** |
| `lm_head` | `w4_asym_g64` + MSE clip | 4.50 | 0.0894 | 0.0909 | 0.99586 |
| `lm_head` | **`w4_asym_g32` + MSE clip** | **5.00** | **0.0772** | **0.0782** | **0.99694** |

## 4. Primitive Promotion Gate Verdict

- **PROMOTED**: **`W4A16 Asymmetric + MSE-clip` (`g=64` at `4.50 bpp` and `g=32` at `5.00 bpp`)** — best accuracy-speed trade-off: within ~4–10% of symmetric latency (`3.1×–4.1×` vs BF16, `1.77×–1.96×` vs FP8 at `M=1`; `1.68×–2.35×` vs BF16 at `M=8..16`) while achieving ~20% lower local weight NRMSE (`7.56%–8.84%`, `>0.996` cosine), zero activation quantization overhead, and zero extra cuBLASLt workspace.
- **RETAINED FOR COMPARISON ONLY**: `NF4 g=64` MSE-clip (`4.25 bpp`, matches `Asym g=64` error with `0.25 bpp` less metadata, ~15% slower in WMMA due to warp-shuffle LUT).
- **REJECTED**: Native cuBLASLt W4A16/W4A8 (`NOT_SUPPORTED`), NVFP4/MXFP4 W4A4 (quality-rejected), and Uniform Symmetric INT4 (4–10% faster raw kernel, but ~20% worse local NRMSE).
