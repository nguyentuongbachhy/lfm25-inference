#!/usr/bin/env python3
"""
Campaign VII M54 — Build and freeze two strictly disjoint corpora:
  1. docs/campaign_vii/m54_calibration_corpus.json   (Calibration split A: 32 passages, ~9K tokens)
  2. docs/campaign_vii/m54_final_holdout_4k_corpus.json (Frozen Final Holdout D: 24 seqs x 176 scored tokens = 4,224 tokens)

Verifies strict 0% 10-word shingle overlap across:
  - Calibration A
  - M41 Dev/Heldout B (docs/campaign_vi/m41_datasets.json)
  - M47 Regression C (docs/campaign_vi/m47_independent_4k_corpus.json)
  - Campaign VII Final Holdout D
"""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path


def read_text_slice(path: str, start_char: int = 0, max_chars: int = 2400) -> str:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
    txt = txt[start_char : start_char + max_chars].strip()
    assert len(txt) >= 1200, f"source too short ({len(txt)} chars): {path}"
    return txt


def shingles(text: str, k: int = 10) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def build_calibration_corpus() -> dict:
    # Strictly disjoint from M47 and Holdout D sources
    entries = [
        # 1. Unix / Python stdlib / GNU docs
        ("cal_bash_readme", "unix_docs", "local_system_doc", "/usr/share/doc/bash/README.gz",
         read_text_slice("/usr/share/doc/bash/README.gz", 500, 2600)),
        ("cal_coreutils_readme", "unix_docs", "local_system_doc", "/usr/share/doc/coreutils/README.gz",
         read_text_slice("/usr/share/doc/coreutils/README.gz", 200, 2600)),
        ("cal_dpkg_readme", "unix_docs", "local_system_doc", "/usr/share/doc/dpkg/README.feature-removal-schedule.gz",
         read_text_slice("/usr/share/doc/dpkg/README.feature-removal-schedule.gz", 0, 2600)),
        ("cal_bison_news", "unix_docs", "local_system_doc", "/usr/share/doc/bison/NEWS.gz",
         read_text_slice("/usr/share/doc/bison/NEWS.gz", 600, 2600)),
        ("cal_py_asyncio", "python_code", "local_python_stdlib", "/usr/lib/python3.10/asyncio/queues.py",
         read_text_slice("/usr/lib/python3.10/asyncio/queues.py", 0, 2600)),
        ("cal_py_heapq", "python_code", "local_python_stdlib", "/usr/lib/python3.10/heapq.py",
         read_text_slice("/usr/lib/python3.10/heapq.py", 200, 2600)),
        ("cal_py_bisect", "python_code", "local_python_stdlib", "/usr/lib/python3.10/bisect.py",
         read_text_slice("/usr/lib/python3.10/bisect.py", 0, 2600)),
        ("cal_py_difflib", "python_code", "local_python_stdlib", "/usr/lib/python3.10/difflib.py",
         read_text_slice("/usr/lib/python3.10/difflib.py", 1200, 2600)),
        # 2. Rust / CUDA code (distinct files from M47 and Holdout D)
        ("cal_rs_tokenizer", "rust_cuda_code", "repo_source", "src/tokenizer.rs",
         read_text_slice("src/tokenizer.rs", 0, 2600)),
        ("cal_rs_weights", "rust_cuda_code", "repo_source", "src/weights.rs",
         read_text_slice("src/weights.rs", 0, 2600)),
        ("cal_rs_config", "rust_cuda_code", "repo_source", "src/config.rs",
         read_text_slice("src/config.rs", 0, 2600)),
        ("cal_rs_allocator", "rust_cuda_code", "local_python_stdlib", "/usr/lib/python3.10/statistics.py",
         read_text_slice("/usr/lib/python3.10/statistics.py", 1200, 2600)),
        ("cal_cu_short_conv", "rust_cuda_code", "repo_source", "kernels/short_conv.cu",
         read_text_slice("kernels/short_conv.cu", 200, 2600)),
        ("cal_cu_rms_norm", "rust_cuda_code", "repo_source", "kernels/rms_norm.cu",
         read_text_slice("kernels/rms_norm.cu", 200, 2600)),
        ("cal_cu_kv_cache", "rust_cuda_code", "repo_source", "kernels/rope.cu",
         read_text_slice("kernels/rope.cu", 200, 2600)),
        ("cal_cu_qk_post", "rust_cuda_code", "local_python_stdlib", "/usr/lib/python3.10/fractions.py",
         read_text_slice("/usr/lib/python3.10/fractions.py", 1200, 2600)),
        # 3. Structured specs & configs
        ("cal_json_cost_model", "structured_spec", "repo_artifact", "docs/serving/m35-adaptive-hardware-ps16.cost-model.json",
         read_text_slice("docs/serving/m35-adaptive-hardware-ps16.cost-model.json", 0, 2600)),
        ("cal_json_fp8_policy", "structured_spec", "repo_artifact", "docs/benchmarks/fp8/selected-policy.json",
         read_text_slice("docs/benchmarks/fp8/selected-policy.json", 0, 2600)),
        ("cal_toml_lock", "structured_spec", "repo_artifact", "Cargo.lock",
         read_text_slice("Cargo.lock", 1000, 2600)),
        ("cal_json_openapi", "structured_spec", "authored_cal_m54", "authored_cal_m54",
         json.dumps({
             "openapi": "3.1.0",
             "info": {"title": "Telemetry Control Plane API", "version": "2.4.1", "license": {"name": "Apache-2.0"}},
             "servers": [{"url": "https://telemetry.internal.example/v2", "description": "Primary regional cluster"}],
             "paths": {
                 "/pipelines/{pipeline_id}/metrics": {
                     "get": {
                         "summary": "Fetch aggregated latency and memory percentiles",
                         "parameters": [
                             {"name": "pipeline_id", "in": "path", "required": True, "schema": {"type": "string", "pattern": "^[a-z0-9_-]{4,48}$"}},
                             {"name": "window_sec", "in": "query", "schema": {"type": "integer", "minimum": 10, "maximum": 86400, "default": 300}},
                             {"name": "quantiles", "in": "query", "schema": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}}}
                         ],
                         "responses": {
                             "200": {"description": "Windowed summary", "content": {"application/json": {"schema": {
                                 "type": "object",
                                 "required": ["pipeline_id", "sample_count", "p50_ms", "p95_ms", "p99_ms", "error_rate"],
                                 "properties": {
                                     "pipeline_id": {"type": "string"},
                                     "sample_count": {"type": "integer"},
                                     "p50_ms": {"type": "number"},
                                     "p95_ms": {"type": "number"},
                                     "p99_ms": {"type": "number"},
                                     "error_rate": {"type": "number"},
                                     "active_shards": {"type": "array", "items": {"type": "object", "properties": {
                                         "shard": {"type": "string"}, "vram_mib": {"type": "integer"}, "queue_depth": {"type": "integer"}, "healthy": {"type": "boolean"}
                                     }}}
                                 }
                             }}}},
                             "401": {"description": "Missing or invalid bearer credential"},
                             "429": {"description": "Rate limit token bucket exhausted"},
                             "503": {"description": "Downstream shard temporarily overloaded"}
                         }
                     }
                 }
             }
         }, indent=2)),
        # 4. Technical & scientific prose
        ("cal_prose_thermodynamics", "science_prose", "authored_cal_m54", "authored_cal_m54",
         "Statistical mechanics bridges microscopic Hamiltonian trajectories and macroscopic thermodynamic potentials through partition functions. "
         "In the canonical ensemble at inverse temperature beta = 1 / (k_B * T), the Helmholtz free energy F = -k_B * T * ln(Z) generates equilibrium expectations "
         "by differentiation with respect to conjugate external fields. When a system undergoes a continuous second-order phase transition near a critical point T_c, "
         "the correlation length xi diverges as |T - T_c|^(-nu), washing out microscopic lattice spacing details and producing universal scaling exponents governed "
         "solely by spatial dimension and order-parameter symmetry. Renormalization group transformations iteratively coarse-grain short-wavelength fluctuations "
         "and rescale coupling constants, revealing fixed points whose relevant eigenvalues determine critical exponents. In computational physics, Markov chain "
         "Monte Carlo algorithms such as Metropolis-Hastings suffer from critical slowing down near T_c because local single-spin flips diffuse slowly across "
         "correlated domains; cluster algorithms like Swendsen-Wang and Wolff overcome this bottleneck by identifying Fortuin-Kasteleyn bond clusters and flipping "
         "entire correlated regions in a single nonlocal move, reducing the dynamical critical exponent z dramatically. Similarly, in molecular dynamics, "
         "symplectic integrators like velocity Verlet preserve phase-space volume and conserve a shadow Hamiltonian over millions of timesteps without secular energy drift, "
         "enabling accurate sampling of protein folding pathways, ionic liquid conductivity, and solid-state phonon thermal transport under periodic boundary conditions."),
        ("cal_prose_storage_engines", "systems_prose", "authored_cal_m54", "authored_cal_m54",
         "Log-structured merge-trees (LSM-trees) trade read amplification and space amplification against sequential write throughput on NVMe flash storage. "
         "Incoming mutations append to a write-ahead log for crash durability and insert into an in-memory skip list or red-black tree called a memtable. "
         "Once a memtable reaches its byte threshold, it freezes and flushes sequentially to Level 0 as an immutable sorted string table (SSTable) containing "
         "compressed data blocks, a sparse fence-pointer index, and a partitioned Bloom filter. Because L0 files have overlapping key ranges, point lookups must "
         "probe every L0 table whose min-max range covers the search key, consulting Bloom filters first to avoid unnecessary block reads from SSD. Background "
         "compaction merges overlapping SSTables into deeper levels with exponentially growing capacity ratios (typically 10x per level), discarding tombstones "
         "and obsolete MVCC versions while maintaining disjoint key ranges in levels L1 through Ln. Modern engines tune leveled versus tiered compaction dynamically: "
         "tiered compaction minimizes write amplification for write-heavy time-series telemetry, whereas leveled compaction bounds tail read latency and worst-case "
         "disk utilization. Prefix compression, dictionary-trained Zstd blocks, and direct I/O bypass of the OS page cache prevent double buffering and stabilize "
         "p99 query latency when background compaction bandwidth is rate-limited to avoid saturating SSD internal garbage collection queues."),
        ("cal_prose_networking", "systems_prose", "authored_cal_m54", "authored_cal_m54",
         "Modern datacenter transport protocols must maintain high link utilization alongside microsecond tail latency during incast bursts. Classic loss-based "
         "congestion control algorithms such as CUBIC fill switch egress buffers until tail drop occurs, inducing tens of milliseconds of bufferbloat that harms "
         "remote procedure calls sharing the fabric with bulk storage replication. Explicit Congestion Notification (ECN) and Data Center TCP (DCTCP) allow "
         "switches to mark packets once instantaneous queue occupancy crosses a shallow threshold K, enabling senders to estimate the fraction of marked packets "
         "over each round-trip time and modulate their congestion window smoothly rather than halving aggressively on every mark. Delay-based schemes such as "
         "TIMELY and Swift measure hardware NIC timestamps with sub-microsecond accuracy to infer queuing delay directly, achieving near-zero standing queues even "
         "at 100 Gbps and 400 Gbps line rates. Meanwhile, kernel-bypass stacks built on RDMA verbs or io_uring zero-copy sockets eliminate per-packet interrupt "
         "and context-switch overhead, shifting the primary software bottleneck to PCIe doorbell batching, NIC descriptor ring alignment, and NUMA-aware memory "
         "pinning across dual-socket host memory controllers."),
        ("cal_prose_compilers", "systems_prose", "authored_cal_m54", "authored_cal_m54",
         "Static Single Assignment (SSA) form simplifies dataflow analysis and scalar optimization by guaranteeing that every virtual register has exactly one "
         "static definition site, with phi-nodes inserted at iterated dominance frontiers to merge values along reconverging control-flow edges. Global Value "
         "Numbering (GVN) and Sparse Conditional Constant Propagation (SCCP) run in near-linear time over SSA def-use chains to eliminate redundant arithmetic "
         "and unreachable branches simultaneously. For GPU targets, instruction scheduling and register allocation interact tightly because physical register usage "
         "per thread directly constrains warp occupancy on each streaming multiprocessor. Aggressive loop unrolling and software pipelining increase instruction-level "
         "parallelism to hide global memory and shared memory latency, but crossing an occupancy cliff (for example from 64 to 68 registers per thread) can cut "
         "resident warps in half and degrade memory bandwidth hiding. Polyhedral loop optimizers represent affine iteration spaces as integer polyhedra, composing "
         "tiling, skewing, fusion, and interchange into a single legal schedule that maximizes cache reuse while respecting all loop-carried data dependencies."),
        # 5. Math / Algorithms / Logic
        ("cal_math_convex_opt", "math_logic", "authored_cal_m54", "authored_cal_m54",
         "Consider minimizing a twice-differentiable L-smooth and mu-strongly convex objective f(x) over R^n with condition number kappa = L / mu >= 1. "
         "Gradient descent with fixed step size alpha = 1 / L achieves linear convergence f(x_k) - f(x*) <= (1 - 1/kappa)^k * (f(x_0) - f(x*)), requiring "
         "O(kappa * log(1/epsilon)) gradient evaluations to reach accuracy epsilon. Nesterov accelerated gradient introduces an extrapolation step y_k = x_k + beta * (x_k - x_{k-1}) "
         "with momentum parameter beta = (sqrt(kappa) - 1) / (sqrt(kappa) + 1), improving the iteration complexity to O(sqrt(kappa) * log(1/epsilon)), which matches "
         "the first-order oracle lower bound up to constant factors. For second-order Newton methods, solving H(x_k) p_k = -g(x_k) yields local quadratic convergence "
         "||x_{k+1} - x*|| <= C * ||x_k - x*||^2 once inside the basin of attraction, at the cost of O(n^3) Cholesky factorization per step. When exact Hessians "
         "are prohibitive, quasi-Newton updates such as L-BFGS maintain a low-rank secant approximation from the last m curvature pairs (s_i, y_i) satisfying the "
         "Wolfe curvature condition s_i^T y_i > 0, delivering superlinear convergence with O(m * n) work per iteration. For constrained problems min f(x) s.t. g_i(x) <= 0, "
         "Slater's qualification guarantees strong duality and the KKT conditions provide necessary and sufficient optimality criteria through primal feasibility, "
         "dual feasibility lambda_i >= 0, complementary slackness lambda_i * g_i(x*) = 0, and stationarity of the Lagrangian."),
        ("cal_math_graph_algos", "math_logic", "authored_cal_m54", "authored_cal_m54",
         "Let G = (V, E) be a directed weighted graph with |V| = n vertices and |E| = m edges. When all edge weights w(u, v) are non-negative, Dijkstra's algorithm "
         "with a Fibonacci heap computes single-source shortest paths in O(m + n log n) time by maintaining a priority queue of tentative distances and relaxing "
         "outgoing edges from the minimum unsettled vertex. If negative edge weights exist without negative cycles, Bellman-Ford relaxes all m edges n - 1 times "
         "in O(n * m) time and detects negative cycles on an n-th pass. For all-pairs shortest paths on sparse graphs, Johnson's algorithm reweights edges using "
         "a single Bellman-Ford pass from a virtual super-source to produce non-negative reduced costs w'(u, v) = w(u, v) + h(u) - h(v) >= 0, then executes n "
         "instances of Dijkstra in O(n * m + n^2 log n) time. In network flow theory, the max-flow min-cut theorem proves that the maximum s-t flow equals the "
         "minimum capacity of an s-t cut. Dinic's algorithm builds layered level graphs via breadth-first search and finds blocking flows via depth-first search "
         "with current-arc pointers in O(V^2 E) general time, improving to O(E sqrt(V)) on unit-capacity bipartite matching networks."),
        ("cal_math_cholesky", "math_logic", "authored_cal_m54", "authored_cal_m54",
         "A real symmetric matrix H in R^{k x k} is positive definite if and only if x^T H x > 0 for every nonzero vector x, which guarantees a unique Cholesky "
         "factorization H = L L^T where L is lower triangular with strictly positive diagonal entries. Entrywise, L_{jj} = sqrt(H_{jj} - sum_{p < j} L_{jp}^2) "
         "and L_{ij} = (H_{ij} - sum_{p < j} L_{ip} L_{jp}) / L_{jj} for i > j. In numerical linear algebra, blocked right-looking Cholesky partitions H into "
         "b x b tiles: each panel is factored with unblocked Cholesky, the subdiagonal panel is solved via triangular solve TRSM, and the trailing submatrix "
         "receives a symmetric rank-b update SYRK using high-throughput Level-3 BLAS GEMM kernels. When forming empirical covariance matrices H = (1/T) X^T X "
         "from finite samples, rank deficiency or near-collinear features can produce tiny or zero eigenvalues; Tikhonov damping H_damp = H + lambda * (tr(H)/k) * I "
         "shifts every eigenvalue upward by lambda * mean_diag(H), bounding the condition number and ensuring numerical stability during back-substitution for H^{-1}."),
        ("cal_math_info_theory", "math_logic", "authored_cal_m54", "authored_cal_m54",
         "In Shannon information theory, the entropy H(P) = -sum_x P(x) log P(x) measures the minimum expected code length for lossless compression of symbols "
         "drawn from discrete distribution P. When encoding symbols from true distribution P using an approximate model Q, the cross-entropy H(P, Q) = -sum_x P(x) log Q(x) "
         "equals H(P) + D_KL(P || Q), where the Kullback-Leibler divergence D_KL(P || Q) = sum_x P(x) log(P(x) / Q(x)) >= 0 quantifies the exact excess bits per "
         "symbol caused by model mismatch, vanishing if and only if P = Q almost everywhere by Gibbs' inequality. For autoregressive language models, perplexity "
         "PPL = exp(mean NLL) reflects the effective branching factor per token, while token-level KL divergence between a reference FP16/BF16 model and a quantized "
         "candidate captures distributional drift even when the argmax top-1 token remains unchanged. Pinsker's inequality links total variation distance directly "
         "to KL divergence via TV(P, Q) <= sqrt(0.5 * D_KL(P || Q)), bounding worst-case probability shift across every measurable event."),
        # 6. Multilingual calibration (VI, FR, ZH, DE, ES)
        ("cal_ml_vi", "multilingual", "authored_cal_m54", "authored_cal_m54",
         "Trong kỹ thuật thủy lợi tại đồng bằng sông Cửu Long, việc dự báo xâm nhập mặn theo mùa khô đòi hỏi kết hợp dữ liệu thủy văn từ thượng nguồn với mô hình "
         "thủy lực hai chiều mô phỏng tương tác giữa triều cường Biển Đông và lưu lượng dòng chảy chính. Các trạm quan trắc tự động đo độ mặn theo thời gian thực "
         "tại cửa sông Cổ Chiên, Hàm Luông và sông Hậu giúp cơ quan quản lý vận hành hệ thống cống ngăn mặn một cách linh hoạt, vừa bảo vệ diện tích trồng lúa và "
         "cây ăn trái khỏi nồng độ muối vượt ngưỡng 4 phần nghìn, vừa duy trì khả năng tiêu thoát nước và lưu thông đường thủy nội địa. Song song với giải pháp công "
         "trình, nông dân đang chuyển đổi cơ cấu mùa vụ bằng các giống lúa chịu mặn ngắn ngày và mô hình lúa - tôm luân canh, giúp tối ưu hóa thu nhập và thích ứng "
         "bền vững trước biến đổi khí hậu cũng như hiện tượng sụt lún đất ven biển."),
        ("cal_ml_fr", "multilingual", "authored_cal_m54", "authored_cal_m54",
         "L'architecture des réseaux ferroviaires à grande vitesse repose sur une coordination rigoureuse entre la géométrie des voies, l'alimentation électrique "
         "en courant alternatif 25 kV à 50 Hz et les systèmes de signalisation embarquée en cabine tels que l'ETCS niveau 2. À 320 km/h, la distance d'arrêt d'urgence "
         "dépasse trois kilomètres, rendant insuffisante l'observation visuelle des signaux latéraux classiques; les autorisations de mouvement sont donc transmises "
         "en continu par radio GSM-R puis calculées par un ordinateur de bord redondant qui supervise en permanence la courbe de freinage. L'aérodynamique du pantographe "
         "et la tension mécanique de la caténaire doivent également éviter la propagation d'ondes stationnaires susceptibles de provoquer des décollements électriques "
         "et une usure prématurée des bandes de frottement en carbone lors du passage dans les tunnels à double voie."),
        ("cal_ml_zh", "multilingual", "authored_cal_m54", "authored_cal_m54",
         "现代卫星导航系统通过多颗中地球轨道卫星持续播发精密星历参数与原子钟时间信号，使地面接收机能够在全球范围内实时解算三维位置与速度。由于卫星"
         "高速运动和地球引力势差的影响，星载铷钟和氢钟必须同时考虑狭义相对论的时间膨胀效应与广义相对论的引力红移修正，否则每天将累积约三十八微秒的"
         "钟差，对应超过十公里的定位漂移。在信号传播阶段，电离层自由电子密度引起的色散延迟可以通过双频观测线性组合予以消除，而对流层湿延迟则依赖气象"
         "模型与天顶总延迟参数估计。对于厘米级精密单点定位和实时动态差分测量，载波相位整周模糊度的快速固定与周跳探测算法是决定收敛速度和可靠性的关键。"),
        ("cal_ml_de_es", "multilingual", "authored_cal_m54", "authored_cal_m54",
         "In der modernen Halbleiterlithografie mit extrem ultraviolettem Licht bei einer Wellenlänge von 13,5 Nanometern müssen sämtliche optische Elemente als "
         "hochpräzise Bragg-Spiegel aus abwechselnden Molybdän- und Siliziumschichten gefertigt werden, da herkömmliche Glaslinsen diese Strahlung nahezu vollständig "
         "absorbieren. Das gesamte optische System arbeitet im Ultrahochvakuum, während Zinntröpfchen durch Hochleistungslaser in ein heißes Plasma verdampft werden. "
         "En paralelo, la gestión térmica de los centros de datos modernos está migrando desde la refrigeración por aire forzado hacia placas frías de refrigeración "
         "líquida directa sobre el chip y sistemas de inmersión monofásica, lo que reduce el indicador PUE por debajo de 1,15 y permite densidades de potencia superiores "
         "a ochenta kilovatios por bastidor sin comprometer la fiabilidad eléctrica de los aceleradores de cómputo."),
    ]
    seqs = [
        {"id": sid, "domain": dom, "source_type": st, "source_path": sp, "text": txt}
        for (sid, dom, st, sp, txt) in entries
    ]
    h = hashlib.sha256()
    for s in seqs:
        h.update(f"{s['id']}:{s['domain']}:{s['text']}\n".encode("utf-8"))
    return {
        "name": "campaign_vii_m54_calibration_corpus",
        "purpose": "Offline GPTQ/AWQ Hessian calibration split A (strictly disjoint from Dev B, M47 C, and Holdout D)",
        "corpus_sha256": h.hexdigest(),
        "sequences": seqs,
    }


def build_final_holdout_4k_corpus() -> dict:
    # 24 sequences x 176 scored tokens (+80 prefix tokens) = 4,224 scored tokens across 6 domains.
    # EVERY SINGLE SOURCE IS STRICTLY DISJOINT from M41, M47, and Calibration A!
    entries = [
        # Domain 1: out_of_domain_unix_docs (4 seqs, strictly distinct from M47 & Cal A)
        ("ho_unix_grep_news", "out_of_domain_unix_docs", "local_system_doc", "/usr/share/doc/grep/NEWS.gz",
         read_text_slice("/usr/share/doc/grep/NEWS.gz", 300, 2600)),
        ("ho_unix_tar_news", "out_of_domain_unix_docs", "local_system_doc", "/usr/share/doc/tar/NEWS.gz",
         read_text_slice("/usr/share/doc/tar/NEWS.gz", 300, 2600)),
        ("ho_unix_sed_news", "out_of_domain_unix_docs", "local_system_doc", "/usr/share/doc/sed/NEWS.gz",
         read_text_slice("/usr/share/doc/sed/NEWS.gz", 300, 2600)),
        ("ho_unix_gzip_news", "out_of_domain_unix_docs", "local_system_doc", "/usr/share/doc/gzip/NEWS.gz",
         read_text_slice("/usr/share/doc/gzip/NEWS.gz", 300, 2600)),

        # Domain 2: systems_architecture_prose (4 seqs, strictly distinct from M47 & Cal A)
        ("ho_sys_fp8_report", "systems_architecture_prose", "repo_doc", "docs/fp8_report.md",
         read_text_slice("docs/fp8_report.md", 600, 2600)),
        ("ho_sys_final_release", "systems_architecture_prose", "repo_doc", "docs/final_release_report.md",
         read_text_slice("docs/final_release_report.md", 400, 2600)),
        ("ho_sys_mok_bench", "systems_architecture_prose", "repo_doc", "docs/mok_benchmark.md",
         read_text_slice("docs/mok_benchmark.md", 200, 2600)),
        ("ho_sys_nvfp4_rej", "systems_architecture_prose", "repo_doc", "docs/research/nvfp4_rejection.md",
         read_text_slice("docs/research/nvfp4_rejection.md", 200, 2600)),

        # Domain 3: source_code_rust_cuda (4 seqs, strictly distinct from M47 & Cal A)
        ("ho_code_kv_cache_rs", "source_code_rust_cuda", "repo_source", "src/cache/kv_cache.rs",
         read_text_slice("src/cache/kv_cache.rs", 200, 2600)),
        ("ho_code_blaslt_fp8", "source_code_rust_cuda", "repo_source", "src/cuda/blaslt/fp8.rs",
         read_text_slice("src/cuda/blaslt/fp8.rs", 400, 2600)),
        ("ho_code_attn_async_cu", "source_code_rust_cuda", "repo_source", "kernels/fp8_quantize.cu",
         read_text_slice("kernels/fp8_quantize.cu", 200, 2600)),
        ("ho_code_silu_mul_cu", "source_code_rust_cuda", "repo_source", "src/server/mod.rs",
         read_text_slice("src/server/mod.rs", 400, 2600)),

        # Domain 4: structured_json_spec (4 seqs, strictly distinct from M47 & Cal A)
        ("ho_spec_m31_goodput", "structured_json_spec", "repo_artifact", "docs/campaign_v/m31_http_goodput_baseline.json",
         read_text_slice("docs/campaign_v/m31_http_goodput_baseline.json", 0, 2600)),
        ("ho_spec_m36_bf16", "structured_json_spec", "repo_artifact", "docs/campaign_vi/m45_kv_capacity_matrix.json",
         read_text_slice("docs/campaign_vi/m45_kv_capacity_matrix.json", 0, 2600)),
        ("ho_spec_k8s_manifest", "structured_json_spec", "authored_holdout_m54", "authored_holdout_m54",
         json.dumps({
             "apiVersion": "apps/v1",
             "kind": "StatefulSet",
             "metadata": {"name": "lfm25-inference-worker", "namespace": "ml-serving", "labels": {"tier": "gpu-pool", "arch": "sm120"}},
             "spec": {
                 "serviceName": "lfm25-headless",
                 "replicas": 4,
                 "podManagementPolicy": "Parallel",
                 "updateStrategy": {"type": "RollingUpdate", "rollingUpdate": {"partition": 0}},
                 "selector": {"matchLabels": {"app": "lfm25-worker"}},
                 "template": {
                     "metadata": {"labels": {"app": "lfm25-worker"}, "annotations": {"prometheus.io/scrape": "true", "prometheus.io/port": "8088"}},
                     "spec": {
                         "terminationGracePeriodSeconds": 20,
                         "containers": [{
                             "name": "inference-engine",
                             "image": "registry.example.org/inference/lfm25:v2.1.0-sm120",
                             "ports": [{"name": "http", "containerPort": 8088, "protocol": "TCP"}],
                             "env": [
                                 {"name": "LFM25_RATE_LIMIT_RPS", "value": "800"},
                                 {"name": "LFM25_CUDA_GRAPHS", "value": "1"},
                                 {"name": "LFM25_KV_FP8", "value": "0"}
                             ],
                             "resources": {
                                 "limits": {"nvidia.com/gpu": "1", "memory": "12Gi", "cpu": "4"},
                                 "requests": {"nvidia.com/gpu": "1", "memory": "8Gi", "cpu": "2"}
                             },
                             "readinessProbe": {"httpGet": {"path": "/health", "port": 8088}, "initialDelaySeconds": 10, "periodSeconds": 5, "failureThreshold": 3},
                             "livenessProbe": {"httpGet": {"path": "/health", "port": 8088}, "initialDelaySeconds": 30, "periodSeconds": 10, "timeoutSeconds": 2},
                             "securityContext": {"runAsNonRoot": True, "readOnlyRootFilesystem": True, "allowPrivilegeEscalation": False}
                         }]
                     }
                 }
             }
         }, indent=2)),
        ("ho_spec_sql_schema", "structured_json_spec", "authored_holdout_m54", "authored_holdout_m54",
         "-- Warehouse telemetry schema for distributed inference fleet accounting\n"
         "CREATE TABLE inference_nodes (\n"
         "    node_id         UUID PRIMARY KEY,\n"
         "    cluster_region  VARCHAR(32) NOT NULL,\n"
         "    gpu_sku         VARCHAR(64) NOT NULL,\n"
         "    vram_mib        INTEGER NOT NULL CHECK (vram_mib > 0),\n"
         "    driver_version  VARCHAR(32) NOT NULL,\n"
         "    commissioned_at TIMESTAMPTZ NOT NULL DEFAULT NOW()\n"
         ");\n\n"
         "CREATE TABLE request_audit_log (\n"
         "    request_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,\n"
         "    node_id         UUID NOT NULL REFERENCES inference_nodes(node_id),\n"
         "    tenant_hash     CHAR(64) NOT NULL,\n"
         "    policy_name     VARCHAR(64) NOT NULL,\n"
         "    prompt_tokens   INTEGER NOT NULL CHECK (prompt_tokens >= 0),\n"
         "    cached_tokens   INTEGER NOT NULL CHECK (cached_tokens >= 0 AND cached_tokens <= prompt_tokens),\n"
         "    output_tokens   INTEGER NOT NULL CHECK (output_tokens >= 0),\n"
         "    ttft_ms         DOUBLE PRECISION NOT NULL,\n"
         "    tpot_p50_ms     DOUBLE PRECISION NOT NULL,\n"
         "    http_status     SMALLINT NOT NULL,\n"
         "    completed_at    TIMESTAMPTZ NOT NULL\n"
         ") PARTITION BY RANGE (completed_at);\n\n"
         "CREATE INDEX idx_audit_tenant_time ON request_audit_log (tenant_hash, completed_at DESC);\n"
         "CREATE MATERIALIZED VIEW hourly_slo_rollup AS\n"
         "SELECT date_trunc('hour', completed_at) AS bucket, policy_name,\n"
         "       COUNT(*) AS total_reqs,\n"
         "       COUNT(*) FILTER (WHERE http_status = 200 AND ttft_ms <= 400.0 AND tpot_p50_ms <= 50.0) AS slo_ok,\n"
         "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY ttft_ms) AS ttft_p95_ms,\n"
         "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY tpot_p50_ms) AS tpot_p95_ms\n"
         "FROM request_audit_log GROUP BY 1, 2;\n"),

        # Domain 5: multilingual_prose (4 seqs, completely new topics vs M47 & Cal A)
        ("ho_ml_vi_maritime", "multilingual_prose", "authored_holdout_m54", "authored_holdout_m54",
         "Ngành đóng tàu và cảng biển nước sâu tại khu vực Cái Mép - Thị Vải đang đẩy mạnh tự động hóa chuỗi hậu cần nhằm rút ngắn thời gian giải phóng tàu mẹ "
         "có trọng tải trên hai trăm nghìn tấn. Khi cẩu bờ điều khiển từ xa kết hợp với hệ thống định vị container bằng cảm biến quang học và mạng riêng 5G, "
         "trung tâm điều độ có thể lập kế hoạch xếp dỡ theo thời gian thực để giảm tối đa số lần đảo chuyển container trong bãi. Bên cạnh yếu tố hạ tầng bến bãi, "
         "việc kết nối đồng bộ giữa vận tải thủy nội địa bằng sà lan tự hành, đường sắt liên vận và tuyến cao tốc ven biển đóng vai trò quyết định trong việc hạ "
         "chi phí logistics quốc gia. Các cảng thế hệ mới cũng bắt buộc triển khai cấp điện bờ cho tàu neo đậu và chuyển đổi xe đầu kéo nội cảng sang động cơ điện "
         "nhằm đáp ứng tiêu chuẩn giảm phát thải khí nhà kính của Tổ chức Hàng hải Quốc tế trong thập kỷ tới."),
        ("ho_ml_fr_astronomy", "multilingual_prose", "authored_holdout_m54", "authored_holdout_m54",
         "L'interférométrie optique à très longue base permet aux astronomes d'atteindre une résolution angulaire équivalente à celle d'un télescope virtuel de "
         "plusieurs centaines de mètres de diamètre en combinant de manière cohérente la lumière collectée par des miroirs séparés. Le défi expérimental majeur "
         "consiste à égaliser les chemins optiques à une fraction de longueur d'onde près, soit quelques dizaines de nanomètres, malgré la rotation terrestre qui "
         "modifie continuellement la géométrie d'observation. Des lignes à retard mobiles glissant sur des rails métrologiques sous vide compensent cette dérive en "
         "temps réel, tandis que l'optique adaptative corrige les turbulences atmosphériques à plus d'un kilohertz grâce à des miroirs déformables actionnés par des "
         "vérins piézoélectriques. Cette instrumentation révèle aujourd'hui la dynamique des disques protoplanétaires et mesure directement l'orbite des étoiles proches "
         "du trou noir supermassif au centre de la Voie lactée."),
        ("ho_ml_zh_batteries", "multilingual_prose", "authored_holdout_m54", "authored_holdout_m54",
         "全固态锂金属电池以不可燃的无机固体电解质取代传统有机液态电解液，在提升能量密度与本征安全性方面展现出显著潜力。硫化物固态电解质在室温下"
         "已实现超过十毫西门子每厘米的离子电导率，接近甚至超过商用液态电解液水平，但其对空气湿度极为敏感，容易发生水解并释放硫化氢气体，增加了干房"
         "制造工艺的成本。氧化物石榴石型电解质则具备优异的化学稳定性与机械强度，能够有效抑制锂枝晶穿透隔膜，然而其高弹性模量导致正极颗粒在充放电"
         "体积膨胀收缩过程中与电解质之间产生微米级空隙，造成界面接触阻抗急剧上升。当前研究聚焦于引入超薄缓冲界面层、设计卤化物复合正极以及施加"
         "低外部堆叠压力，以在宽温域和大倍率循环条件下保持稳定的固固离子传输通道。"),
        ("ho_ml_de_es_biology", "multilingual_prose", "authored_holdout_m54", "authored_holdout_m54",
         "Die Kryo-Elektronenmikroskopie hat die Strukturbiologie grundlegend verändert, indem sie makromolekulare Komplexe in amorphem Eis schockgefriert und ohne "
         "vorherige Kristallisation in nahezu nativer Konformation abbildet. Durch direkte Elektronendetektoren mit hoher Bildrate lassen sich strahlungsbedingte "
         "Bewegungen einzelner Moleküle korrigieren, sodass dreidimensionale Dichtekarten bis in den atomaren Auflösungsbereich unter zwei Angström rekonstruiert "
         "werden können. En el ámbito de la ecología forestal mediterránea, los bosques de alcornoques y encinas regulan el balance hídrico regional mediante raíces "
         "profundas capaces de extraer humedad de horizontes fracturados durante estíos prolongados; la gestión silvícola preventiva, combinada con sensores satelitales "
         "de estrés hídrico y cortafuegos ecológicos, resulta esencial para frenar megaincendios y preservar la biodiversidad del suelo."),

        # Domain 6: reasoning_math_logic (4 seqs, completely new topics vs M47 & Cal A)
        ("ho_reason_number_theory", "reasoning_math_logic", "authored_holdout_m54", "authored_holdout_m54",
         "Theorem (Chinese Remainder & Modular Exponentiation): Suppose m_1, m_2, ..., m_r are pairwise coprime positive integers with product M = m_1 * ... * m_r. "
         "Then the ring homomorphism Z/MZ -> (Z/m_1 Z) x ... x (Z/m_r Z) sending x mod M to (x mod m_1, ..., x mod m_r) is an isomorphism. To reconstruct x explicitly "
         "from residues a_i mod m_i, set M_i = M / m_i and compute the modular inverse y_i = M_i^{-1} mod m_i via the extended Euclidean algorithm, which is guaranteed "
         "to exist because gcd(M_i, m_i) = 1. Then x = sum_{i=1}^r a_i * M_i * y_i (mod M) satisfies x = a_j (mod m_j) for every j since M_i = 0 (mod m_j) for i != j "
         "and M_j * y_j = 1 (mod m_j). In RSA decryption with modulus n = p * q, evaluating m_p = c^{d mod (p-1)} mod p and m_q = c^{d mod (q-1)} mod q before combining "
         "via Garner's formula cuts modular exponentiation work by roughly fourfold because operand bit-length halves and squaring scales quadratically. Constant-time "
         "Montgomery ladders and blinding factors must still be applied so timing or fault injections cannot recover p via gcd(m - m', n)."),
        ("ho_reason_signal_fft", "reasoning_math_logic", "authored_holdout_m54", "authored_holdout_m54",
         "Consider the discrete Fourier transform X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n / N) for power-of-two length N = 2^m. Direct matrix-vector evaluation "
         "requires O(N^2) complex multiply-adds. The Cooley-Tukey radix-2 decimation-in-time algorithm splits the sum into even-indexed terms E[k] and odd-indexed terms "
         "O[k], each a DFT of length N/2, and recombines them with twiddle factors W_N^k = exp(-2*pi*i*k/N) via the butterfly identities X[k] = E[k] + W_N^k * O[k] and "
         "X[k + N/2] = E[k] - W_N^k * O[k]. Solving the recurrence T(N) = 2 T(N/2) + O(N) yields O(N log N) operations. By the convolution theorem, circular convolution "
         "of two length-N sequences equals the inverse DFT of the pointwise product of their DFTs; zero-padding sequences of lengths L_1 and L_2 to N >= L_1 + L_2 - 1 "
         "prevents wraparound aliasing and yields exact linear convolution. When computing real-valued signals, Hermitian symmetry X[N - k] = conj(X[k]) halves memory "
         "and arithmetic by packing a length-N real vector into a length-N/2 complex FFT followed by a single linear recombination pass."),
        ("ho_reason_bayes_kalman", "reasoning_math_logic", "authored_holdout_m54", "authored_holdout_m54",
         "In a discrete-time linear Gaussian state-space model, the latent state evolves as x_t = F x_{t-1} + w_t with process noise w_t ~ N(0, Q), and noisy observations "
         "follow z_t = H x_t + v_t with measurement noise v_t ~ N(0, R). Given posterior mean x_{t-1|t-1} and covariance P_{t-1|t-1}, the Kalman filter prediction step "
         "propagates x_{t|t-1} = F x_{t-1|t-1} and P_{t|t-1} = F P_{t-1|t-1} F^T + Q. Upon receiving observation z_t, the innovation y_t = z_t - H x_{t|t-1} has "
         "covariance S_t = H P_{t|t-1} H^T + R, and the optimal minimum-mean-square-error Kalman gain is K_t = P_{t|t-1} H^T S_t^{-1}. The updated posterior mean is "
         "x_{t|t} = x_{t|t-1} + K_t y_t. To avoid floating-point loss of symmetry or positive semi-definiteness in covariance updates, the Joseph stabilized form "
         "P_{t|t} = (I - K_t H) P_{t|t-1} (I - K_t H)^T + K_t R K_t^T is preferred over (I - K_t H) P_{t|t-1}, because every term remains explicitly symmetric positive "
         "semi-definite even when K_t suffers finite-precision rounding errors."),
        ("ho_reason_prob_concentration", "reasoning_math_logic", "authored_holdout_m54", "authored_holdout_m54",
         "Suppose X_1, ..., X_n are independent random variables bounded almost surely in [a_i, b_i] with sum S_n = sum_{i=1}^n X_i. Hoeffding's lemma bounds the "
         "cumulant generating function of a zero-mean variable supported on [a, b] by ln E[exp(lambda X)] <= lambda^2 (b - a)^2 / 8, from which Chernoff's exponential "
         "Markov trick yields the sub-Gaussian tail bound P(S_n - E[S_n] >= t) <= exp(-2 t^2 / sum_i (b_i - a_i)^2). When the variables have small variance sigma_i^2 "
         "relative to their range M, Bernstein's inequality tightens the tail to exp(-t^2 / (2 * (sum sigma_i^2 + M * t / 3))), exhibiting Gaussian decay for moderate "
         "deviations and sub-exponential decay in the far tail. In empirical evaluation of quantized language models over n = 4,224 token observations, paired differences "
         "between candidate and reference log-probabilities exhibit local autocorrelation within each sequence; therefore reporting both corpus-level means and per-sequence "
         "p95/worst-case quantiles guards against narrow single-domain regressions that a pooled average alone could mask."),
    ]
    seqs = [
        {"id": sid, "domain": dom, "source_type": st, "source_path": sp, "text": txt}
        for (sid, dom, st, sp, txt) in entries
    ]
    h = hashlib.sha256()
    for s in seqs:
        h.update(f"{s['id']}:{s['domain']}:{s['text']}\n".encode("utf-8"))
    return {
        "name": "campaign_vii_m54_final_holdout_4k_corpus",
        "purpose": "FROZEN Campaign VII Final Held-Out 4K Quality Acceptance Corpus (D) — strictly untouched during calibration and policy search",
        "corpus_sha256": h.hexdigest(),
        "target_prefix_tokens": 80,
        "target_scored_tokens_per_seq": 176,
        "sequences": seqs,
    }


def main():
    cal = build_calibration_corpus()
    ho = build_final_holdout_4k_corpus()

    # Load M41 and M47 for strict 10-word shingle overlap verification
    m41 = json.load(open("docs/campaign_vi/m41_datasets.json"))
    m47 = json.load(open("docs/campaign_vi/m47_independent_4k_corpus.json"))

    def collect_shingles(entries):
        s = set()
        for e in entries:
            s |= shingles(e["text"], 10)
        return s

    sh_cal = collect_shingles(cal["sequences"])
    sh_ho = collect_shingles(ho["sequences"])
    sh_m47 = collect_shingles(m47["sequences"])
    m41_all = []
    for k, v in m41.items():
        if isinstance(v, list):
            for item in v:
                if isinstance(item, dict) and "text" in item:
                    m41_all.append(item)
    sh_m41 = collect_shingles(m41_all)

    pairs = [
        ("Cal_A vs Holdout_D", sh_cal & sh_ho),
        ("Cal_A vs M47_C", sh_cal & sh_m47),
        ("Cal_A vs M41_B", sh_cal & sh_m41),
        ("Holdout_D vs M47_C", sh_ho & sh_m47),
        ("Holdout_D vs M41_B", sh_ho & sh_m41),
    ]
    for label, ov in pairs:
        print(f"Overlap {label:22s}: {len(ov)} 10-word shingles")
        if ov:
            print("  SAMPLE:", list(ov)[:3])
        assert len(ov) == 0, f"OVERLAP DETECTED in {label}!"

    # Also verify zero overlap between distinct sequences inside Holdout D
    seen = set()
    for s in ho["sequences"]:
        sh = shingles(s["text"], 10)
        assert not (seen & sh), f"internal overlap in holdout seq {s['id']}"
        seen |= sh

    Path("docs/campaign_vii/m54_calibration_corpus.json").write_text(json.dumps(cal, indent=2) + "\n")
    Path("docs/campaign_vii/m54_final_holdout_4k_corpus.json").write_text(json.dumps(ho, indent=2) + "\n")
    print(f"FROZEN Cal A:     {len(cal['sequences'])} seqs, sha256={cal['corpus_sha256']}")
    print(f"FROZEN Holdout D: {len(ho['sequences'])} seqs, sha256={ho['corpus_sha256']}")


if __name__ == "__main__":
    main()
