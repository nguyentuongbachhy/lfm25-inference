#!/usr/bin/env python3
"""Build a strictly independent ~4,224-token multi-domain corpus for M47.2.

Zero overlap with Campaign VI M41 calibration/dev/held-out splits.
Records exact local file provenance and SHA-256 hashes for every entry.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_slice(path_str: str, start_char: int, max_chars: int) -> tuple[str, str]:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    raw = p.read_bytes()
    file_hash = sha256_bytes(raw)
    text = raw.decode("utf-8", errors="replace")
    chunk = text[start_char : start_char + max_chars].strip()
    return chunk, file_hash


LOCAL_SOURCES = [
    # 1. Out-of-domain Unix / Linux system documentation
    (
        "ood_git_readme",
        "out_of_domain_unix_docs",
        "/usr/share/doc/git/README.md",
        0,
        2400,
    ),
    (
        "ood_gcc_bugs",
        "out_of_domain_unix_docs",
        "/usr/share/doc/gcc-11/README.Bugs",
        0,
        2400,
    ),
    (
        "ood_mandb_faq",
        "out_of_domain_unix_docs",
        "/usr/share/doc/man-db/FAQ",
        0,
        2400,
    ),
    (
        "ood_tinfo_faq",
        "out_of_domain_unix_docs",
        "/usr/share/doc/libtinfo6/FAQ",
        0,
        2400,
    ),
    # 2. Systems & Architecture Technical Prose (Campaign I-IV docs, never in M41)
    (
        "sys_architecture",
        "systems_architecture_prose",
        "docs/campaign/architecture.md",
        0,
        2400,
    ),
    (
        "sys_invariants",
        "systems_architecture_prose",
        "docs/campaign/invariants_and_lifecycle.md",
        0,
        2400,
    ),
    (
        "sys_benchmark_method",
        "systems_architecture_prose",
        "docs/campaign/benchmark_methodology.md",
        0,
        2400,
    ),
    (
        "sys_optimization",
        "systems_architecture_prose",
        "docs/optimization.md",
        0,
        2400,
    ),
    # 3. Source Code (Rust + CUDA production files, never in M41)
    (
        "code_scheduler_planner",
        "source_code_rust_cuda",
        "src/scheduler/planner.rs",
        0,
        2800,
    ),
    (
        "code_cache_radix",
        "source_code_rust_cuda",
        "src/cache/radix.rs",
        0,
        2800,
    ),
    (
        "code_cuda_attention",
        "source_code_rust_cuda",
        "kernels/attention.cu",
        0,
        2800,
    ),
    (
        "code_cuda_sampling",
        "source_code_rust_cuda",
        "kernels/sampling.cu",
        0,
        2800,
    ),
    # 4. Structured JSON, Jinja Templates, and Capability Specs (never in M41)
    (
        "spec_bench_cold_json",
        "structured_json_spec",
        "docs/campaign/final_benchmark_cold.json",
        0,
        2800,
    ),
    (
        "spec_bench_warm_json",
        "structured_json_spec",
        "docs/campaign/final_benchmark_warm.json",
        1500,
        2800,
    ),
    (
        "spec_chat_template",
        "structured_json_spec",
        "models/LFM2.5-1.2B-Instruct/chat_template.jinja",
        0,
        2800,
    ),
    (
        "spec_capability_matrix",
        "structured_json_spec",
        "docs/campaign/capability_matrix.md",
        0,
        2800,
    ),
]

AUTHORED_INDEPENDENT = [
    # 5. Multilingual Technical & Scientific Prose (VI, FR, ZH, DE/ES)
    (
        "ml_vietnamese_grid",
        "multilingual_prose",
        "Hệ thống lưới điện thông minh hiện đại kết hợp cảm biến đo lường pha đồng bộ với thuật toán điều độ thời gian thực nhằm cân bằng cung cầu khi tỷ trọng điện gió và điện mặt trời tăng cao. "
        "Khác với các nhà máy nhiệt điện truyền thống có quán tính cơ học lớn giúp ổn định tần số xoay chiều năm mươi héc, bộ biến tần điện tử của nguồn năng lượng tái tạo phản ứng rất nhanh nhưng thiếu quán tính tự nhiên. "
        "Do đó, các kỹ sư điều khiển phát triển mô hình máy phát đồng bộ ảo để mô phỏng đặc tính quán tính và độ giảm chấn ngay trong phần mềm điều khiển của bộ biến tần công suất. "
        "Khi xảy ra sự cố mất một tổ máy phát lớn hoặc ngắn mạch trên đường dây truyền tải cao áp, hệ thống lưu trữ năng lượng bằng pin lithium-ion phải bơm công suất tác dụng trong vòng vài chục mili giây để ngăn tần số sụt giảm dưới ngưỡng bảo vệ. "
        "Song song với điều khiển sơ cấp cục bộ, trung tâm điều độ quốc gia chạy bài toán tối ưu hóa trào lưu công suất có ràng buộc an ninh cứ mỗi năm phút một lần. "
        "Thuật toán này tính đến giới hạn phát nhiệt của dây dẫn trên không, dự báo bức xạ mặt trời theo ảnh vệ tinh, chi phí khởi động của tuabin khí chu trình hỗn hợp và biên độ điện áp tại các nút phụ tải trọng yếu. "
        "Ngoài ra, cơ chế đáp ứng phụ tải cho phép các khu công nghiệp và trạm sạc xe điện tự động điều chỉnh công suất tiêu thụ theo tín hiệu giá điện biến động từng giờ, giảm áp lực đầu tư mở rộng trạm biến áp mới mà vẫn bảo đảm độ tin cậy cung cấp điện liên tục cho toàn vùng kinh tế trọng điểm.",
    ),
    (
        "ml_french_oceanography",
        "multilingual_prose",
        "La circulation thermohaline mondiale joue un rôle fondamental dans la régulation du climat terrestre en redistribuant la chaleur accumulée dans les régions tropicales vers les hautes latitudes. "
        "Dans l'Atlantique Nord, les eaux chaudes et salées transportées par la dérive nord-atlantique se refroidissent au contact de l'atmosphère polaire, deviennent plus denses et plongent vers les abysses pour former l'eau profonde nord-atlantique. "
        "Ce moteur convectif dépend d'un équilibre délicat entre la température superficielle et la salinité, car un apport massif d'eau douce provenant de la fonte de la calotte glaciaire du Groenland diminue la densité de surface et peut ralentir la plongée des masses d'eau. "
        "Pour suivre l'évolution de ce système complexe, les océanographes déploient un réseau international de plusieurs milliers de flotteurs autonomes dérivants capables de mesurer la pression, la température et la conductivité électrique jusqu'à deux mille mètres de profondeur. "
        "Chaque flotteur remonte périodiquement à la surface tous les dix jours afin de transmettre ses profils hydrologiques par liaison satellitaire avant de replonger dans son cycle de dérive. "
        "En combinant ces observations in situ avec l'altimétrie radar spatiale et des modèles numériques de dynamique des fluides géophysiques, les chercheurs parviennent à assimiler les données en temps quasi réel. "
        "Cette assimilation réduit les incertitudes sur le stockage thermique océanique, améliore la prévision saisonnière des phénomènes cycloniques et permet d'estimer plus précisément la dilatation thermique responsable d'une part importante de l'élévation du niveau moyen des mers au cours du vingt-et-unième siècle.",
    ),
    (
        "ml_chinese_compilers",
        "multilingual_prose",
        "现代优化编译器在将高级程序设计语言翻译为高效机器指令的过程中，广泛采用静态单赋值形式作为核心中间表示。在静态单赋值图中，每一个虚拟寄存器只会被定值一次，而在控制流汇聚的基本块入口处，编译器插入特殊的合并节点来根据前驱路径选择对应的变量版本。这种表示方法显著简化了稀疏条件常量传播、全局值编号以及死代码消除等关键分析遍的实现复杂度，因为数据依赖边直接编码在使用点与唯一定值点之间，不再需要反复迭代求解传统的数据流到达定值方程。随着指令级并行度和向量单元宽度的不断提升，循环优化阶段的重要性日益突出。多面体模型将嵌套循环的迭代空间抽象为整数格点集合，并通过仿射变换统一描述循环交换、分块、融合与歪斜等重构策略，从而在保证数据依赖顺序不被破坏的前提下最大化缓存局部性与单指令多数据通道利用率。在后端代码生成阶段，指令调度器必须在隐藏访存延迟与控制寄存器压力之间做出精细权衡：如果过早提升大量加载指令，活跃变量区间会相互重叠，导致图着色寄存器分配器不得不生成昂贵的栈溢出读写代码。因此，工业级编译器通常结合目标微架构的发射端口模型、功能单元流水线延迟表以及启发式回溯策略，在编译时间预算内协同完成指令选择、调度与寄存器分配，确保生成的二进制程序在真实工作负载上获得稳定可预测的性能表现。",
    ),
    (
        "ml_german_spanish_metrology",
        "multilingual_prose",
        "Die moderne optische Frequenzmetrologie stützt sich auf phasenkohärente Frequenzkämme, die ultrakurze Laserpulse in einem exakt stabilisierten zeitlichen Abstand aussenden. Im Frequenzraum entspricht diese Pulsfolge einem gleichmäßigen Kamm aus Hunderttausenden schmalbandiger Spektrallinien, deren Abstand durch die Wiederholrate des Resonators bestimmt wird. Durch die Kopplung der Träger-Einhüllenden-Versatzfrequenz an eine hochstabile Referenz lässt sich jede einzelne optische Linie mit einer relativen Unsicherheit im Bereich von zehn hoch minus achtzehn vermessen. "
        "En paralelo, los relojes atómicos de red óptica confinan miles de átomos neutros de estroncio o iterbio en potenciales periódicos creados por láseres estacionarios ajustados a una longitud de onda mágica. A dicha longitud de onda, los desplazamientos de energía inducidos por el campo óptico sobre el estado fundamental y el estado excitado se cancelan con extraordinaria precisión, evitando perturbaciones sistemáticas durante la interrogación espectroscópica. "
        "Die Verbindung zwischen solchen optischen Uhren über phasenstabilisierte Glasfaserstrecken ermöglicht nicht nur eine zukünftige Neudefinition der Sekunde im Internationalen Einheitensystem, sondern eröffnet auch die relativistische Geodäsie. Schon ein Höhenunterschied von wenigen Zentimetern im Schwerefeld der Erde verursacht aufgrund der gravitativen Zeitdilatation eine messbare Frequenzverschiebung zwischen zwei entfernten Laboratorien, wodurch sich langfristige Bewegungen der Erdkruste und Veränderungen des Grundwasserspiegels kontinuierlich beobachten lassen.",
    ),
    # 6. Reasoning, Mathematics, Queueing Theory, and Formal Logic
    (
        "reason_queueing_littles_law",
        "reasoning_math_logic",
        "Consider a single-server M/M/1 queueing system with Poisson arrival rate lambda and exponentially distributed service times with mean 1/mu, where utilization rho = lambda / mu satisfies 0 < rho < 1. "
        "To derive the steady-state distribution pi_n of having n customers in the system, write the global balance equations for the birth-death Markov chain. "
        "For state 0, the rate of leaving state 0 equals the rate of entering state 0, giving lambda * pi_0 = mu * pi_1, so pi_1 = rho * pi_0. "
        "By induction on n >= 1, detailed balance across the cut between states n-1 and n yields lambda * pi_{n-1} = mu * pi_n, hence pi_n = rho^n * pi_0. "
        "Normalization requires sum_{n=0}^{infinity} rho^n * pi_0 = 1, which converges because rho < 1 to pi_0 / (1 - rho) = 1, yielding pi_0 = 1 - rho and pi_n = (1 - rho) * rho^n. "
        "The expected number of customers in the system is L = sum_{n=0}^{infinity} n * (1 - rho) * rho^n = rho / (1 - rho). "
        "Applying Little's Law L = lambda * W, the mean sojourn time is W = L / lambda = 1 / (mu - lambda). "
        "Now suppose an engineer doubles both the arrival rate and the service rate simultaneously: lambda' = 2 * lambda and mu' = 2 * mu. "
        "The utilization rho' = lambda' / mu' remains identical, so the expected queue length L' = rho / (1 - rho) does not change at all. "
        "However, the mean response time becomes W' = 1 / (2*mu - 2*lambda) = W / 2, cutting total latency exactly in half. "
        "In contrast, running two independent M/M/1 servers each at rate mu handling split arrival rate lambda yields two queues with identical utilization rho, leaving mean response time at W rather than W / 2. "
        "This demonstrates why consolidating capacity into a single faster server strictly dominates statically partitioned slower servers under heavy variability, whereas a shared-queue M/M/2 system improves queueing delay while keeping service time fixed at 1/mu.",
    ),
    (
        "reason_linear_algebra_svd",
        "reasoning_math_logic",
        "Let A be a real m-by-n matrix with singular value decomposition A = U Sigma V^T, where U is m-by-m orthogonal, V is n-by-n orthogonal, and Sigma is m-by-n diagonal with non-negative singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0, where r = rank(A). "
        "By the Eckart-Young-Mirsky theorem, for any target rank k < r, the best rank-k approximation A_k to A in both the Frobenius norm and the spectral (operator 2-) norm is obtained by truncating the expansion to the top k singular triplets: A_k = sum_{i=1}^{k} sigma_i u_i v_i^T. "
        "Let us verify the exact error in both norms. Because orthogonal transformations preserve the Frobenius norm and spectral norm, ||A - A_k||_F = ||U^T (A - A_k) V||_F = ||Sigma - Sigma_k||_F = sqrt(sum_{i=k+1}^{r} sigma_i^2). "
        "Similarly, the spectral norm error equals the largest remaining singular value: ||A - A_k||_2 = sigma_{k+1}. "
        "Now connect this to matrix quantization error E = Q(W) - W when applying a linear layer y = W x to an input vector x drawn from a distribution with second-moment matrix C = E[x x^T]. "
        "The expected squared output error is E[||E x||_2^2] = E[tr(E x x^T E^T)] = tr(E C E^T) = ||E C^{1/2}||_F^2. "
        "Notice that minimizing plain weight Frobenius error ||E||_F^2 treats all input directions isotropically, corresponding to C = I. "
        "When activation covariance C is strongly anisotropic—meaning a few outlier channels carry much larger variance lambda_j—the error projected onto those high-variance directions is amplified proportionally to lambda_j. "
        "Therefore, either reducing group size along the input dimension K or preserving high-sensitivity projections at higher bit-width directly bounds tr(E C E^T) far more effectively than uniform weight-space RMSE minimization alone.",
    ),
    (
        "reason_distributed_consensus",
        "reasoning_math_logic",
        "In an asynchronous crash-stop distributed system with n processes of which at most f may fail, consider quorum-based state machine replication. "
        "Safety requires that any two write quorums Q_w1 and Q_w2 intersect in at least one non-faulty process, or more generally that every read quorum Q_r intersects every write quorum Q_w in at least one process so that a read cannot miss the latest committed value. "
        "For crash failures (non-Byzantine), choosing |Q_w| + |Q_r| > n guarantees Q_w intersect Q_r is non-empty by the pigeonhole principle. "
        "To also ensure liveness when f processes have crashed, no quorum may require more than n - f responses, so |Q_w| <= n - f and |Q_r| <= n - f. "
        "Combining both inequalities yields 2(n - f) >= |Q_w| + |Q_r| >= n + 1, which simplifies to n >= 2f + 1. "
        "With majority quorums of size floor(n/2) + 1, the system tolerates f = floor((n-1)/2) crashes while maintaining intersection. "
        "Now contrast this with Byzantine failures, where up to f faulty nodes may send conflicting signed or unsigned messages to different peers. "
        "If two quorums intersect in only f nodes, all nodes in the intersection could be Byzantine and equivocate, hiding a committed decision from a subsequent quorum. "
        "Thus safety requires every pair of quorums to intersect in at least f + 1 nodes so at least one honest node witnesses both operations: |Q_1| + |Q_2| - n >= f + 1. "
        "Combined with the liveness constraint |Q| <= n - f, we obtain 2(n - f) - n >= f + 1, hence n >= 3f + 1 with quorum size 2f + 1. "
        "This single counting argument explains why Raft and Paxos require 2f + 1 replicas whereas PBFT and HotStuff require 3f + 1 replicas under partial synchrony.",
    ),
    (
        "reason_combinatorics_dp",
        "reasoning_math_logic",
        "Suppose we have N independent items where item i has M discrete configuration options. Option j of item i incurs a resource cost c_{i,j} >= 0 and an additive quality penalty p_{i,j} >= 0. "
        "We seek to select exactly one option x_i in {1, ..., M} for each item i such that total resource cost sum_i c_{i, x_i} <= B while minimizing total penalty sum_i p_{i, x_i}. "
        "This is the Multiple-Choice Knapsack Problem (MCKP). First, within any single class i, option a strictly dominates option b if c_{i,a} <= c_{i,b} and p_{i,a} <= p_{i,b} with at least one strict inequality; dominated options can be discarded immediately because replacing b with a never increases cost or penalty. "
        "After pruning dominated options and sorting the remaining options of class i in increasing order of cost c_{i,1} < c_{i,2} < ... < c_{i,k}, the corresponding penalties must be strictly decreasing: p_{i,1} > p_{i,2} > ... > p_{i,k}. "
        "For the linear programming relaxation where fractional selections are allowed, we further compute the lower convex hull of (c_{i,j}, p_{i,j}) points in each class. "
        "Each edge from j-1 to j on the hull has an incremental penalty-saved-per-unit-cost slope s_{i,j} = (p_{i,j-1} - p_{i,j}) / (c_{i,j} - c_{i,j-1}) > 0, strictly decreasing along the hull. "
        "Sorting all incremental edges across all N classes by decreasing slope and greedily upgrading items until the budget B is exhausted solves the LP relaxation optimally in O(NM log(NM)) time, leaving at most one fractional split item. "
        "However, when the true system objective is non-additive due to cross-layer error compounding, the additive surrogate serves as an informed candidate generator whose top Pareto points must be verified directly under full end-to-end evaluation.",
    ),
]


def main() -> None:
    entries = []
    for entry_id, domain, src_path, start_c, max_c in LOCAL_SOURCES:
        text, src_hash = read_slice(src_path, start_c, max_c)
        entries.append(
            {
                "id": entry_id,
                "domain": domain,
                "source_type": "local_file",
                "source_path": src_path,
                "source_file_sha256": src_hash,
                "char_offset": start_c,
                "char_len": len(text),
                "text_sha256": sha256_bytes(text.encode("utf-8")),
                "text": text,
            }
        )
    for entry_id, domain, text in AUTHORED_INDEPENDENT:
        entries.append(
            {
                "id": entry_id,
                "domain": domain,
                "source_type": "authored_m47_independent",
                "source_path": "authored_inline_m47_2",
                "source_file_sha256": None,
                "char_offset": 0,
                "char_len": len(text),
                "text_sha256": sha256_bytes(text.encode("utf-8")),
                "text": text,
            }
        )

    # Verify zero overlap with M41 datasets
    m41 = json.loads((ROOT / "docs/campaign_vi/m41_datasets.json").read_text())
    m41_hashes = set()
    for split in ("calibration_split", "dev_validation_split", "heldout_acceptance_split"):
        for item in m41[split]:
            m41_hashes.add(sha256_bytes(item["text"].encode("utf-8")))
    for e in entries:
        assert e["text_sha256"] not in m41_hashes, f"Overlap detected for {e['id']}"

    corpus_h = hashlib.sha256()
    for e in entries:
        corpus_h.update(f"{e['id']}:{e['domain']}:{e['text']}\n".encode("utf-8"))
    corpus_sha256 = corpus_h.hexdigest()

    manifest = {
        "schema_version": 1,
        "name": "m47_independent_4k_acceptance_corpus",
        "description": (
            "Strictly independent 24-sequence, 6-domain local acceptance corpus for M47.2. "
            "Sourced from local Unix docs, Campaign I-IV repo docs/code/JSON, and newly authored "
            "multilingual/reasoning passages. Zero overlap with M41 calibration/dev/held-out splits."
        ),
        "corpus_sha256": corpus_sha256,
        "target_prefix_tokens": 80,
        "target_scored_tokens_per_seq": 176,
        "target_total_scored_tokens": 24 * 176,
        "pre_registered_thresholds": {
            "quality_accepted_opt_in_strict": {
                "non_finite_logits": 0,
                "corpus_ppl_delta_pct_max": 3.0,
                "worst_domain_ppl_delta_pct_max": 5.0,
                "p95_seq_ppl_delta_pct_max": 5.0,
                "worst_seq_ppl_delta_pct_max": 8.0,
                "mean_kl_max": 0.025,
                "p95_kl_max": 0.100,
                "top1_agreement_min": 0.920,
                "top5_overlap_min": 0.880,
                "needle_2k_pass": True,
                "needle_4k_pass": True,
                "json_valid_min": 4,
            },
            "balanced_diagnostic_reference": {
                "non_finite_logits": 0,
                "corpus_ppl_delta_pct_max": 5.0,
                "mean_kl_max": 0.060,
                "top1_agreement_min": 0.880,
                "needle_2k_pass": True,
                "needle_4k_pass": True,
                "json_valid_min": 4,
            },
            "rejected_severe_degradation": {
                "corpus_ppl_delta_pct_gt": 10.0,
                "mean_kl_gt": 0.100,
                "or_any_non_finite_or_failed_needle_or_json": True,
            },
        },
        "sequences": entries,
    }

    out_path = ROOT / "docs/campaign_vi/m47_independent_4k_corpus.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} ({len(entries)} sequences, corpus_sha256={corpus_sha256[:16]}...)")
    for d in sorted(set(e["domain"] for e in entries)):
        cnt = sum(1 for e in entries if e["domain"] == d)
        min_c = min(e["char_len"] for e in entries if e["domain"] == d)
        print(f"  domain={d:28s} count={cnt} min_chars={min_c}")


if __name__ == "__main__":
    main()
