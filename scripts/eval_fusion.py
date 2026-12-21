"""BM25 + 向量混合检索融合对照实验（18 题检索评测集）。

用法（在 apps/api 下用项目自带 venv）：
    .venv/Scripts/python.exe ../../scripts/eval_fusion.py
    .venv/Scripts/python.exe ../../scripts/eval_fusion.py --repeats 5

约束：
- 题目与 Hit@1/Hit@3 口径沿用 ``scripts/eval_retrieval.py`` 的 CASES 与判定方式
  （期望小节关键字出现在前 1 / 前 3 条候选的 section 中）；
- 检索词扩展读冻结缓存 ``data/eval_expansions.json``，再并上离线术语表，
  与线上默认路径一致，不调用线上服务，也不重新调用大模型；
- 本地 PDF 与 ``eval_retrieval.py`` 默认相同：``pdf/1706.03762v7.pdf``；
- 向量通道使用本地 ``models/bge-small-en-v1.5``（ONNX + onnxruntime + tokenizers）；
  模型或依赖缺失时跳过向量相关配置并如实记录，不生成假数据。
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _load_cases() -> list[tuple[str, str]]:
    """从 eval_retrieval.py 直接取 CASES，保证题目来源唯一。"""
    path = ROOT / "scripts" / "eval_retrieval.py"
    spec = importlib.util.spec_from_file_location("_eval_retrieval", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.CASES)


# 预注册的判定门槛（先写死再看数字）：
# 18 题里一题 5.6 个百分点，按 E-065 的规矩 <=2 题视为噪声；
# 因此达到"稳定优于基线"候选门槛需要 Hit@1 至少高 2 题且 Hit@3 不下降，
# 并且即使达到门槛也还需要独立留出集复核才考虑接入默认路径。
MIN_HIT1_GAIN = 2


CONFIGS: list[dict] = [
    {
        "name": "bm25",
        "label": "BM25 默认词法链路（扩展 + 术语表 + 内部 RRF）",
        "kind": "lexical",
    },
    {
        "name": "bm25_raw",
        "label": "BM25 零扩展（只查原始问题，参考基线）",
        "kind": "lexical_raw",
    },
    {
        "name": "dense",
        "label": "Dense 单路（同样检索式 + 内部 RRF）",
        "kind": "dense",
    },
    {
        "name": "rrf_60",
        "label": "通道级 RRF(k=60) 等权",
        "kind": "fusion",
        "method": "rrf",
        "rrf_k": 60,
        "weights": (1.0, 1.0),
    },
    {
        "name": "rrf_60_w07_03",
        "label": "通道级 RRF(k=60) 词法 0.7 / 向量 0.3",
        "kind": "fusion",
        "method": "rrf",
        "rrf_k": 60,
        "weights": (0.7, 0.3),
    },
    {
        "name": "weighted_minmax_05_05",
        "label": "加权分数融合 min-max 0.5/0.5",
        "kind": "fusion",
        "method": "weighted",
        "weights": (0.5, 0.5),
        "normalize": "minmax",
    },
    {
        "name": "weighted_minmax_07_03",
        "label": "加权分数融合 min-max 0.7/0.3",
        "kind": "fusion",
        "method": "weighted",
        "weights": (0.7, 0.3),
        "normalize": "minmax",
    },
    {
        "name": "weighted_rank_05_05",
        "label": "加权分数融合 rank 0.5/0.5",
        "kind": "fusion",
        "method": "weighted",
        "weights": (0.5, 0.5),
        "normalize": "rank",
    },
    {
        "name": "weighted_rank_07_03",
        "label": "加权分数融合 rank 0.7/0.3",
        "kind": "fusion",
        "method": "weighted",
        "weights": (0.7, 0.3),
        "normalize": "rank",
    },
]


def _rss_mb() -> float | None:
    """进程常驻内存（Windows 工作集 / Linux RSS）；不可用返回 None。"""
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / 1048576, 2)
    except Exception:  # noqa: BLE001
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(pmc),
                pmc.cb,
            )
            if ok:
                return round(pmc.WorkingSetSize / 1048576, 2)
        except Exception:  # noqa: BLE001
            pass
        return None
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 1048576, 2)
    except Exception:  # noqa: BLE001
        return None


def _rank_from_searcher(searcher, queries: list[str], k: int):
    from app.retrieval import reciprocal_rank_fusion

    rankings = []
    for query in queries:
        hits = searcher.search(query, k=k)
        if hits:
            rankings.append(hits)
    if not rankings:
        return []
    if len(rankings) == 1:
        return list(rankings[0][:k])
    return reciprocal_rank_fusion(rankings, limit=k)


def _apply_fusion(spec: dict, lexical, vector, k: int):
    from app.retrieval.fusion import fuse_hits

    return fuse_hits(
        lexical,
        vector,
        method=spec.get("method", "rrf"),
        rrf_k=spec.get("rrf_k", 60),
        weights=spec.get("weights"),
        normalize=spec.get("normalize", "minmax"),
        limit=k,
    )


def _run_config(spec: dict, item: dict, bm25, dense, k: int):
    kind = spec["kind"]
    if kind == "lexical_raw":
        return _rank_from_searcher(bm25, item["queries_raw"], k)
    if kind == "lexical":
        return _rank_from_searcher(bm25, item["queries_full"], k)
    if kind == "dense":
        return _rank_from_searcher(dense, item["queries_full"], k)
    lexical = _rank_from_searcher(bm25, item["queries_full"], k)
    vector = _rank_from_searcher(dense, item["queries_full"], k)
    return _apply_fusion(spec, lexical, vector, k)


def _expected_rank(hits, expected: str, k: int) -> int | None:
    for idx, hit in enumerate(hits[:k], start=1):
        if expected in (hit.chunk.section or ""):
            return idx
    return None


def _evaluate(configs: list[dict], items: list[dict], bm25, dense, k: int, repeats: int):
    results: dict[str, dict] = {}

    for spec in configs:
        name = spec["name"]
        # 预热 1 遍，随后重复计时；计时包含查询扩展之外的完整检索（通道检索 + 融合），
        # 检索式来自冻结缓存，因此不含大模型调用时间。
        for item in items:
            _run_config(spec, item, bm25, dense, k)

        per_question_ms: dict[int, list[float]] = {i: [] for i in range(len(items))}
        for _ in range(repeats):
            for idx, item in enumerate(items):
                t0 = time.perf_counter()
                _run_config(spec, item, bm25, dense, k)
                per_question_ms[idx].append((time.perf_counter() - t0) * 1000.0)

        all_times = [t for ts in per_question_ms.values() for t in ts]
        avg_ms = round(statistics.fmean(all_times), 3) if all_times else 0.0
        median_ms = round(statistics.median(all_times), 3) if all_times else 0.0

        # tracemalloc：一次完整 18 题通过期间的 Python 分配峰值（不含 onnxruntime 原生内存）。
        gc.collect()
        tracemalloc.start()
        tracemalloc.reset_peak()
        for item in items:
            _run_config(spec, item, bm25, dense, k)
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 逐题最终结果（k 条）与名次
        question_rows = []
        hit1 = hit3 = 0
        for idx, item in enumerate(items):
            hits = _run_config(spec, item, bm25, dense, k)
            rank = _expected_rank(hits, item["expected"], k)
            ok1 = rank == 1
            ok3 = rank is not None and rank <= 3
            hit1 += int(ok1)
            hit3 += int(ok3)
            question_rows.append({
                "index": idx + 1,
                "question": item["question"],
                "expected": item["expected"],
                "rank": rank,
                "hit1": ok1,
                "hit3": ok3,
                "top_section": (hits[0].chunk.section if hits else None),
                "avg_ms": round(statistics.fmean(per_question_ms[idx]), 3),
            })

        results[name] = {
            "label": spec["label"],
            "kind": spec["kind"],
            "method": spec.get("method"),
            "rrf_k": spec.get("rrf_k"),
            "weights": list(spec["weights"]) if spec.get("weights") else None,
            "normalize": spec.get("normalize"),
            "hit1": hit1,
            "hit3": hit3,
            "hit1_pct": round(100.0 * hit1 / len(items), 1),
            "hit3_pct": round(100.0 * hit3 / len(items), 1),
            "avg_ms": avg_ms,
            "median_ms": median_ms,
            "tracemalloc_peak_mb": round(peak_bytes / 1048576, 3),
            "tracemalloc_current_mb": round(current_bytes / 1048576, 3),
            "questions": question_rows,
        }
    return results


def _measure_fusion_overhead(configs: list[dict], items: list[dict], bm25, dense, k: int) -> dict[str, float]:
    """单独测量融合函数本身的耗时（通道排名预先算好，不重复取数）。"""
    channel_cache = []
    for item in items:
        lexical = _rank_from_searcher(bm25, item["queries_full"], k)
        vector = _rank_from_searcher(dense, item["queries_full"], k)
        channel_cache.append((lexical, vector))

    loops = 100
    out: dict[str, float] = {}
    for spec in configs:
        if spec["kind"] != "fusion":
            continue
        for lexical, vector in channel_cache:  # 预热
            _apply_fusion(spec, lexical, vector, k)
        t0 = time.perf_counter()
        for _ in range(loops):
            for lexical, vector in channel_cache:
                _apply_fusion(spec, lexical, vector, k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out[spec["name"]] = round(elapsed_ms / (loops * len(items)), 4)
    return out


def _write_markdown(report: dict, path: Path) -> None:
    meta = report["meta"]
    configs = report["configs"]
    baseline = configs["bm25"]
    lines: list[str] = []
    lines.append("# BM25 + 向量混合检索融合对照实验")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{meta['generated_at']}")
    lines.append("- 脚本：`scripts/eval_fusion.py`")
    lines.append(f"- 评测集：`scripts/eval_retrieval.py` 的 {meta['cases']} 题（同一份 CASES 与 Hit@1/Hit@3 口径）")
    lines.append(f"- 文档：`{meta['pdf']}`，切块 {meta['chunks']} 块，取前 k={meta['k']} 条")
    lines.append("- 检索式：冻结缓存 `data/eval_expansions.json` + 离线术语表（`with_offline`），未调用线上服务")
    lines.append(f"- 计时：预热 1 遍后重复 {meta['repeats']} 遍，均值按 18 题逐题耗时取平均；不含大模型改写时间")
    lines.append("")
    lines.append("## 环境与模型可用性")
    lines.append("")
    lines.append(f"- Python：{meta['deps']['python']}")
    lines.append(f"- onnxruntime：{meta['deps'].get('onnxruntime', '不可用')}；tokenizers：{meta['deps'].get('tokenizers', '不可用')}；numpy：{meta['deps'].get('numpy', '不可用')}")
    if meta["dense"]["available"]:
        lines.append(
            f"- 本地模型：`{meta['dense']['model_dir']}`，维度 {meta['dense']['dim']}；"
            f"加载 {meta['dense']['load_ms']} ms，构建索引 {meta['dense']['build_ms']} ms，"
            f"索引向量占用 {meta['dense']['index_mb']} MB"
        )
    else:
        lines.append(f"- 本地向量模型不可用：{meta['dense'].get('reason', '未知原因')}；向量相关配置已跳过：{meta.get('skipped_configs', [])}")
    lines.append(
        f"- 内存：进程 RSS {meta['memory']['rss_before_dense_mb']} MB（建向量索引前）"
        f" → {meta['memory']['rss_after_dense_build_mb']} MB（建索引后）"
        f" → {meta['memory']['rss_final_mb']} MB（评测结束）；{meta['memory']['method']}"
    )
    lines.append(
        "- 计时说明：本机同时有其他子智能体在并行运行测试，端到端耗时受 CPU 争用影响会波动；"
        "故同时列出平均值与中位数，融合步骤为预计算通道排名后的单独计时。"
    )
    lines.append("")
    lines.append("## 总表")
    lines.append("")
    lines.append("| 配置 | Hit@1 | Hit@3 | ΔHit@1 vs BM25 | 平均耗时 ms/题 | 中位耗时 ms/题 | 融合步骤 ms/题 | tracemalloc 峰值 MB |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cfg in configs.values():
        delta = cfg["hit1"] - baseline["hit1"]
        fusion_ms = cfg.get("fusion_overhead_ms")
        fusion_text = f"{fusion_ms:.4f}" if fusion_ms is not None else "—"
        lines.append(
            f"| {cfg['label']} | {cfg['hit1']}/{meta['cases']} = {cfg['hit1_pct']}% | "
            f"{cfg['hit3']}/{meta['cases']} = {cfg['hit3_pct']}% | {delta:+d} | "
            f"{cfg['avg_ms']:.3f} | {cfg['median_ms']:.3f} | {fusion_text} | "
            f"{cfg['tracemalloc_peak_mb']:.3f} |"
        )
    lines.append("")
    lines.append("## 逐题名次（期望小节在结果中的位置，1 为第一名，— 表示前 k 条未命中）")
    lines.append("")
    names = list(configs.keys())
    header = "| # | 问题 | 期望 | " + " | ".join(names) + " |"
    sep = "|---|---|---|" + "---|" * len(names)
    lines.append(header)
    lines.append(sep)
    for idx in range(meta["cases"]):
        q = configs["bm25"]["questions"][idx]
        cells = []
        for name in names:
            rank = configs[name]["questions"][idx]["rank"]
            cells.append(str(rank) if rank is not None else "—")
        lines.append(
            f"| {idx + 1} | {q['question']} | {q['expected']} | " + " | ".join(cells) + " |"
        )
    lines.append("")
    lines.append("## 与 E-004 的口径差异")
    lines.append("")
    lines.append(
        "- E-004 的双通道 RRF 把「每条检索式 × 每条通道」的排名全部放进同一个 RRF；"
        "本实验先用 RRF 把词法通道内部合成一个 top-k 排名列表、把向量通道内部合成另一个 top-k 列表，"
        "再对这两个列表做融合（对应 `app/retrieval/fusion.py` 的两路输入）。"
    )
    lines.append(
        f"- 复现值：BM25 默认链路 {baseline['hit1']}/18、{baseline['hit3']}/18；"
        + (
            f"Dense 单路 {configs['dense']['hit1']}/18、{configs['dense']['hit3']}/18。"
            if "dense" in configs else "Dense 未运行。"
        )
    )
    lines.append("")
    lines.append("## 结论与决策")
    lines.append("")
    lines.append(f"- 预注册门槛：融合配置 Hit@1 至少比 BM25 基线高 {MIN_HIT1_GAIN} 题且 Hit@3 不低于基线，才算达到候选门槛；达到门槛仍需独立留出集复核。")
    conclusion = report["conclusion"]
    lines.append(f"- 达到门槛的配置：{('、'.join(conclusion['candidates']) if conclusion['candidates'] else '无')}。")
    lines.append(f"- 是否接入默认路径/开关：{conclusion['integration']}")
    lines.append(f"- 局限：样本量仅 {meta['cases']} 题、单一论文；一题等于 5.6 个百分点，<=2 题的差异按仓库既有规矩视为噪声；本次没有跑留出集。")
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("cd apps/api")
    lines.append(".venv/Scripts/python.exe ../../scripts/eval_fusion.py")
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "pdf" / "1706.03762v7.pdf"))
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out-json", default=str(ROOT / "build" / "eval-fusion.json"))
    ap.add_argument("--out-md", default=str(ROOT / "build" / "eval-fusion.md"))
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "apps" / "api"))
    sys.path.insert(0, str(ROOT / "scripts"))

    from app.parsing.chunker import chunk_pdf
    from app.rag.glossary import expand_offline
    from app.rag.query import with_offline
    from app.retrieval import BM25
    from app.retrieval.embeddings import DEFAULT_MODEL_DIR, load_embedder

    cases = _load_cases()
    cache_path = ROOT / "data" / "eval_expansions.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    missing_cache = [q for q, _ in cases if q not in cache]

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"找不到论文 PDF：{pdf_path}")
        return 2

    chunks = chunk_pdf(str(pdf_path))
    bm25 = BM25(chunks)

    items = []
    for question, expected in cases:
        cached = cache.get(question, [])
        queries_full = with_offline(question, cached)
        # 保证默认链路一定包含离线术语表（即使缓存里只有模型改写那一组）。
        for extra in expand_offline(question):
            if extra not in queries_full:
                queries_full.append(extra)
        items.append({
            "question": question,
            "expected": expected,
            "queries_raw": [question],
            "queries_full": queries_full,
        })

    deps = {"python": platform.python_version()}
    for mod in ("onnxruntime", "tokenizers", "numpy"):
        try:
            deps[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            deps[mod] = "不可用"

    rss_before_dense = _rss_mb()

    dense = None
    dense_meta: dict = {
        "model_dir": str(DEFAULT_MODEL_DIR.relative_to(ROOT)).replace("\\", "/"),
        "available": False,
    }
    t0 = time.perf_counter()
    embedder = load_embedder()
    load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if embedder is None:
        dense_meta["reason"] = "load_embedder() 返回 None：模型文件或 onnxruntime/tokenizers 依赖缺失"
    else:
        from app.retrieval.dense import DenseIndex

        t0 = time.perf_counter()
        try:
            dense = DenseIndex.build(chunks, embedder)
            build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            dense_meta.update({
                "available": True,
                "dim": int(embedder.dim),
                "load_ms": load_ms,
                "build_ms": build_ms,
                "index_mb": round(dense.embeddings.nbytes / 1048576, 3),
            })
        except Exception as exc:  # noqa: BLE001 —— 向量通道失败时退化为只跑词法
            dense = None
            dense_meta["reason"] = f"构建向量索引失败：{type(exc).__name__}: {exc}"

    rss_after_dense = _rss_mb()

    active_configs = [
        cfg for cfg in CONFIGS
        if cfg["kind"] in {"lexical", "lexical_raw"} or dense is not None
    ]
    results = _evaluate(active_configs, items, bm25, dense, args.k, args.repeats)

    skipped: list[str] = []
    if dense is not None:
        overhead = _measure_fusion_overhead(active_configs, items, bm25, dense, args.k)
        for name, ms in overhead.items():
            results[name]["fusion_overhead_ms"] = ms
    else:
        skipped = [cfg["name"] for cfg in CONFIGS if cfg["name"] not in results]

    baseline = results["bm25"]
    candidates = []
    comparisons = {}
    for name, cfg in results.items():
        if cfg.get("kind") != "fusion":
            continue
        delta1 = cfg["hit1"] - baseline["hit1"]
        delta3 = cfg["hit3"] - baseline["hit3"]
        comparisons[name] = {"delta_hit1": delta1, "delta_hit3": delta3}
        if delta1 >= MIN_HIT1_GAIN and delta3 >= 0:
            candidates.append(name)

    if candidates:
        integration = (
            "达到候选门槛，但本次按预注册规则不直接改默认路径；需先在独立留出集复核，"
            "若仍稳定优于基线再以默认关闭的环境变量开关接入（沿用 200 块上限护栏）。"
        )
    else:
        integration = "未达到门槛，不修改 query.py 默认路径，不接入运行期开关；只记录负结果。"

    report = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script": "scripts/eval_fusion.py",
            "pdf": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
            "chunks": len(chunks),
            "cases": len(items),
            "k": args.k,
            "repeats": args.repeats,
            "query_cache": "data/eval_expansions.json",
            "missing_cache_questions": missing_cache,
            "deps": deps,
            "dense": dense_meta,
            "skipped_configs": skipped,
            "memory": {
                "rss_before_dense_mb": rss_before_dense,
                "rss_after_dense_build_mb": rss_after_dense,
                "rss_final_mb": _rss_mb(),
                "method": "进程 RSS（psutil / 系统 API）；tracemalloc 为 Python 分配峰值，不含 onnxruntime 原生内存。RSS 为进程级数字，非单配置差值。",
            },
        },
        "configs": results,
        "conclusion": {
            "baseline": "bm25",
            "min_hit1_gain": MIN_HIT1_GAIN,
            "comparisons_vs_baseline": comparisons,
            "candidates": candidates,
            "integration": integration,
            "limitations": "18 题、单一论文、无留出集；一题 5.6 个百分点，<=2 题按仓库规则视为噪声。",
        },
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(report, out_md)

    print(f"chunks={len(chunks)} dense={'yes' if dense is not None else 'no'} "
          f"dense_build_ms={dense_meta.get('build_ms', '-')}")
    print(f"{'config':<24} {'Hit@1':>8} {'Hit@3':>8} {'avg_ms':>9} {'fusion_ms':>10}")
    for name, cfg in results.items():
        fusion_ms = cfg.get("fusion_overhead_ms")
        fusion_text = f"{fusion_ms:.4f}" if fusion_ms is not None else "-"
        print(f"{name:<24} {cfg['hit1']:>3}/{len(items):<4} {cfg['hit3']:>3}/{len(items):<4} "
              f"{cfg['avg_ms']:>9.3f} {fusion_text:>10}")
    print(f"candidates={candidates or 'none'}")
    print(f"wrote {out_json.relative_to(ROOT)} and {out_md.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
