"""检索后重排的对照实验：18 题开发集，检索式冻结，离线可跑。

基线是 `scripts/eval_retrieval.py` 的默认口径（扩展 + 术语表合并 + RRF 等权，
k=6）。本脚本只改变 `app.rag.query.retrieve` 的 `rerank` 参数，其余保持一致：

    uv run python ../../scripts/eval_rerank.py            # 汇总表
    uv run python ../../scripts/eval_rerank.py --detail   # 最好配置的逐题名次变化

所有候选都来自同一批 RRF 结果，重排只在召回池内换顺序，不引入新块。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "apps" / "api"))

from ask import load_dotenv  # noqa: E402
from eval_retrieval import CASES, _load_cache  # noqa: E402

# (名称, signal, alpha, terms)
CONFIGS: list[tuple[str, str | None, float, int]] = [
    ("baseline", None, 0.0, 1),
    ("coverage     a=1", "coverage", 1.0, 1),
    ("coverage     a=2", "coverage", 2.0, 1),
    ("idf          a=0.5", "idf", 0.5, 1),
    ("idf          a=1", "idf", 1.0, 1),
    ("idf          a=2", "idf", 2.0, 1),
    ("title        a=1", "title", 1.0, 1),
    ("title        a=2", "title", 2.0, 1),
    ("density      a=1", "density", 1.0, 1),
    ("density      a=2", "density", 2.0, 1),
    ("proximity    a=1", "proximity", 1.0, 1),
    ("proximity    a=2", "proximity", 2.0, 1),
    ("idf_title    a=1.2", "idf_title", 1.2, 1),
    ("idf_title    a=1.5", "idf_title", 1.5, 1),
    ("idf_title    a=2.0", "idf_title", 2.0, 1),
    ("idf_title    a=2.5", "idf_title", 2.5, 1),
    ("idf_coverage a=0.8", "idf_coverage", 0.8, 1),
    ("idf_coverage a=1.2", "idf_coverage", 1.2, 1),
    ("idf_cov_title a=1.2", "idf_coverage_title", 1.2, 1),
    ("idf_title a=2 terms=all", "idf_title", 2.0, 99),
]


def _rank(sections: list[str], expected: str) -> int:
    for i, s in enumerate(sections, start=1):
        if expected in s:
            return i
    return 0


def evaluate(retriever, queries_by_q, signal: str | None, alpha: float, terms: int):
    from app.rag.query import retrieve

    rows = []
    for q, expected in CASES:
        hits = retrieve(
            q,
            retriever=retriever,
            k=6,
            queries=queries_by_q[q],
            rerank=signal,
            rerank_alpha=alpha,
            rerank_terms=terms,
        )
        sections = [h.chunk.section for h in hits]
        rank = _rank(sections, expected)
        rows.append((q, expected, rank, sections[0] if sections else ""))
    hit1 = sum(1 for _, _, r, _ in rows if r == 1)
    hit3 = sum(1 for _, _, r, _ in rows if 1 <= r <= 3)
    return hit1, hit3, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "pdf" / "1706.03762v7.pdf"))
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    from app.parsing.chunker import chunk_pdf
    from app.rag.query import with_offline
    from app.retrieval import BM25

    chunks = chunk_pdf(args.pdf)
    retriever = BM25(chunks)
    cache = _load_cache()
    queries_by_q = {
        q: with_offline(q, cache.get(q) or []) for q, _ in CASES
    }

    results = {}
    print(f"{'配置':<28} {'Hit@1':<10} {'Hit@3':<10}")
    print("-" * 56)
    for label, signal, alpha, terms in CONFIGS:
        h1, h3, rows = evaluate(retriever, queries_by_q, signal, alpha, terms)
        results[label] = (h1, h3, rows, signal, alpha, terms)
        print(f"{label:<28} {h1:>2}/18 {h1/18:>6.1%}  {h3:>2}/18 {h3/18:>6.1%}")

    if args.detail:
        # 选 Hit@1 最高、并列时 Hit@3 最高、再并列时取 alpha 更小的配置
        best_label = max(
            results,
            key=lambda k: (results[k][0], results[k][1], -results[k][4]),
        )
        b1, b3, brows, _, _, _ = results[best_label]
        _, _, base_rows = results["baseline"][:3]
        rank_before = {q: r for q, _, r, _ in base_rows}
        rank_after = {q: r for q, _, r, _ in brows}

        print("\n最好配置：", best_label, f"Hit@1={b1}/18 Hit@3={b3}/18")
        print(f"\n{'问题':<38} {'期望':<24} {'前':>3} {'后':>3}  变化")
        print("-" * 92)
        for q, expected, r, top in brows:
            before = rank_before[q]
            change = "持平" if before == r else (
                f"↑{before - r}" if before and r and r < before else
                f"↓{r - before}" if before and r else
                ("首次命中" if r and not before else "掉出")
            )
            print(f"{q[:36]:<38} {expected[:22]:<24} {before:>3} {r:>3}  {change}")
        print("-" * 92)
        print("前 3：")
        for q, expected, r, top in brows:
            print(f"  {q[:30]:<32} -> {top[:48]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
