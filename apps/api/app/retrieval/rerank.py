"""检索后重排：不引入新模型、不联网的若干词法重排信号。

背景
----
多路召回用 RRF 融合时只吃名次、丢掉分数（见 `bm25.reciprocal_rank_fusion`），
于是"排名第一"和"勉强上榜"在融合结果里只差 1/61 与 1/66。
如果块里其实同时出现了问题里的若干关键词，这个信息在 RRF 之后就没有了。

本模块在融合结果之上再做一次打分，把已经召回到的候选按"和检索词的贴合程度"
重新排序。**默认关闭**：只有 `retrieve(rerank=...)` 显式指定时才生效，
不改动现有检索路径。

信号都用检索式里已经出现的词，不调用模型、不下载任何东西：

- `coverage`：主检索式里有多少比例的不同词出现在块内（标题 + 正文）。
- `idf`：出现在块内的主检索式词的 IDF 之和，按候选池里的最大值归一化。
  越罕见、越有区分度的词命中，分越高。
- `title`：主检索式里有多少比例的词出现在本节标题里。
- `density`：命中词数除以块长的平方根。只按词数比会偏好长块，
  这个信号反过来给短而集中的块加分。
- `proximity`：命中词在块内的最小跨度。几个检索词挨得越近（像短语），
  越可能是真正讲这件事的块。

主检索式默认取 `queries[0]`：`rag/query.py` 里已有说明——第一条是模型对
原问题的直译，后两条是同义改写，更容易跑偏。用全部检索式会把术语表补进来的
近义词也算进去，实测反而稀释了区分度。

输入是已经融合好的 `Hit` 列表，输出是同一批 `Hit`（只改顺序），
因此重排不会引入新的候选，只会在召回池内调整名次。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.parsing.text_index import split_tokens
from app.retrieval.bm25 import Hit, stem

SIGNALS = ("coverage", "idf", "title", "density", "proximity")

# 单个信号两两组合时用的名字（下划线连接）
_COMBOS: dict[str, tuple[tuple[str, float], ...]] = {
    "coverage": (("coverage", 1.0),),
    "idf": (("idf", 1.0),),
    "title": (("title", 1.0),),
    "density": (("density", 1.0),),
    "proximity": (("proximity", 1.0),),
    "idf_title": (("idf", 0.7), ("title", 0.3)),
    "idf_coverage": (("idf", 0.6), ("coverage", 0.4)),
    "idf_coverage_title": (("idf", 0.5), ("coverage", 0.3), ("title", 0.2)),
}


@dataclass(frozen=True, slots=True)
class _Features:
    coverage: float
    idf: float          # 原始 IDF 命中量，池内归一化在 scorer 里做
    title: float
    density: float
    proximity: float


def _matched_terms(hit: Hit, qterms: set[str]) -> set[str]:
    text = f"{hit.chunk.section} {hit.chunk.text}"
    return {stem(t) for t in split_tokens(text)} & qterms


def _title_matches(hit: Hit, qterms: set[str]) -> set[str]:
    return {stem(t) for t in split_tokens(hit.chunk.section)} & qterms


def _proximity(hit: Hit, qterms: set[str]) -> float:
    """命中词在块内的最小跨度密度：max(不同命中词数 / 跨度)。

    跨度按 token 计。几个检索词连续出现时接近 1，散落全篇时接近 0。
    这是"伪短语"信号：真正的答案句通常把关键词放在一起。
    """
    tokens = [stem(t) for t in split_tokens(f"{hit.chunk.section} {hit.chunk.text}")]
    positions = [(i, tok) for i, tok in enumerate(tokens) if tok in qterms]
    if not positions:
        return 0.0
    best = 0.0
    for a in range(len(positions)):
        seen: set[str] = set()
        for b in range(a, len(positions)):
            seen.add(positions[b][1])
            span = positions[b][0] - positions[a][0] + 1
            best = max(best, len(seen) / span)
    return best


def _features(hit: Hit, qterms: set[str], idf: dict[str, float]) -> _Features:
    hit_terms = _matched_terms(hit, qterms)
    n = max(1, len(qterms))
    return _Features(
        coverage=len(hit_terms) / n,
        idf=sum(idf.get(t, 0.0) for t in hit_terms),
        title=len(_title_matches(hit, qterms)) / n,
        density=len(hit_terms) / math.sqrt(max(1, hit.chunk.n_tokens)),
        proximity=_proximity(hit, qterms),
    )


def rerank_hits(
    hits: list[Hit],
    queries: list[str],
    *,
    signal: str = "idf",
    alpha: float = 1.0,
    terms: int = 1,
    idf: dict[str, float] | None = None,
) -> list[Hit]:
    """按 `signal` 对已融合的候选重新排序；默认路径不会走到这里。

    `score = rrf_norm + alpha * signal_norm`。`rrf_norm` 与信号都在候选池内
    归一化到 [0, 1]，保证 alpha 的物理意义是"一个信号满分能顶几个名次分"。
    `terms` 控制用前几条检索式的词；默认只用第一条（最贴题的那条）。
    """
    if not hits or signal not in _COMBOS:
        return hits
    src = queries[:terms] if queries else []
    qterms = {stem(t) for q in src for t in split_tokens(q)}
    if not qterms:
        return hits
    idf = idf or {}

    feats = [_features(h, qterms, idf) for h in hits]
    raw_idf = [f.idf for f in feats]
    max_idf = max(raw_idf) or 1.0
    # density / proximity 与 coverage / title 量纲差很远，按池内最大值缩到 [0,1]。
    max_density = max(f.density for f in feats) or 1.0
    max_prox = max(f.proximity for f in feats) or 1.0

    def _value(f: _Features, name: str) -> float:
        if name == "coverage":
            return f.coverage
        if name == "idf":
            return f.idf / max_idf
        if name == "title":
            return f.title
        if name == "density":
            return f.density / max_density
        if name == "proximity":
            return f.proximity / max_prox
        return 0.0

    weights = _COMBOS[signal]
    signals = [sum(w * _value(f, name) for name, w in weights) for f in feats]

    scores = [h.score for h in hits]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    order = sorted(
        range(len(hits)),
        key=lambda i: (-((scores[i] - lo) / span + alpha * signals[i]), i),
    )
    return [hits[i] for i in order]
