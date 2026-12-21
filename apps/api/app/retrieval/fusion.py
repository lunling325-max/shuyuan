"""词法排名与向量排名的融合：RRF 与加权分数融合。

纯函数模块：不读环境变量、不加载模型、不联网，也不改动输入列表与元素。

元素身份（去重键）按以下顺序取：
- `Hit` 或带 `.chunk` 的对象：取 `.chunk.index`；
- 带 `.index` 的对象：取 `.index`；
- 整数/字符串等可哈希值：取自身；
- 其余不可哈希对象：退回 `id(item)`。

两种融合方式：
- RRF：`score(d) = Σ w_i / (k + rank_i(d))`，只看名次，默认 `k=60`；
- 加权分数融合：每一路先把分数归一化到 `[0, 1]` 再按权重相加。
  归一化支持 `minmax`（用元素自身的 `.score`，缺失时退回名次）与
  `rank`（线性名次分：第 1 名 1.0，最后一名 0.0；只有一个元素时为 1.0）。
  只出现在一路里的元素，另一路按 0 分计。

单通道（另一路为空或未提供）时，按原顺序返回去重后的结果。
同分时按首次出现的顺序稳定排序：词法列表在前，向量列表在后。
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

from app.retrieval.bm25 import Hit

METHODS = ("rrf", "weighted")
NORMALIZATIONS = ("minmax", "rank")


def item_key(item: Any) -> Any:
    """返回用于去重与累加的元素身份。"""
    if isinstance(item, bool):
        return item
    if isinstance(item, int):
        return item
    chunk = getattr(item, "chunk", None)
    if chunk is not None:
        idx = getattr(chunk, "index", None)
        if idx is not None:
            return idx
    idx = getattr(item, "index", None)
    if idx is not None:
        return idx
    if isinstance(item, Hashable):
        return item
    return id(item)


def _unique(ranking: Sequence[Any] | None) -> list[Any]:
    """去重并保持首次出现的顺序。"""
    if not ranking:
        return []
    seen: set[Any] = set()
    out: list[Any] = []
    for item in ranking:
        key = item_key(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _raw_score(item: Any) -> float | None:
    score = getattr(item, "score", None)
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return float(score)
    return None


def _rank_scores(channel: Sequence[Any]) -> dict[Any, float]:
    n = len(channel)
    if n == 1:
        return {item_key(channel[0]): 1.0}
    return {
        item_key(item): 1.0 - (rank - 1) / (n - 1)
        for rank, item in enumerate(channel, start=1)
    }


def _normalized_scores(channel: Sequence[Any], normalize: str) -> dict[Any, float]:
    if normalize == "rank":
        return _rank_scores(channel)
    if normalize != "minmax":
        raise ValueError(f"未知的归一化方式：{normalize}（可选 {NORMALIZATIONS}）")

    raws = [_raw_score(item) for item in channel]
    if any(s is None for s in raws):
        # 纯索引/无 score 的输入没有分数可归一化，退回名次归一化。
        return _rank_scores(channel)

    values = [float(s) for s in raws if s is not None]
    lo, hi = min(values), max(values)
    if hi == lo:
        # 全部同分时无法区分高低，统一给 1.0，名次由稳定排序决定。
        return {item_key(item): 1.0 for item in channel}
    return {
        item_key(item): (float(s) - lo) / (hi - lo)
        for item, s in zip(channel, values)
    }


def _check_weights(weights: Sequence[float] | None, default: tuple[float, float]) -> tuple[float, float]:
    if weights is None:
        return default
    if len(weights) != 2:
        raise ValueError(f"weights 需要 2 个权重（词法、向量），收到 {len(weights)} 个")
    return float(weights[0]), float(weights[1])


def fuse_scored(
    lexical: Sequence[Any] | None = None,
    vector: Sequence[Any] | None = None,
    *,
    method: str = "rrf",
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
    normalize: str = "minmax",
    limit: int | None = None,
) -> list[tuple[Any, float]]:
    """融合两路排名，返回 `(原元素, 融合分)` 的有序列表。"""
    if method not in METHODS:
        raise ValueError(f"未知的融合方式：{method}（可选 {METHODS}）")
    if rrf_k < 0:
        raise ValueError("rrf_k 不能为负数")
    if limit is not None and limit < 0:
        raise ValueError("limit 不能为负数")
    if normalize not in NORMALIZATIONS:
        raise ValueError(f"未知的归一化方式：{normalize}（可选 {NORMALIZATIONS}）")

    lex = _unique(lexical)
    vec = _unique(vector)

    # 单通道原样返回：顺序与被去重后的元素都不变，分数保留原值（没有则记 1.0）。
    if not lex or not vec:
        only = lex or vec
        pairs = [
            (item, score if (score := _raw_score(item)) is not None else 1.0)
            for item in only
        ]
        return pairs if limit is None else pairs[:limit]

    first_seen: dict[Any, Any] = {}
    order: list[Any] = []
    for item in (*lex, *vec):
        key = item_key(item)
        if key not in first_seen:
            first_seen[key] = item
            order.append(key)

    scores: dict[Any, float] = {}
    if method == "rrf":
        w_lex, w_vec = _check_weights(weights, (1.0, 1.0))
        for channel, weight in ((lex, w_lex), (vec, w_vec)):
            for rank, item in enumerate(channel, start=1):
                key = item_key(item)
                scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)
    else:
        w_lex, w_vec = _check_weights(weights, (0.5, 0.5))
        lex_scores = _normalized_scores(lex, normalize)
        vec_scores = _normalized_scores(vec, normalize)
        for key in order:
            scores[key] = w_lex * lex_scores.get(key, 0.0) + w_vec * vec_scores.get(key, 0.0)

    # 同分时按首次出现顺序；显式带序号排序，不依赖 sort 的稳定性细节。
    ranked = sorted(enumerate(order), key=lambda pair: (-scores[pair[1]], pair[0]))
    pairs = [(first_seen[key], round(scores[key], 8)) for _, key in ranked]
    return pairs if limit is None else pairs[:limit]


def fuse(
    lexical: Sequence[Any] | None = None,
    vector: Sequence[Any] | None = None,
    *,
    method: str = "rrf",
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
    normalize: str = "minmax",
    limit: int | None = None,
) -> list[Any]:
    """融合两路排名，只返回有序元素列表。"""
    return [
        item
        for item, _ in fuse_scored(
            lexical, vector, method=method, rrf_k=rrf_k,
            weights=weights, normalize=normalize, limit=limit,
        )
    ]


def rrf_fuse(
    lexical: Sequence[Any] | None = None,
    vector: Sequence[Any] | None = None,
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[Any]:
    """RRF 融合的简写接口。`k` 是 RRF 平滑常数（默认 60）。"""
    return fuse(
        lexical, vector, method="rrf", rrf_k=k,
        weights=weights, limit=limit,
    )


def weighted_fuse(
    lexical: Sequence[Any] | None = None,
    vector: Sequence[Any] | None = None,
    *,
    weights: Sequence[float] = (0.5, 0.5),
    normalize: str = "minmax",
    limit: int | None = None,
) -> list[Any]:
    """加权分数融合的简写接口。"""
    return fuse(
        lexical, vector, method="weighted", weights=weights,
        normalize=normalize, limit=limit,
    )


def fuse_hits(
    lexical: Sequence[Hit] | None = None,
    vector: Sequence[Hit] | None = None,
    *,
    method: str = "rrf",
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
    normalize: str = "minmax",
    limit: int | None = None,
    source: str | None = None,
) -> list[Hit]:
    """融合两路 `Hit`，返回带融合分的 `Hit` 列表。

    单通道时直接沿用原 `Hit` 对象（保持"原样返回"语义）。
    两路融合时生成新 `Hit`，不修改输入对象；`source` 默认是 `fusion:<method>`。
    """
    lex = _unique(lexical)
    vec = _unique(vector)
    if not lex or not vec:
        only = lex or vec
        return list(only if limit is None else only[:limit])

    pairs = fuse_scored(
        lex, vec, method=method, rrf_k=rrf_k, weights=weights,
        normalize=normalize, limit=limit,
    )
    label = source or f"fusion:{method}"
    out: list[Hit] = []
    for item, score in pairs:
        chunk = getattr(item, "chunk", None)
        if chunk is None:
            raise TypeError(f"fuse_hits 只接受带 .chunk 的元素，收到 {type(item).__name__}")
        out.append(Hit(chunk=chunk, score=round(score, 5), source=label))
    return out
