"""融合模块的单元测试：RRF、加权分数融合、单通道、去重与稳定排序。"""

from __future__ import annotations

import pytest

from app.parsing.chunker import Chunk
from app.retrieval.bm25 import Hit
from app.retrieval.fusion import (
    fuse,
    fuse_hits,
    fuse_scored,
    item_key,
    rrf_fuse,
    weighted_fuse,
)


def _chunk(idx: int, text: str = "body") -> Chunk:
    return Chunk(
        index=idx,
        text=text,
        section=f"Section {idx}",
        page_start=1,
        page_end=1,
        n_tokens=2,
        rects=(),
    )


def _hit(idx: int, score: float = 1.0, source: str = "bm25") -> Hit:
    return Hit(chunk=_chunk(idx), score=score, source=source)


def _keys(items) -> list:
    return [item_key(item) for item in items]


# ------------------------------------------------------------------ RRF


def test_rrf_orders_by_reciprocal_rank_sum():
    lexical = [_hit(1), _hit(2), _hit(3)]
    vector = [_hit(2), _hit(3), _hit(1)]

    pairs = fuse_scored(lexical, vector, method="rrf", rrf_k=60)
    # 2: 1/62 + 1/61；1: 1/61 + 1/63；3: 1/63 + 1/62
    assert _keys([item for item, _ in pairs]) == [2, 1, 3]
    scores = {item_key(item): score for item, score in pairs}
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61, abs=1e-8)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 63, abs=1e-8)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 62, abs=1e-8)


def test_rrf_only_counts_each_item_once_per_channel():
    # 同一路里重复出现不能多拿票：重复项按首次出现计名次，后续忽略。
    lexical = [_hit(1), _hit(1), _hit(2)]
    vector = [_hit(3)]
    scores = {
        item_key(item): score
        for item, score in fuse_scored(
            lexical, vector, method="rrf", rrf_k=60, weights=(1.0, 0.0)
        )
    }
    assert scores[1] == pytest.approx(1 / 61, abs=1e-8)
    assert scores[2] == pytest.approx(1 / 62, abs=1e-8)


def test_rrf_k_is_configurable():
    lexical = [_hit(1), _hit(2)]
    vector = [_hit(3)]
    # k=0 时第 1 名为 1.0、第 2 名为 0.5；k=60 时两者只差 1/61 与 1/62。
    scores = {
        item_key(item): score
        for item, score in fuse_scored(lexical, vector, method="rrf", rrf_k=0)
    }
    assert scores[1] == pytest.approx(1.0, abs=1e-8)
    assert scores[2] == pytest.approx(0.5, abs=1e-8)
    assert scores[3] == pytest.approx(1.0, abs=1e-8)


def test_rrf_weights_downweight_one_channel():
    lexical = [_hit(1), _hit(2), _hit(3)]
    vector = [_hit(3), _hit(2), _hit(1)]
    out = rrf_fuse(lexical, vector, k=60, weights=(1.0, 0.0))
    assert _keys(out) == [1, 2, 3]


# --------------------------------------------------------- 加权分数融合


def test_weighted_minmax_uses_scores_and_weights():
    lexical = [_hit(1, 10.0), _hit(2, 8.0)]
    vector = [_hit(2, 0.9, "dense"), _hit(3, 0.5, "dense")]

    # min-max 后：词法 {1: 1, 2: 0}，向量 {2: 1, 3: 0}
    pairs = fuse_scored(
        lexical, vector, method="weighted",
        weights=(0.7, 0.3), normalize="minmax",
    )
    assert _keys([item for item, _ in pairs]) == [1, 2, 3]
    scores = {item_key(item): score for item, score in pairs}
    assert scores[1] == pytest.approx(0.7, abs=1e-8)
    assert scores[2] == pytest.approx(0.3, abs=1e-8)
    assert scores[3] == pytest.approx(0.0, abs=1e-8)

    # 换权重让向量第一名的块胜出
    out = weighted_fuse(
        lexical, vector, weights=(0.3, 0.7), normalize="minmax"
    )
    assert _keys(out) == [2, 1, 3]


def test_weighted_rank_normalization_ignores_score_values():
    # 整数输入没有 .score：按名次线性归一化，第 1 名 1.0、最后一名 0.0。
    lexical = [10, 20, 30]  # 10→1.0, 20→0.5, 30→0.0
    vector = [30, 40]       # 30→1.0, 40→0.0

    out = weighted_fuse(
        lexical, vector, weights=(0.7, 0.3), normalize="rank"
    )
    assert out == [10, 20, 30, 40]

    pairs = fuse_scored(
        lexical, vector, method="weighted",
        weights=(0.5, 0.5), normalize="rank",
    )
    # 10 与 30 同为 0.5，按首次出现顺序 10 在前。
    assert _keys([item for item, _ in pairs]) == [10, 30, 20, 40]


def test_weighted_minmax_falls_back_to_rank_without_scores():
    out = weighted_fuse([1, 2, 3], [3, 4], weights=(0.5, 0.5), normalize="minmax")
    assert out == [1, 3, 2, 4]


# --------------------------------------------------------- 单通道 / 空输入


def test_single_channel_returns_order_unchanged():
    lexical = [_hit(3, 5.0), _hit(1, 2.0), _hit(2, 1.0)]
    out = fuse(lexical)
    assert [item_key(item) for item in out] == [3, 1, 2]
    assert out[0] is lexical[0]
    assert fuse(lexical, []) == lexical
    assert fuse([], lexical) == lexical


def test_single_channel_keeps_original_scores():
    h = _hit(1, 3.5)
    assert fuse_scored([h]) == [(h, 3.5)]
    assert fuse_scored([1, 2]) == [(1, 1.0), (2, 1.0)]


def test_empty_inputs_return_empty():
    assert fuse() == []
    assert fuse(None, None) == []
    assert fuse([], []) == []
    assert fuse_scored([], []) == []


# ------------------------------------------------------------ 去重与稳定


def test_duplicates_across_and_within_channels_are_removed():
    lexical = [_hit(1), _hit(2), _hit(1)]
    vector = [_hit(2), _hit(3), _hit(2)]
    out = fuse(lexical, vector, method="rrf")
    assert _keys(out) == [2, 1, 3]
    assert len(set(_keys(out))) == len(out)


def test_single_channel_deduplicates_preserving_first_order():
    out = fuse([_hit(2), _hit(1), _hit(2)])
    assert _keys(out) == [2, 1]


def test_equal_scores_keep_first_seen_order_stable():
    # 词法 1、3 同分（各 1/61），2、4 同分（各 1/62）：
    # 同分按首次出现顺序，词法列表在前，向量列表在后。
    out = fuse([1, 2], [3, 4], method="rrf", rrf_k=60)
    assert out == [1, 3, 2, 4]

    # 加权 rank 归一化下 1 与 3 同为 0.5，同样保持首次出现顺序。
    out = fuse(
        [1, 2], [3, 4], method="weighted",
        weights=(0.5, 0.5), normalize="rank",
    )
    assert out == [1, 3, 2, 4]


def test_limit_slices_after_fusion():
    lexical = [_hit(1), _hit(2), _hit(3)]
    vector = [_hit(3), _hit(2), _hit(1)]
    # 1 与 3 同分（1/61 + 1/63），按首次出现顺序 1 在前；2 略低。
    assert _keys(fuse(lexical, vector, method="rrf", limit=2)) == [1, 3]
    assert fuse(lexical, limit=0) == []
    assert len(fuse(lexical, vector, method="weighted", limit=1)) == 1


def test_inputs_are_not_mutated():
    lexical = [_hit(1), _hit(2)]
    vector = [_hit(2), _hit(3)]
    lex_before = list(lexical)
    vec_before = list(vector)
    fuse(lexical, vector, method="rrf")
    fuse(lexical, vector, method="weighted")
    assert lexical == lex_before
    assert vector == vec_before


# ------------------------------------------------------------ 参数与 Hit 包装


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "bogus"},
        {"normalize": "bogus"},
        {"weights": (1.0,)},
        {"weights": (1.0, 0.5, 0.2)},
        {"rrf_k": -1},
        {"limit": -1},
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        fuse_scored([1], [2], **kwargs)


def test_fuse_hits_builds_new_hits_and_preserves_single_channel_identity():
    lexical = [_hit(1, 10.0), _hit(2, 8.0)]
    vector = [_hit(2, 0.9, "dense"), _hit(3, 0.5, "dense")]

    out = fuse_hits(lexical, vector, method="weighted", weights=(0.7, 0.3))
    assert _keys(out) == [1, 2, 3]
    assert all(hit.source == "fusion:weighted" for hit in out)
    assert out[0].score == pytest.approx(0.7, abs=1e-5)
    # 输入对象不被修改
    assert lexical[0].source == "bm25"

    # 单通道原样返回：同一批 Hit 对象，不新建、不改分。
    single = fuse_hits(lexical)
    assert [hit is original for hit, original in zip(single, lexical)] == [True, True]


def test_fuse_hits_rejects_non_hit_elements_in_two_channel_mode():
    with pytest.raises(TypeError):
        fuse_hits([1, 2], [3])
