"""长文档多跳检索：章号解析、按章取块与点名章节的证据覆盖。

守住四件事：
1. 章节路径带父标题（`Gradients and initialization › 7.5 ...`）时也能认出章号；
2. 按章取块覆盖该章所有小节，不再漏掉带父标题的块；
3. 题面点名两章时，证据必须覆盖两章，同时保留全局最相关的块；
4. `MULTIHOP_AUTO` 默认关闭，未点名章号的关系型问题不多做章节扩展。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import app.rag.query as Q
from app.parsing.chunker import Chunk
from app.rag.query import retrieve
from app.retrieval.bm25 import BM25
from app.retrieval.sections import build as build_sections
from app.retrieval.sections import chapter_of


def _chunk(i: int, text: str, section: str) -> Chunk:
    return Chunk(
        index=i,
        text=text,
        section=section,
        page_start=i + 1,
        page_end=i + 1,
        n_tokens=len(text.split()),
        rects=(),
    )


def _long_paper() -> list[Chunk]:
    """240 块的长文档：第 6、7 章使用「章标题 › 小节」的完整路径。"""
    chunks: list[Chunk] = []
    for s in range(58):
        name = f"Other {100 + s} › {100 + s}.1 topic{s}"
        for j in range(4):
            chunks.append(_chunk(len(chunks), f"paragraph {j} about filler{s}", name))
    # 第 6 章：多个块高分命中 query 里的 gradient
    for j in range(3):
        chunks.append(_chunk(len(chunks), "gradient gradient descent update rule " * 3,
                             "Fitting models › 6.2 Stochastic gradient descent"))
    # 第 7 章：唯一相关的块命中一次；另一个块只提一次 gradient
    chunks.append(_chunk(len(chunks), "backpropagation computes gradient once",
                         "Gradients and initialization › 7.4 Backpropagation algorithm"))
    chunks.append(_chunk(len(chunks), "initialization notes without the keyword",
                         "Gradients and initialization › 7.5 Parameter initialization"))
    return chunks


def test_chapter_of_handles_title_stack_and_chapter_prefix():
    assert chapter_of("11.2 Residual connections") == 11
    assert chapter_of("Gradients and initialization › 7.5 Parameter initialization") == 7
    assert chapter_of("4. Applications of deep learning › 12.9 Transformers for long sequences") == 12
    assert chapter_of("Chapter 20 › 20.1 The case against deep learning") == 20
    assert chapter_of("Notes") is None


def test_positions_of_chapters_include_prefixed_subsections():
    chunks = _long_paper()
    index = build_sections(chunks)
    chapter7 = index.positions_of_chapters({7})
    names = {chunks[p].section for p in chapter7}
    assert "Gradients and initialization › 7.4 Backpropagation algorithm" in names
    assert "Gradients and initialization › 7.5 Parameter initialization" in names
    assert len(chapter7) == 2


def test_hint_chapters_keep_global_ranking_and_cover_both_chapters():
    chunks = _long_paper()
    bm = BM25(chunks)
    hits = retrieve(
        "gradient descent 与反向传播各自负责什么？",
        retriever=bm,
        queries=["gradient descent update"],
        k=4,
        hint_chapters={6, 7},
        relational=True,
    )
    chapters = {chapter_of(h.chunk.section) for h in hits}
    assert {6, 7} <= chapters, [(h.chunk.index, h.chunk.section) for h in hits]
    # 第 6 章命中更强，首条应是全局融合的第一名，而不是按章轮转塞进来的弱块。
    assert chapter_of(hits[0].chunk.section) == 6
    assert hits[0].chunk.section.endswith("6.2 Stochastic gradient descent")


def test_multihop_auto_off_by_default(monkeypatch):
    chunks = _long_paper()
    bm = BM25(chunks)
    monkeypatch.delenv(Q.MULTIHOP_AUTO_ENV, raising=False)
    kwargs = dict(
        retriever=bm,
        queries=["gradient descent update"],
        k=4,
        relational=True,
    )
    default_hits = retrieve("gradient descent 与反向传播各自负责什么？", **kwargs)
    monkeypatch.setenv(Q.MULTIHOP_AUTO_ENV, "1")
    auto_hits = retrieve("gradient descent 与反向传播各自负责什么？", **kwargs)
    assert [h.chunk.index for h in default_hits] == [h.chunk.index for h in auto_hits]


def _load_eval_multihop():
    path = Path(__file__).resolve().parents[3] / "scripts" / "eval_multihop.py"
    spec = importlib.util.spec_from_file_location("eval_multihop_for_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evidence(*sections: str) -> list[dict]:
    return [{"section": s} for s in sections]


def test_judge_requires_every_must_contain_group():
    mod = _load_eval_multihop()
    spec = {
        "chapters": [11, 12],
        "must_contain": ["残差|residual|路径|path", "注意力|attention|加权|weighted"],
    }
    evidence = _evidence(
        "Residual networks › 11.2 Residual connections and residual blocks",
        "Transformers › 12.2 Dot-product self-attention",
    )
    ok, note = mod.judge(
        spec,
        {
            "evidence": evidence,
            "claims": [{"text": "残差连接形成直接路径，自注意力按权重加权输入。"}],
        },
    )
    assert ok, note

    # 只提到一侧内容时不能因为命中任一关键词就通过。
    ok, note = mod.judge(
        spec,
        {
            "evidence": evidence,
            "claims": [{"text": "自注意力按权重加权输入。"}],
        },
    )
    assert not ok and "缺少期望内容" in note


def test_judge_requires_all_chapters_and_is_case_insensitive():
    mod = _load_eval_multihop()
    spec = {"chapters": [11, 12], "must_contain": ["attention"]}
    body = {
        "evidence": _evidence("Transformers › 12.2 Dot-product self-attention"),
        "claims": [{"text": "The Attention mechanism aggregates values."}],
    }
    ok, note = mod.judge(spec, body)
    assert not ok and "缺 [11]" in note

    ok, note = mod.judge(spec, {**body, "evidence": body["evidence"] + _evidence(
        "Residual networks › 11.2 Residual connections and residual blocks"
    )})
    assert ok, note
