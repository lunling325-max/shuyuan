"""问答链路的测试（离线，不调网络）。

关键是证明：模型编出来的那条会被**摘掉**，而不是被"温和改写"后放行。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.parsing.chunker import Chunk, chunk_pdf
from app.parsing.text_index import TextIndex
from app.rag import answer_question, build_evidence
from app.rag.answer import augment_table_evidence, looks_quantitative
from app.retrieval import BM25, Hit

ROOT = Path(__file__).resolve().parents[3]
PDF_V7 = ROOT / "pdf" / "1706.03762v7.pdf"

REAL_QUOTE = (
    "We suspect that for large values of dk, the dot products grow large in magnitude"
)
FAKE_QUOTE = "Our model achieves 90.2 percent top-1 accuracy on ImageNet classification"


@pytest.fixture(scope="module")
def env():
    chunks = chunk_pdf(str(PDF_V7))
    return BM25(chunks), TextIndex(str(PDF_V7))


def _fake_llm(payload: dict):
    def call(user: str, *, system: str | None = None, **_) -> dict:
        return payload

    return call


def test_real_quote_is_kept_with_anchor(env):
    bm25, index = env
    payload = {"claims": [{"text": "除以 sqrt(dk) 是为了抵消点积变大", "quotes": [REAL_QUOTE]}]}
    ans = answer_question(
        "为什么要除以 sqrt(dk)？", retriever=bm25, index=index, llm_call=_fake_llm(payload)
    )
    assert len(ans.kept) == 1
    anchor = ans.kept[0].anchors[0]
    assert anchor.exact
    assert anchor.page == 4
    assert "p.4" in ans.render()


def test_fabricated_quote_is_dropped(env):
    bm25, index = env
    payload = {
        "claims": [
            {"text": "真实结论", "quotes": [REAL_QUOTE]},
            {"text": "编造结论：ImageNet 90.2%", "quotes": [FAKE_QUOTE]},
        ]
    }
    ans = answer_question("why divide by square root of dk", retriever=bm25, index=index, llm_call=_fake_llm(payload))
    assert [c.claim.text for c in ans.kept] == ["真实结论"]
    assert [c.claim.text for c in ans.dropped] == ["编造结论：ImageNet 90.2%"]
    assert "编造" not in ans.render()


def test_claim_without_quote_is_dropped(env):
    bm25, index = env
    payload = {"claims": [{"text": "没有证据的断言", "quotes": []}]}
    ans = answer_question("why divide by square root of dk", retriever=bm25, index=index, llm_call=_fake_llm(payload))
    assert ans.kept == []
    assert "证据不足" in ans.render()


def test_no_evidence_short_circuits(env):
    bm25, index = env

    def boom(*_a, **_k):
        raise AssertionError("没有证据时不应该调用 LLM")

    ans = answer_question(
        "zzzqqq xylophone", retriever=bm25, index=index, llm_call=boom
    )
    assert ans.evidence == []
    assert ans.claims == []


def test_evidence_is_not_truncated(env):
    """E-002 的教训：截断证据会逼模型去猜。"""
    bm25, _ = env
    hits = bm25.search("why divide by square root of dk", k=3)
    text = build_evidence(hits)
    assert hits[0].chunk.text in text
    assert len(text) > 2000


def test_prompt_requires_claims_to_answer_the_question_itself():
    """Q37 的教训：引文真实但答非所问时，提示词要求按证据不足处理。"""
    from app.rag.answer import SYSTEM_PROMPT

    assert "直接回答用户所问" in SYSTEM_PROMPT
    assert "不要用周边事实拼凑结论" in SYSTEM_PROMPT


def test_answer_question_passes_the_relevance_rule_to_the_model(env):
    bm25, index = env
    seen: dict[str, str | None] = {}

    def capture(user: str, *, system: str | None = None, **_):
        seen["system"] = system
        return {"claims": []}

    ans = answer_question(
        "why divide by square root of dk", retriever=bm25, index=index, llm_call=capture
    )
    assert ans.claims == []
    assert seen["system"] and "直接回答用户所问" in seen["system"]


def _chunk(index: int, text: str, page: int = 1) -> Chunk:
    return Chunk(
        index=index,
        text=text,
        section="2 Approach",
        page_start=page,
        page_end=page,
        n_tokens=len(text.split()),
        rects=((page, (0.0, 0.0, 100.0, 20.0)),),
    )


def test_quantitative_question_detection_is_generic():
    assert looks_quantitative("GPT-3 有多少层？")
    assert looks_quantitative("BERT-Base 有多少层、隐藏维度是多少？")
    assert looks_quantitative("How many attention heads does the base model use?")
    assert not looks_quantitative("这篇论文提出了什么方法？")
    assert not looks_quantitative("用了哪几类稀疏注意力组件？")


def test_table_reference_adds_caption_chunk_for_quantity_question():
    ref = _chunk(0, "Table 2.1 shows the sizes and architectures of our 8 models.")
    table = _chunk(
        1,
        "Model Name nparams nlayers\nGPT-3 175B 96 12288\n"
        "Table 2.1: Sizes, architectures, and learning hyper-parameters.",
    )
    other = _chunk(2, "unrelated evidence")
    hits = [Hit(chunk=ref, score=0.5), Hit(chunk=other, score=0.1)]

    got = augment_table_evidence("GPT-3 有多少层？", hits, [ref, table, other])

    assert [h.chunk.index for h in got] == [0, 1, 2]
    assert got[1].source == "table_ref"
    assert got[1].score == 0.5
    assert "96" in got[1].chunk.text
    # 原始列表不被原地修改；已经补过的结果再跑一遍不重复添加
    assert [h.chunk.index for h in hits] == [0, 2]
    assert [h.chunk.index for h in augment_table_evidence("GPT-3 有多少层？", got, [ref, table, other])] == [0, 1, 2]


def test_table_augmentation_is_skipped_for_non_quantity_question():
    ref = _chunk(0, "Table 2.1 shows the sizes and architectures of our 8 models.")
    table = _chunk(1, "GPT-3 175B 96\nTable 2.1: Sizes.")
    hits = [Hit(chunk=ref, score=0.5)]

    assert augment_table_evidence("这篇论文提出了什么方法？", hits, [ref, table]) == hits


def test_table_augmentation_caps_extra_chunks_and_ignores_body_only_mentions():
    ref = _chunk(0, "See Table 1, Table 2 and Table 3 for details.")
    chunks = [
        ref,
        _chunk(1, "value 1\nTable 1: First table."),
        _chunk(2, "value 2\nTable 2: Second table."),
        _chunk(3, "value 3\nTable 3: Third table."),
        _chunk(4, "Table 4 is referenced but its caption lives elsewhere."),
    ]
    got = augment_table_evidence("一共有多少项？", [Hit(chunk=ref, score=0.5)], chunks)

    assert len(got) == 3  # 原证据 + 最多 2 块表
    assert [h.source for h in got] == ["bm25", "table_ref", "table_ref"]
    assert [h.chunk.index for h in got] == [0, 1, 2]

    body_only = [Hit(chunk=_chunk(0, "See Table 4 for details."), score=0.5)]
    assert augment_table_evidence("一共有多少项？", body_only, chunks) == body_only


def test_table_augmentation_requires_same_page_and_top_hit():
    ref = _chunk(0, "Table 2.1 shows the sizes and architectures of our 8 models.", page=8)
    far_table = _chunk(1, "GPT-3 175B 96\nTable 2.1: Sizes.", page=3)
    top_other = _chunk(2, "unrelated evidence ranked first", page=8)

    # 表题块与引用段不在同一页：不补
    assert augment_table_evidence(
        "GPT-3 有多少层？", [Hit(chunk=ref, score=0.5)], [ref, far_table]
    ) == [Hit(chunk=ref, score=0.5)]

    # 引用表的段落在第 2 名：不扫描，避免给第二梯队证据额外扩表
    near_table = _chunk(3, "GPT-3 175B 96\nTable 2.1: Sizes.", page=8)
    hits = [Hit(chunk=top_other, score=0.9), Hit(chunk=ref, score=0.5)]
    assert augment_table_evidence("GPT-3 有多少层？", hits, [top_other, ref, near_table]) == hits


def test_answer_question_feeds_table_chunk_to_model():
    ref = _chunk(0, "Table 2.1 shows the sizes and architectures of our 8 models.")
    table = _chunk(1, "GPT-3 175B 96 12288\nTable 2.1: Sizes and architectures.")
    seen: dict[str, str] = {}

    class FakeRetriever:
        chunks = [ref, table]

        def search(self, _question: str, k: int = 5):
            return [Hit(chunk=ref, score=0.5)]

    def capture(user: str, *, system: str | None = None, **_):
        seen["user"] = user
        return {"claims": []}

    answer_question(
        "GPT-3 有多少层？",
        retriever=FakeRetriever(),
        index=None,
        llm_call=capture,
    )

    assert "GPT-3 175B 96 12288" in seen["user"]
    assert "Table 2.1: Sizes and architectures." in seen["user"]
