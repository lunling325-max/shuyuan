"""引用校验的证据块归属：引文要在**本轮召回的那几块**里。

为什么单独为这件事写测试：文字层逐字命中只能证明「这句话在论文里」，
证明不了「它来自本轮证据」。模型完全可以抄第 40 页一句真实的话，
去支撑一条只召回第 5 页的结论 —— 界面上页码、引文、高亮全都对得上，
唯一的破绽是那句话根本不是证据。

这些用例不依赖真实 PDF：给一个最小假的 index，`find` 直接返回构造好的 Anchor。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.guardrails.citation import Claim, Quote, _missing_math_symbols, verify_claims
from app.parsing.chunker import Chunk
from app.parsing.text_index import Anchor


def anchor_at(page: int, x: float, y: float) -> Anchor:
    """页面坐标上 (x, y) 处 100×10 的一条引用。"""
    return Anchor(
        page=page,
        rect=(x, y, x + 100, y + 10),
        source_text="the dominant sequence transduction models",
        exact=True,
        similarity=1.0,
        token_span=(0, 6),
    )


class FakeIndex:
    """按页码返回预置锚点：够验证归属逻辑，不必真解析 PDF。"""

    def __init__(self, anchors: dict[int, Anchor]):
        self._anchors = anchors
        self.calls = 0

    def find(self, text: str, min_similarity: float = 0.90):
        self.calls += 1
        return self._anchors.get(self.calls)


def chunk_on(page: int, box=(50.0, 100.0, 500.0, 300.0)) -> Chunk:
    return Chunk(
        index=0,
        text="evidence chunk",
        section="1 Introduction",
        page_start=page,
        page_end=page,
        n_tokens=10,
        rects=((page, box),),
    )


def test_quote_inside_evidence_chunk_passes():
    index = FakeIndex({1: anchor_at(1, 100, 150)})
    claims = [Claim(text="结论一", quotes=[Quote(doc="p1", text="the dominant sequence transduction models")])]

    got = verify_claims(claims, {"p1": index}, evidence={"p1": [chunk_on(1)]})

    assert got[0].status == "supported"
    assert got[0].anchors and got[0].anchors[0].page == 1


def test_quote_from_other_page_is_rejected_even_if_verbatim():
    """文字真实但不在证据块里 —— 这正是要拦住的情形。"""
    index = FakeIndex({1: anchor_at(40, 100, 150)})
    claims = [Claim(text="结论二", quotes=[Quote(doc="p1", text="the dominant sequence transduction models")])]

    got = verify_claims(claims, {"p1": index}, evidence={"p1": [chunk_on(1)]})

    assert got[0].status == "unsupported"
    assert not got[0].anchors
    assert "证据块" in got[0].reason


def test_quote_on_same_page_but_outside_box_is_rejected():
    index = FakeIndex({1: anchor_at(1, 900, 700)})   # 同一页，但在框外
    claims = [Claim(text="结论三", quotes=[Quote(doc="p1", text="the dominant sequence transduction models")])]

    got = verify_claims(claims, {"p1": index}, evidence={"p1": [chunk_on(1)]})

    assert got[0].status == "unsupported"


def test_without_evidence_the_old_behaviour_is_kept():
    """不传 evidence 时行为与加这个判据之前一致。"""
    index = FakeIndex({1: anchor_at(40, 100, 150)})
    claims = [Claim(text="结论四", quotes=[Quote(doc="p1", text="the dominant sequence transduction models")])]

    got = verify_claims(claims, {"p1": index})

    assert got[0].status == "supported"


def test_partial_evidence_counts_are_reported():
    """一条在证据里、一条不在：结论仍可通过，但要把被忽略的条数写出来。"""
    anchors = {1: anchor_at(1, 100, 150), 2: anchor_at(40, 100, 150)}
    claims = [
        Claim(
            text="结论五",
            quotes=[
                Quote(doc="p1", text="the dominant sequence transduction models"),
                Quote(doc="p1", text="the dominant sequence transduction models"),
            ],
        )
    ]

    got = verify_claims(claims, {"p1": FakeIndex(anchors)}, evidence={"p1": [chunk_on(1)]})

    assert got[0].status == "supported"
    assert "1 条引用不在本轮证据块内" in got[0].reason


def test_hit_objects_are_accepted_not_only_chunks():
    """调用点传的是 Hit，不是 Chunk —— 两种形状都要认。"""

    class Hit:
        def __init__(self, chunk):
            self.chunk = chunk

    index = FakeIndex({1: anchor_at(1, 100, 150)})
    claims = [Claim(text="结论六", quotes=[Quote(doc="p1", text="the dominant sequence transduction models")])]

    got = verify_claims(claims, {"p1": index}, evidence={"p1": [Hit(chunk_on(1))]})

    assert got[0].status == "supported"


# ------------------------------------------------------------ 字符级复核


def test_token_exact_but_char_mismatch_is_downgraded():
    """词元对得上、字符差太多时降为 weak。

    实测案例：模型把 "R^d" 写成 "Rd"、连字符去掉，词元流里一模一样，
    字符层面只重合 102/114。这种引用不该挂"逐字命中"的标签。
    """
    class Index:
        def find(self, text, min_similarity=0.90):
            return Anchor(
                page=1, rect=(100, 150, 200, 160),
                source_text="Note that R d is an orthogonal matrix which ensures stability",
                exact=True, similarity=1.0, token_span=(0, 6),
            )

    claims = [Claim(text="结论", quotes=[Quote(
        doc="p1", text="Note that Rd is an orthogonal matrix, which guarantees stability")])]

    got = verify_claims(claims, {"p1": Index()})
    # 词元对上、字符不合：按"不采信"处理 —— 与"逐字命中"的宣称保持一致
    assert got[0].status == "unsupported"
    assert not got[0].anchors


def test_verbatim_quote_stays_supported():
    class Index:
        def find(self, text, min_similarity=0.90):
            return Anchor(
                page=1, rect=(100, 150, 200, 160),
                source_text="the dominant sequence transduction models are based on complex networks",
                exact=True, similarity=1.0, token_span=(0, 9),
            )

    claims = [Claim(text="结论", quotes=[Quote(
        doc="p1", text="the dominant sequence transduction models are based on complex networks")])]
    assert verify_claims(claims, {"p1": Index()})[0].status == "supported"


# ------------------------------------------------------------ 数学符号逐字复核


ROOT = Path(__file__).resolve().parents[3]
PDF_GQA = ROOT / "pdf" / "2305.13245_GQA.pdf"


@pytest.fixture(scope="module")
def gqa_index():
    if not PDF_GQA.exists():
        pytest.skip("GQA 样本不在仓库里")
    from app.parsing.text_index import TextIndex

    return TextIndex(str(PDF_GQA))


def test_missing_greek_letter_is_rejected_even_when_char_ratio_is_high(gqa_index):
    """漏掉 α 的引文不能被判成逐字命中（E-070 Q47）。

    原文是 `For α = 0.05, ...`，引文写成 `For 0.05, ...`。两者词元流完全一致，
    整句字符相似度仍有 0.967（高于 0.95）；必须靠数学符号逐字比对拦住。
    """
    bad = "For 0.05, training took approximately 600 TPUv3 chip-days."
    [got] = verify_claims(
        [Claim(text="uptraining 比例", quotes=[Quote("gqa", bad)])],
        {"gqa": gqa_index},
    )

    assert got.status == "unsupported"
    assert not got.anchors
    assert "字符级复核" in got.reason


def test_verbatim_quote_with_greek_letter_is_supported_and_keeps_symbol(gqa_index):
    """带 α 的逐字引文不受影响，回显原文里也要真的保留 α。"""
    good = "For α = 0.05, training took approximately 600 TPUv3 chip-days."
    [got] = verify_claims(
        [Claim(text="uptraining 比例", quotes=[Quote("gqa", good)])],
        {"gqa": gqa_index},
    )

    assert got.status == "supported"
    assert got.anchors[0].exact is True
    assert "α" in got.anchors[0].source_text


class FixedAnchorIndex:
    def __init__(self, source_text: str):
        self.source_text = source_text

    def find(self, text: str, min_similarity: float = 0.90):
        return Anchor(
            page=1,
            rect=(100, 150, 200, 160),
            source_text=self.source_text,
            exact=True,
            similarity=1.0,
            token_span=(0, 6),
        )


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (
            "The coefficient β = 0.9 controls the decay rate in this longer experiment window",
            "The coefficient 0.9 controls the decay rate in this longer experiment window",
        ),
        (
            "We set μ = 1e-3 as the learning rate for all training runs in this study",
            "We set 1e-3 as the learning rate for all training runs in this study",
        ),
    ],
)
def test_missing_beta_or_mu_is_rejected(source, quote):
    """β、μ 等非 ASCII 数学字母缺失同样按字符级不复核通过处理。"""
    assert _missing_math_symbols(quote, source)
    [got] = verify_claims(
        [Claim(text="结论", quotes=[Quote("p1", quote)])],
        {"p1": FixedAnchorIndex(source)},
    )
    assert got.status == "unsupported"
    assert not got.anchors


def test_quotes_containing_beta_and_mu_stay_supported():
    for source in (
        "The coefficient β = 0.9 controls the decay rate in this longer experiment window",
        "We set μ = 1e-3 as the learning rate for all training runs in this study",
    ):
        [got] = verify_claims(
            [Claim(text="结论", quotes=[Quote("p1", source)])],
            {"p1": FixedAnchorIndex(source)},
        )
        assert got.status == "supported"


def test_r_superscript_formatting_difference_is_still_not_supported():
    """E-067 的排版差异行为不回归：R^d 写成 Rd 不能挂"逐字命中"。

    这里的整句字符相似度约 0.99（只差一个 ^），单靠 0.95 阈值会放过；
    数学符号比对把它拦住。
    """
    source = "Note that R^d is an orthogonal matrix, which ensures stability during the process"
    bad = "Note that Rd is an orthogonal matrix, which ensures stability during the process"
    [got] = verify_claims(
        [Claim(text="结论", quotes=[Quote("p1", bad)])],
        {"p1": FixedAnchorIndex(source)},
    )
    assert got.status == "unsupported"
    assert not got.anchors


def test_r_superscript_verbatim_quote_stays_supported():
    source = "Note that R^d is an orthogonal matrix, which ensures stability during the process"
    [got] = verify_claims(
        [Claim(text="结论", quotes=[Quote("p1", source)])],
        {"p1": FixedAnchorIndex(source)},
    )
    assert got.status == "supported"
