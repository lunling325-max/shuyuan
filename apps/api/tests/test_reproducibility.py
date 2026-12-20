"""代码复现链接抽取的测试（全程离线，不依赖 PDF 与网络）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.reproducibility import (
    AUTHOR,
    MAX_LINKS,
    THIRD_PARTY,
    UNKNOWN,
    CodeLink,
    classify_link,
    extract_code_links,
)


def _chunk(text: str, *, section: str = "1 Introduction", page: int = 1):
    return SimpleNamespace(text=text, section=section, page_start=page, page_end=page)


def test_extracts_repo_links_from_body_chunks():
    chunks = [
        _chunk("Code is released at https://github.com/google-research/bert. We also use github.com/huggingface/transformers."),
        _chunk("More details: https://github.com/google-research/bert/tree/main"),
        _chunk("Mirror: github.com/owner/repo.git", section="2 Implementation", page=3),
    ]
    links = extract_code_links(chunks)
    assert [c.url for c in links] == [
        "https://github.com/google-research/bert",
        "https://github.com/huggingface/transformers",
        "https://github.com/owner/repo",
    ]
    assert links[0].section == "1 Introduction"
    assert links[0].page == 1
    assert "Code is released" in links[0].context
    assert links[2].page == 3


def test_reference_list_chunks_are_skipped():
    chunks = [
        _chunk("Our code: https://github.com/author/paper.", section="1 Intro"),
        _chunk("References\n[1] Someone. https://github.com/other/cited", section="References"),
        _chunk("Appendix\n[1] A [2] B [3] C [4] D [5] E [6] F github.com/cited/refs"),
        _chunk("Feature page github.com/features/actions is not a repo"),
    ]
    links = extract_code_links(chunks)
    assert [c.url for c in links] == ["https://github.com/author/paper"]


def test_links_are_capped_in_appearance_order():
    text = " ".join(f"github.com/org{i}/repo{i}" for i in range(10))
    links = extract_code_links([_chunk(text)])
    assert len(links) == MAX_LINKS
    assert links[0].url == "https://github.com/org0/repo0"


def test_no_github_means_empty():
    assert extract_code_links([_chunk("No repository is mentioned here.")]) == []


def test_paper_code_links_property_caches_and_serializes():
    from app.api.deps import paper_out
    from app.api.registry import Paper

    paper = Paper(
        id="abc123", filename="x.pdf", title="X", pages=3,
        chunks=[_chunk("Code: https://github.com/foo/bar")],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    first = paper.code_links
    assert [c.url for c in first] == ["https://github.com/foo/bar"]
    assert paper.code_links is first  # 缓存：第二次不再重算

    out = paper_out(paper)
    assert [c.url for c in out.code_links] == ["https://github.com/foo/bar"]
    assert out.code_links[0].context
    assert out.code_links[0].kind == UNKNOWN


def test_classify_link_author_release_phrases():
    assert classify_link("Our code is available at https://github.com/foo/bar.") == AUTHOR
    assert classify_link("Code is released at https://github.com/foo/bar") == AUTHOR
    assert classify_link("vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.") == AUTHOR
    assert classify_link("We release our implementation: https://github.com/foo/bar") == AUTHOR
    assert classify_link("Some experiments are available on GitHub: https://github.com/foo/bar.") == AUTHOR


def test_classify_link_third_party_phrases():
    assert classify_link("we use NVIDIA/apex as baseline https://github.com/NVIDIA/apex") == THIRD_PARTY
    assert classify_link(
        "For this experiment, we adopt code (MIT License) from https://github.com/lucidrains/performer-pytorch"
    ) == THIRD_PARTY
    assert classify_link(
        "Our implementation uses Apex’s FMHA code "
        "(https://github.com/NVIDIA/apex/tree/master/apex/contrib/csrc/fmha) as a starting point."
    ) == THIRD_PARTY
    assert classify_link(
        "We follow the hyperparameters from the repo "
        "https://github.com/google-research/long-range-arena and a reproduction [90]."
    ) == THIRD_PARTY


def test_classify_link_negative_words_override_author():
    # 同一句里既有 "our code" 又有 baseline，不能判成作者代码
    assert classify_link(
        "Unlike the baseline, our code is available at https://github.com/foo/bar"
    ) == THIRD_PARTY
    assert classify_link(
        "Our code is available at https://github.com/foo/bar, compared with baselines."
    ) == THIRD_PARTY


def test_classify_link_unknown_when_ambiguous():
    assert classify_link("See https://github.com/foo/bar for details.") == UNKNOWN
    assert classify_link("") == UNKNOWN
    assert classify_link("Following this, we train a model. https://github.com/foo/bar") == UNKNOWN


def test_classify_link_does_not_leak_keyword_across_other_urls():
    ctx = (
        "1code available at http://goo.gle/bigbird-transformer "
        "2https://github.com/pytorch/fairseq/tree/master/examples/roberta smaller subset"
    )
    assert classify_link(ctx, "https://github.com/pytorch/fairseq") == UNKNOWN
    assert classify_link("1code available at https://github.com/foo/bar") == AUTHOR


def test_extraction_sets_kind_and_scans_all_occurrences():
    chunks = [
        _chunk("See https://github.com/facebookresearch/llama for links."),
        _chunk(
            "These code samples are available here: https://github.com/facebookresearch/llama.",
            section="5 Discussion", page=5,
        ),
        _chunk("We use NVIDIA/apex as baseline: https://github.com/NVIDIA/apex"),
    ]
    links = extract_code_links(chunks)
    assert [c.url for c in links] == [
        "https://github.com/facebookresearch/llama",
        "https://github.com/NVIDIA/apex",
    ]
    # 位置与 context 仍取首次出现，归属则综合各处上下文
    assert links[0].section == "1 Introduction"
    assert links[0].kind == AUTHOR
    assert links[1].kind == THIRD_PARTY


def test_paper_out_passes_kind_and_defaults_are_compatible():
    from app.api.deps import paper_out
    from app.api.registry import Paper

    paper = Paper(
        id="abc124", filename="x.pdf", title="X", pages=3,
        chunks=[
            _chunk("Our code is available at https://github.com/foo/bar"),
            _chunk("We use NVIDIA/apex as baseline: https://github.com/NVIDIA/apex"),
        ],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    out = paper_out(paper)
    assert [c.kind for c in out.code_links] == [AUTHOR, THIRD_PARTY]
    assert CodeLink(url="https://github.com/foo/bar").kind == UNKNOWN

    from app.api.schemas import CodeLinkOut
    assert CodeLinkOut(url="https://github.com/foo/bar").kind == UNKNOWN
