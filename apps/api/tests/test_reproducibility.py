"""代码复现链接与复现画像抽取的测试（全程离线，不依赖 PDF 与网络）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.reproducibility import (
    AUTHOR,
    CODE,
    DATA,
    DATASET,
    MAX_DATA_LINKS,
    MAX_LINKS,
    MAX_STATEMENT_CHARS,
    MAX_STATEMENTS,
    MODEL,
    RESOURCE,
    THIRD_PARTY,
    UNKNOWN,
    CodeLink,
    DataLink,
    ReproStatement,
    classify_link,
    extract_code_links,
    extract_data_links,
    extract_repro_statements,
    reproducibility_profile,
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


def test_extracts_data_and_model_links_with_normalization():
    chunks = [
        _chunk(
            "Dataset at https://huggingface.co/datasets/acme/imagenet-v2/tree/main?utm_source=x. "
            "Model: https://www.huggingface.co/acme/bert-base. "
            "Archive: http://zenodo.org/record/12345/files/data.zip, "
            "and benchmark https://paperswithcode.com/sota/mnist.",
            section="3 Data", page=4,
        ),
        _chunk(
            "Mirror hf.co/datasets/acme/imagenet-v2/ and https://doi.org/10.5281/zenodo.12345.",
            section="Appendix", page=9,
        ),
    ]
    links = extract_data_links(chunks)
    assert [link.url for link in links] == [
        "https://huggingface.co/datasets/acme/imagenet-v2",
        "https://huggingface.co/acme/bert-base",
        "https://zenodo.org/records/12345",
        "https://paperswithcode.com/sota/mnist",
    ]
    assert [link.kind for link in links] == [DATASET, MODEL, RESOURCE, RESOURCE]
    assert links[0].section == "3 Data"
    assert links[0].page == 4
    assert "Dataset at" in links[0].context


def test_data_links_only_accept_explicit_resource_shapes():
    chunks = [_chunk(
        "Docs https://huggingface.co/docs/transformers/index. "
        "Org https://huggingface.co/acme. "
        "Kaggle profile https://kaggle.com/acme. "
        "Kaggle dataset https://kaggle.com/datasets/acme/toy. "
        "Zenodo home https://zenodo.org/. "
        "Random https://example.com/datasets/foo. "
        "Space https://huggingface.co/spaces/acme/demo. "
        "Figshare https://figshare.com/articles/dataset/toy/42."
    )]
    links = extract_data_links(chunks)
    assert [link.url for link in links] == [
        "https://kaggle.com/datasets/acme/toy",
        "https://huggingface.co/spaces/acme/demo",
        "https://figshare.com/articles/dataset/toy/42",
    ]
    assert [link.kind for link in links] == [DATASET, RESOURCE, DATASET]


def test_data_links_skip_references_dedupe_and_cap():
    refs = _chunk(
        "References\n[1] A. https://huggingface.co/datasets/cited/ref [2] B [3] C [4] D [5] E [6] F",
        section="References",
    )
    chunks = [refs, _chunk(
        " ".join(f"https://huggingface.co/datasets/org{i}/data{i}" for i in range(10))
        + " https://huggingface.co/datasets/org0/data0/."
    )]
    links = extract_data_links(chunks)
    assert len(links) == MAX_DATA_LINKS
    assert links[0].url == "https://huggingface.co/datasets/org0/data0"
    assert links[-1].url == "https://huggingface.co/datasets/org5/data5"
    assert all("cited" not in link.url for link in links)


def test_extracts_english_statements_and_kinds():
    chunks = [
        _chunk(
            "Our code is available at https://github.com/foo/bar. "
            "The dataset is available at https://zenodo.org/records/1. "
            "We release variants of this model with 7B parameters. "
            "The source code was small enough to fit in the context window. "
            "No data is available for this subset. "
            "We use the public dataset available on BigQuery. "
            "Source code and data are available in the supplementary.",
            section="1 Introduction", page=2,
        ),
        _chunk("Our code is available at https://github.com/foo/bar.", section="9 Appendix", page=8),
    ]
    statements = extract_repro_statements(chunks)
    assert [s.kind for s in statements] == [CODE, DATA, UNKNOWN, CODE]
    assert statements[0].section == "1 Introduction"
    assert statements[0].page == 2
    assert "Our code is available" in statements[0].text
    assert statements[2].text.startswith("We release variants")


def test_extracts_chinese_statements():
    chunks = [_chunk(
        "本文代码已开源，详见附录。数据集已公开在项目主页。我们将开源代码与数据。我们使用公开数据集做评测。",
        section="摘要", page=1,
    )]
    statements = extract_repro_statements(chunks)
    assert [s.kind for s in statements] == [CODE, DATA, CODE]
    assert "代码已开源" in statements[0].text
    assert "数据集已公开" in statements[1].text


def test_statements_skip_references_truncate_dedupe_and_cap():
    refs = _chunk(
        "References\n[1] Our code is available at https://github.com/cited/ref.",
        section="References",
    )
    assert extract_repro_statements([refs]) == []

    long_sentence = (
        "Our code is available at https://github.com/foo/bar "
        + "and " * 200
        + "details."
    )
    statements = extract_repro_statements([_chunk(long_sentence)])
    assert len(statements) == 1
    assert len(statements[0].text) <= MAX_STATEMENT_CHARS
    assert statements[0].text.endswith("…")

    repeated = _chunk("Code is available at https://github.com/foo/bar.")
    assert len(extract_repro_statements([repeated, repeated])) == 1

    many = _chunk(" ".join(
        f"Group {i} code is available at https://github.com/o/r{i}." for i in range(9)
    ))
    capped = extract_repro_statements([many])
    assert len(capped) == MAX_STATEMENTS
    assert capped[0].text.startswith("Group 0")
    assert capped[-1].text.startswith("Group 5")


def test_paper_out_passes_reproducibility_profile_and_defaults():
    from app.api.deps import paper_out
    from app.api.registry import Paper
    from app.api.schemas import (
        DataLinkOut,
        PaperOut,
        ReproducibilityOut,
        ReproStatementOut,
    )

    paper = Paper(
        id="abc125", filename="x.pdf", title="X", pages=3,
        chunks=[_chunk(
            "Dataset: https://huggingface.co/datasets/acme/toy. "
            "Code is available at https://github.com/acme/toy.",
            section="Data", page=2,
        )],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    out = paper_out(paper)
    assert [d.url for d in out.reproducibility.datasets] == [
        "https://huggingface.co/datasets/acme/toy"
    ]
    assert out.reproducibility.datasets[0].kind == DATASET
    assert [s.kind for s in out.reproducibility.statements] == [CODE]
    assert [s.kind for s in out.code_links] == [AUTHOR]
    dumped = out.model_dump()
    assert dumped["reproducibility"]["datasets"][0]["section"] == "Data"

    # 旧响应没有 reproducibility 字段也能通过校验，默认空列表
    legacy = PaperOut(
        id="old", filename="old.pdf", title="Old", pages=1, chunks=1, uploaded_at=""
    )
    assert legacy.reproducibility.datasets == []
    assert legacy.reproducibility.statements == []
    restored = PaperOut.model_validate(legacy.model_dump(exclude={"reproducibility"}))
    assert restored.reproducibility == ReproducibilityOut()

    # 未知/缺省 kind 有确定默认值
    assert DataLink(url="https://zenodo.org/records/1").kind == RESOURCE
    assert DataLinkOut(url="https://zenodo.org/records/1").kind == RESOURCE
    assert ReproStatement(text="x").kind == UNKNOWN
    assert ReproStatementOut(text="x").kind == UNKNOWN


def test_reproducibility_profile_is_cached_by_paper():
    from app.api.registry import Paper

    paper = Paper(
        id="cache-test-paper", filename="x.pdf", title="X", pages=1,
        chunks=[_chunk("Our code is available at https://github.com/foo/bar.")],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    first = reproducibility_profile(paper)
    second = reproducibility_profile(paper)
    assert first is second
    assert [s.kind for s in first.statements] == [CODE]
