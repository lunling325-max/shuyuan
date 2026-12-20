"""摘要作者/机构串剥离的回归测试。

修前实测库内 20 篇论文，残留集中在几类：
  · vLLM：`3Independent Researcher 4UC San Diego`（未知机构 + 数字上标）；
  · ResNet / BigBird：`{a, b}@x` 被 PDF 拆成多个 token 后留下的邮箱本地名残尾；
  · LLaMA / DISTFLASHATTN / FSA / FlashAttention：元数据未认全的作者+机构串；
  · SHA-RNN：作者名后孤立的脚注编号 `1`。

剥离判据只用已识别的事实与形状证据；拿不准时保留现状，不冒险吃摘要正文。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pymupdf
import pytest

# 本模块在 test_api.py 之前收集/运行；导入 app.api.* 会触发包 __init__ 尽早建立
# registry。与 test_agent.py 一样先指到临时目录，避免把真实 data/papers 绑进去。
os.environ.setdefault(
    "PAPER_STORE_DIR", tempfile.mkdtemp(prefix="papers_abstract_env_")
)

from app.api.registry import _abstract_of, _strip_author_blob

ROOT = Path(__file__).resolve().parents[3]
VLLM_PDF = ROOT / "data" / "papers" / "55b3b324d779.pdf"


def test_vllm_numbered_affiliations_are_stripped():
    raw = (
        "1UC Berkeley 2Stanford University 3Independent Researcher 4UC San Diego "
        "High throughput serving of large language models requires batching."
    )
    got = _strip_author_blob(raw, [], ["1UC Berkeley", "2Stanford University"])
    assert got == (
        "High throughput serving of large language models requires batching."
    )


def test_cached_vllm_prefix_is_stripped_without_numbered_metadata():
    raw = (
        "3Independent Researcher 4UC San Diego High throughput serving of large "
        "language models requires batching."
    )
    got = _strip_author_blob(raw, [], ["1UC Berkeley", "2Stanford University"])
    assert got.startswith("High throughput serving")


def test_email_brace_block_split_across_tokens():
    raw_full = (
        "{kahe, v-xiangz, v-shren, jiansun}@microsoft.com "
        "Deeper neural networks are more difficult to train."
    )
    got = _strip_author_blob(raw_full, ["Kaiming He"], ["Microsoft Research"])
    assert got.startswith("Deeper neural networks")

    # 旧 sidecar 里只剩邮箱残尾（开头的 `{kahe,` 已被旧规则剥掉）
    raw_tail = (
        "v-xiangz, v-shren, jiansun}@microsoft.com "
        "Deeper neural networks are more difficult to train."
    )
    got = _strip_author_blob(raw_tail, ["Kaiming He"], ["Microsoft Research"])
    assert got.startswith("Deeper neural networks")


def test_unknown_author_blob_with_marks_stops_at_sentence():
    raw = (
        "Hugo Touvron∗, Thibaut Lavril∗, Xavier Martinet "
        "Edouard Grave∗, Guillaume Lample∗ Meta AI "
        "We introduce LLaMA, a collection of foundation language models."
    )
    got = _strip_author_blob(raw, ["Edouard Grave"], ["Meta AI"])
    assert got.startswith("We introduce LLaMA")


def test_affiliations_with_math_italic_markers():
    raw = (
        "Dacheng Li ∗𝑏 Rulin Shao ∗𝑤 Anze Xie 𝑠 "
        "𝑏UC Berkeley 𝑤University of Washington 𝑠UCSD 𝑐CMU 𝑢USC "
        "FlashAttention (Dao, 2023) effectively reduces peak memory."
    )
    got = _strip_author_blob(raw, [], ["𝑏UC Berkeley"])
    assert got.startswith("FlashAttention (Dao, 2023) effectively reduces")


def test_numbered_authors_affiliations_and_emails():
    raw = (
        "Ran Yan1∗, Youhe Jiang1∗, Zhuoming Chen2, Haohui Mai1, Beidi Chen2, "
        "Binhang Yuan1 1. The Hong Kong University of Science and Technology "
        "2. Carnegie Mellon University ryanaf@connect.ust.hk, "
        "youhejiang@gmail.com {zhuominc, beidic}@andrew.cmu.edu, "
        "{haohui, biyuan}@ust.hk Recent advances in sparse attention mechanisms."
    )
    got = _strip_author_blob(raw, [], ["2. Carnegie Mellon University"])
    assert got.startswith("Recent advances in sparse attention mechanisms")


def test_affiliation_markers_do_not_truncate_longer_affiliation():
    raw = (
        "†Department of Computer Science, Stanford University "
        "‡Department of Computer Science and Engineering, "
        "University at Buffalo, SUNY {trid,danfu}@cs.stanford.edu, "
        "ermon@stanford.edu, June 24, 2022 "
        "Transformers are slow and memory-hungry on long sequences."
    )
    got = _strip_author_blob(
        raw, [], ["Department of Computer Science", "Stanford University"]
    )
    assert got.startswith("Transformers are slow")
    assert not got.startswith("and Engineering")

    # 已知机构名只是更长机构名的前缀时，不能截在 "and Engineering" 前
    raw = (
        "Department of Computer Science and Engineering, University at Buffalo "
        "{a, b}@example.edu We propose a method."
    )
    got = _strip_author_blob(raw, [], ["Department of Computer Science"])
    assert got == "We propose a method."


def test_standalone_footnote_number_after_author():
    got = _strip_author_blob(
        "Stephen Merity 1 The leading approaches in language modeling are diverse.",
        ["Stephen Merity"], [],
    )
    assert got.startswith("The leading approaches")

    # 旧 sidecar 已经只剩孤立编号
    got = _strip_author_blob(
        "1 The leading approaches in language modeling are diverse.", [], []
    )
    assert got.startswith("The leading approaches")


@pytest.mark.parametrize(
    "body",
    [
        "3D convolutional networks are widely used in vision.",
        "2D Convolutional Networks are trained on images.",
        "Large Language Models are trained on large corpora.",
        "High throughput serving of large language models requires batching.",
        "Transformer-based models are unable to process long sequences.",
    ],
)
def test_prose_lookalikes_are_untouched(body):
    assert _strip_author_blob(body, ["Ashish Vaswani"], ["Google"]) == body


def test_ambiguous_title_case_opening_keeps_blob_rather_than_eating_word():
    raw = (
        "Hugo Touvron∗ Meta AI "
        "Large Language Models are trained on large corpora."
    )
    # 前缀以 Title Case 词结尾时规则拒绝剥离：宁可留下作者串，也不能吃掉 "Large"
    got = _strip_author_blob(raw, [], ["Meta AI"])
    assert got == raw
    assert got.endswith("Large Language Models are trained on large corpora.")


@pytest.mark.skipif(not VLLM_PDF.exists(), reason="local demo paper not present")
def test_real_vllm_pdf_abstract_starts_with_body():
    from app.parsing.chunker import chunk_pdf
    from app.parsing.frontmatter import extract_front_matter

    chunks = chunk_pdf(str(VLLM_PDF))
    fm = extract_front_matter(VLLM_PDF)
    got = _abstract_of(
        chunks,
        fm.authors,
        fm.affiliations,
        "Efficient Memory Management for Large Language Model Serving with PagedAttention",
    )
    assert got.startswith("High throughput serving of large language models")
    assert not got.startswith("3Independent")


def _make_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "A Synthetic Paper About Testing", fontsize=16)
    page.insert_text((72, 130), "Abstract", fontsize=14)
    text = " ".join(
        ["This synthetic abstract sentence describes how a registry persists metadata."] * 7
    )
    page.insert_textbox(pymupdf.Rect(72, 145, 520, 230), text, fontsize=9)
    page.insert_text((72, 260), "1 Introduction", fontsize=14)
    page.insert_textbox(
        pymupdf.Rect(72, 275, 520, 340),
        "This is the introduction body with enough text to form a paragraph.",
        fontsize=9,
    )
    doc.save(str(path))
    doc.close()
    return path


def test_cached_sidecar_with_old_dirty_abstract_is_cleaned_on_load(tmp_path):
    from app.api.registry import PaperRegistry

    pdf = _make_pdf(tmp_path / "sample.pdf")
    reg = PaperRegistry(tmp_path / "store")
    paper = reg.add(pdf.read_bytes(), pdf.name)
    meta_path = reg.store_dir / f"{paper.id}.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["authors"] = []
    meta["affiliations"] = ["1UC Berkeley", "2Stanford University"]
    meta["abstract"] = (
        "3Independent Researcher 4UC San Diego High throughput serving of large "
        "language models requires batching."
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    reloaded = PaperRegistry(reg.store_dir)
    assert reloaded.get(paper.id).abstract.startswith("High throughput serving")
