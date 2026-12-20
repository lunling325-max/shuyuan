"""sidecar 必须记住 abstract，否则每次启动都会重算摘要并重写全部 sidecar。

这两条用例用运行时生成的 PDF，不依赖仓库根的 `pdf/`，所以在没有演示
PDF 的 CI 环境里也照常运行。
"""

from __future__ import annotations

import json

import pymupdf
import pytest

ABSTRACT_TEXT = " ".join(
    ["This synthetic abstract sentence describes how a registry persists metadata to a sidecar file."]
    * 7
)


def _make_pdf(path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "A Synthetic Paper About Testing", fontsize=16)
    page.insert_text((72, 130), "Abstract", fontsize=14)
    page.insert_textbox(pymupdf.Rect(72, 145, 520, 230), ABSTRACT_TEXT, fontsize=9)
    page.insert_text((72, 260), "1 Introduction", fontsize=14)
    page.insert_textbox(
        pymupdf.Rect(72, 275, 520, 340),
        "This is the introduction body with enough text to form a paragraph.",
        fontsize=9,
    )
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def sample_pdf(tmp_path):
    return _make_pdf(tmp_path / "sample.pdf")


def test_sidecar_contains_abstract_and_second_load_does_not_rewrite(tmp_path, sample_pdf, monkeypatch):
    from app.api.registry import PaperRegistry

    reg = PaperRegistry(tmp_path / "store")
    paper = reg.add(sample_pdf.read_bytes(), sample_pdf.name)
    assert paper.abstract
    assert paper.abstract.startswith("This synthetic abstract sentence")

    meta_path = reg.store_dir / f"{paper.id}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["abstract"] == paper.abstract, "sidecar 里必须写入 abstract"
    before = meta_path.stat().st_mtime_ns

    calls = []
    original = PaperRegistry._write_meta

    def spy(self, p):
        calls.append(p.id)
        return original(self, p)

    monkeypatch.setattr(PaperRegistry, "_write_meta", spy)
    reloaded = PaperRegistry(reg.store_dir)  # 模拟进程重启

    assert reloaded.get(paper.id).abstract == paper.abstract
    assert calls == [], "字段齐全的 sidecar 第二次加载不该再重写"
    assert meta_path.stat().st_mtime_ns == before


def test_old_sidecar_without_abstract_is_backfilled_once(tmp_path, sample_pdf, monkeypatch):
    from app.api.registry import PaperRegistry

    reg = PaperRegistry(tmp_path / "store")
    paper = reg.add(sample_pdf.read_bytes(), sample_pdf.name)
    meta_path = reg.store_dir / f"{paper.id}.json"

    old = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = old.pop("abstract")
    meta_path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")

    calls = []
    original = PaperRegistry._write_meta

    def spy(self, p):
        calls.append(p.id)
        return original(self, p)

    monkeypatch.setattr(PaperRegistry, "_write_meta", spy)
    reloaded = PaperRegistry(reg.store_dir)  # 老 sidecar：缺 abstract，要补算并回写

    assert reloaded.get(paper.id).abstract == expected
    assert calls == [paper.id], "缺字段时要补写一次"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["abstract"] == expected

    calls.clear()
    PaperRegistry(reg.store_dir)  # 补写后再启动一次
    assert calls == [], "补写过的 sidecar 下次启动不该再重写"
