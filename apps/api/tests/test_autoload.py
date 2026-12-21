"""官方预置 pdf/ 自动加载的单元测试。

全部用临时目录 + 现场生成的小 PDF，不依赖仓库根 pdf/（CI 可能没有演示文件）。
"""

from __future__ import annotations

import time
from pathlib import Path

import pymupdf

from app import autoload
from app.api.registry import PaperRegistry


def _make_pdf(path: Path, title: str = "Autoload Test Paper") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), title, fontsize=16)
    page.insert_text((72, 120), "Abstract", fontsize=12)
    page.insert_textbox(
        pymupdf.Rect(72, 135, 520, 220),
        "This synthetic paper exists only for the pdf autoload tests.",
        fontsize=10,
    )
    data = doc.tobytes()
    doc.close()
    path.write_bytes(data)
    return data


class _FakeRegistry:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.papers: dict[str, tuple[bytes, str]] = {}
        self.calls: list[str] = []

    def lookup(self, data: bytes):
        return self.papers.get(str(hash(data)))

    def add(self, data: bytes, filename: str):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append(filename)
        key = str(hash(data))
        self.papers[key] = (data, filename)
        return filename


def test_missing_directory_does_not_start(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "1")
    reg = _FakeRegistry()
    thread = autoload.start_autoload(reg, tmp_path / "does-not-exist")
    assert thread is None
    assert reg.calls == []
    assert autoload.get_status()["state"] == "missing"


def test_loads_pdfs_and_skips_existing(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "1")
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    data_a = _make_pdf(pdf_dir / "a.pdf", "Alpha Paper")
    _make_pdf(pdf_dir / "b.pdf", "Beta Paper")
    (pdf_dir / "notes.txt").write_text("not a pdf", encoding="utf-8")

    store = PaperRegistry(tmp_path / "store")
    # 预先入库一份与 a.pdf 内容相同的文件，验证按内容哈希跳过
    store.add(data_a, "already-in-store.pdf")
    assert len(store.all()) == 1

    thread = autoload.start_autoload(store, pdf_dir)
    assert thread is not None
    thread.join(timeout=30)
    assert not thread.is_alive()

    status = autoload.get_status()
    assert status["state"] == "done"
    assert status["total"] == 2
    assert status["new"] == 1
    assert status["existing"] == 1
    assert status["failed"] == 0
    assert status["current"] == ""
    assert status["elapsed"] >= 0
    assert len(store.all()) == 2

    # 状态快照是副本，修改它不影响内部状态
    status["errors"].append({"file": "x", "error": "y"})
    assert autoload.get_status()["errors"] == []


def test_env_can_disable(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "0")
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    _make_pdf(pdf_dir / "a.pdf")
    reg = _FakeRegistry()

    assert autoload.enabled() is False
    thread = autoload.start_autoload(reg, pdf_dir)
    assert thread is None
    assert reg.calls == []
    assert autoload.get_status()["state"] == "disabled"

    for value in ("false", "OFF", "no"):
        monkeypatch.setenv("PDF_AUTOLOAD", value)
        assert autoload.enabled() is False


def test_env_dir_override(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "custom"
    pdf_dir.mkdir()
    _make_pdf(pdf_dir / "a.pdf")
    monkeypatch.setenv("PDF_AUTOLOAD", "1")
    monkeypatch.setenv("PDF_AUTOLOAD_DIR", str(pdf_dir))

    reg = _FakeRegistry()
    thread = autoload.start_autoload(reg)
    assert thread is not None
    thread.join(timeout=30)
    status = autoload.get_status()
    assert status["state"] == "done"
    assert status["new"] == 1
    assert reg.calls == ["a.pdf"]


def test_failed_file_does_not_stop_others(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "1")
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    (pdf_dir / "broken.pdf").write_bytes(b"this is not a valid pdf")
    _make_pdf(pdf_dir / "good.pdf", "Good Paper")

    store = PaperRegistry(tmp_path / "store")
    thread = autoload.start_autoload(store, pdf_dir)
    assert thread is not None
    thread.join(timeout=30)

    status = autoload.get_status()
    assert status["state"] == "done"
    assert status["total"] == 2
    assert status["new"] == 1
    assert status["failed"] == 1
    assert [e["file"] for e in status["errors"]] == ["broken.pdf"]
    assert len(store.all()) == 1


def test_start_autoload_does_not_block_caller(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "1")
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    _make_pdf(pdf_dir / "a.pdf")
    reg = _FakeRegistry(delay=0.4)

    t0 = time.monotonic()
    thread = autoload.start_autoload(reg, pdf_dir)
    elapsed = time.monotonic() - t0
    assert thread is not None
    assert elapsed < 0.2, f"start_autoload 阻塞了调用方 {elapsed:.2f}s"
    assert thread.daemon is True

    thread.join(timeout=5)
    assert autoload.get_status()["new"] == 1


def test_status_is_read_only_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_AUTOLOAD", "0")
    status = autoload.get_status()
    status["state"] = "tampered"
    assert autoload.get_status()["state"] != "tampered"
