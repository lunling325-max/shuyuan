"""切块磁盘缓存的回归测试。

覆盖四件事：
1. 首次加载生成 `<id>.chunks.json`，字段（含 rects 嵌套 tuple 与浮点精度）无损往返；
2. 第二次加载直接读缓存，不再调用 `_chunk` 解析 PDF；
3. 缓存损坏、缺字段、版本号不符时自动回退重新切块，并把缓存重写好；
4. PDF 内容变了（即使 mtime 被改回原值）缓存失效，必须重新切块。

全部用 pymupdf 现场生成小 PDF，不依赖 `pdf/` 与网络，CI 可跑。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# 与 test_abstract_strip / test_agent 同样处理：本模块会导入 app.api，
# 先在导入前把资料库指到临时目录，避免碰真实 data/papers。
os.environ.setdefault(
    "PAPER_STORE_DIR", tempfile.mkdtemp(prefix="papers_chunk_cache_env_")
)

import pymupdf
import pytest

from app.api import registry as reg_mod
from app.api.registry import PaperRegistry
from app.parsing.chunk_cache import (
    CACHE_SUFFIX,
    CACHE_VERSION,
    cache_path,
    fingerprint,
    load_cached_chunks,
    save_cached_chunks,
)
from app.parsing.chunker import Chunk

BODY = (
    "Attention mechanisms let a model weigh different positions of the input. "
    "We describe the retrieval pipeline and its evaluation on several benchmarks. "
    "This paragraph is long enough to produce a meaningful chunk with coordinates. "
)


def _make_pdf(path: Path, *, pages: int = 3, marker: str = "first") -> Path:
    """生成一份带标题与正文的多页小 PDF。"""
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), "1 Introduction", fontsize=14)
        page.insert_textbox(
            pymupdf.Rect(72, 100, 520, 360),
            f"{marker} page {i + 1}. " + BODY * 6,
            fontsize=10,
        )
    doc.save(str(path))
    doc.close()
    return path


def _snapshot(chunks: list[Chunk]) -> list[tuple]:
    return [
        (
            c.index,
            c.text,
            c.section,
            c.page_start,
            c.page_end,
            c.n_tokens,
            c.rects,
        )
        for c in chunks
    ]


@pytest.fixture(autouse=True)
def _no_ocr(monkeypatch):
    """这些测试只关心缓存机制，不需要探测/加载本机 OCR 引擎。"""
    monkeypatch.setattr("app.api.registry._ocr_hook", lambda: None)


def test_first_load_creates_cache_and_keeps_rect_tuple_structure(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    pdf = _make_pdf(store / "sample.pdf")
    cache = cache_path(pdf)

    reg = PaperRegistry(store)

    assert len(reg.all()) == 1
    paper = reg.get("sample")
    assert paper.chunks
    assert cache.exists(), "首次加载应写出切块缓存"
    assert not (store / "sample.chunks.json.tmp").exists()

    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["cache_v"] == CACHE_VERSION
    assert data["pdf_sha256"] == fingerprint(pdf)
    assert len(data["chunks"]) == len(paper.chunks)

    for chunk in paper.chunks:
        assert isinstance(chunk.rects, tuple)
        assert chunk.rects, "每块都有用于高亮的坐标"
        for page, bbox in chunk.rects:
            assert isinstance(page, int) and not isinstance(page, bool)
            assert isinstance(bbox, tuple) and len(bbox) == 4
            assert all(isinstance(v, float) for v in bbox)

    # 重新从磁盘读也应得到同一份对象（等价于 dataclass 字段逐一相等）
    loaded = load_cached_chunks(pdf)
    assert loaded == paper.chunks


def test_second_load_uses_cache_without_calling_chunk(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    _make_pdf(store / "sample.pdf")
    first = PaperRegistry(store)
    expected = _snapshot(first.get("sample").chunks)

    def fail_chunk(_path):
        raise AssertionError("命中缓存时不应再次调用 _chunk")

    monkeypatch.setattr(reg_mod, "_chunk", fail_chunk)

    second = PaperRegistry(store)

    assert [p.id for p in second.all()] == ["sample"]
    assert _snapshot(second.get("sample").chunks) == expected


def test_add_writes_cache_and_restart_reads_it(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    src = _make_pdf(tmp_path / "source.pdf")
    data = src.read_bytes()

    reg = PaperRegistry(store)
    paper = reg.add(data, "source.pdf")
    cache = store / f"{paper.id}{CACHE_SUFFIX}"
    assert cache.exists(), "add() 新入库时也要写切块缓存"
    assert json.loads(cache.read_text(encoding="utf-8"))["pdf_sha256"] == fingerprint(
        store / f"{paper.id}.pdf"
    )

    def fail_chunk(_path):
        raise AssertionError("重启后应直接读缓存")

    monkeypatch.setattr(reg_mod, "_chunk", fail_chunk)
    reloaded = PaperRegistry(store)
    assert reloaded.get(paper.id).chunks == paper.chunks


def test_corrupt_cache_falls_back_and_is_rewritten(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    pdf = _make_pdf(store / "sample.pdf")
    reg = PaperRegistry(store)
    expected = _snapshot(reg.get("sample").chunks)
    cache = cache_path(pdf)
    cache.write_text("{not valid json", encoding="utf-8")

    real_chunk = reg_mod._chunk
    calls: list[Path] = []

    def counting_chunk(path):
        calls.append(Path(path))
        return real_chunk(path)

    monkeypatch.setattr(reg_mod, "_chunk", counting_chunk)
    reloaded = PaperRegistry(store)

    assert calls == [pdf], "缓存损坏应回退到重新切块一次"
    assert _snapshot(reloaded.get("sample").chunks) == expected
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["cache_v"] == CACHE_VERSION
    assert len(data["chunks"]) == len(expected)

    # 坏缓存已被重写的有效缓存替换：再启动不再解析
    calls.clear()
    PaperRegistry(store)
    assert calls == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.pop("chunks"),
        lambda data: data.__setitem__("chunks", []),
        lambda data: data.pop("pdf_sha256"),
        lambda data: data["chunks"][0].pop("n_tokens"),
        lambda data: data["chunks"][0].pop("rects"),
        lambda data: data["chunks"][0].__setitem__("index", "0"),
        lambda data: data["chunks"][0].__setitem__("rects", [[1, [1.0, 2.0, 3.0]]]),
        lambda data: data["chunks"][0].__setitem__("rects", [[1, [1.0, None, 3.0, 4.0]]]),
        lambda data: data["chunks"].reverse(),
    ],
)
def test_malformed_cache_falls_back(tmp_path, monkeypatch, mutate):
    store = tmp_path / "store"
    store.mkdir()
    pdf = _make_pdf(store / "sample.pdf")
    reg = PaperRegistry(store)
    expected = _snapshot(reg.get("sample").chunks)
    cache = cache_path(pdf)
    data = json.loads(cache.read_text(encoding="utf-8"))
    mutate(data)
    cache.write_text(json.dumps(data), encoding="utf-8")

    real_chunk = reg_mod._chunk
    calls: list[Path] = []

    def counting_chunk(path):
        calls.append(Path(path))
        return real_chunk(path)

    monkeypatch.setattr(reg_mod, "_chunk", counting_chunk)
    reloaded = PaperRegistry(store)

    assert calls == [pdf]
    assert _snapshot(reloaded.get("sample").chunks) == expected


def test_version_mismatch_falls_back_and_rewrites(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    pdf = _make_pdf(store / "sample.pdf")
    reg = PaperRegistry(store)
    expected = _snapshot(reg.get("sample").chunks)
    cache = cache_path(pdf)
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["cache_v"] = CACHE_VERSION + 1
    cache.write_text(json.dumps(data), encoding="utf-8")

    real_chunk = reg_mod._chunk
    calls: list[Path] = []

    def counting_chunk(path):
        calls.append(Path(path))
        return real_chunk(path)

    monkeypatch.setattr(reg_mod, "_chunk", counting_chunk)
    reloaded = PaperRegistry(store)

    assert calls == [pdf], "版本号不符必须回退重新切块"
    assert _snapshot(reloaded.get("sample").chunks) == expected
    rewritten = json.loads(cache.read_text(encoding="utf-8"))
    assert rewritten["cache_v"] == CACHE_VERSION


def test_pdf_content_change_invalidates_cache(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    pdf = _make_pdf(store / "sample.pdf", marker="first")
    first = PaperRegistry(store)
    old = _snapshot(first.get("sample").chunks)
    old_stat = pdf.stat()
    old_sha = fingerprint(pdf)

    # 内容变了，但把 mtime 改回原值 —— 校验必须依赖内容指纹而不是时间戳
    _make_pdf(pdf, pages=4, marker="second")
    os.utime(pdf, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    new_sha = fingerprint(pdf)
    assert new_sha != old_sha

    real_chunk = reg_mod._chunk
    calls: list[Path] = []

    def counting_chunk(path):
        calls.append(Path(path))
        return real_chunk(path)

    monkeypatch.setattr(reg_mod, "_chunk", counting_chunk)
    reloaded = PaperRegistry(store)

    assert calls == [pdf]
    new = _snapshot(reloaded.get("sample").chunks)
    assert new != old
    assert any("second" in c.text for c in reloaded.get("sample").chunks)
    assert json.loads(cache_path(pdf).read_text(encoding="utf-8"))["pdf_sha256"] == new_sha


def test_precise_float_roundtrip(tmp_path):
    """JSON 往返不能丢浮点精度；rects 的嵌套结构必须还原成 tuple。"""
    pdf = _make_pdf(tmp_path / "sample.pdf")
    chunks = [
        Chunk(
            index=0,
            text="line one\n\nline two",
            section="1 Intro › 1.1 Scope",
            page_start=1,
            page_end=2,
            n_tokens=17,
            rects=(
                (1, (72.12345678901234, 100.00000000000001, 500.9876543210987, 123.45678901234567)),
                (2, (0.125, 1e-7, 3.0, 4.5)),
            ),
        ),
        Chunk(index=1, text="tail", section="", page_start=2, page_end=2, n_tokens=1, rects=()),
    ]

    assert save_cached_chunks(pdf, chunks) is True
    loaded = load_cached_chunks(pdf)

    assert loaded == chunks
    assert isinstance(loaded[0].rects, tuple)
    assert isinstance(loaded[0].rects[0], tuple)
    assert isinstance(loaded[0].rects[0][1], tuple)
    assert loaded[0].rects[0][1][0] == 72.12345678901234
    assert loaded[1].rects == ()
