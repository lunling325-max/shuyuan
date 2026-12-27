"""向量通道运行期开关的测试。

重点不是"向量检索准不准"（那是 `test_dense.py` 的事），而是三件事：
默认不加载模型、打开后失败能降级、同一篇只建一次索引。
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.parsing.chunker import Chunk
from app.rag.query import retrieve
from app.retrieval import dense_switch
from app.retrieval.dense_switch import dense_enabled, dense_for


class _FakeEmbedder:
    """按关键词给向量：alpha 命中第一维，beta 命中第二维。"""

    dim = 4

    def __init__(self) -> None:
        self.document_calls = 0

    def encode_documents(self, texts, **_):
        self.document_calls += 1
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            v[0] = 1.0 if "alpha" in t else 0.0
            v[1] = 1.0 if "beta" in t else 0.0
            out.append(v / max(np.linalg.norm(v), 1e-9))
        return np.vstack(out)

    def encode_queries(self, queries, **_):
        return self.encode_documents(queries)


class _FakePaper:
    def __init__(self) -> None:
        self.chunks = [
            Chunk(index=0, text="alpha body", section="alpha",
                  page_start=1, page_end=1, n_tokens=2, rects=[]),
            Chunk(index=1, text="beta body", section="beta",
                  page_start=1, page_end=1, n_tokens=2, rects=[]),
        ]
        self._lock = threading.Lock()


def test_auto_uses_lexical_while_building_and_bounds_pending(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "auto")
    entered = threading.Event()
    release = threading.Event()
    model = _FakeEmbedder()
    paper = _FakePaper()

    def slow_load():
        entered.set()
        assert release.wait(5)
        return model

    monkeypatch.setattr(dense_switch, "load_embedder", slow_load)
    monkeypatch.setattr(dense_switch, "MAX_PENDING", 1)
    with ThreadPoolExecutor(max_workers=1) as worker:
        monkeypatch.setattr(dense_switch, "_WARMER", worker)
        try:
            trace = {}
            assert dense_for(paper, trace=trace) is None
            assert trace["dense_status"] == "warming"
            assert entered.wait(5)
            assert paper._lock.acquire(blocking=False)
            paper._lock.release()
            assert dense_for(paper) is None
            assert dense_for(_FakePaper(), trace=trace) is None
            assert trace["dense_status"] == "busy"
        finally:
            release.set()
    assert not dense_switch._PENDING
    assert dense_for(paper, trace=trace) is paper._dense and model.document_calls == 1
    assert trace["dense_status"] == "ready"


def test_auto_failed_build_can_retry(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "auto")
    paper = _FakePaper()
    model = _FakeEmbedder()
    attempts = iter((None, model))
    monkeypatch.setattr(dense_switch, "load_embedder", lambda: next(attempts))
    for _ in range(2):
        with ThreadPoolExecutor(max_workers=1) as worker:
            monkeypatch.setattr(dense_switch, "_WARMER", worker)
            assert dense_for(paper) is None
        assert not dense_switch._PENDING
    assert dense_for(paper).embedder is model


class _EmptyRetriever:
    """只走向量通道时用：词法一条都不返回，命中只能来自 dense。"""

    chunks: list = []

    def search(self, _query, k=6):
        return []


def _forbid_load(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("开关关闭时不应该触碰模型")

    monkeypatch.setattr(dense_switch, "load_embedder", boom)


def test_env_unset_is_off_and_never_touches_model(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_DENSE", raising=False)
    _forbid_load(monkeypatch)

    assert dense_enabled() is False
    assert dense_for(_FakePaper()) is None


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "on", "On", " 1 "])
def test_truthy_values_enable(monkeypatch, value):
    monkeypatch.setenv("RETRIEVAL_DENSE", value)
    assert dense_enabled() is True


@pytest.mark.parametrize("value", ["", "0", "false", "off", "yes", "2"])
def test_other_values_stay_off(monkeypatch, value):
    monkeypatch.setenv("RETRIEVAL_DENSE", value)
    assert dense_enabled() is False


def test_enabled_but_model_unavailable_returns_none(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "1")
    monkeypatch.setattr(dense_switch, "load_embedder", lambda *a, **k: None)

    paper = _FakePaper()
    assert dense_for(paper) is None

    # 请求本身不能崩：降级成纯词法，词法召回照常返回。
    hits = retrieve("alpha", retriever=_EmptyRetriever(), dense=dense_for(paper),
                    expand=False, k=2)
    assert hits == []


def test_build_failure_returns_none(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "1")
    monkeypatch.setattr(dense_switch, "load_embedder", lambda *a, **k: _FakeEmbedder())

    def boom(*_a, **_k):
        raise RuntimeError("索引构建失败")

    monkeypatch.setattr(dense_switch.DenseIndex, "build", boom)
    assert dense_for(_FakePaper()) is None


def test_enabled_with_fake_embedder_is_used_by_retrieve(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "1")
    monkeypatch.setattr(dense_switch, "load_embedder", lambda *a, **k: _FakeEmbedder())

    paper = _FakePaper()
    index = dense_for(paper)
    assert index is not None
    # 先确认索引本身能按语义命中；retrieve 之后 source 会被 RRF 改写成 "rrf"。
    assert index.search("alpha", k=2)[0].chunk.index == 0
    assert index.search("alpha", k=2)[0].source == "dense"

    trace: dict = {}
    hits = retrieve("alpha", retriever=_EmptyRetriever(), dense=index,
                    expand=False, k=2, trace=trace)

    assert hits and hits[0].chunk.index == 0
    assert trace["dense_channel"] is True


def test_index_is_built_once_per_paper(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DENSE", "1")
    embedder = _FakeEmbedder()
    monkeypatch.setattr(dense_switch, "load_embedder", lambda *a, **k: embedder)

    paper = _FakePaper()
    first = dense_for(paper)
    second = dense_for(paper)

    assert first is not None
    assert second is first
    assert paper._dense is first
    assert embedder.document_calls == 1


def test_trace_defaults_to_false_without_dense(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_DENSE", raising=False)
    trace: dict = {}
    retrieve("alpha", retriever=_EmptyRetriever(), expand=False, k=2, trace=trace)
    assert trace["dense_channel"] is False

def test_large_document_skips_dense(monkeypatch):
    """块数超过上限的文档不建向量索引：780 块实测要 78.5 秒、3.3 GB 内存。

    这道护栏是拿一台 2C4G 演示机换来的教训 —— 开了开关再问一本 541 页的教材，
    机器直接失去响应，SSH 都连不上。
    """
    from app.retrieval import dense_switch

    class Paper:
        def __init__(self, n):
            self.chunks = [object()] * n

    monkeypatch.setenv(dense_switch.ENV_VAR, "1")
    calls = []
    monkeypatch.setattr(dense_switch, "load_embedder", lambda: calls.append(1) or None)

    assert dense_switch.dense_for(Paper(dense_switch.MAX_CHUNKS_FOR_DENSE + 1)) is None
    assert calls == [], "超限的文档连模型都不该加载"
