"""运行期开关：向量检索通道是否参与问答。

为什么要有这一层，而不是在调用处直接 `load_embedder()`？
- 默认必须是**纯词法**。E-004 的实测结论是：单篇论文上向量通道没有净增益，
  所以环境变量不设时一个模型都不该加载（否则每次启动白白多几百 MB 和几秒）。
- 打开后要能复用。一篇论文只建一次 DenseIndex，缓存挂在 Paper 上，
  与 `_bm25` 同一套懒加载方式。
- 任何失败都退回纯词法。模型缺失、依赖缺失、建索引抛异常，
  都不能让一个问答请求变成 500 —— 向量通道是增强项，不是单点依赖。
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

from app.retrieval.dense import DenseIndex
from app.retrieval.embeddings import load_embedder

ENV_VAR = "RETRIEVAL_DENSE"
_TRUTHY = frozenset({"1", "true", "on", "auto"})

# 超过这个块数就不建向量索引，直接退回纯词法。
# 依据（本机实测，2026-12-05）：28 块的论文冷启动 4.4 秒、进程内存 +1.0 GB；
# 780 块的 541 页教材首次请求 78.5 秒、进程内存涨到 3.3 GB —— 在 2C4G 的演示机上
# 这就是一次 OOM。演示要的是「能开能关」，不是「任何文档都硬上」。
MAX_CHUNKS_FOR_DENSE = 200

# 一个工作线程串行建索引，最多保留四篇等待或正在处理的文献。
# 这个锁独立于 Paper._lock，避免向量冷启动拖住同篇的 BM25、图表或公式查询。
_INDEX_SLOT = threading.Lock()
_WARMER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dense-index")
_PENDING_LOCK = threading.Lock()
_PENDING: set[int] = set()
MAX_PENDING = 4


def dense_enabled() -> bool:
    """环境变量每次现读，保证运行期改完立即生效（无需重启进程）。"""
    return os.environ.get(ENV_VAR, "").strip().lower() in _TRUTHY


def _build(paper) -> DenseIndex | None:
    with _INDEX_SLOT:
        cached = getattr(paper, "_dense", None)
        if cached is not None:
            return cached
        try:
            embedder = load_embedder()
            if embedder is None:
                return None
            index = DenseIndex.build(paper.chunks, embedder)
        except Exception:  # noqa: BLE001 —— 可选通道失败时保留词法结果
            return None
        try:
            paper._dense = index
        except (AttributeError, TypeError):
            pass
        return index


def _warm(paper) -> None:
    try:
        if dense_enabled():
            _build(paper)
    finally:
        with _PENDING_LOCK:
            _PENDING.discard(id(paper))


def dense_for(paper, *, trace: dict | None = None) -> DenseIndex | None:
    """强制模式等待索引。auto 冷请求先走词法，同篇后续请求复用已建索引。"""
    status = trace if trace is not None else {}
    if not dense_enabled():
        status["dense_status"] = "off"
        return None
    cached = getattr(paper, "_dense", None)
    if cached is not None:
        status["dense_status"] = "ready"
        return cached
    chunks = getattr(paper, "chunks", None)
    if not chunks or len(chunks) > MAX_CHUNKS_FOR_DENSE:
        status["dense_status"] = "too_large" if chunks else "empty"
        return None
    if os.getenv(ENV_VAR, "").strip().lower() != "auto":
        index = _build(paper)
        status["dense_status"] = "ready" if index is not None else "unavailable"
        return index

    with _PENDING_LOCK:
        # 在拿锁之前已有任务可能刚刚结束。
        cached = getattr(paper, "_dense", None)
        if cached is not None:
            status["dense_status"] = "ready"
            return cached
        if id(paper) in _PENDING:
            status["dense_status"] = "warming"
            return None
        if len(_PENDING) >= MAX_PENDING:
            status["dense_status"] = "busy"
            return None
        _PENDING.add(id(paper))
        try:
            _WARMER.submit(_warm, paper)
            status["dense_status"] = "warming"
        except RuntimeError:  # 解释器退出或线程池已关闭
            _PENDING.discard(id(paper))
            status["dense_status"] = "unavailable"
    return None
