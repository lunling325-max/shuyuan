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

from app.retrieval.dense import DenseIndex
from app.retrieval.embeddings import load_embedder

ENV_VAR = "RETRIEVAL_DENSE"
_TRUTHY = frozenset({"1", "true", "on"})

# 超过这个块数就不建向量索引，直接退回纯词法。
# 依据（本机实测，2026-12-05）：28 块的论文冷启动 4.4 秒、进程内存 +1.0 GB；
# 780 块的 541 页教材首次请求 78.5 秒、进程内存涨到 3.3 GB —— 在 2C4G 的演示机上
# 这就是一次 OOM。演示要的是「能开能关」，不是「任何文档都硬上」。
MAX_CHUNKS_FOR_DENSE = 200

# 只有测试或被别的代码构造出来的假 paper 才没有 `_lock`；给一个进程级兜底，
# 保证"同一篇只建一次"在那种情况下也成立。
_FALLBACK_LOCK = threading.Lock()


def dense_enabled() -> bool:
    """环境变量每次现读，保证运行期改完立即生效（无需重启进程）。"""
    return os.environ.get(ENV_VAR, "").strip().lower() in _TRUTHY


def dense_for(paper) -> DenseIndex | None:
    """按需返回这篇论文的向量索引；关闭或不可用时返回 None。

    返回 None 的语义是"这次只走词法"：`retrieve()` 收到 None 后行为与
    加这个开关之前完全一致（包括长文档的章节粗筛）。
    """
    if not dense_enabled():
        return None

    cached = getattr(paper, "_dense", None)
    if cached is not None:
        return cached

    lock = getattr(paper, "_lock", None) or _FALLBACK_LOCK
    with lock:
        # 双检：两个请求同时进来时只建一份，和 `_bm25` 的懒加载一致。
        cached = getattr(paper, "_dense", None)
        if cached is not None:
            return cached

        try:
            chunks = getattr(paper, "chunks", None) or []
            if not chunks or len(chunks) > MAX_CHUNKS_FOR_DENSE:
                return None
            embedder = load_embedder()
            if embedder is None:  # 模型或依赖缺失：降级到纯词法
                return None
            index = DenseIndex.build(chunks, embedder)
        except Exception:  # noqa: BLE001 —— 增强通道的任何异常都不能让请求失败
            return None

        try:
            paper._dense = index
        except Exception:  # noqa: BLE001 —— 极端情况下对象不允许挂属性，也要能用
            pass
        return index
