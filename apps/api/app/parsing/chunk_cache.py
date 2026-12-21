"""切块结果的磁盘缓存。

启动时 `PaperRegistry._load_existing` 原本要对库里的每一份 PDF 重新切块，
20 来篇里只要有一本几百页的教材，启动到健康就要二十几秒。切块结果只取决于
PDF 内容与切块规则，所以把它落到 PDF 同目录的 `<id>.chunks.json`，下次启动
直接读回。

缓存内部带两项校验：
- `cache_v`：缓存格式 / 切块规则的版本号，升级后旧缓存自动作废；
- `pdf_sha256`：PDF 全文的 sha256，PDF 内容变了旧缓存自动失效。
读缓存遇到文件损坏、版本不符、缺字段、指纹不符，一律返回 `None`
（等同于没有缓存），由调用方重新切块并重写，绝不让启动失败。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path

from app.parsing.chunker import Chunk

# 改动切块逻辑或缓存格式时加一。这里的版本号只描述缓存内容本身；
# 旧版本缓存会被忽略并重写，不会影响 PaperRegistry 里的 sidecar 逻辑。
CACHE_VERSION = 1

CACHE_SUFFIX = ".chunks.json"


def cache_path(pdf_path: Path) -> Path:
    """缓存与 PDF 同目录同名，只把后缀换成 `.chunks.json`。"""
    pdf_path = Path(pdf_path)
    return pdf_path.with_name(f"{pdf_path.stem}{CACHE_SUFFIX}")


def fingerprint(pdf_path: Path) -> str:
    """PDF 内容的 sha256。70 MB 的库实测几十毫秒，比任何解析都便宜。"""
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _rect_to_data(rect: tuple[int, tuple[float, float, float, float]]) -> list:
    page, bbox = rect
    return [int(page), [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]]


def _chunk_to_data(chunk: Chunk) -> dict:
    return {
        "index": chunk.index,
        "text": chunk.text,
        "section": chunk.section,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "n_tokens": chunk.n_tokens,
        "rects": [_rect_to_data(rect) for rect in chunk.rects],
    }


def _chunk_from_data(raw: object) -> Chunk:
    """严格按字段类型还原；任何一处不对就抛 ValueError 交给上层回退。"""
    if not isinstance(raw, dict):
        raise ValueError("chunk 不是对象")
    index = raw["index"]
    text = raw["text"]
    section = raw["section"]
    page_start = raw["page_start"]
    page_end = raw["page_end"]
    n_tokens = raw["n_tokens"]
    rects_raw = raw["rects"]
    if not (
        _is_int(index)
        and _is_int(page_start)
        and _is_int(page_end)
        and _is_int(n_tokens)
    ):
        raise ValueError("chunk 整数字段类型不对")
    if not isinstance(text, str) or not isinstance(section, str):
        raise ValueError("chunk 文本字段类型不对")
    if not isinstance(rects_raw, list):
        raise ValueError("rects 不是列表")
    rects: list[tuple[int, tuple[float, float, float, float]]] = []
    for item in rects_raw:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("rect 结构不对")
        page, bbox = item
        if not _is_int(page) or not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("rect 坐标结构不对")
        if not all(_is_finite_number(v) for v in bbox):
            raise ValueError("rect 坐标不是有限数字")
        rects.append(
            (page, (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
        )
    return Chunk(
        index=index,
        text=text,
        section=section,
        page_start=page_start,
        page_end=page_end,
        n_tokens=n_tokens,
        rects=tuple(rects),
    )


def load_cached_chunks(pdf_path: Path) -> list[Chunk] | None:
    """读取并校验缓存；任何异常或校验不通过都返回 None。"""
    path = cache_path(pdf_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if raw.get("cache_v") != CACHE_VERSION:
            return None
        if raw.get("pdf_sha256") != fingerprint(pdf_path):
            return None
        items = raw.get("chunks")
        if not isinstance(items, list):
            return None
        chunks = [_chunk_from_data(item) for item in items]
        if not chunks:
            return None  # 空结果从不写缓存，出现空列表说明缓存坏了
        if any(chunk.index != i for i, chunk in enumerate(chunks)):
            return None
        return chunks
    except Exception:  # noqa: BLE001 —— 缓存坏成什么样都退回重新切块，绝不能拖垮启动
        return None


def save_cached_chunks(pdf_path: Path, chunks: list[Chunk]) -> bool:
    """原子写缓存（临时文件 + replace）。写失败只返回 False，不影响启动。"""
    path = cache_path(pdf_path)
    # 同一进程的两个线程同时上传同一份文件时，临时文件名不能互相覆盖。
    tmp_path = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        payload = {
            "cache_v": CACHE_VERSION,
            "pdf_sha256": fingerprint(pdf_path),
            "chunks": [_chunk_to_data(chunk) for chunk in chunks],
        }
        text = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
        return True
    except Exception:  # noqa: BLE001 —— 缓存写失败只是少一次加速，不影响上传/启动
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False
