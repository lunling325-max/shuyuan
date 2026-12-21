"""官方预置 `pdf/` 目录自动加载。

评审把 PDF 放进仓库根的 `pdf/`，服务启动后由守护线程逐份灌入注册表，
健康检查与其它接口不受阻塞。容器里 ROOT 是 `/app`，compose 把宿主机 `./pdf`
只读挂到 `/app/pdf`，与默认目录一致。

环境变量：
    PDF_AUTOLOAD      设为 0 / false / off / no 时关闭（默认开启）
    PDF_AUTOLOAD_DIR  覆盖扫描目录（默认仓库根 `pdf/`）

已入库的判定沿用 `registry.add` 的内容哈希：`lookup` 命中直接跳过；
单份文件解析失败只记入统计并继续处理下一份。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# apps/api/app/autoload.py → 仓库根（容器内为 /app）
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "pdf"

_OFF_VALUES = {"0", "false", "off", "no"}

_status_lock = threading.Lock()
_status: dict[str, Any] = {
    "state": "idle",
    "dir": "",
    "total": 0,
    "new": 0,
    "existing": 0,
    "failed": 0,
    "elapsed": 0.0,
    "current": "",
    "errors": [],
}


def enabled() -> bool:
    raw = os.environ.get("PDF_AUTOLOAD", "1").strip().lower()
    return raw not in _OFF_VALUES


def autoload_dir() -> Path:
    raw = (os.environ.get("PDF_AUTOLOAD_DIR") or "").strip()
    return Path(raw) if raw else DEFAULT_DIR


def get_status() -> dict[str, Any]:
    """返回状态快照，调用方改返回值不会影响内部状态。"""
    with _status_lock:
        snapshot = dict(_status)
        snapshot["errors"] = list(_status["errors"])
        return snapshot


def _reset(state: str, directory: Path) -> None:
    with _status_lock:
        _status.update(
            state=state,
            dir=str(directory),
            total=0,
            new=0,
            existing=0,
            failed=0,
            elapsed=0.0,
            current="",
            errors=[],
        )


def _update(**fields: Any) -> None:
    with _status_lock:
        _status.update(fields)


def _bump(counter: str) -> None:
    with _status_lock:
        _status[counter] += 1


def _record_error(filename: str, error: str) -> None:
    with _status_lock:
        _status["failed"] += 1
        _status["errors"].append({"file": filename, "error": error})


def _pdf_files(directory: Path) -> list[Path]:
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        ),
        key=lambda p: p.name.lower(),
    )


def _load(registry, directory: Path, started: float) -> None:
    try:
        try:
            files = _pdf_files(directory)
        except OSError as exc:
            log.warning("pdf autoload: cannot list %s: %s", directory, exc)
            _record_error(str(directory), f"目录读取失败：{exc}")
            _update(state="error", current="")
            return

        _update(total=len(files))
        for path in files:
            _update(current=path.name)
            try:
                data = path.read_bytes()
                if registry.lookup(data) is not None:
                    _bump("existing")
                    continue
                registry.add(data, path.name)
                _bump("new")
            except Exception as exc:  # noqa: BLE001 —— 单份失败只影响它自己
                log.warning("pdf autoload: failed %s: %s", path.name, exc)
                _record_error(path.name, str(exc))
        _update(state="done")
    except Exception as exc:  # noqa: BLE001 —— 守护线程兜底，绝不让统计卡在 running
        log.exception("pdf autoload: unexpected failure")
        _record_error("(worker)", str(exc))
        _update(state="error")
    finally:
        _update(current="", elapsed=round(time.monotonic() - started, 2))


def start_autoload(registry, directory: Path | None = None) -> threading.Thread | None:
    """在守护线程里扫描并加载 PDF 目录；不满足条件时返回 None。

    directory 参数优先于 PDF_AUTOLOAD_DIR，便于测试传入临时目录。
    """
    if not enabled():
        _reset("disabled", directory or autoload_dir())
        return None

    target = Path(directory) if directory is not None else autoload_dir()
    if not target.is_dir():
        _reset("missing", target)
        return None

    _reset("running", target)
    started = time.monotonic()
    thread = threading.Thread(
        target=_load,
        args=(registry, target, started),
        name="pdf-autoload",
        daemon=True,
    )
    thread.start()
    return thread
