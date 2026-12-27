"""把国赛 3.5 点名的官方测试用例逐份传到正在运行的服务。

    python scripts/load_testcases.py --dry-run
    python scripts/load_testcases.py
    python scripts/load_testcases.py --dir <目录> --server http://127.0.0.1:8017

四份文件：v1、v7、扫描件（兼容 1706.03762v1_img.pdf 与 1706.03762v1_scan.pdf）、
541 页教材。只走现有上传接口 POST /api/papers，不直接写 data/。

限流：一次上传计 3 个令牌、突发额度 20；库内已有同一内容时服务端返回快路径。
脚本按 Retry-After 退避重试 429，并区分打印 成功 / 已存在 / 失败，最后调用
scripts/check_testcases.py 核对四项覆盖情况。

只用标准库，不新增依赖。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = "完整作品文件链接/06-官方测试用例"
DEFAULT_SERVER = "http://127.0.0.1:8017"

# 限流退避：一次上传计 3 个令牌、突发额度 20，重跑或并发时可能撞 429。
MAX_RETRIES = 5
RETRY_AFTER_SECONDS = 2.0

# (用途, 候选文件名)。扫描件同时兼容官方名与旧名，按顺序取第一个存在的文件。
TESTCASES: list[tuple[str, tuple[str, ...]]] = [
    ("v1 矢量版（版本去重）", ("1706.03762v1.pdf",)),
    ("v7 矢量版（版本去重）", ("1706.03762v7.pdf",)),
    ("扫描件（OCR）", ("1706.03762v1_img.pdf", "1706.03762v1_scan.pdf")),
    ("541 页教材（长篇解析）", ("UnderstandingDeepLearning_02_09_26_C.pdf",)),
]


def _resolve_dir(raw: str) -> Path:
    """相对路径先按当前目录解析，目录不存在时再按仓库根解析，兼容两种调用位置。"""
    folder = Path(raw).expanduser()
    if folder.is_absolute():
        return folder
    from_cwd = Path.cwd() / folder
    if from_cwd.is_dir():
        return from_cwd.resolve()
    # 解压参赛源码包后，官方样本与 shuyuan/ 并列。仅默认目录可自动匹配。
    if raw == DEFAULT_DIR and not (ROOT / folder).is_dir():
        sibling = ROOT.parent / folder.name
        if sibling.is_dir():
            return sibling.resolve()
    return (ROOT / folder).resolve()


def _locate(
    folder: Path,
) -> tuple[list[tuple[str, Path]], list[tuple[str, tuple[str, ...]]]]:
    found: list[tuple[str, Path]] = []
    missing: list[tuple[str, tuple[str, ...]]] = []
    for purpose, names in TESTCASES:
        path = next((folder / name for name in names if (folder / name).is_file()), None)
        if path is None:
            missing.append((purpose, names))
        else:
            found.append((purpose, path))
    return found, missing


def _safe_name(name: str) -> str:
    """multipart 头里只放 ASCII 文件名；中文名退化成 paper.pdf，内容不受影响。"""
    ascii_name = name.encode("ascii", "ignore").decode().strip()
    return ascii_name or "paper.pdf"


def _body(data: bytes, filename: str, boundary: str) -> bytes:
    ctype = mimetypes.guess_type(filename)[0] or "application/pdf"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{_safe_name(filename)}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + data + tail


def upload(
    server: str, path: Path, data: bytes, timeout: float = 600.0
) -> tuple[bool, str, float | None, dict | None]:
    """返回 (是否成功, 一句话结果, 建议重试等待秒数, 响应 JSON)。

    第三个元素为 None 表示不重试；为 0 表示按指数退避重试。
    """
    boundary = "----load" + uuid.uuid4().hex
    req = urllib.request.Request(
        server.rstrip("/") + "/api/papers",
        data=_body(data, path.name, boundary),
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        summary = (
            f"{payload.get('pages')} 页 / {payload.get('chunks')} 块"
            f" · 《{payload.get('title')}》"
        )
        return True, summary, None, payload
    except urllib.error.HTTPError as exc:
        # 读错误响应体本身可能被掐断（限流时服务端可能直接关连接）。
        try:
            detail = exc.read().decode("utf-8", "replace")
        except OSError:
            detail = "响应体读取被中断"
        try:
            detail = json.loads(detail).get("detail") or detail
        except (ValueError, AttributeError):
            pass
        retry_after: float | None = None
        if exc.code == 429:
            header = exc.headers.get("Retry-After") if exc.headers else None
            try:
                retry_after = max(0.0, float(header)) if header else 0.0
            except ValueError:
                retry_after = 0.0
        return False, f"HTTP {exc.code}：{detail}", retry_after, None
    except urllib.error.URLError as exc:
        return False, f"连不上 {server}：{exc.reason}", None, None
    except OSError as exc:
        # 限流掐连接时读响应会抛 ConnectionResetError（OSError 子类）。
        return False, f"连接被中断（{exc.__class__.__name__}）", 0.0, None


def fetch_existing(server: str, timeout: float = 30.0) -> dict[str, dict] | None:
    """读取库内已有文献，按内容哈希 id 判断本次上传是否走「已存在」快路径。"""
    url = server.rstrip("/") + "/api/papers"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            papers = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 —— 列表读不到时继续上传，由上传结果决定成败
        print(f"列表读取失败（{exc}），继续逐份上传。", file=sys.stderr)
        return None
    return {p["id"]: p for p in papers if isinstance(p, dict) and p.get("id")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把官方测试用例逐份上传到正在运行的服务")
    parser.add_argument(
        "--dir",
        default=DEFAULT_DIR,
        help=f"测试用例目录（默认：{DEFAULT_DIR}）",
    )
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER,
        help=f"服务地址（默认：{DEFAULT_SERVER}）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出将上传的文件与对应接口，不发起任何请求",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="单份上传超时秒数（默认 600；541 页教材首次解析需要几十秒）",
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="上传后不调用 scripts/check_testcases.py 核对",
    )
    args = parser.parse_args(argv)

    folder = _resolve_dir(args.dir)
    if not folder.is_dir():
        print(f"没有这个目录：{folder}", file=sys.stderr)
        return 2
    found, missing = _locate(folder)
    if missing:
        for purpose, names in missing:
            print(f"缺少文件：{purpose}（候选：{' / '.join(names)}）", file=sys.stderr)
        print(f"在 {folder} 中未找齐四份测试用例，未上传。", file=sys.stderr)
        return 2

    endpoint = args.server.rstrip("/") + "/api/papers"
    print(f"目录：{folder}")
    print(f"服务：{args.server}")
    print(f"接口：POST {endpoint}")

    if args.dry_run:
        print(f"\n[dry-run] 将上传 {len(found)} 份文件：")
        for idx, (purpose, path) in enumerate(found, 1):
            size = path.stat().st_size
            print(f"  {idx}. {path.name}  ({size:,} bytes)  {purpose}  -> POST {endpoint}")
        print("\n[dry-run] 未发起任何请求。")
        return 0

    existing = fetch_existing(args.server)
    existing_ids = set(existing) if existing else set()

    started = time.monotonic()
    ok_count = existed_count = failed = 0
    for purpose, path in found:
        data = path.read_bytes()
        # 服务端以 sha256(data) 前 12 位作为文献 id；命中已有 id 说明走「已存在」快路径。
        paper_id = hashlib.sha256(data).hexdigest()[:12]
        was_existing = paper_id in existing_ids
        print(f"... {path.name}（{purpose}）", flush=True)

        ok = False
        message = ""
        elapsed = 0.0
        for attempt in range(MAX_RETRIES):
            t0 = time.monotonic()
            ok, message, retry_after, _payload = upload(args.server, path, data, args.timeout)
            elapsed = time.monotonic() - t0
            if ok or retry_after is None:
                break
            wait = retry_after if retry_after > 0 else RETRY_AFTER_SECONDS * (attempt + 1)
            print(
                f"  被限流或连接中断，{wait:.0f} 秒后重试（第 {attempt + 1}/{MAX_RETRIES - 1} 次）",
                flush=True,
            )
            time.sleep(wait)

        if ok:
            if was_existing:
                existed_count += 1
                label = "已存在"
            else:
                ok_count += 1
                label = "成功"
            print(f"  [{label}] {elapsed:.2f}s  {message}", flush=True)
        else:
            failed += 1
            print(f"  [失败]  {elapsed:.2f}s  {message}", flush=True)

    total_elapsed = time.monotonic() - started
    print(
        f"\n共 {len(found)} 份：成功 {ok_count}，已存在 {existed_count}，"
        f"失败 {failed}（耗时 {total_elapsed:.2f}s）。",
        flush=True,
    )

    check_rc = 0
    if not args.no_check:
        check_script = ROOT / "scripts" / "check_testcases.py"
        if check_script.is_file():
            print(f"\n核对：python scripts/check_testcases.py --server {args.server}", flush=True)
            check_rc = subprocess.run(
                [sys.executable, str(check_script), "--server", args.server],
                check=False,
            ).returncode
        else:
            print(
                f"未找到 {check_script}，请手动运行："
                f"python scripts/check_testcases.py --server {args.server}"
            )

    return 0 if failed == 0 and check_rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
