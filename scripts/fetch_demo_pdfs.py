"""按 `docs/PAPER-SOURCES.md` 记录的 arXiv 来源与 sha256 下载演示论文 PDF。

只处理同时满足两个条件的条目：来源是 `arxiv.org/pdf/<id>`，且记录了 64 位 sha256。
`1706.03762v1_scan.pdf`（来源待确认）与 `UnderstandingDeepLearning_02_09_26_C.pdf`
（GitHub release 来源）不进入下载清单，需要手动放进 `pdf/`。

用法：
    python scripts/fetch_demo_pdfs.py --list
    python scripts/fetch_demo_pdfs.py --dry-run
    python scripts/fetch_demo_pdfs.py

安全校验（下载文件四查中可自动化的三项）：
- 来源固定为 arXiv 官方 `https://arxiv.org/pdf/<id>`；
- 写入前核对 sha256、`%PDF-` 文件头、尾部 1KB 内的 `%%EOF`，空文件直接拒绝；
- 校验失败删除临时文件并返回非零退出码；已存在但哈希不符的文件保留原样并报错。
Windows Defender 无法跨平台，脚本在 Linux CI 中不执行；Windows 上可另行运行：
`MpCmdRun.exe -Scan -ScanType 3 -File <pdf 目录的反斜杠路径>`。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = ROOT / "docs" / "PAPER-SOURCES.md"
DEST_DIR = ROOT / "pdf"

ARXIV_BASE = "https://arxiv.org/pdf/"
USER_AGENT = "Mozilla/5.0 (compatible; research-agent-fetch-demo-pdfs/1.0)"
TIMEOUT = 60
CHUNK_SIZE = 64 * 1024
TAIL_BYTES = 1024

_FILENAME_RE = re.compile(r"^`?([A-Za-z0-9._+-]+\.pdf)`?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ARXIV_SOURCE_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?arxiv\.org/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)$"
)


@dataclass(frozen=True)
class PaperSource:
    filename: str
    arxiv_id: str
    sha256: str
    size: int | None = None

    @property
    def url(self) -> str:
        return f"{ARXIV_BASE}{self.arxiv_id}"


class FetchError(Exception):
    """单个文件的下载或校验失败。"""


def _parse_size(raw: str) -> int | None:
    digits = raw.replace(",", "").strip()
    return int(digits) if digits.isdigit() else None


def load_manifest(path: Path) -> list[PaperSource]:
    """解析来源记录里的 Markdown 表格，只保留 arXiv + 已记录 sha256 的行。"""
    entries: list[PaperSource] = []
    seen: set[str] = set()
    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 4:
            continue
        name_match = _FILENAME_RE.match(cells[0])
        if name_match is None:
            continue
        source_match = _ARXIV_SOURCE_RE.match(cells[3])
        if source_match is None:
            continue
        sha = cells[2].strip("` ").lower()
        if not _SHA256_RE.fullmatch(sha):
            raise ValueError(f"{path.name}:{line_no} 的 sha256 格式不正确：{cells[2]!r}")
        filename = name_match.group(1)
        if filename in seen:
            raise ValueError(f"{path.name}:{line_no} 文件名重复：{filename}")
        seen.add(filename)
        entries.append(
            PaperSource(
                filename=filename,
                arxiv_id=source_match.group(1),
                sha256=sha,
                size=_parse_size(cells[1]),
            )
        )
    return entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pdf_file(path: Path, expected_sha256: str) -> str | None:
    """校验一个候选 PDF 文件；通过返回 None，否则返回错误说明。"""
    size = path.stat().st_size
    if size == 0:
        return "文件为空"
    actual = sha256_file(path)
    if actual != expected_sha256:
        return f"sha256 不一致（期望 {expected_sha256}，实际 {actual}）"
    with path.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            return "文件头不是 %PDF-"
        fh.seek(max(0, size - TAIL_BYTES))
        tail = fh.read()
    if b"%%EOF" not in tail:
        return "尾部 1KB 内缺少 %%EOF"
    return None


def download_one(entry: PaperSource, dest: Path) -> None:
    """下载到临时文件，校验通过后原子替换到目标路径。"""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / entry.filename
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{entry.filename}.", suffix=".part", dir=dest)
    tmp = Path(raw_tmp)
    try:
        req = urllib.request.Request(entry.url, headers={"User-Agent": USER_AGENT})
        with os.fdopen(fd, "wb") as fh:
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
            except urllib.error.HTTPError as exc:
                raise FetchError(f"HTTP {exc.code}：{entry.url}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise FetchError(f"下载失败：{entry.url}（{exc}）") from exc
        error = validate_pdf_file(tmp, entry.sha256)
        if error is not None:
            raise FetchError(f"校验失败：{error}")
        if target.exists():
            raise FetchError("下载期间目标文件出现，拒绝覆盖")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _print_list(manifest: list[PaperSource], sources_path: Path) -> int:
    print(f"# {sources_path.as_posix()}：共 {len(manifest)} 份（arXiv 来源 + 已记录 sha256）")
    for entry in manifest:
        size = f"\t{entry.size} bytes" if entry.size is not None else ""
        print(f"{entry.filename}\t{entry.url}\tsha256={entry.sha256}{size}")
    return 0


def _run_dry(manifest: list[PaperSource], dest: Path) -> int:
    pending = ok = mismatched = 0
    for entry in manifest:
        target = dest / entry.filename
        if not target.exists():
            pending += 1
            print(f"[待下载] {entry.filename}  {entry.url}  sha256={entry.sha256}")
            continue
        actual = sha256_file(target)
        if actual == entry.sha256:
            ok += 1
            print(f"[已存在] {entry.filename}  sha256 一致")
        else:
            mismatched += 1
            print(
                f"[哈希不符] {entry.filename}  期望 {entry.sha256}  实际 {actual}",
                file=sys.stderr,
            )
    print(f"计划：待下载 {pending}，已存在 {ok}，哈希不符 {mismatched}。")
    return 1 if mismatched else 0


def _run_fetch(manifest: list[PaperSource], dest: Path) -> int:
    downloaded = skipped = failures = 0
    for entry in manifest:
        target = dest / entry.filename
        if target.exists():
            actual = sha256_file(target)
            if actual == entry.sha256:
                skipped += 1
                print(f"[跳过] {entry.filename} 已存在且 sha256 一致")
                continue
            failures += 1
            print(
                f"[错误] {entry.filename} 已存在但 sha256 不一致，拒绝覆盖"
                f"（期望 {entry.sha256}，实际 {actual}）",
                file=sys.stderr,
            )
            continue
        print(f"[下载] {entry.filename} <- {entry.url}")
        try:
            download_one(entry, dest)
        except FetchError as exc:
            failures += 1
            print(f"[错误] {entry.filename}：{exc}", file=sys.stderr)
            continue
        downloaded += 1
        print(f"[完成] {entry.filename} 已校验并写入")
    print(f"结果：下载 {downloaded}，跳过 {skipped}，失败 {failures}。")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按 docs/PAPER-SOURCES.md 记录的 arXiv 来源与 sha256 下载演示论文 PDF。",
        epilog=(
            "校验：固定使用 https://arxiv.org/pdf/<id>；逐个核对 sha256、%PDF- 文件头与尾部 %%EOF。"
            "Windows 上可另行运行 Defender 扫描 pdf/ 目录"
            "（MpCmdRun.exe -Scan -ScanType 3 -File <pdf 目录的反斜杠路径>）。"
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只列出下载计划，不访问网络也不写盘")
    mode.add_argument("--list", action="store_true", help="打印可下载清单（文件名、URL、sha256）")
    parser.add_argument("--sources", type=Path, default=SOURCES_PATH, help="来源记录 Markdown 路径")
    parser.add_argument("--dest", type=Path, default=DEST_DIR, help="PDF 目标目录，默认仓库根 pdf/")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.sources)
    except (OSError, ValueError) as exc:
        print(f"读取来源记录失败：{exc}", file=sys.stderr)
        return 2
    if not manifest:
        print(f"来源记录中没有可下载的 arXiv 论文：{args.sources}", file=sys.stderr)
        return 2
    if args.list:
        return _print_list(manifest, args.sources)
    if args.dry_run:
        return _run_dry(manifest, args.dest)
    return _run_fetch(manifest, args.dest)


if __name__ == "__main__":
    sys.exit(main())
