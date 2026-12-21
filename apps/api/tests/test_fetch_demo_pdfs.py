"""`scripts/fetch_demo_pdfs.py` 的离线测试：不联网、不依赖真实 PDF 文件。"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "fetch_demo_pdfs.py"


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_demo_pdfs_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclass 在 exec_module 期间要通过 sys.modules 查模块字典。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fetch_demo_pdfs = _load_fetch_module()


def _pdf_bytes(tag: str = "demo") -> bytes:
    return f"%PDF-1.4\n% {tag}\n".encode() + b"0" * 2048 + b"\n%%EOF\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_sources(path: Path, entries: list[tuple[str, str, str]]) -> Path:
    lines = [
        "# 测试来源记录",
        "",
        "| 文件 | 大小 (bytes) | sha256 | 来源 | 校验方式 |",
        "|---|---|---|---|---|",
    ]
    for filename, arxiv_id, sha in entries:
        lines.append(f"| `{filename}` | 2,048 | `{sha}` | arxiv.org/pdf/{arxiv_id} | test |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _run_cli(sources: Path, dest: Path, *extra: str) -> int:
    return fetch_demo_pdfs.main(["--sources", str(sources), "--dest", str(dest), *extra])


def _forbid_network(*args, **kwargs):
    raise AssertionError("本用例不应访问网络")


def _temp_files(dest: Path) -> list[Path]:
    if not dest.exists():
        return []
    return [p for p in dest.iterdir() if p.name.startswith(".") or p.suffix == ".part"]


def test_load_manifest_keeps_only_arxiv_entries_with_recorded_hash(tmp_path):
    good_sha = "a" * 64
    path = tmp_path / "PAPER-SOURCES.md"
    path.write_text(
        "\n".join(
            [
                "| 文件 | 大小 (bytes) | sha256 | 来源 | 校验方式 |",
                "|---|---|---|---|---|",
                f"| `1706.03762v7.pdf` | 2,215,244 | `{good_sha}` "
                "| arxiv.org/pdf/1706.03762v7 | test |",
                f"| `book.pdf` | 10 | `{'b' * 64}` | github.com/udlbook/udlbook/releases | test |",
                f"| `1706.03762v1_scan.pdf` | 10 | `{'c' * 64}` | 来源待确认 | test |",
                "",
                "## 扫描件",
                f"| sha256 | `{'d' * 64}` |",
                "",
            ]
        ),
        encoding="utf-8",
    )

    manifest = fetch_demo_pdfs.load_manifest(path)

    assert [entry.filename for entry in manifest] == ["1706.03762v7.pdf"]
    entry = manifest[0]
    assert entry.url == "https://arxiv.org/pdf/1706.03762v7"
    assert entry.sha256 == good_sha
    assert entry.size == 2215244


def test_load_manifest_rejects_malformed_arxiv_hash(tmp_path):
    path = tmp_path / "PAPER-SOURCES.md"
    path.write_text(
        "| `1706.03762v7.pdf` | 1 | `not-a-sha` | arxiv.org/pdf/1706.03762v7 | test |\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sha256"):
        fetch_demo_pdfs.load_manifest(path)


def test_repo_manifest_covers_arxiv_sources_and_skips_unverified():
    manifest = fetch_demo_pdfs.load_manifest(fetch_demo_pdfs.SOURCES_PATH)
    names = {entry.filename for entry in manifest}

    for name in (
        "1706.03762v1.pdf",
        "1706.03762v7.pdf",
        "1810.04805_BERT.pdf",
        "2005.14165_GPT-3.pdf",
        "2303.08774_GPT-4.pdf",
    ):
        assert name in names
    assert "1706.03762v1_scan.pdf" not in names
    assert "1706.03762v1_img.pdf" not in names
    assert "UnderstandingDeepLearning_02_09_26_C.pdf" not in names
    assert all(entry.url.startswith("https://arxiv.org/pdf/") for entry in manifest)
    assert all(len(entry.sha256) == 64 for entry in manifest)


def test_list_prints_manifest_without_network(tmp_path, monkeypatch, capsys):
    payload = _pdf_bytes()
    sha = _sha256(payload)
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v1.pdf", "1706.03762v1", sha)],
    )
    with sources.open("a", encoding="utf-8") as fh:
        fh.write(f"| `book.pdf` | 10 | `{'b' * 64}` | github.com/release | test |\n")
    dest = tmp_path / "pdf"
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    assert _run_cli(sources, dest, "--list") == 0

    out = capsys.readouterr().out
    assert "1706.03762v1.pdf" in out
    assert "https://arxiv.org/pdf/1706.03762v1" in out
    assert sha in out
    assert "book.pdf" not in out
    assert not dest.exists()


def test_dry_run_lists_plan_without_network_or_writes(tmp_path, monkeypatch, capsys):
    sha = _sha256(_pdf_bytes())
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    assert _run_cli(sources, dest, "--dry-run") == 0

    out = capsys.readouterr().out
    assert "1706.03762v7.pdf" in out
    assert "https://arxiv.org/pdf/1706.03762v7" in out
    assert "待下载 1" in out
    assert not dest.exists()


def test_dry_run_reports_existing_hash_mismatch(tmp_path, monkeypatch, capsys):
    sha = _sha256(_pdf_bytes())
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"
    dest.mkdir()
    target = dest / "1706.03762v7.pdf"
    target.write_bytes(b"corrupted local file")
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    assert _run_cli(sources, dest, "--dry-run") == 1

    captured = capsys.readouterr()
    assert "哈希不符" in captured.err
    assert target.read_bytes() == b"corrupted local file"


def test_skip_existing_file_with_matching_hash(tmp_path, monkeypatch, capsys):
    payload = _pdf_bytes()
    sha = _sha256(payload)
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"
    dest.mkdir()
    target = dest / "1706.03762v7.pdf"
    target.write_bytes(payload)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    assert _run_cli(sources, dest) == 0

    out = capsys.readouterr().out
    assert "跳过" in out
    assert "跳过 1" in out
    assert target.read_bytes() == payload


def test_download_success_writes_verified_pdf(tmp_path, monkeypatch, capsys):
    payload = _pdf_bytes("v7")
    sha = _sha256(payload)
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "nested" / "pdf"
    calls: list[tuple[urllib.request.Request, float | None]] = []

    def fake_urlopen(request, timeout=None):
        calls.append((request, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert _run_cli(sources, dest) == 0

    target = dest / "1706.03762v7.pdf"
    assert target.read_bytes() == payload
    assert _temp_files(dest) == []
    assert len(calls) == 1
    request, timeout = calls[0]
    assert request.full_url == "https://arxiv.org/pdf/1706.03762v7"
    assert request.get_header("User-agent") == fetch_demo_pdfs.USER_AGENT
    assert timeout == fetch_demo_pdfs.TIMEOUT
    assert "完成" in capsys.readouterr().out


def test_download_rejects_hash_mismatch_and_removes_temp(tmp_path, monkeypatch, capsys):
    payload = _pdf_bytes()
    expected_sha = _sha256(b"%PDF-1.4\nother content\n%%EOF\n")
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", expected_sha)],
    )
    dest = tmp_path / "pdf"
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout=None: io.BytesIO(payload)
    )

    assert _run_cli(sources, dest) == 1

    assert not (dest / "1706.03762v7.pdf").exists()
    assert _temp_files(dest) == []
    captured = capsys.readouterr()
    assert "sha256 不一致" in captured.err
    assert "失败 1" in captured.out


@pytest.mark.parametrize(
    ("payload", "needle"),
    [
        pytest.param(b"not a pdf %%EOF", "文件头不是 %PDF-", id="bad-magic"),
        pytest.param(b"%PDF-1.4\n" + b"0" * 2000, "缺少 %%EOF", id="missing-eof"),
        pytest.param(b"", "文件为空", id="empty"),
    ],
)
def test_download_rejects_invalid_pdf(tmp_path, monkeypatch, capsys, payload, needle):
    sha = _sha256(payload)
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout=None: io.BytesIO(payload)
    )

    assert _run_cli(sources, dest) == 1

    assert not (dest / "1706.03762v7.pdf").exists()
    assert _temp_files(dest) == []
    assert needle in capsys.readouterr().err


def test_http_error_is_reported_and_exit_nonzero(tmp_path, monkeypatch, capsys):
    sha = _sha256(_pdf_bytes())
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert _run_cli(sources, dest) == 1

    assert not (dest / "1706.03762v7.pdf").exists()
    assert _temp_files(dest) == []
    assert "HTTP 404" in capsys.readouterr().err


def test_existing_corrupted_target_is_not_overwritten(tmp_path, monkeypatch, capsys):
    sha = _sha256(_pdf_bytes())
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [("1706.03762v7.pdf", "1706.03762v7", sha)],
    )
    dest = tmp_path / "pdf"
    dest.mkdir()
    target = dest / "1706.03762v7.pdf"
    target.write_bytes(b"broken existing file")
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    assert _run_cli(sources, dest) == 1

    captured = capsys.readouterr()
    assert target.read_bytes() == b"broken existing file"
    assert "拒绝覆盖" in captured.err
    assert "失败 1" in captured.out


def test_partial_failure_continues_with_other_files(tmp_path, monkeypatch, capsys):
    payload = _pdf_bytes()
    good_sha = _sha256(payload)
    bad_sha = _sha256(b"different")
    sources = _write_sources(
        tmp_path / "PAPER-SOURCES.md",
        [
            ("bad.pdf", "1706.03762v1", bad_sha),
            ("good.pdf", "1706.03762v7", good_sha),
        ],
    )
    dest = tmp_path / "pdf"
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout=None: io.BytesIO(payload)
    )

    assert _run_cli(sources, dest) == 1

    assert not (dest / "bad.pdf").exists()
    assert (dest / "good.pdf").read_bytes() == payload
    out = capsys.readouterr().out
    assert "下载 1" in out
    assert "失败 1" in out


def test_missing_or_empty_sources_returns_error(tmp_path, capsys):
    dest = tmp_path / "pdf"
    assert _run_cli(tmp_path / "missing.md", dest) == 2
    assert "读取来源记录失败" in capsys.readouterr().err

    empty_sources = tmp_path / "empty.md"
    empty_sources.write_text("| 文件 | 大小 | sha256 | 来源 |\n|---|---|---|---|\n", encoding="utf-8")
    assert _run_cli(empty_sources, dest) == 2
    assert "没有可下载的 arXiv 论文" in capsys.readouterr().err
