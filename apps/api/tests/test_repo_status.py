"""仓库可达性核验的离线测试（不访问真实外网）。

覆盖：ok 字段解析、404、限流、超时/断网、缓存命中不发第二次请求、缓存过期、
非 GitHub 链接跳过、批量去重与顺序、按需端点（不返回 500）。
"""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.reproducibility as repro
from app.reproducibility import (
    REPO_CACHE_TTL,
    REPO_NOT_FOUND,
    REPO_OK,
    REPO_RATE_LIMITED,
    REPO_TIMEOUT_SECONDS,
    REPO_UNKNOWN,
    REPO_UNREACHABLE,
    check_repo_status,
    clear_repo_status_cache,
    normalize_github_repo,
    repo_statuses,
)


class _Resp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n: int = -1) -> bytes:
        return self._payload if n is None or n < 0 else self._payload[:n]


class _FakeUrlopen:
    def __init__(self, outcome):
        self.calls: list[dict] = []
        self.outcome = outcome

    def __call__(self, req, timeout=None):
        self.calls.append({
            "url": req.full_url,
            "headers": {k.lower(): v for k, v in req.header_items()},
            "timeout": timeout,
        })
        if callable(self.outcome):
            return self.outcome(len(self.calls))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_repo_status_cache()
    yield
    clear_repo_status_cache()


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.github.com/repos/o/r", code, "err", {}, io.BytesIO(b"")
    )


def test_repo_status_ok_parses_fields_and_caches(monkeypatch):
    payload = json.dumps({
        "archived": True,
        "stargazers_count": 1234,
        "pushed_at": "2026-01-02T03:04:05Z",
    }).encode()
    fake = _FakeUrlopen(_Resp(payload))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)

    first = check_repo_status("https://github.com/Owner/Repo")
    second = check_repo_status("https://github.com/Owner/Repo/tree/main")
    assert first.status == REPO_OK
    assert first.url == "https://github.com/Owner/Repo"
    assert first.archived is True
    assert first.stars == 1234
    assert first.pushed_at == "2026-01-02T03:04:05Z"
    assert first.checked_at
    assert second == first
    assert len(fake.calls) == 1  # 缓存命中不发第二次请求
    call = fake.calls[0]
    assert call["url"] == "https://api.github.com/repos/Owner/Repo"
    assert call["headers"]["user-agent"]
    assert 0 < call["timeout"] <= REPO_TIMEOUT_SECONDS <= 5


def test_repo_status_404_is_not_found(monkeypatch):
    monkeypatch.setattr(repro.urllib.request, "urlopen", _FakeUrlopen(_http_error(404)))
    result = check_repo_status("https://github.com/o/missing")
    assert result.status == REPO_NOT_FOUND
    assert "404" in result.error
    assert result.stars is None


def test_repo_status_rate_limited(monkeypatch):
    monkeypatch.setattr(repro.urllib.request, "urlopen", _FakeUrlopen(_http_error(403)))
    assert check_repo_status("https://github.com/o/limited").status == REPO_RATE_LIMITED


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        urllib.error.URLError(socket.timeout("timed out")),
        urllib.error.URLError("name resolution failed"),
    ],
)
def test_repo_status_timeout_and_network_error_are_unreachable(monkeypatch, exc):
    monkeypatch.setattr(repro.urllib.request, "urlopen", _FakeUrlopen(exc))
    result = check_repo_status("https://github.com/o/unreachable")
    assert result.status == REPO_UNREACHABLE
    assert result.error


def test_repo_status_bad_json_is_unknown(monkeypatch):
    monkeypatch.setattr(repro.urllib.request, "urlopen", _FakeUrlopen(_Resp(b"not json")))
    result = check_repo_status("https://github.com/o/badjson")
    assert result.status == REPO_UNKNOWN
    assert result.error


def test_non_github_links_are_skipped_without_request(monkeypatch):
    fake = _FakeUrlopen(_Resp(b"{}"))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)
    for url in (
        "https://gitlab.com/o/r",
        "https://example.com/o/r",
        "https://github.com/features/actions",
        "https://github.com/only-owner",
        "",
    ):
        result = check_repo_status(url)
        assert result.status == REPO_UNKNOWN
        assert result.error
    assert fake.calls == []


def test_normalize_github_repo_variants():
    assert normalize_github_repo("https://github.com/foo/bar/") == (
        "https://github.com/foo/bar", "foo", "bar",
    )
    assert normalize_github_repo("github.com/foo/bar.git/tree/main") == (
        "https://github.com/foo/bar", "foo", "bar",
    )
    assert normalize_github_repo("https://github.com") is None


def test_repo_status_cache_expires(monkeypatch):
    fake = _FakeUrlopen(_Resp(b'{"stargazers_count": 1}'))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)
    clock = {"t": 100.0}
    monkeypatch.setattr(repro, "_repo_clock", lambda: clock["t"])

    assert check_repo_status("https://github.com/o/cache").status == REPO_OK
    clock["t"] += 10
    check_repo_status("https://github.com/o/cache")
    assert len(fake.calls) == 1

    clock["t"] += REPO_CACHE_TTL + 1
    check_repo_status("https://github.com/o/cache")
    assert len(fake.calls) == 2


def test_repo_statuses_batch_dedupes_preserves_order_and_skips(monkeypatch):
    payload = json.dumps({"stargazers_count": 7, "archived": False}).encode()
    fake = _FakeUrlopen(_Resp(payload))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)

    urls = [
        "https://github.com/o/one",
        "https://example.com/not-github",
        "https://github.com/o/one/",
        "https://github.com/o/two",
    ]
    results = repo_statuses(urls)
    assert [r.url for r in results] == [
        "https://github.com/o/one",
        "https://example.com/not-github",
        "https://github.com/o/one",
        "https://github.com/o/two",
    ]
    assert [r.status for r in results] == [
        REPO_OK, REPO_UNKNOWN, REPO_OK, REPO_OK,
    ]
    assert len(fake.calls) == 2
    assert sorted(c["url"] for c in fake.calls) == [
        "https://api.github.com/repos/o/one",
        "https://api.github.com/repos/o/two",
    ]


def test_code_status_endpoint_uses_paper_links_offline(monkeypatch):
    from app.api import deps
    from app.api.registry import Paper, PaperNotFound
    from app.api.routers import repro as repro_routes

    paper = Paper(
        id="repo-status-paper", filename="x.pdf", title="X", pages=3,
        chunks=[
            SimpleNamespace(
                text="Our code is available at https://github.com/acme/demo.",
                section="1 Intro", page_start=1, page_end=1,
            )
        ],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )

    class _Reg:
        def get(self, paper_id):
            if paper_id == paper.id:
                return paper
            raise PaperNotFound(paper_id)

    monkeypatch.setattr(deps, "registry", _Reg())
    fake = _FakeUrlopen(_Resp(b'{"archived": false, "stargazers_count": 3}'))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)

    app = FastAPI()
    app.include_router(repro_routes.router)
    client = TestClient(app)

    res = client.get(f"/api/papers/{paper.id}/code-status")
    assert res.status_code == 200
    assert res.json()[0]["url"] == "https://github.com/acme/demo"
    assert res.json()[0]["status"] == REPO_OK
    assert res.json()[0]["stars"] == 3
    # 第二次请求命中缓存
    assert client.get(f"/api/papers/{paper.id}/code-status").status_code == 200
    assert len(fake.calls) == 1
    assert client.get("/api/papers/missing/code-status").status_code == 404


def test_code_status_endpoint_degrades_on_offline(monkeypatch):
    """离线/超时返回 200 + unreachable，不抛 500。"""
    from app.api import deps
    from app.api.registry import Paper
    from app.api.routers import repro as repro_routes

    paper = Paper(
        id="repo-offline-paper", filename="x.pdf", title="X", pages=3,
        chunks=[
            SimpleNamespace(
                text="Code: https://github.com/acme/offline.",
                section="1 Intro", page_start=1, page_end=1,
            )
        ],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    monkeypatch.setattr(deps, "get_paper", lambda paper_id: paper)
    monkeypatch.setattr(
        repro.urllib.request, "urlopen",
        _FakeUrlopen(urllib.error.URLError(socket.timeout("timed out"))),
    )

    app = FastAPI()
    app.include_router(repro_routes.router)
    res = TestClient(app).get(f"/api/papers/{paper.id}/code-status")
    assert res.status_code == 200
    assert res.json()[0]["status"] == REPO_UNREACHABLE


def test_code_status_endpoint_empty_when_no_links(monkeypatch):
    from app.api import deps
    from app.api.registry import Paper
    from app.api.routers import repro as repro_routes

    paper = Paper(
        id="repo-none-paper", filename="x.pdf", title="X", pages=1,
        chunks=[SimpleNamespace(text="No code here.", section="1", page_start=1, page_end=1)],
        path=Path("unused.pdf"), uploaded_at="2026-01-01T00:00:00+00:00",
    )
    monkeypatch.setattr(deps, "get_paper", lambda paper_id: paper)
    fake = _FakeUrlopen(_Resp(b"{}"))
    monkeypatch.setattr(repro.urllib.request, "urlopen", fake)
    app = FastAPI()
    app.include_router(repro_routes.router)
    res = TestClient(app).get(f"/api/papers/{paper.id}/code-status")
    assert res.status_code == 200
    assert res.json() == []
    assert fake.calls == []
