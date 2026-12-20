"""Agent 工具 compare_versions 的代码仓库对比（离线，假论文 + 假差异）。"""

from __future__ import annotations

from types import SimpleNamespace


def _link(url: str):
    return SimpleNamespace(url=url, context="", section="", page=0)


def _paper(
    paper_id: str,
    title: str,
    urls: list[str] | None = None,
    *,
    with_code_links: bool = True,
    arxiv_version: int = 1,
):
    data = {
        "id": paper_id,
        "title": title,
        "path": f"{paper_id}.pdf",
        "scanned": False,
        "fingerprint": {"w1", "w2", "w3", "w4", "w5"},
        "created_at": "",
        "uploaded_at": "2024-01-01T00:00:00",
        "arxiv_id": "1706.03762",
        "arxiv_version": arxiv_version,
    }
    if with_code_links:
        data["code_links"] = [_link(url) for url in (urls or [])]
    return SimpleNamespace(**data)


def _fake_diff():
    from app.versioning import VersionDiff

    return VersionDiff(
        old_pages=10,
        new_pages=10,
        old_sentences=100,
        new_sentences=100,
        changes=[],
        trivial_dropped=0,
    )


def _run(monkeypatch, papers, paper_a: str, paper_b: str):
    from app.agent.registry import TOOLS, ToolContext

    monkeypatch.setattr("app.agent.registry.diff_versions", lambda *a, **k: _fake_diff())
    return TOOLS.execute(
        "compare_versions",
        {"paper_a": paper_a, "paper_b": paper_b, "summarize": False},
        ToolContext(papers),
    )


def test_compare_versions_reports_code_repos_with_case_insensitive_dedup(monkeypatch):
    old = _paper(
        "p1",
        "Alpha 旧版",
        [
            "https://github.com/Acme/Alpha",
            "https://github.com/acme/alpha",
            "https://github.com/acme/old-only",
        ],
        arxiv_version=1,
    )
    new = _paper(
        "p2",
        "Alpha 新版",
        [
            "https://github.com/acme/alpha",
            "https://github.com/Acme/Beta",
        ],
        arxiv_version=2,
    )

    # 故意倒着传参：old/new 应按版本号判定，不能按参数顺序
    outcome = _run(monkeypatch, [old, new], "p2", "p1")

    assert outcome.ok is True
    assert outcome.data["old"]["paper_id"] == "p1"
    assert outcome.data["new"]["paper_id"] == "p2"
    assert outcome.data["code_repos"] == {
        "old": [
            "https://github.com/Acme/Alpha",
            "https://github.com/acme/old-only",
        ],
        "new": [
            "https://github.com/acme/alpha",
            "https://github.com/Acme/Beta",
        ],
        "added": ["https://github.com/Acme/Beta"],
        "removed": ["https://github.com/acme/old-only"],
    }
    assert (
        "代码仓库：新增 1 个（https://github.com/Acme/Beta）、"
        "移除 1 个（https://github.com/acme/old-only）"
    ) in outcome.summary


def test_compare_versions_omits_code_line_when_repos_unchanged(monkeypatch):
    old = _paper("p1", "Alpha 旧版", ["https://github.com/Acme/Alpha"], arxiv_version=1)
    new = _paper("p2", "Alpha 新版", ["https://github.com/acme/alpha"], arxiv_version=2)

    outcome = _run(monkeypatch, [old, new], "p1", "p2")

    assert outcome.ok is True
    assert outcome.data["code_repos"] == {
        "old": ["https://github.com/Acme/Alpha"],
        "new": ["https://github.com/acme/alpha"],
        "added": [],
        "removed": [],
    }
    assert "代码仓库：" not in outcome.summary


def test_compare_versions_code_repos_handles_missing_code_links_attr(monkeypatch):
    old = _paper("p1", "Alpha 旧版", with_code_links=False, arxiv_version=1)
    new = _paper("p2", "Alpha 新版", with_code_links=False, arxiv_version=2)

    outcome = _run(monkeypatch, [old, new], "p1", "p2")

    assert outcome.ok is True
    assert outcome.data["code_repos"] == {
        "old": [],
        "new": [],
        "added": [],
        "removed": [],
    }
    assert "代码仓库：" not in outcome.summary


def test_compare_versions_reports_removed_only_repo(monkeypatch):
    old = _paper(
        "p1", "Alpha 旧版", ["https://github.com/acme/drop-only"], arxiv_version=1
    )
    new = _paper("p2", "Alpha 新版", [], arxiv_version=2)

    outcome = _run(monkeypatch, [old, new], "p1", "p2")

    assert outcome.ok is True
    assert outcome.data["code_repos"]["added"] == []
    assert outcome.data["code_repos"]["removed"] == [
        "https://github.com/acme/drop-only"
    ]
    assert (
        "代码仓库：新增 0 个、移除 1 个（https://github.com/acme/drop-only）"
        in outcome.summary
    )
