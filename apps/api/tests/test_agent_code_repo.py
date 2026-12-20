"""Agent 工具层的代码复现链接查询（离线，假论文即可）。"""

from __future__ import annotations

from types import SimpleNamespace


def _link(url: str):
    return SimpleNamespace(url=url, context="", section="", page=0)


def _paper(paper_id: str, title: str, urls: list[str] | None = None):
    return SimpleNamespace(
        id=paper_id,
        title=title,
        pages=10,
        chunks=[SimpleNamespace(index=0)],
        filename=f"{paper_id}.pdf",
        code_links=[_link(url) for url in (urls or [])],
    )


def _papers():
    return [
        _paper("p2", "Zeta 方法", ["https://github.com/Acme/Zeta-Repo"]),
        _paper("p1", "Alpha 模型", ["https://github.com/acme/alpha"]),
        _paper("p3", "Beta 基线", []),
    ]


def test_find_code_repo_returns_only_papers_with_links_sorted_by_title():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute("find_code_repo", {}, ToolContext(_papers()))

    assert outcome.ok is True
    assert outcome.data["count"] == 2
    assert [row["paper_id"] for row in outcome.data["results"]] == ["p1", "p2"]
    assert outcome.data["results"][0] == {
        "paper_id": "p1",
        "title": "Alpha 模型",
        "urls": ["https://github.com/acme/alpha"],
    }
    assert "《Alpha 模型》 paper_id=p1 → https://github.com/acme/alpha" in outcome.summary
    assert "《Zeta 方法》 paper_id=p2 → https://github.com/Acme/Zeta-Repo" in outcome.summary
    assert "Beta 基线" not in outcome.summary


def test_find_code_repo_filters_by_title_or_url_case_insensitive():
    from app.agent.registry import TOOLS, ToolContext

    by_title = TOOLS.execute(
        "find_code_repo", {"keyword": "alpha"}, ToolContext(_papers())
    )
    assert [r["paper_id"] for r in by_title.data["results"]] == ["p1"]

    by_url = TOOLS.execute(
        "find_code_repo", {"keyword": "ZETA-REPO"}, ToolContext(_papers())
    )
    assert [r["paper_id"] for r in by_url.data["results"]] == ["p2"]


def test_find_code_repo_no_hit_is_ok_with_clear_summary():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute(
        "find_code_repo", {"keyword": "不存在的仓库"}, ToolContext(_papers())
    )

    assert outcome.ok is True
    assert outcome.data["results"] == []
    assert "库内未检出与关键词" in outcome.summary
    assert "不存在的仓库" in outcome.summary


def test_find_code_repo_empty_library_says_no_repo():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute(
        "find_code_repo", {}, ToolContext([_paper("p1", "无代码论文", [])])
    )

    assert outcome.ok is True
    assert outcome.data["results"] == []
    assert "库内未检出公开代码仓库" in outcome.summary


def test_get_paper_data_and_summary_include_code_links():
    from app.agent.registry import TOOLS, ToolContext

    papers = _papers()
    paper = papers[0]
    paper.code_links.append(_link("https://github.com/acme/extra"))
    outcome = TOOLS.execute("get_paper", {"paper_id": "p2"}, ToolContext(papers))

    assert outcome.ok is True
    assert outcome.data["code_links"] == [
        "https://github.com/Acme/Zeta-Repo",
        "https://github.com/acme/extra",
    ]
    assert (
        "公开代码仓库：https://github.com/Acme/Zeta-Repo、https://github.com/acme/extra"
        in outcome.summary
    )


def test_get_paper_omits_code_line_when_no_links():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute(
        "get_paper", {"paper_id": "p3"}, ToolContext(_papers())
    )

    assert outcome.ok is True
    assert outcome.data["code_links"] == []
    assert "公开代码仓库" not in outcome.summary


def test_list_papers_rows_include_code_links_and_marker():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute("list_papers", {}, ToolContext(_papers()))

    assert outcome.ok is True
    rows = {row["paper_id"]: row for row in outcome.data["papers"]}
    assert rows["p1"]["code_links"] == ["https://github.com/acme/alpha"]
    assert rows["p3"]["code_links"] == []
    assert "有代码" in outcome.summary
    assert "https://github.com/acme/alpha" not in outcome.summary


def test_find_code_repo_registered_read_only_and_in_roles():
    from app.agent.registry import TOOLS
    from app.agent.roles import ROLES, tools_for

    spec = TOOLS.get("find_code_repo")
    assert spec is not None
    assert spec.read_only is True
    assert "开源代码" in spec.description or "代码仓库" in spec.description
    assert "list_papers" not in spec.args_model.model_fields
    assert set(spec.args_model.model_fields) == {"keyword"}

    by_name = {role.name: role for role in ROLES}
    assert "find_code_repo" in tools_for(by_name["reader"], TOOLS).names()
    assert "find_code_repo" in tools_for(by_name["analyst"], TOOLS).names()


def test_find_code_repo_rejects_extra_args():
    from app.agent.registry import TOOLS, ToolContext

    outcome = TOOLS.execute(
        "find_code_repo", {"keyword": "alpha", "year": 2024}, ToolContext(_papers())
    )

    assert outcome.ok is False
    assert outcome.dropped_reason
    assert "year" in outcome.dropped_reason
