"""清单型工具结果的完整呈现（离线，假论文 + 脚本式假模型）。

覆盖三条线：
1. find_code_repo 的完整观测进入决策提示词，trace 预览仍保持短截断；
2. 模型只举几例时，回答由工具观测补全完整清单，而不是让用户再查工具；
3. 清单/元信息类工具没有 chunk 证据，模型硬塞的 evidence 指针仍被剔除。
"""

from __future__ import annotations

from types import SimpleNamespace

from app.agent.planner import run_task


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


def _code_papers(count: int):
    return [
        _paper(
            f"id{i:02d}",
            f"Paper Title {i:02d}",
            [f"https://github.com/acme/repo-{i:02d}"],
        )
        for i in range(1, count + 1)
    ]


class ScriptedLLM:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, user: str, *, system=None, **kwargs):
        self.calls.append((user, system))
        if not self.responses:
            raise AssertionError("假模型调用次数超出脚本")
        return self.responses.pop(0)


def _plan():
    return {
        "steps": [
            {
                "tool": "find_code_repo",
                "args": {},
                "why": "列出库内公开代码仓库的论文",
            }
        ]
    }


def test_full_code_repo_list_reaches_decision_prompt_while_preview_stays_short():
    papers = _code_papers(13)
    full_answer = "库内共有 13 篇论文公开了代码仓库：\n" + "\n".join(
        f"- 《{p.title}》 {p.id} → {p.code_links[0].url}" for p in papers
    )
    script = ScriptedLLM(
        [
            _plan(),
            {"action": "finish", "answer": full_answer, "evidence": []},
        ]
    )

    run = run_task("库里哪些论文公开了代码仓库？列出来", papers, llm_call=script)

    assert len(script.calls) == 2
    decision_prompt = script.calls[1][0]
    for paper in papers:
        assert paper.title in decision_prompt
        assert paper.id in decision_prompt
        assert paper.code_links[0].url in decision_prompt

    preview = run.trace[0].observation_preview
    assert len(preview) <= 281, "trace 预览仍按短上限截断，不撑胀接口响应"
    assert len(run.trace[0].observation_full) > len(preview)

    for paper in papers:
        assert paper.title in run.answer
    assert "工具返回的完整清单" not in run.answer, "模型已列全时不再重复追加"
    assert not any("剔除" in note for note in run.notes)


def test_lazy_answer_is_completed_with_full_tool_list():
    papers = _code_papers(13)
    lazy = (
        "库内共有 13 篇论文公开了代码仓库。已确认的包括："
        "《Paper Title 01》(id01) → https://github.com/acme/repo-01；"
        "《Paper Title 02》(id02) → https://github.com/acme/repo-02。"
        "其余论文的仓库地址在 find_code_repo 的完整返回列表中，可按需再展开列出。"
    )
    script = ScriptedLLM(
        [
            _plan(),
            {"action": "finish", "answer": lazy, "evidence": []},
        ]
    )

    run = run_task("库里哪些论文公开了代码仓库？列出来", papers, llm_call=script)

    assert "工具返回的完整清单" in run.answer
    for paper in papers:
        assert paper.title in run.answer
        assert paper.code_links[0].url in run.answer
    assert not any("剔除" in note for note in run.notes)


def test_metadata_only_tool_evidence_pointers_are_still_dropped():
    """清单工具没有 chunk 证据：保守校验不能因为工具返回了 paper_id 就放行。"""
    papers = _code_papers(4)
    answer = "库内共有 4 篇论文公开了代码仓库：\n" + "\n".join(
        f"- 《{p.title}》 {p.id} → {p.code_links[0].url}" for p in papers
    )
    script = ScriptedLLM(
        [
            _plan(),
            {
                "action": "finish",
                "answer": answer,
                "evidence": [{"paper_id": papers[0].id, "chunk_index": 0}],
            },
        ]
    )

    run = run_task("库里哪些论文公开了代码仓库？列出来", papers, llm_call=script)

    assert run.evidence == []
    assert run.dropped_evidence == 1
    assert any("剔除 1 条" in note for note in run.notes)


def test_overlong_code_repo_list_gives_explicit_truncation_notice():
    papers = _code_papers(25)
    script = ScriptedLLM(
        [
            _plan(),
            {"action": "finish", "answer": "共 25 篇，见工具清单。", "evidence": []},
        ]
    )

    run = run_task("库里哪些论文公开了代码仓库？列出来", papers, llm_call=script)

    decision_prompt = script.calls[1][0]
    observation = run.trace[0].observation_full
    assert "检出 25 篇带公开代码仓库的论文" in observation
    for paper in papers[:20]:
        assert paper.title in observation
    assert "另有 5 篇未列出" in observation
    assert papers[20].title not in observation, "超出上限的条目不再展开"
    assert "另有 5 篇未列出" in decision_prompt
    assert "另有 5 篇未列出" in run.answer
