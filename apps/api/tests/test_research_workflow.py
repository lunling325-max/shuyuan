"""科研任务覆盖：执行依赖、证据边界、双路检索和图谱。均不需要 API key。"""

import json
from types import SimpleNamespace

import pytest

from app.agent.planner import _parse_plan, fallback_plan, run_task
from app.agent.registry import TOOLS, ListPapersArgs, ToolOutcome, ToolRegistry, ToolSpec
from app.agent.roles import route
from app.api.registry import PaperRegistry
from app.citegraph import betweenness
from app.guardrails.citation import Claim, Quote, VerifiedClaim
from app.guardrails.support import review_support
from app.parsing.formulas import MATH_FONT, _formula_at, _Line
from app.rag import qa_retrieval
from app.rag.answer import _parse_claims
from app.rag.query import retrieve
from app.rag.review import FutureIdea, _dedupe_future


def test_dependency_validation_remaps_indices_and_rejects_forward_or_lost_edges():
    steps = [{"tool": "absent"}, {"tool": "list_papers"}]
    steps.extend({"tool": "list_papers", "depends_on": raw} for raw in (
        [1], [False], [6], [2, 2], "bad", [8], [{}],
    ))
    plan = _parse_plan("test", {"steps": steps}, TOOLS, 10)
    assert [(s.id, s.depends_on) for s in plan.steps] == [(1, None), (2, (1,))]
    assert len(plan.dropped) == 7


@pytest.mark.parametrize("ok", [False, True])
def test_dependency_waves_keep_independent_branches_and_prune_failures(ok):
    tools = ToolRegistry()
    steps = []
    for name, parents in [("a", []), ("b", [1]), ("c", []), ("d", [2, 3])]:
        def execute(ctx, args, name=name):
            return ToolOutcome(ok=ok or name != "a", summary=name)
        tools.register(ToolSpec(name, name, ListPapersArgs, execute))
        steps.append({"tool": name, "depends_on": parents})

    replies = iter([{"steps": steps}] + [{"action": "finish", "answer": "ok"}] * 3)
    result = run_task("test", [], tools=tools, llm_call=lambda *a, **kw: next(replies))
    assert [(t.plan_id, t.batch) for t in result.trace] == [
        (1, 1), (3, 1), (2, 2 if ok else 0), (4, 3 if ok else 0),
    ]
    assert sum(t.step > 0 for t in result.trace) == (4 if ok else 2)


def test_offline_graph_ranking_obeys_order_budget_and_permissions():
    task = "请列出 PageRank 基石和桥梁论文"
    steps = fallback_plan(task)
    assert [s.args["metric"] for s in steps] == ["rank", "betweenness"]
    assert [s.id for s in steps] == [1, 2]
    assert fallback_plan(task, max_steps=1) == steps[:1]
    assert fallback_plan(task, max_steps=0) == []
    assert fallback_plan(task, ToolRegistry()) == []
    assert fallback_plan(task, TOOLS.subset(("search_library",)))[0].tool == "search_library"


def test_offline_graph_execution_does_not_claim_paper_evidence():
    def offline(*a, **kw):
        raise RuntimeError("offline")

    task = "按 betweenness 查找论文并提供原文依据"
    role, _ = route(task)
    result = run_task(task, [], role=role, llm_call=offline)
    assert result.degraded and not result.evidence
    assert result.trace[0].tool == "find_main_papers"
    assert result.trace[0].args["metric"] == "betweenness"
    assert result.trace[0].ok and "中介中心性" in result.answer
    assert "未核对论文原文" in "".join(result.notes)


def test_graph_cache_reuses_same_snapshot_across_agent_and_ui(tmp_path, monkeypatch):
    registry = PaperRegistry(tmp_path)
    a = SimpleNamespace(id="a", arxiv_id=None)
    b = SimpleNamespace(id="b", arxiv_id=None)
    registry._papers = {"a": a, "b": b}
    calls = []

    def build(papers, *, max_external):
        calls.append((sorted(p.id for p in papers), max_external))
        return SimpleNamespace(nodes=[])

    def offline(*a, **kw):
        raise RuntimeError("offline")

    monkeypatch.setattr("app.citegraph.build_graph", build)
    original = registry.graph()
    snapshot = [b, a]
    result = run_task("找桥梁和基石论文", snapshot, llm_call=offline,
                      graph_loader=lambda: registry.graph(snapshot=snapshot))
    assert len(result.trace) == 2 and all(step.ok for step in result.trace)
    assert calls == [(["a", "b"], 24)]
    registry._papers.pop("b")
    assert registry.graph(snapshot=snapshot) is original
    assert registry.graph() is not original
    assert calls[-1] == (["a"], 24)
    registry.graph(max_external=0)
    assert calls[-1] == (["a"], 0)


def test_adjacent_equations_keep_separate_crops_and_ignore_other_column_numbers():
    markers = [_Line((490, y, 504, y + 10), f"({i})", 0, 3)
               for i, y in enumerate((10, 24, 38), start=3)]
    bodies = [_Line((250, y, 360, y + 10), f"x = {i}", 3, 3)
              for i, y in enumerate((10, 24, 38), start=3)]
    extra = [_Line((108, 38, 126, 48), "and", 0, 3),
             _Line((175, 28, 192, 38), "(9)", 0, 3)]
    for marker, body in zip(markers, bodies):
        found = _formula_at(marker, markers + bodies + extra, [192, 504])
        assert found and found.bbox == body.bbox and found.text == body.text


def test_formula_crop_excludes_adjacent_prose_and_other_markers():
    assert not MATH_FONT.search("TeXGyrePagella-Regular")
    assert MATH_FONT.search("TeXGyrePagellaMath-Regular")
    marker = _Line((200, 20, 215, 30), "(1)", 0, 3)
    body = _Line((60, 20, 150, 30), "x = y", 3, 3)
    adjacent = [
        _Line((30, 8, 180, 18), "training objectives", 0, 18),
        _Line((65, 36, 152, 46), "Denote v = x + y", 8, 11),
        _Line((80, 36, 215, 46), "x = y + z", 5, 5),
    ]
    found = _formula_at(marker, [body, marker, *adjacent], [215])
    assert found and found.bbox == body.bbox


def test_cross_role_includes_evidence_and_graph_tools():
    role, _ = route("找桥梁论文和原文依据")
    assert {"search_library", "find_main_papers"} <= set(role.tools)
    assert "search_arxiv" not in role.tools


def test_brandes_directed_diamond_and_external_filter():
    scores = betweenness("abcd", [
        ("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"),
        ("d", "external"), ("a", "b"), ("a", "a"),
    ])
    assert scores == pytest.approx({"a": 0, "b": 1/12, "c": 1/12, "d": 0})
    assert betweenness("ab", [("a", "b")]) == {"a": 0, "b": 0}
    assert betweenness("abc", [("a", "b"), ("b", "c")])["b"] == .5


def claim(status="supported"):
    return VerifiedClaim(
        claim=Claim(text="12 层", quotes=[Quote("p", "fabricated")]),
        status=status, anchors=[SimpleNamespace(source_text="12 heads")], reason="已定位",
    )


def test_semantic_check_uses_only_matched_anchor_and_never_promotes():
    items = [claim(), claim("weak"), claim("unsupported"), claim()]
    calls = []

    def judge(packet, **kw):
        calls.append(json.loads(packet))
        return {"checks": [
            {"id": 3, "verdict": "supported"}, {"id": 0, "verdict": "contradicted"},
        ]}

    out = review_support("问题", items, call=judge)
    assert len(calls) == 1
    assert [r["sources"] for r in calls[0]["items"]] == [["12 heads"], ["12 heads"]]
    assert [c.status for c in out] == ["weak", "weak", "unsupported", "supported"]
    assert items[0].ok and out[0].anchors == items[0].anchors
    assert "矛盾" in out[0].reason


@pytest.mark.parametrize("bad", [None, {}, False, 3, 0, 0.0, "0"])
def test_invalid_judge_reverts_entire_batch(bad):
    def invalid(*args, **kwargs):
        return {"checks": [
            {"id": 0, "verdict": "insufficient"}, {"id": bad, "verdict": "supported"},
        ]}
    out = review_support("Q", [claim(), claim()], call=invalid)
    assert all(v.ok and "未完成" in v.reason for v in out)


def test_claims_reject_non_array_quote_and_wrong_type():
    result = _parse_claims({"claims": [{"text": "错", "quotes": "xyz"}, {"text": 3}]}, "p")
    assert len(result) == 1 and result[0].quotes == []


def test_followup_expands_question_only_and_uses_chapters(monkeypatch):
    req = SimpleNamespace(question="那它和第 12 章有什么联系？", expand=True, k=4,
                          history=[SimpleNamespace(question="第 13 章讲图注意力吗？", answer="fake")])
    paper = SimpleNamespace(bm25=SimpleNamespace(chunks=[]))
    opts = {}
    monkeypatch.setenv("RETRIEVAL_DENSE", "auto")
    monkeypatch.setattr(qa_retrieval, "dense_for", lambda p: pytest.fail("章节检索走词法"))
    monkeypatch.setattr(qa_retrieval, "retrieve", lambda q, **kw: opts.update(kw) or [])
    trace = {}
    queries, _ = qa_retrieval.prepare_qa(paper, req, trace, offline=True)
    assert trace["contextual"] and opts["hint_chapters"] == {12, 13}
    assert "图注意力" in queries[0] and "fake" not in queries[0]
    req.question = "ResNet 是什么？"
    assert qa_retrieval.contextual_question(req) == req.question
    req.question, req.expand = "那它呢？", False
    assert qa_retrieval.contextual_question(req) == req.question


def test_dense_query_error_retries_pure_bm25():
    def fail(*args, **kw):
        raise RuntimeError("dense unavailable")
    trace = {}
    lexical = SimpleNamespace(chunks=[], search=lambda q, k: [])
    assert retrieve("test", dense=SimpleNamespace(search=fail), retriever=lexical,
                    trace=trace, expand=False) == []
    assert not trace["dense_channel"] and trace["dense_status"] == "failed"


def test_short_formula_excludes_nonoverlapping_prose_but_requires_math():
    assert MATH_FONT.search("ABC+NewTXMI") and MATH_FONT.search("LibertineMathMI")
    marker = _Line((200, 20, 215, 30), "(1)", 0, 3)
    intro = _Line((10, 8, 115, 18), "normalization constants:", 0, 23)
    body = _Line((90, 20, 155, 30), "L = x", 2, 3)
    found = _formula_at(marker, [intro, body, marker], [215])
    assert found and found.text == body.text and found.bbox == body.bbox
    assert _formula_at(marker, [intro, marker], [215]) is None


def test_group_paraphrases_keep_variants_and_different_goals_separate():
    ideas = [
        FutureIdea("减少长文本实验的内存成本", evidence=[1], focus="长文本", goal="降低显存开销"),
        FutureIdea("更省显存的上下文建模", evidence=[2], focus="长上下文", goal="减少显存占用"),
        FutureIdea("减少长文本实验的内存成本和延迟", focus="长文本", goal="降低延迟"),
    ]
    result = _dedupe_future(ideas)
    assert len(result) == 2 and result[0].evidence == [1, 2]
    assert len(result[0].variants) == 2
    assert len(_dedupe_future([FutureIdea("训练成本降低10%"), FutureIdea("训练成本降低20%")])) == 2
