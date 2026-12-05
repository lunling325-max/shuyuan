"""计划内的并行子任务：同组步骤并发执行，跨组或无序步骤保持串行。

为什么要这层能力：一句话任务里常有彼此独立的子问题（分别取两篇论文的元信息、
同时查两个关键词）。串行跑完再决策，等于把可以重叠的等待累加。
判据只有一条：**没有数据依赖才并行** —— 组号一变就停，宁可不并发也不提前执行。
"""

from __future__ import annotations

import time

from app.agent.planner import (
    MAX_PARALLEL_STEPS,
    PlanStep,
    _parse_plan,
    _run_batch,
    _take_batch,
)


def step(id_: int, group: int | None = None, tool: str = "list_papers") -> PlanStep:
    return PlanStep(id=id_, tool=tool, args={}, why="", parallel_group=group)


# ------------------------------------------------------------ 取批


def test_steps_without_group_are_taken_one_by_one():
    queue = [step(1), step(2), step(3)]
    assert [s.id for s in _take_batch(queue, budget=10)] == [1]
    assert [s.id for s in queue] == [2, 3]


def test_same_group_adjacent_steps_are_taken_together():
    queue = [step(1, group=7), step(2, group=7), step(3)]
    assert [s.id for s in _take_batch(queue, budget=10)] == [1, 2]
    assert [s.id for s in queue] == [3]


def test_group_boundary_stops_the_batch():
    """组号一变就停：后一组可能依赖前一组的结果。"""
    queue = [step(1, group=1), step(2, group=2), step(3, group=2)]
    assert [s.id for s in _take_batch(queue, budget=10)] == [1]
    assert [s.id for s in queue] == [2, 3]


def test_budget_and_max_parallel_cap_the_batch():
    queue = [step(i, group=1) for i in range(1, 9)]
    batch = _take_batch(queue, budget=2)
    assert len(batch) == 2, "步数预算优先"

    queue = [step(i, group=1) for i in range(1, 9)]
    batch = _take_batch(queue, budget=99)
    assert len(batch) == MAX_PARALLEL_STEPS, "并发上限优先"


# ------------------------------------------------------------ 执行


class SlowTools:
    """每次调用睡固定时长的假工具，用来量并发是否真的重叠。"""

    def __init__(self, delay: float = 0.25):
        self.delay = delay
        self.seen: list[str] = []

    def execute(self, tool, args, context):
        time.sleep(self.delay)
        self.seen.append(tool)

        class Outcome:
            ok = True
            summary = "ok"
            evidence: list = []
            dropped_reason = ""

        return Outcome()


def test_group_runs_concurrently():
    tools = SlowTools(0.25)
    batch = [step(1, group=1, tool="a"), step(2, group=1, tool="b"), step(3, group=1, tool="c")]

    started = time.perf_counter()
    results = _run_batch(batch, tools, context=None)
    elapsed = time.perf_counter() - started

    assert [r[0].tool for r in results] == ["a", "b", "c"], "结果顺序必须与计划一致"
    # 串行至少 0.75s；并发应当明显更快
    assert elapsed < 0.6, f"看起来没并发：{elapsed:.2f}s"


def test_single_step_does_not_look_concurrent():
    tools = SlowTools(0.1)
    started = time.perf_counter()
    results = _run_batch([step(1)], tools, context=None)
    assert len(results) == 1
    assert time.perf_counter() - started >= 0.1


# ------------------------------------------------------------ 解析


def _plan_payload(**extra):
    base = {"tool": "list_papers", "args": {}, "why": "发现库里有什么"}
    base.update(extra)
    return {"steps": [base]}


def test_parse_reads_parallel_group():
    tools = __import__("app.agent.registry", fromlist=["build_tool_registry"]).build_tool_registry()
    raw = {"steps": [
        {"tool": "list_papers", "args": {}, "why": "a", "parallel_group": 1},
        {"tool": "list_papers", "args": {}, "why": "b", "parallel_group": 1},
    ]}
    plan = _parse_plan("任务", raw, tools, max_steps=8)
    assert [s.parallel_group for s in plan.steps] == [1, 1]


def test_lone_group_member_is_cleared():
    """只有一步的组没有并发意义，清掉标记免得执行器为它开线程池。"""
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    raw = {"steps": [{"tool": "list_papers", "args": {}, "why": "a", "parallel_group": 3}]}
    plan = _parse_plan("任务", raw, tools, max_steps=8)
    assert plan.steps[0].parallel_group is None


def test_invalid_group_value_is_ignored_not_fatal():
    """组号写错不该丢掉整步 —— 它只是个可选优化。"""
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    for bad in ("1", 0, -2, True, None, 1.5):
        raw = {"steps": [{"tool": "list_papers", "args": {}, "why": "a", "parallel_group": bad}]}
        plan = _parse_plan("任务", raw, tools, max_steps=8)
        assert len(plan.steps) == 1, f"{bad!r} 把整步丢了"
        assert plan.steps[0].parallel_group is None


# ------------------------------------------------------------ 自动分组


def test_autogroup_joins_adjacent_readonly_same_tool_different_args():
    """实测模型不标 parallel_group，所以由服务端按确定性规则补上。"""
    from app.agent.planner import _autogroup_readonly_runs
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    steps = [
        PlanStep(id=1, tool="list_papers", args={"limit": 1}, why=""),
        PlanStep(id=2, tool="list_papers", args={"limit": 2}, why=""),
        PlanStep(id=3, tool="search_library", args={"query": "x"}, why=""),
    ]
    _autogroup_readonly_runs(steps, tools)

    assert steps[0].parallel_group is not None
    assert steps[0].parallel_group == steps[1].parallel_group
    assert steps[2].parallel_group is None, "工具一变就断开"


def test_autogroup_skips_identical_args():
    from app.agent.planner import _autogroup_readonly_runs
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    same = {"limit": 3}
    steps = [PlanStep(id=1, tool="list_papers", args=same, why=""),
             PlanStep(id=2, tool="list_papers", args=dict(same), why="")]
    _autogroup_readonly_runs(steps, tools)
    assert all(s.parallel_group is None for s in steps), "参数相同并起来只是白跑"


def test_autogroup_skips_write_tools():
    """写操作绝不并发 —— 只读白名单之外的一律串行。"""
    from app.agent.planner import _autogroup_readonly_runs
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    write_tools = [name for name in tools.names()
                   if not (tools.get(name) and tools.get(name).read_only)]
    if not write_tools:
        return  # 当前没有写工具，这条约束由白名单本身保证
    name = write_tools[0]
    steps = [PlanStep(id=1, tool=name, args={"a": 1}, why=""),
             PlanStep(id=2, tool=name, args={"a": 2}, why="")]
    _autogroup_readonly_runs(steps, tools)
    assert all(s.parallel_group is None for s in steps)


def test_autogroup_respects_explicit_groups():
    from app.agent.planner import _autogroup_readonly_runs
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    steps = [PlanStep(id=1, tool="list_papers", args={"limit": 1}, why="", parallel_group=9),
             PlanStep(id=2, tool="list_papers", args={"limit": 2}, why="")]
    _autogroup_readonly_runs(steps, tools)
    assert steps[0].parallel_group == 9, "模型显式标的组不被改写"
    assert steps[1].parallel_group is None


# ------------------------------------------------------------ 原生工具调用


def test_native_tool_call_is_mapped_to_call_decision(monkeypatch):
    from app.agent import planner
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")

    called = {}

    def fake_chat_tools(user, *, tools, system=None, temperature=0.0, model=None):
        called["tools"] = [t["function"]["name"] for t in tools]
        return {"tool_calls": [{"function": {"name": "list_papers", "arguments": "{}"}}]}

    monkeypatch.setattr("app.llm.client.chat_tools", fake_chat_tools)

    raw, error = planner._ask_decision("任务", [], tools, lambda *a, **k: {}, remaining=5)
    assert error == ""
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "call"
    assert decision.step is not None and decision.step.tool == "list_papers"
    assert "finish" in called["tools"], "收尾也要作为一个工具发给模型"


def test_native_finish_tool_becomes_finish_decision(monkeypatch):
    from app.agent import planner
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **k: {"tool_calls": [{"function": {
            "name": "finish",
            "arguments": '{"answer": "两篇都提到了注意力。", "evidence": []}',
        }}]},
    )

    raw, error = planner._ask_decision("任务", [], tools, lambda *a, **k: {}, remaining=3)
    decision = planner._parse_decision(raw, tools)
    assert error == ""
    assert decision.kind == "finish"
    assert "注意力" in (decision.answer or "")


def test_native_failure_falls_back_to_prompt_protocol(monkeypatch):
    """网关不支持 tools 时必须回退，而不是整个 Agent 失败。"""
    from app.agent import planner
    from app.agent.registry import build_tool_registry

    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")

    def boom(*a, **k):
        raise RuntimeError("400 tools not supported")

    monkeypatch.setattr("app.llm.client.chat_tools", boom)

    def prompt_call(user, *, system=None, temperature=0.0, **k):
        return {"action": "finish", "answer": "回退路径给出的结论。", "evidence": []}

    raw, error = planner._ask_decision("任务", [], tools, prompt_call, remaining=3)
    assert error == "", "回退成功不该报错"
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "finish"
    assert "回退路径" in (decision.answer or "")


def test_switch_defaults_to_on_and_can_be_turned_off(monkeypatch):
    """默认走原生 tools；显式设 0/false/off/no 才回到提示词协议。"""
    from app.agent import planner

    monkeypatch.delenv(planner.NATIVE_TOOLS_ENV, raising=False)
    assert planner.native_tools_enabled() is True, "默认应当是开启"

    for value in ("0", "false", "off", "no", "FALSE"):
        monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, value)
        assert planner.native_tools_enabled() is False, value


# ------------------------------------------------------------ 角色路由


def test_route_picks_specialist_by_keyword():
    from app.agent.roles import route

    assert route("库里哪篇论文是被引用最多的基石论文？")[0].name == "analyst"
    assert route("这篇论文用了几个注意力头？")[0].name == "reader"
    assert route("arXiv 上最近有没有稀疏注意力的新论文？")[0].name == "explorer"
    assert route("这份扫描件能识别吗？")[0].name == "inspector"


def test_route_falls_back_to_general_without_keyword():
    from app.agent.roles import route

    role, keyword = route("帮我组织一下思路")
    assert role.name == "general"
    assert keyword == ""


def test_role_limits_the_tool_space():
    """路由的意义就是把选择空间缩小 —— 这里直接对工具子集断言。"""
    from app.agent.registry import TOOLS
    from app.agent.roles import route, tools_for

    reader = tools_for(route("这篇论文用了几个注意力头？")[0], TOOLS)
    assert "scan_pdf" not in reader.names(), "阅读角色不该带着扫描件工具"
    assert "answer_question" in reader.names()

    general = tools_for(route("帮我组织一下思路")[0], TOOLS)
    assert set(general.names()) == set(TOOLS.names()), "通用角色必须拿到全部工具"


def test_subset_keeps_everything_when_no_name_matches():
    """裁到空集时返回原注册表：工具全没了比"路由失败"糟糕得多。"""
    from app.agent.registry import TOOLS

    same = TOOLS.subset(["不存在的工具"])
    assert set(same.names()) == set(TOOLS.names())
