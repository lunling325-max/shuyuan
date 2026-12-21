"""Agent 回答组装的安全边界（离线，脚本式假模型）。

覆盖 E-070 旧任务 9 这类偶发输出：
1. 原生调用把工具调用 JSON 写进正文时，不能整段当作 answer；
2. 回答开头的工具调用 JSON / 代码块被清理，后续正文保留；
3. 正常代码块、普通 JSON 示例原样保留；
4. 解析失败触发一次回退重试，空回答、只剩工具 JSON、超长回答都有兜底。
"""

from __future__ import annotations

from types import SimpleNamespace

from app.agent import planner
from app.agent.planner import (
    MAX_ANSWER_CHARS,
    _cap_answer,
    _strip_leading_tool_call_json,
    run_task,
)
from app.agent.registry import build_tool_registry

TOOL_NAMES = {"search_library", "list_papers", "find_code_repo"}
RAW_CALL = (
    '{"action": "search_library", "args": '
    '{"query": "confinement gauge theory strong interaction", "k": 8}, '
    '"why": "换用更宽泛的物理关键词"}'
)
REFUSAL = "库内没有提到量子色动力学或胶子禁闭的内容。"


class ScriptedLLM:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, user: str, *, system=None, **kwargs):
        self.calls.append((user, system))
        if not self.responses:
            raise AssertionError("假模型调用次数超出脚本")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _paper(paper_id: str = "p1", title: str = "示例论文") -> SimpleNamespace:
    return SimpleNamespace(
        id=paper_id,
        title=title,
        pages=5,
        chunks=[SimpleNamespace(index=0)],
        filename=f"{paper_id}.pdf",
        code_links=[],
    )


def _plan():
    return {"steps": [{"tool": "list_papers", "args": {}, "why": "先确认库内文献"}]}


# ------------------------------------------------------------ 清理开头工具调用 JSON


def test_strip_leading_tool_call_json_keeps_following_answer():
    text = f"{RAW_CALL}\n\n{REFUSAL}"

    assert _strip_leading_tool_call_json(text, TOOL_NAMES) == REFUSAL


def test_strip_leading_tool_call_json_handles_fence_and_multiple_envelopes():
    fenced = f"```json\n{RAW_CALL}\n```\n{REFUSAL}"
    assert _strip_leading_tool_call_json(fenced, TOOL_NAMES) == REFUSAL

    openai_shape = '{"name": "search_library", "arguments": {"query": "qcd"}}'
    assert _strip_leading_tool_call_json(f"{openai_shape}\n{REFUSAL}", TOOL_NAMES) == REFUSAL

    doubled = f"{RAW_CALL}\n{RAW_CALL}\n{REFUSAL}"
    assert _strip_leading_tool_call_json(doubled, TOOL_NAMES) == REFUSAL

    array_shape = '[{"name": "search_library", "arguments": {"query": "qcd"}}]'
    assert _strip_leading_tool_call_json(f"{array_shape}\n{REFUSAL}", TOOL_NAMES) == REFUSAL


def test_strip_unwraps_finish_protocol_envelope():
    finish = f'{{"action": "finish", "answer": "{REFUSAL}", "evidence": []}}'

    assert _strip_leading_tool_call_json(finish, TOOL_NAMES) == REFUSAL


def test_strip_leaves_normal_code_blocks_and_json_examples_untouched():
    cases = [
        "```python\nprint('hello')\n```\n以上是代码示例。",
        "```json\n{\"name\": \"example\", \"value\": 1}\n```\n以上是配置示例。",
        "{\"name\": \"example\", \"value\": 1}\n以上是配置示例。",
        "示例：\n```python\ndata = {\"action\": \"call\"}\n```",
        "```python\ndata = {\"name\": \"search_library\", \"arguments\": {}}\n```\n这是调用示例。",
    ]
    for text in cases:
        assert _strip_leading_tool_call_json(text, TOOL_NAMES) == text, text


# ------------------------------------------------------------ 原生路径的解析失败


def test_native_content_tool_json_triggers_one_retry_and_is_not_answer(monkeypatch):
    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **kwargs: {"content": RAW_CALL},
    )
    retries: list[str] = []

    def fallback(user, *, system=None, temperature=0.0, **kwargs):
        retries.append(system or "")
        return {"action": "finish", "answer": REFUSAL, "evidence": []}

    raw, error = planner._ask_decision(
        "库里有没有提到量子色动力学或胶子禁闭的内容？", [], tools, fallback, remaining=5
    )

    assert error == ""
    assert len(retries) == 1, "解析失败后应当回退重试一次"
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "finish"
    assert decision.answer == REFUSAL


def test_native_content_tool_json_error_never_returns_raw_text(monkeypatch):
    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **kwargs: {"content": RAW_CALL},
    )
    calls = 0

    def fallback(user, *, system=None, temperature=0.0, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("回退也不可用")

    raw, error = planner._ask_decision(
        "库里有没有提到量子色动力学或胶子禁闭的内容？", [], tools, fallback, remaining=5
    )

    assert raw is None
    assert calls == 1
    assert "工具调用 JSON" in error
    assert RAW_CALL not in str(raw)


def test_native_malformed_tool_json_text_triggers_fallback_not_answer(monkeypatch):
    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    broken = '{"action": "search_library", "args": {"query": "qcd"'
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **kwargs: {"content": broken},
    )
    calls: list[int] = []

    def fallback(user, *, system=None, temperature=0.0, **kwargs):
        calls.append(1)
        return {"action": "finish", "answer": REFUSAL, "evidence": []}

    raw, error = planner._ask_decision(
        "库里有没有提到量子色动力学或胶子禁闭的内容？", [], tools, fallback, remaining=5
    )

    assert error == ""
    assert len(calls) == 1
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "finish"
    assert decision.answer == REFUSAL


def test_native_content_with_leading_tool_json_returns_clean_answer(monkeypatch):
    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    content = f"```json\n{RAW_CALL}\n```\n{REFUSAL}"
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **kwargs: {"content": content},
    )

    def fallback(*args, **kwargs):
        raise AssertionError("正文已含可展示结论，不该触发回退")

    raw, error = planner._ask_decision(
        "库里有没有提到量子色动力学或胶子禁闭的内容？", [], tools, fallback, remaining=5
    )

    assert error == ""
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "finish"
    assert decision.answer == REFUSAL


def test_native_bad_finish_arguments_falls_back_instead_of_empty_answer(monkeypatch):
    tools = build_tool_registry()
    monkeypatch.setenv(planner.NATIVE_TOOLS_ENV, "1")
    monkeypatch.setattr(
        "app.llm.client.chat_tools",
        lambda user, **kwargs: {
            "tool_calls": [{"function": {"name": "finish", "arguments": "{broken"}}]
        },
    )
    calls: list[int] = []

    def fallback(user, *, system=None, temperature=0.0, **kwargs):
        calls.append(1)
        return {"action": "finish", "answer": REFUSAL, "evidence": []}

    raw, error = planner._ask_decision(
        "库里有没有提到量子色动力学或胶子禁闭的内容？", [], tools, fallback, remaining=5
    )

    assert error == ""
    assert len(calls) == 1
    decision = planner._parse_decision(raw, tools)
    assert decision.kind == "finish"
    assert decision.answer == REFUSAL


# ------------------------------------------------------------ 回答组装兜底


def test_run_task_cleans_leading_tool_json_from_finish_answer():
    script = ScriptedLLM(
        [_plan(), {"action": "finish", "answer": f"{RAW_CALL}\n\n{REFUSAL}", "evidence": []}]
    )

    run = run_task("库里有没有提到量子色动力学或胶子禁闭的内容？", [_paper()], llm_call=script)

    assert run.answer == REFUSAL
    assert RAW_CALL not in run.answer
    assert any("工具调用 JSON" in note for note in run.notes)


def test_run_task_keeps_normal_code_answer_intact():
    answer = "```python\ndef hello():\n    return 'hi'\n```\n以上是代码示例。"
    script = ScriptedLLM([_plan(), {"action": "finish", "answer": answer, "evidence": []}])

    run = run_task("展示一段代码", [_paper()], llm_call=script)

    assert run.answer == answer


def test_run_task_only_tool_json_falls_back_to_observation_summary():
    script = ScriptedLLM([_plan(), {"action": "finish", "answer": RAW_CALL, "evidence": []}])

    run = run_task("库里有没有提到量子色动力学或胶子禁闭的内容？", [_paper()], llm_call=script)

    assert RAW_CALL not in run.answer
    assert "工具观测摘要" in run.answer
    assert any("工具调用 JSON" in note for note in run.notes)


def test_run_task_empty_finish_answer_falls_back_to_observation_summary():
    script = ScriptedLLM([_plan(), {"action": "finish", "answer": "  \n", "evidence": []}])

    run = run_task("库里有哪些论文？", [_paper()], llm_call=script)

    assert run.answer.strip()
    assert "工具观测摘要" in run.answer
    assert not any("模型收尾只给出了工具调用 JSON" in note for note in run.notes)


def test_cap_answer_keeps_total_length_within_limit_and_newlines():
    text = ("a" * 80 + "\n") * 80

    capped = _cap_answer(text, limit=500)

    assert len(capped) <= 500
    assert capped.endswith("\n…（回答过长，已截断）")
    assert capped.startswith("a" * 80 + "\n")


def test_run_task_overlong_answer_is_capped_with_notice():
    long_answer = "开头\n" + ("内容" * 2500)
    script = ScriptedLLM([_plan(), {"action": "finish", "answer": long_answer, "evidence": []}])

    run = run_task("库里有没有提到量子色动力学或胶子禁闭的内容？", [_paper()], llm_call=script)

    assert len(run.answer) <= MAX_ANSWER_CHARS
    assert run.answer.startswith("开头\n")
    assert run.answer.endswith("\n…（回答过长，已截断）")



def test_strip_model_tool_markup_and_run_task_fallback():
    from app.agent.planner import _strip_model_tool_markup

    raw = "</｜｜DSML｜｜ parameter> </｜｜DSML｜｜ invoke> </｜｜DSML｜｜ calls>"
    assert _strip_model_tool_markup(raw) == ""
    mixed = "<｜tool▁calls▁begin｜>调用</｜tool▁calls▁end｜> 真正结论"
    assert _strip_model_tool_markup(mixed) == "调用 真正结论"
    assert _strip_model_tool_markup("<b>正常标签</b>") == "<b>正常标签</b>"


def test_run_task_markup_only_answer_falls_back_to_observation_summary():
    script = ScriptedLLM(
        [_plan(), {"action": "finish", "answer": "</｜｜DSML｜｜ parameter> </｜｜DSML｜｜ calls>", "evidence": []}]
    )
    run = run_task("库里有没有提到量子色动力学或胶子禁闭的内容？", [_paper()], llm_call=script)
    assert "</｜｜DSML" not in run.answer
    assert run.answer.strip()
    assert any("工具调用标记" in note for note in run.notes)


def test_run_task_markup_prefix_is_stripped_from_answer():
    script = ScriptedLLM(
        [_plan(), {"action": "finish", "answer": "<｜tool▁calls▁begin｜>真正结论", "evidence": []}]
    )
    run = run_task("总结一下", [_paper()], llm_call=script)
    assert run.answer == "真正结论"
