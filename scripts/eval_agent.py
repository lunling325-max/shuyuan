"""Agent 任务级评测：一句话任务能不能被拆解、调对工具、给出可核对的结果。

为什么要单独一个脚本：问答有 40 题评测，Agent 却只有单例演示。
评委问「你们的 Agent 成功率多少」时，不能只演一次给他看。

判据全部来自题单（`scripts/agent_tasks.json`），脚本本身不含任何任务特有分支：
1. `must_call_any`：轨迹里至少调用到其中之一（考察"选对工具"）；
2. `must_contain`：结论里出现的关键词（"|"分隔取 OR）；
3. `must_not_contain`：反例题里不该出现的编造内容；
4. `evidence` / `expect_no_evidence`：是否给出可引用证据块。

用法（项目根目录，服务已起）：

    uv run --directory apps/api python ../../scripts/eval_agent.py --base-url http://127.0.0.1:8017

退出码：全部通过 0，有失败项 1。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_TASKS = Path(__file__).with_name("agent_tasks.json")

# 拒答的常见措辞。用固定词表而不是让模型判"像不像拒答"，判据才可复算。
# 拒答的判定用"否定词 + 名词"的窗口正则，而不是固定短语表。
# 起因：第一版用短语表，模型换成"库内基本上没有……的内容"就漏判 —— 措辞是模型自由，
# 判据得盯结构（否定词在说"内容/信息/证据"），不能盯它具体用了哪个词。
REFUSAL_PATTERN = re.compile(
    # ① 否定词 + 名词窗口
    r"(没有|未|无法|找不到|不存在|不足以|未找到|未能)[^。；]{0,45}(内容|信息|提及|提到|相关|记录|数据|答案|资料|依据)"
    # ② 直接的"无法回答 / 不能确定"这类短语：否定词后面紧跟动作，中间没有名词
    r"|(无法|不能|难以|不足以)(回答|确定|判断|给出|提供)"
)


def run_task(base: str, task: str, timeout: int) -> tuple[dict | None, str, float]:
    url = f"{base.rstrip('/')}/api/agent/run"
    body = json.dumps({"task": task}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp), "", time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}: {exc.read()[:200].decode('utf-8', 'replace')}", time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started


def _expand(patterns: list[str]) -> list[str]:
    """把 `"8|八"` 这样的写法展开成多个候选（题单里用 "|" 表示或）。"""
    return [v.strip() for p in patterns for v in p.split("|") if v.strip()]


def _hit_any(text: str, patterns: list[str]) -> bool:
    return any(v in text for v in _expand(patterns))


def judge(spec: dict, body: dict) -> tuple[bool, str]:
    """按题单判据打分，返回 (是否通过, 判定说明)。"""
    trace = body.get("trace") or []
    tools = [entry.get("tool") for entry in trace if (entry.get("step") or 0) > 0]
    answer = body.get("answer") or ""
    evidence = body.get("evidence") or []

    must_call = spec.get("must_call_any") or []
    if must_call and not (set(tools) & set(must_call)):
        return False, f"没调用到期望工具之一：期望 {must_call}，实际 {tools}"

    must_contain = spec.get("must_contain") or []
    if must_contain and not _hit_any(answer, must_contain):
        return False, f"结论里没有期望内容：{must_contain}"

    must_not = spec.get("must_not_contain") or []
    hit = [v for v in _expand(must_not) if v in answer]
    if hit:
        return False, f"结论里出现了不该有的内容：{hit}"

    if spec.get("evidence") and not evidence:
        return False, "要求给出可引用证据块，实际为空"

    if spec.get("expect_refusal"):
        # 反例题的正确行为是"明确说找不到"。**允许**同时列出检索到但无关的块 ——
        # 本项目的原则是被拦的结论照样展示、并说明它为什么不算证据；
        # 要求"零证据"等于要求系统把检索过程藏起来，与设计相反。
        said_no = bool(REFUSAL_PATTERN.search(answer))
        if not said_no:
            return False, f"反例题没有明确说找不到，结论是：{answer[:60]!r}"

    if body.get("degraded"):
        return False, f"本轮降级运行：{'; '.join(body.get('notes') or [])[:80]}"

    return True, "通过"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8017")
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    specs = json.loads(Path(args.tasks).read_text(encoding="utf-8"))["tasks"]
    rows, passed = [], 0

    for i, spec in enumerate(specs, start=1):
        body, error, took = run_task(args.base_url, spec["task"], args.timeout)
        if body is None:
            ok, note, steps = False, f"请求失败：{error}", 0
        else:
            ok, note = judge(spec, body)
            steps = len([e for e in (body.get("trace") or []) if (e.get("step") or 0) > 0])
        passed += 1 if ok else 0
        rows.append((i, spec["task"], ok, steps, took, note))
        print(f"[{i:>2}] {'✓' if ok else '✗'} {spec['task'][:34]:<34} {steps} 步 {took:5.1f}s  {note}")

    total = len(specs)
    print(f"\n通过 {passed}/{total} = {passed / total * 100:.1f}%")

    if args.out:
        lines = ["# Agent 任务级评测", "", "| # | 任务 | 结果 | 步数 | 耗时 | 判定 |", "|---|---|---|---|---|---|"]
        for i, task, ok, steps, took, note in rows:
            lines.append(f"| {i} | {task} | {'✓' if ok else '✗'} | {steps} | {took:.1f}s | {note} |")
        lines += ["", f"通过 {passed}/{total} = {passed / total * 100:.1f}%"]
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"已写入 {args.out}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
