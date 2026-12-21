#!/usr/bin/env python3
"""一键重跑五类评测：检索、端到端 QA、Agent、多跳、综述去重。

用法（仓库根目录）：

    apps/api/.venv/Scripts/python.exe scripts/run_evals.py --help
    apps/api/.venv/Scripts/python.exe scripts/run_evals.py
    apps/api/.venv/Scripts/python.exe scripts/run_evals.py --server http://127.0.0.1:8017
    apps/api/.venv/Scripts/python.exe scripts/run_evals.py --skip-review

说明：
- 脚本只使用标准库；子进程默认用 `apps/api/.venv` 的 Python，找不到时退回当前解释器。
- 检索评测 `eval_retrieval.py` 是本地评测，不依赖线上服务；前置条件是仓库内有
  `pdf/1706.03762v7.pdf`、`data/eval_expansions.json`（冻结的检索词扩展缓存）以及
  apps/api 的依赖。缺少缓存时脚本会现场调用模型，耗时和费用都会增加。
- 其余四类评测请求 `--server`（默认线上 `http://43.142.244.119`）。运行前先检查
  `/api/health`；健康检查不通过时跳过线上评测并返回非 0。
- 任一类评测失败（退出码非 0）时整体退出码为 1；其余类别继续运行并如实汇总。
- 结果写入 `build/`：QA 同时写 Markdown 与 JSON，其他类别写各自结果文件，
  过程日志统一放在 `build/eval-logs/`（检索评测日志直接作为结果文件）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVER = "http://43.142.244.119"
DEFAULT_OUT_DIR = ROOT / "build"


def _venv_python() -> str:
    candidates = [
        ROOT / "apps" / "api" / ".venv" / "Scripts" / "python.exe",
        ROOT / "apps" / "api" / ".venv" / "bin" / "python",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return sys.executable


def _check_health(server: str) -> tuple[bool, str]:
    url = f"{server.rstrip('/')}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            return False, f"健康检查返回 ok={body.get('ok')!r}"
        return True, json.dumps(body, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _run(argv: list[str], log_path: Path, timeout: int) -> tuple[int, str, float]:
    """运行子进程并实时回显；返回 (退出码, 全部输出, 耗时秒)。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [_venv_python(), "-u", *argv]
    print(f"$ {' '.join(cmd)}", flush=True)
    started = time.perf_counter()
    chunks: list[str] = []
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                chunks.append(line)
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            msg = f"\n[run_evals] 超时（{timeout}s），已终止子进程\n"
            sys.stdout.write(msg)
            log.write(msg)
            chunks.append(msg)
            code = 124
    return code, "".join(chunks), time.perf_counter() - started


def _parse_progress(text: str) -> tuple[int, int, str] | None:
    matches = re.findall(r"通过\s*(\d+)/(\d+)\s*=\s*([\d.]+%)", text)
    if not matches:
        return None
    passed, total, pct = matches[-1]
    return int(passed), int(total), pct


def _fmt_pct(part: int, whole: int) -> str:
    return f"{part / whole * 100:.1f}%" if whole else "—"


def run_retrieval(out_dir: Path, timeout: int) -> dict:
    out_path = out_dir / "eval-retrieval.txt"
    script = ROOT / "scripts" / "eval_retrieval.py"
    pdf = ROOT / "pdf" / "1706.03762v7.pdf"
    cache = ROOT / "data" / "eval_expansions.json"
    if not pdf.exists():
        return {
            "name": "检索",
            "ok": False,
            "summary": f"缺少前置文件 {pdf.relative_to(ROOT)}",
            "outputs": [],
        }
    if not cache.exists():
        print(f"[run_evals] 提示：{cache.relative_to(ROOT)} 不存在，将现场调用模型扩展检索词。", flush=True)
    code, text, took = _run([str(script)], out_path, timeout)
    m1 = re.search(r"Hit@1\s*=\s*(\d+)/(\d+)\s*=\s*([\d.]+%)", text)
    m3 = re.search(r"Hit@3\s*=\s*(\d+)/(\d+)\s*=\s*([\d.]+%)", text)
    if m1 and m3:
        summary = f"Hit@1 {m1.group(1)}/{m1.group(2)} = {m1.group(3)}；Hit@3 {m3.group(1)}/{m3.group(2)} = {m3.group(3)}；耗时 {took:.1f}s"
        ok = code == 0
    else:
        summary = f"未解析到 Hit@1/Hit@3（退出码 {code}）；耗时 {took:.1f}s"
        ok = False
    return {"name": "检索", "ok": ok, "summary": summary, "outputs": [out_path]}


def run_qa(server: str, out_dir: Path, timeout: int) -> dict:
    out_md = out_dir / "eval-qa-expanded.md"
    out_json = out_dir / "eval-qa-expanded.json"
    log_path = out_dir / "eval-logs" / "eval-qa.log"
    script = ROOT / "scripts" / "eval_qa.py"
    code, _text, took = _run(
        [
            str(script),
            "--base-url",
            server,
            "--out",
            str(out_md),
            "--json",
            str(out_json),
        ],
        log_path,
        timeout,
    )
    outputs = [out_md, out_json] if out_md.exists() and out_json.exists() else [log_path]
    if not out_json.exists():
        return {
            "name": "QA",
            "ok": False,
            "summary": f"未生成结果 JSON（退出码 {code}）；耗时 {took:.1f}s",
            "outputs": outputs,
        }
    results = json.loads(out_json.read_text(encoding="utf-8"))
    passed = sum(1 for r in results if r.get("ok"))
    total = len(results)
    answered = [r for r in results if r.get("expect") == "answer"]
    refused = [r for r in results if r.get("expect") == "refuse"]
    ans_ok = sum(1 for r in answered if r.get("ok"))
    ref_ok = sum(1 for r in refused if r.get("ok"))
    anchors = [a for r in results for a in (r.get("anchors") or [])]
    verified = sum(1 for a in anchors if a.get("verified"))
    durations = sorted(r.get("took_ms") or 0 for r in results if not r.get("error"))
    median = int(statistics.median(durations)) if durations else 0
    summary = (
        f"通过 {passed}/{total} = {_fmt_pct(passed, total)}；"
        f"答 {ans_ok}/{len(answered)}，拒 {ref_ok}/{len(refused)}；"
        f"引用核验 {verified}/{len(anchors)}；单题中位 {median} ms；总耗时 {took:.1f}s"
    )
    return {
        "name": "QA",
        "ok": code == 0 and passed == total,
        "summary": summary,
        "outputs": outputs,
    }


def run_agent(server: str, out_dir: Path, timeout: int) -> dict:
    out_md = out_dir / "eval-agent-expanded.md"
    log_path = out_dir / "eval-logs" / "eval-agent.log"
    script = ROOT / "scripts" / "eval_agent.py"
    code, text, took = _run(
        [str(script), "--base-url", server, "--out", str(out_md)],
        log_path,
        timeout,
    )
    parsed = _parse_progress(text)
    if parsed:
        passed, total, pct = parsed
        summary = f"通过 {passed}/{total} = {pct}；耗时 {took:.1f}s"
        ok = code == 0 and passed == total
    else:
        summary = f"未解析到通过率（退出码 {code}）；耗时 {took:.1f}s"
        ok = False
    outputs = [out_md] if out_md.exists() else [log_path]
    return {"name": "Agent", "ok": ok, "summary": summary, "outputs": outputs}


def run_multihop(server: str, out_dir: Path, timeout: int) -> dict:
    out_md = out_dir / "eval-multihop-expanded.md"
    log_path = out_dir / "eval-logs" / "eval-multihop.log"
    script = ROOT / "scripts" / "eval_multihop.py"
    code, text, took = _run(
        [str(script), "--base-url", server, "--out", str(out_md)],
        log_path,
        timeout,
    )
    parsed = _parse_progress(text)
    if parsed:
        passed, total, pct = parsed
        summary = f"通过 {passed}/{total} = {pct}；耗时 {took:.1f}s"
        ok = code == 0 and passed == total
    else:
        summary = f"未解析到通过率（退出码 {code}）；耗时 {took:.1f}s"
        ok = False
    outputs = [out_md] if out_md.exists() else [log_path]
    return {"name": "多跳", "ok": ok, "summary": summary, "outputs": outputs}


def run_review(server: str, out_dir: Path, timeout: int) -> dict:
    out_json = out_dir / "eval-review-dedupe-expanded.json"
    log_path = out_dir / "eval-logs" / "eval-review.log"
    script = ROOT / "scripts" / "eval_review_dedupe.py"
    code, _text, took = _run(
        [str(script), "--server", server, "--out", str(out_json)],
        log_path,
        timeout,
    )
    if not out_json.exists():
        return {
            "name": "综述去重",
            "ok": False,
            "summary": f"未生成结果 JSON（退出码 {code}）；耗时 {took:.1f}s",
            "outputs": [log_path],
        }
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    unit = payload.get("unit_dedupe") or {}
    live_ok = summary.get("http_200") == summary.get("runs") and summary.get("runs", 0) > 0
    unit_ok = unit.get("passed") == unit.get("total")
    text_summary = (
        f"线上 200={summary.get('http_200')}/{summary.get('runs')}，"
        f"降级={summary.get('degraded')}，future {summary.get('future_total')} 条，"
        f"merged>1 {summary.get('merged_gt1_entries')} 条；"
        f"确定性对照 {unit.get('passed')}/{unit.get('total')}；总耗时 {took:.1f}s"
    )
    return {
        "name": "综述去重",
        "ok": code == 0 and live_ok and unit_ok,
        "summary": text_summary,
        "outputs": [out_json],
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(
        description="一键重跑检索、QA、Agent、多跳、综述去重五类评测",
    )
    parser.add_argument("--server", default=DEFAULT_SERVER, help="线上服务地址")
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="结果输出目录（默认 build/）",
    )
    parser.add_argument("--skip-retrieval", action="store_true", help="跳过本地检索评测")
    parser.add_argument("--skip-qa", action="store_true", help="跳过端到端 QA 评测")
    parser.add_argument("--skip-agent", action="store_true", help="跳过 Agent 任务评测")
    parser.add_argument("--skip-multihop", action="store_true", help="跳过多跳评测")
    parser.add_argument("--skip-review", action="store_true", help="跳过综述去重评测")
    parser.add_argument(
        "--skip-health", action="store_true", help="跳过线上健康检查"
    )
    parser.add_argument(
        "--step-timeout",
        type=int,
        default=1800,
        help="单个评测脚本的最长运行时间（秒，默认 1800）",
    )
    args = parser.parse_args()

    server = args.server.rstrip("/")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    online_steps = [
        ("qa", args.skip_qa),
        ("agent", args.skip_agent),
        ("multihop", args.skip_multihop),
        ("review", args.skip_review),
    ]
    need_online = any(not skipped for _name, skipped in online_steps)
    online_ready = True
    health_text = ""
    if need_online and not args.skip_health:
        print(f"=== 健康检查：{server}/api/health ===", flush=True)
        online_ready, health_text = _check_health(server)
        print(f"{'正常' if online_ready else '异常'}：{health_text}", flush=True)
        print(flush=True)

    results: list[dict] = []

    if not args.skip_retrieval:
        print("=== [1/5] 检索评测（本地）===", flush=True)
        results.append(run_retrieval(out_dir, args.step_timeout))
        print(flush=True)

    online_plan = [
        ("qa", args.skip_qa, "[2/5] 端到端 QA", run_qa),
        ("agent", args.skip_agent, "[3/5] Agent 任务", run_agent),
        ("multihop", args.skip_multihop, "[4/5] 长文档多跳", run_multihop),
        ("review", args.skip_review, "[5/5] 综述去重", run_review),
    ]
    for name, skipped, title, runner in online_plan:
        if skipped:
            continue
        print(f"=== {title} ===", flush=True)
        if not online_ready and not args.skip_health:
            results.append(
                {
                    "name": name,
                    "ok": False,
                    "summary": f"健康检查失败，未运行：{health_text}",
                    "outputs": [],
                }
            )
            print(f"健康检查失败，跳过：{health_text}", flush=True)
            print(flush=True)
            continue
        results.append(runner(server, out_dir, args.step_timeout))
        print(flush=True)

    print("=== 汇总 ===", flush=True)
    for row in results:
        mark = "通过" if row["ok"] else "失败"
        print(f"- {row['name']}：{mark} —— {row['summary']}", flush=True)
        for path in row["outputs"]:
            print(f"  输出：{path}", flush=True)

    failed = [row for row in results if not row["ok"]]
    if not results:
        print("没有运行任何评测。", flush=True)
        return 1
    print(f"\n完成：{len(results) - len(failed)}/{len(results)} 类通过。", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
