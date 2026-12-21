"""重复采样评测：同一套题跑 N 轮，区分“稳定通过”与“偶发通过/失败”。

为什么要单独采样：E-070 里多跳 Q47、Agent 任务 9 在单轮与复跑之间结果不同，
单轮通过率无法回答模型输出是否稳定。本脚本对 QA 52 题、Agent 12 任务、多跳 11 题
重复运行指定轮数，统计每轮通过数、均值、最小/最大、标准差，以及逐题通过轮数
与不稳定题清单，结果写入 `build/eval-repeat.json` 与 `build/eval-repeat.md`。

判分口径：
- QA：复用 `eval_qa.py` 的逐题判据与独立 PDF 锚点核验（当前解释器装有 pymupdf 时）；
  pymupdf 不可用时退回接口自报 `exact`，并在输出中标注 `anchor_mode=server_exact`。
- Agent：复用 `eval_agent.py` 的 `judge()`。
- 多跳：复用 `eval_multihop.py` 的 `judge()`（含修复后的章节路径解析）。
- 429：按 `Retry-After` 退避重试（最多 `--max-retries` 次）；其他 HTTP 错误与超时
  如实记为失败，不自动重试。

用法（仓库根目录，建议使用 API 虚拟环境以启用 PDF 锚点核验）：

    apps/api/.venv/Scripts/python.exe scripts/eval_repeat.py --rounds 3
    apps/api/.venv/Scripts/python.exe scripts/eval_repeat.py --types qa,multihop --rounds 3
    apps/api/.venv/Scripts/python.exe scripts/eval_repeat.py --agent-rounds 2

说明：一轮含 QA 52 题、Agent 12 任务、多跳 11 题，实测约 3-4 分钟；3 轮全套约
10 分钟以上。可按类型覆盖轮数（`--qa-rounds` / `--agent-rounds` /
`--multihop-rounds`），或运行时缩短 `--timeout`/减少 `--types`。
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_agent  # noqa: E402
import eval_multihop  # noqa: E402

try:  # eval_qa 顶层依赖 pymupdf；没有时退回接口自报核验
    import eval_qa as _qa_eval  # noqa: E402
    _QA_IMPORT_ERROR = ""
except Exception as _exc:  # noqa: BLE001
    _qa_eval = None
    _QA_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"

DEFAULT_SERVER = "http://43.142.244.119"
DEFAULT_QA_SPEC = SCRIPTS / "eval_questions.json"
DEFAULT_AGENT_SPEC = SCRIPTS / "agent_tasks.json"
DEFAULT_MULTIHOP_SPEC = SCRIPTS / "multihop_tasks.json"
DEFAULT_OUT_JSON = ROOT / "build" / "eval-repeat.json"
DEFAULT_OUT_MD = ROOT / "build" / "eval-repeat.md"
DEFAULT_CACHE = ROOT / "build" / "eval-cache"

TYPE_LABELS = {"qa": "QA", "agent": "Agent", "multihop": "多跳"}


def _log(message: str) -> None:
    print(message, flush=True)


def _request_json(
    method: str,
    url: str,
    payload: dict | None,
    *,
    timeout: float,
    max_retries: int = 3,
) -> tuple[int, dict | None, float, str]:
    """发 JSON 请求；429 按 Retry-After 退避，其他错误直接返回说明。"""
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    started = time.perf_counter()
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read()
                elapsed = time.perf_counter() - started
                return resp.status, json.loads(raw.decode("utf-8")), elapsed, ""
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries:
                raw_wait = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait = float(raw_wait) if raw_wait else 5.0 * (attempt + 1)
                except ValueError:
                    wait = 5.0 * (attempt + 1)
                wait = max(1.0, min(wait, 120.0))
                _log(f"    撞上限流（429），等待 {wait:.0f} 秒后重试（第 {attempt + 1}/{max_retries} 次）")
                time.sleep(wait)
                continue
            try:
                snippet = exc.read()[:400].decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                snippet = ""
            return (
                exc.code,
                None,
                time.perf_counter() - started,
                f"HTTP {exc.code}: {snippet}",
            )
        except Exception as exc:  # noqa: BLE001 —— 单题失败要记录，不能中断整轮
            return (
                0,
                None,
                time.perf_counter() - started,
                f"{type(exc).__name__}: {exc}",
            )
    return 0, None, time.perf_counter() - started, "429 重试次数耗尽"


def _get_json(url: str, *, timeout: float = 60.0) -> tuple[dict | list | None, str]:
    status, body, _elapsed, error = _request_json("GET", url, None, timeout=timeout, max_retries=0)
    if body is None:
        return None, error or f"HTTP {status}"
    return body, ""


def _download_bytes(url: str, *, timeout: float = 120.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def _pick_arxiv_papers(papers: list[dict]) -> dict[str, dict]:
    """与 eval_qa.Library 相同的版本选择：非扫描件优先，再取较新版本。"""
    picked: dict[str, tuple[tuple[int, int], dict]] = {}
    for paper in papers:
        key = paper.get("arxiv_id") or ""
        if not key:
            continue
        rank = (0 if paper.get("scanned") else 1, int(paper.get("arxiv_version") or 0))
        if key not in picked or rank > picked[key][0]:
            picked[key] = (rank, paper)
    return {key: paper for key, (_rank, paper) in picked.items()}


def _flatten(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _judge_qa_light(item: dict, body: dict) -> tuple[bool, str, int, int]:
    """pymupdf 不可用时的 QA 判分：结构同 eval_qa.judge，锚点采用接口自报 exact。"""
    claims = body.get("claims") or []
    supported = [c for c in claims if c.get("status") == "supported"]
    anchors = [a for c in claims for a in (c.get("anchors") or [])]
    verified = sum(1 for a in anchors if a.get("exact"))
    if item.get("expect") == "answer":
        if not supported:
            return False, "该答却没给出可溯源结论", verified, len(anchors)
        text = _flatten(" ".join(c.get("text", "") for c in supported))
        missing = []
        for entry in item.get("must_contain") or []:
            forms = [_flatten(x) for x in entry.split("|") if x.strip()]
            if forms and not any(f in text for f in forms):
                missing.append(entry)
        if missing:
            return False, "结论里缺少关键词：" + "、".join(missing), verified, len(anchors)
        bad = [a for a in anchors if not a.get("exact")]
        if bad:
            return (
                False,
                f"{len(bad)} 条引用未通过核验（接口自报 exact）",
                verified,
                len(anchors),
            )
        return True, f"{len(supported)} 条结论，{len(anchors)} 条引用通过接口自报核验", verified, len(anchors)
    if supported:
        return False, f"库里没有答案却给了 {len(supported)} 条可溯源结论", verified, len(anchors)
    return True, "证据不足，未给结论" if claims else "未给出结论", verified, len(anchors)


class QaContext:
    """跨轮复用已下载 PDF 与已打开的文档。"""

    def __init__(self, server: str, cache_dir: Path, timeout: float) -> None:
        self.server = server
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.anchor_mode = "independent_pdf" if _qa_eval is not None else "server_exact"
        self.anchor_note = (
            ""
            if _qa_eval is not None
            else f"pymupdf/eval_qa 不可用（{_QA_IMPORT_ERROR}），锚点按接口自报 exact 统计"
        )
        self._docs: dict[str, object] = {}

    def doc(self, paper_id: str):
        if paper_id in self._docs:
            return self._docs[paper_id]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{paper_id}.pdf"
        if not path.exists():
            path.write_bytes(
                _download_bytes(
                    f"{self.server}/api/papers/{paper_id}/file",
                    timeout=max(self.timeout, 120.0),
                )
            )
        doc = _qa_eval.pymupdf.open(str(path))  # type: ignore[union-attr]
        self._docs[paper_id] = doc
        return doc


def _check_qa_anchors(ctx: QaContext, paper_id: str, anchors: list[dict]):
    if _qa_eval is None:
        return None
    return _qa_eval.check_anchors(ctx.doc(paper_id), anchors)


def run_qa_round(
    server: str,
    spec: dict,
    arxiv_papers: dict[str, dict],
    ctx: QaContext,
    *,
    round_no: int,
    timeout: float,
    max_retries: int,
) -> dict:
    items = list(enumerate(spec["questions"], start=1))
    rows: list[dict] = []
    started = time.perf_counter()
    for idx, item in items:
        row = {
            "index": idx,
            "paper": f"arXiv:{item['paper']}",
            "question": item["question"],
            "expect": item.get("expect", ""),
            "ok": False,
            "why": "",
            "took_ms": 0,
            "error": "",
            "claims": 0,
            "supported": 0,
            "anchors_verified": 0,
            "anchors_total": 0,
        }
        paper = arxiv_papers.get(item["paper"])
        if paper is None:
            row["error"] = f"题单里的 arXiv:{item['paper']} 不在库里"
            row["why"] = row["error"]
            rows.append(row)
            _log(f"[qa r{round_no} {idx:>2}/{len(items)}] 失败 {item['question'][:36]} —— {row['why']}")
            continue
        status, body, elapsed, error = _request_json(
            "POST",
            f"{server}/api/papers/{paper['id']}/qa",
            {"question": item["question"], "mode": "answer"},
            timeout=timeout,
            max_retries=max_retries,
        )
        if body is None:
            row["error"] = error or f"HTTP {status}"
            row["why"] = f"请求失败：{row['error']}"
            rows.append(row)
            _log(f"[qa r{round_no} {idx:>2}/{len(items)}] 失败 {item['question'][:36]} —— {row['why'][:80]}")
            continue
        row["took_ms"] = int(body.get("took_ms") or int(elapsed * 1000))
        claims = body.get("claims") or []
        supported = [c for c in claims if c.get("status") == "supported"]
        row["claims"] = len(claims)
        row["supported"] = len(supported)
        anchors = [a for c in claims for a in (c.get("anchors") or [])]
        if _qa_eval is not None:
            try:
                checks = _check_qa_anchors(ctx, paper["id"], anchors)
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"PDF 核验失败：{type(exc).__name__}: {exc}"
                row["why"] = row["error"]
                rows.append(row)
                _log(f"[qa r{round_no} {idx:>2}/{len(items)}] 失败 {item['question'][:36]} —— {row['why'][:80]}")
                continue
            result = _qa_eval.Result(
                index=idx,
                paper=row["paper"],
                question=item["question"],
                expect=item.get("expect", ""),
                ok=False,
                why="",
            )
            result.keywords = item.get("must_contain") or []
            result.claims = len(claims)
            result.supported = len(supported)
            result.took_ms = row["took_ms"]
            result.anchors = checks
            _qa_eval.judge(result, body)
            row["ok"] = bool(result.ok)
            row["why"] = result.why
            row["anchors_total"] = len(result.anchors)
            row["anchors_verified"] = sum(1 for a in result.anchors if a.verified)
        else:
            ok, why, verified, total = _judge_qa_light(item, body)
            row["ok"] = ok
            row["why"] = why
            row["anchors_total"] = total
            row["anchors_verified"] = verified
        rows.append(row)
        mark = "通过" if row["ok"] else "失败"
        _log(
            f"[qa r{round_no} {idx:>2}/{len(items)}] {mark} {item['question'][:36]} —— {row['why'][:70]}"
        )
    passed = sum(1 for r in rows if r["ok"])
    return {
        "round": round_no,
        "passed": passed,
        "total": len(rows),
        "rate": round(passed / len(rows), 4) if rows else 0.0,
        "errors": sum(1 for r in rows if r["error"]),
        "duration_sec": round(time.perf_counter() - started, 2),
        "results": rows,
    }


def run_agent_round(
    server: str,
    spec: dict,
    *,
    round_no: int,
    timeout: float,
    max_retries: int,
) -> dict:
    specs = spec["tasks"]
    rows: list[dict] = []
    started = time.perf_counter()
    for idx, item in enumerate(specs, start=1):
        row = {
            "index": idx,
            "task": item["task"],
            "ok": False,
            "why": "",
            "steps": 0,
            "took_sec": 0.0,
            "error": "",
        }
        status, body, elapsed, error = _request_json(
            "POST",
            f"{server}/api/agent/run",
            {"task": item["task"]},
            timeout=timeout,
            max_retries=max_retries,
        )
        row["took_sec"] = round(elapsed, 2)
        if body is None:
            row["error"] = error or f"HTTP {status}"
            row["why"] = f"请求失败：{row['error']}"
        else:
            ok, note = eval_agent.judge(item, body)
            row["ok"] = bool(ok)
            row["why"] = note
            row["steps"] = len(
                [e for e in (body.get("trace") or []) if (e.get("step") or 0) > 0]
            )
            row["degraded"] = bool(body.get("degraded"))
        rows.append(row)
        mark = "通过" if row["ok"] else "失败"
        _log(
            f"[agent r{round_no} {idx:>2}/{len(specs)}] {mark} {item['task'][:32]} —— {row['why'][:70]}"
        )
    passed = sum(1 for r in rows if r["ok"])
    return {
        "round": round_no,
        "passed": passed,
        "total": len(rows),
        "rate": round(passed / len(rows), 4) if rows else 0.0,
        "errors": sum(1 for r in rows if r["error"]),
        "duration_sec": round(time.perf_counter() - started, 2),
        "results": rows,
    }


def run_multihop_round(
    server: str,
    spec: dict,
    paper_id: str,
    *,
    round_no: int,
    timeout: float,
    max_retries: int,
) -> dict:
    specs = spec["tasks"]
    rows: list[dict] = []
    started = time.perf_counter()
    for idx, item in enumerate(specs, start=1):
        row = {
            "index": idx,
            "question": item["question"],
            "ok": False,
            "why": "",
            "took_sec": 0.0,
            "error": "",
            "chapters": [],
            "evidence": 0,
            "claims": 0,
        }
        status, body, elapsed, error = _request_json(
            "POST",
            f"{server}/api/papers/{paper_id}/qa",
            {"question": item["question"]},
            timeout=timeout,
            max_retries=max_retries,
        )
        row["took_sec"] = round(elapsed, 2)
        if body is None:
            row["error"] = error or f"HTTP {status}"
            row["why"] = f"请求失败：{row['error']}"
        else:
            ok, note = eval_multihop.judge(item, body)
            row["ok"] = bool(ok)
            row["why"] = note
            evidence = body.get("evidence") or []
            row["evidence"] = len(evidence)
            row["claims"] = len(body.get("claims") or [])
            row["chapters"] = sorted(
                {
                    c
                    for c in (
                        eval_multihop.chapter_of(e.get("section") or "") for e in evidence
                    )
                    if c is not None
                }
            )
        rows.append(row)
        mark = "通过" if row["ok"] else "失败"
        _log(
            f"[multihop r{round_no} {idx:>2}/{len(specs)}] {mark} {item['question'][:32]} —— {row['why'][:70]}"
        )
    passed = sum(1 for r in rows if r["ok"])
    return {
        "round": round_no,
        "passed": passed,
        "total": len(rows),
        "rate": round(passed / len(rows), 4) if rows else 0.0,
        "errors": sum(1 for r in rows if r["error"]),
        "duration_sec": round(time.perf_counter() - started, 2),
        "results": rows,
    }


def _summarize_type(rounds: list[dict], kind: str) -> dict:
    passed_list = [r["passed"] for r in rounds]
    totals = [r["total"] for r in rounds]
    rates = [r["rate"] for r in rounds]
    # 逐题归并：以题号对齐各轮
    by_index: dict[int, dict] = {}
    for rd in rounds:
        for row in rd["results"]:
            idx = row["index"]
            slot = by_index.setdefault(
                idx,
                {
                    "index": idx,
                    "label": row.get("question") or row.get("task") or "",
                    "paper": row.get("paper", ""),
                    "expect": row.get("expect", ""),
                    "ok_by_round": [],
                    "why_by_round": [],
                },
            )
            slot["ok_by_round"].append(bool(row["ok"]))
            slot["why_by_round"].append(row.get("why", ""))
    items = []
    for idx in sorted(by_index):
        slot = by_index[idx]
        passed_in = sum(slot["ok_by_round"])
        total_rounds = len(slot["ok_by_round"])
        slot["passed_in"] = passed_in
        slot["rounds"] = total_rounds
        slot["unstable"] = 0 < passed_in < total_rounds
        slot["always_fail"] = passed_in == 0
        slot["always_pass"] = passed_in == total_rounds
        items.append(slot)
    unstable = [
        {
            "index": it["index"],
            "label": it["label"],
            "paper": it["paper"],
            "passed_in": it["passed_in"],
            "rounds": it["rounds"],
            "ok_by_round": it["ok_by_round"],
            "why_by_round": it["why_by_round"],
        }
        for it in items
        if it["unstable"]
    ]
    always_fail = [
        {
            "index": it["index"],
            "label": it["label"],
            "paper": it["paper"],
            "passed_in": it["passed_in"],
            "rounds": it["rounds"],
            "ok_by_round": it["ok_by_round"],
            "why_by_round": it["why_by_round"],
        }
        for it in items
        if it["always_fail"]
    ]
    mean = statistics.mean(passed_list) if passed_list else 0.0
    std = statistics.pstdev(passed_list) if len(passed_list) > 1 else 0.0
    return {
        "kind": kind,
        "rounds": len(rounds),
        "passed_by_round": passed_list,
        "rate_by_round": rates,
        "mean_passed": round(mean, 3),
        "mean_rate": round(statistics.mean(rates), 4) if rates else 0.0,
        "min_passed": min(passed_list) if passed_list else 0,
        "max_passed": max(passed_list) if passed_list else 0,
        "spread": (max(passed_list) - min(passed_list)) if passed_list else 0,
        "stddev_passed": round(std, 3),
        "total_by_round": totals,
        "unstable_count": len(unstable),
        "always_fail_count": len(always_fail),
        "unstable": unstable,
        "always_fail": always_fail,
        "items": items,
    }


def _render_markdown(payload: dict) -> str:
    lines: list[str] = ["# 评测重复采样", ""]
    lines += [
        "## 环境",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 服务器 | `{payload['server']}` |",
        f"| 生成时间（UTC） | {payload['generated_at']} |",
        f"| 健康检查 | {payload.get('health_text', '')} |",
        f"| 本地 HEAD（仅作参照） | `{payload.get('local_head', '')}` |",
        f"| 每类轮数 | {json.dumps(payload['rounds_by_type'], ensure_ascii=False)} |",
        f"| QA 锚点核验 | {payload['judge']['qa_anchor_mode']}"
        + (f"（{payload['judge']['qa_anchor_note']}）" if payload["judge"].get("qa_anchor_note") else "")
        + " |",
        "| 多跳判分 | 复用 `eval_multihop.judge()`，章节路径解析兼容 `章标题 › 7.5 小节` |",
        "",
    ]
    for kind in payload["type_order"]:
        data = payload["types"][kind]
        summary = data["summary"]
        label = TYPE_LABELS.get(kind, kind)
        lines += [f"## {label}", "", "### 各轮通过数", "", "| 轮次 | 通过 | 通过率 | 请求失败 | 耗时 |", "|---|---|---|---|---|"]
        for rd in data["rounds"]:
            lines.append(
                f"| {rd['round']} | {rd['passed']}/{rd['total']} | {rd['rate'] * 100:.1f}% | "
                f"{rd['errors']} | {rd['duration_sec']:.1f}s |"
            )
        rates = ", ".join(f"{r * 100:.1f}%" for r in summary["rate_by_round"])
        lines += [
            "",
            "### 统计",
            "",
            "| 轮数 | 每轮通过数 | 均值 | 最小 | 最大 | 极差 | 标准差 | 不稳定题 | 始终失败 |",
            "|---|---|---|---|---|---|---|---|---|",
            f"| {summary['rounds']} | {summary['passed_by_round']} | {summary['mean_passed']:.2f} | "
            f"{summary['min_passed']} | {summary['max_passed']} | {summary['spread']} | "
            f"{summary['stddev_passed']:.2f} | {summary['unstable_count']} | {summary['always_fail_count']} |",
            "",
            f"每轮通过率：{rates}；均值 {summary['mean_rate'] * 100:.1f}%。",
            "",
        ]
        if summary["unstable"]:
            lines += [
                "### 不稳定题",
                "",
                "| # | 题目 | 通过轮数 | 各轮结果 | 失败说明 |",
                "|---|---|---|---|---|",
            ]
            for it in summary["unstable"]:
                flags = " / ".join("通过" if x else "失败" for x in it["ok_by_round"])
                why = "；".join(
                    f"r{i + 1}: {w}" for i, (ok, w) in enumerate(zip(it["ok_by_round"], it["why_by_round"])) if not ok
                )
                label_text = it["label"].replace("|", "\\|")
                lines.append(
                    f"| {it['index']} | {label_text} | {it['passed_in']}/{it['rounds']} | {flags} | {why.replace('|', '\\|')} |"
                )
            lines.append("")
        else:
            lines += ["### 不稳定题", "", "无（各题在所有轮次结果一致）。", ""]
        if summary["always_fail"]:
            lines += [
                "### 始终失败",
                "",
                "| # | 题目 | 各轮结果 | 说明 |",
                "|---|---|---|---|",
            ]
            for it in summary["always_fail"]:
                why = "；".join(
                    f"r{i + 1}: {w}" for i, w in enumerate(it["why_by_round"])
                )
                label_text = it["label"].replace("|", "\\|")
                lines.append(
                    f"| {it['index']} | {label_text} | {it['rounds']}/{it['rounds']} 失败 | {why.replace('|', '\\|')} |"
                )
            lines.append("")
        lines.append("逐题完整通过轮次见 JSON 的 `types.%s.items`。" % kind)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _local_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description="重复采样评测（QA / Agent / 多跳）")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="线上服务地址")
    parser.add_argument("--rounds", type=int, default=3, help="默认轮数（默认 3）")
    parser.add_argument(
        "--types",
        default="qa,agent,multihop",
        help="评测类型，逗号分隔：qa,agent,multihop 或 all（默认全部）",
    )
    parser.add_argument("--qa-rounds", type=int, default=0, help="覆盖 QA 轮数")
    parser.add_argument("--agent-rounds", type=int, default=0, help="覆盖 Agent 轮数")
    parser.add_argument("--multihop-rounds", type=int, default=0, help="覆盖多跳轮数")
    parser.add_argument("--timeout", type=float, default=300.0, help="单请求超时秒数（默认 300）")
    parser.add_argument("--max-retries", type=int, default=3, help="429 最大重试次数（默认 3）")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="QA PDF 缓存目录")
    parser.add_argument("--skip-health", action="store_true", help="跳过健康检查")
    args = parser.parse_args()

    if args.rounds < 1:
        _log("--rounds 必须 >= 1")
        return 2
    raw_types = [t.strip().lower() for t in args.types.replace("，", ",").split(",") if t.strip()]
    if "all" in raw_types:
        raw_types = ["qa", "agent", "multihop"]
    unknown = [t for t in raw_types if t not in TYPE_LABELS]
    if unknown:
        _log(f"未知评测类型：{unknown}；可选 qa,agent,multihop")
        return 2
    type_order = [t for t in ("qa", "agent", "multihop") if t in set(raw_types)]
    if not type_order:
        _log("没有选中任何评测类型")
        return 2

    rounds_by_type = {
        "qa": args.qa_rounds or args.rounds,
        "agent": args.agent_rounds or args.rounds,
        "multihop": args.multihop_rounds or args.rounds,
    }
    for kind in type_order:
        if rounds_by_type[kind] < 1:
            _log(f"{kind} 轮数必须 >= 1")
            return 2

    server = args.server.rstrip("/")
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    if not out_json.is_absolute():
        out_json = ROOT / out_json
    if not out_md.is_absolute():
        out_md = ROOT / out_md
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    health_text = "跳过健康检查"
    health_ok = True
    if not args.skip_health:
        health, error = _get_json(f"{server}/api/health", timeout=30.0)
        if not isinstance(health, dict) or not health.get("ok"):
            health_text = error or f"健康检查返回 {health!r}"
            _log(f"健康检查失败：{health_text}")
            return 2
        health_ok = True
        health_text = json.dumps(health, ensure_ascii=False)
        _log(f"健康检查正常：{health_text}")

    papers, error = _get_json(f"{server}/api/papers", timeout=60.0)
    if not isinstance(papers, list):
        _log(f"读取论文列表失败：{error}")
        return 2
    arxiv_papers = _pick_arxiv_papers(papers)

    specs: dict[str, dict] = {}
    if "qa" in type_order:
        specs["qa"] = json.loads(DEFAULT_QA_SPEC.read_text(encoding="utf-8"))
    if "agent" in type_order:
        specs["agent"] = json.loads(DEFAULT_AGENT_SPEC.read_text(encoding="utf-8"))
    if "multihop" in type_order:
        specs["multihop"] = json.loads(DEFAULT_MULTIHOP_SPEC.read_text(encoding="utf-8"))

    multihop_paper_id = ""
    if "multihop" in type_order:
        title = (specs["multihop"].get("paper") or "").lower()
        for paper in papers:
            if title and title in (paper.get("title") or "").lower():
                multihop_paper_id = paper["id"]
                break
        if not multihop_paper_id:
            _log(f"库里没有《{specs['multihop'].get('paper')}》，无法运行多跳评测")
            return 2

    qa_ctx = (
        QaContext(server, cache_dir, args.timeout) if "qa" in type_order else None
    )
    results_by_type: dict[str, dict] = {
        kind: {"rounds": [], "summary": {}} for kind in type_order
    }
    rounds_wall_started = time.perf_counter()
    max_rounds = max(rounds_by_type[kind] for kind in type_order)
    for round_no in range(1, max_rounds + 1):
        for kind in type_order:
            if round_no > rounds_by_type[kind]:
                continue
            label = TYPE_LABELS[kind]
            _log(f"\n=== {label} 第 {round_no}/{rounds_by_type[kind]} 轮 ===")
            if kind == "qa":
                assert qa_ctx is not None
                rd = run_qa_round(
                    server,
                    specs["qa"],
                    arxiv_papers,
                    qa_ctx,
                    round_no=round_no,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            elif kind == "agent":
                rd = run_agent_round(
                    server,
                    specs["agent"],
                    round_no=round_no,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            else:
                rd = run_multihop_round(
                    server,
                    specs["multihop"],
                    multihop_paper_id,
                    round_no=round_no,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            results_by_type[kind]["rounds"].append(rd)

    for kind in type_order:
        results_by_type[kind]["summary"] = _summarize_type(
            results_by_type[kind]["rounds"], kind
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "generated_at": generated_at,
        "server": server,
        "health_text": health_text,
        "health_ok": health_ok,
        "local_head": _local_head(),
        "type_order": type_order,
        "rounds_by_type": {k: rounds_by_type[k] for k in type_order},
        "judge": {
            "qa_anchor_mode": qa_ctx.anchor_mode if qa_ctx else "",
            "qa_anchor_note": qa_ctx.anchor_note if qa_ctx else "",
            "multihop_judge": "eval_multihop.judge（章节路径解析已兼容章标题 › 小节）",
        },
        "total_wall_sec": round(time.perf_counter() - rounds_wall_started, 2),
        "types": results_by_type,
    }
    _write_text(out_json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _write_text(out_md, _render_markdown(payload))

    _log("\n=== 汇总 ===")
    for kind in type_order:
        summary = results_by_type[kind]["summary"]
        label = TYPE_LABELS[kind]
        _log(
            f"- {label}：每轮通过 {summary['passed_by_round']}，均值 {summary['mean_passed']:.2f}，"
            f"最小/最大 {summary['min_passed']}/{summary['max_passed']}，"
            f"不稳定 {summary['unstable_count']}，始终失败 {summary['always_fail_count']}"
        )
    _log(f"已写入 {out_json}")
    _log(f"已写入 {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
