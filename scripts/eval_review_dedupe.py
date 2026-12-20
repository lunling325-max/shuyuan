"""Future Work 去重评测：线上真实调用 + 确定性对照。

为什么要单独一个脚本：`_dedupe_future` 有单测覆盖合并规则，但单测用的是假模型；
文档里需要一组线上真实模型的数字，回答"提示词要求模型先合并、服务端再兜底"这条
链路在真实输入上的表现。同时把构造样例的确定性对照一起跑一遍，避免只有真模型
碰巧没吐重复时无法判断服务端合并逻辑是否可用。

做法分两部分：

1. **线上请求**：对每个主题调用一次 `POST /api/review`，记录 HTTP 状态、耗时、
   `degraded`、`note`、`future` 条数，以及每条 `future` 的
   `idea / status / merged / evidence` 数量；统计 `merged > 1` 的条目数与总条数。
2. **确定性对照**：不调模型，直接导入 `app.rag.review._dedupe_future`，对 4 组
   构造样例（同方向不同说法、共享关键词但方向不同等）检查合并后条数、证据并集、
   `merged` 计数与状态。

用法（仓库根目录，使用 API 的虚拟环境以拿到依赖）：

    apps/api/.venv/Scripts/python.exe scripts/eval_review_dedupe.py

    # 覆盖主题（可空格分隔多个，也可逗号分隔）
    apps/api/.venv/Scripts/python.exe scripts/eval_review_dedupe.py \\
        --server http://43.142.244.119 \\
        --topics "attention mechanism efficiency" "large language model scaling"

结果写入 `build/eval-review-dedupe.json`（可用 `--out` 改路径）。退出码：
线上请求全部 200 且确定性对照全部通过为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.rag.review import (  # noqa: E402
    DEDUPE_CONTAINMENT,
    FutureIdea,
    _dedupe_future,
)

DEFAULT_SERVER = "http://43.142.244.119"
DEFAULT_OUT = ROOT / "build" / "eval-review-dedupe.json"
DEFAULT_MAX_PAPERS = 4
DEFAULT_TIMEOUT = 180

DEFAULT_TOPICS = [
    "attention mechanism efficiency",
    "large language model scaling",
    "sparse attention long context",
]

MAX_RETRY_ON_429 = 3


def _post_json(
    url: str, payload: dict, timeout: float
) -> tuple[int, dict | None, float, str]:
    """发 POST 请求，返回 (HTTP 状态, JSON 体或 None, 耗时秒, 错误说明)。

    撞上限流（429）时按 `Retry-After` 等待后重试，与 `scripts/eval_qa.py` 的口径一致；
    耗时从第一次尝试前开始计，包含等待时间，方便看出限流带来的影响。
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    started = time.perf_counter()
    for attempt in range(MAX_RETRY_ON_429 + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read()
                elapsed = time.perf_counter() - started
                return resp.status, json.loads(raw.decode("utf-8")), elapsed, ""
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < MAX_RETRY_ON_429:
                wait = float(exc.headers.get("Retry-After") or 5)
                print(
                    f"    撞上限流，等 {wait:.0f} 秒（第 {attempt + 1} 次）",
                    flush=True,
                )
                time.sleep(wait)
                continue
            snippet = exc.read()[:400].decode("utf-8", "replace")
            return exc.code, None, time.perf_counter() - started, f"HTTP {exc.code}: {snippet}"
        except Exception as exc:  # noqa: BLE001 —— 单题失败要记录，不能中断整轮
            return 0, None, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"
    return 0, None, time.perf_counter() - started, "请求重试次数耗尽"


def _summarize_live(topic: str, status: int, body: dict | None, elapsed: float, error: str) -> dict:
    """把一次 /api/review 响应整理成落盘结构。"""
    if body is None:
        return {
            "topic": topic,
            "http_status": status,
            "elapsed_sec": round(elapsed, 3),
            "error": error,
            "degraded": None,
            "note": "",
            "paper_count": 0,
            "papers": [],
            "future_count": 0,
            "merged_gt1_count": 0,
            "future": [],
        }

    papers = body.get("papers") or []
    future = body.get("future") or []
    items = [
        {
            "idea": item.get("idea", ""),
            "status": item.get("status", ""),
            "merged": item.get("merged", 1),
            "evidence_count": len(item.get("evidence") or []),
            "evidence": list(item.get("evidence") or []),
            "why": item.get("why", ""),
        }
        for item in future
    ]
    return {
        "topic": topic,
        "http_status": status,
        "elapsed_sec": round(elapsed, 3),
        "error": error,
        "degraded": bool(body.get("degraded")),
        "note": body.get("note", ""),
        "paper_count": len(papers),
        "papers": [
            {"id": p.get("id", ""), "title": p.get("title", ""), "year": p.get("year", "")}
            for p in papers
        ],
        "future_count": len(items),
        "merged_gt1_count": sum(1 for item in items if (item["merged"] or 1) > 1),
        "future": items,
    }


def _unit_cases() -> list[dict]:
    """构造确定性对照样例：同方向不同说法应合并，不同方向应保留。"""
    return [
        {
            "name": "中文·同方向不同说法 + 一条无关方向",
            "description": "两条近重复条目合并，证据取并集，任一 open 即 open；无关方向保留",
            "input": [
                {
                    "idea": "探索长上下文稀疏注意力的高效实现",
                    "status": "open",
                    "evidence": [1],
                    "why": "长文本成本高",
                },
                {
                    "idea": "探索长上下文稀疏注意力的高效实现方法",
                    "status": "solved",
                    "evidence": [2, 1],
                    "why": "已有后续工作",
                },
                {
                    "idea": "研究低资源语言的分词器",
                    "status": "open",
                    "evidence": [3],
                    "why": "词表覆盖不足",
                },
            ],
            "expect": [
                {"merged": 2, "evidence": [1, 2], "status": "open"},
                {"merged": 1, "evidence": [3], "status": "open"},
            ],
        },
        {
            "name": "英文·同方向措辞微调",
            "description": "同一方向补了限定词，应合并为一条",
            "input": [
                {
                    "idea": "Efficient sparse attention for long-context inference",
                    "status": "open",
                    "evidence": [4],
                    "why": "KV cache grows with context",
                },
                {
                    "idea": "Efficient sparse attention for long-context inference in LLMs",
                    "status": "solved",
                    "evidence": [5],
                    "why": "Follow-up work covers this",
                },
            ],
            "expect": [
                {"merged": 2, "evidence": [4, 5], "status": "open"},
            ],
        },
        {
            "name": "中文·共享关键词但方向不同",
            "description": "两条都含「稀疏注意力」，但一个讲效率、一个讲分词，应保留两条",
            "input": [
                {
                    "idea": "稀疏注意力降低长文本的计算开销",
                    "status": "open",
                    "evidence": [6],
                    "why": "计算复杂度随长度平方增长",
                },
                {
                    "idea": "稀疏注意力改善低资源语言的分词",
                    "status": "open",
                    "evidence": [7],
                    "why": "词表外词需要更好切分",
                },
            ],
            "expect": [
                {"merged": 1, "evidence": [6], "status": "open"},
                {"merged": 1, "evidence": [7], "status": "open"},
            ],
        },
        {
            "name": "英文·方向互不相关",
            "description": "三条方向不同，全部保留",
            "input": [
                {
                    "idea": "Pruning transformer layers for faster inference",
                    "status": "open",
                    "evidence": [8],
                    "why": "",
                },
                {
                    "idea": "Quantizing large language models to four bits",
                    "status": "solved",
                    "evidence": [9],
                    "why": "",
                },
                {
                    "idea": "Reinforcement learning from human feedback for instruction following",
                    "status": "open",
                    "evidence": [10],
                    "why": "",
                },
            ],
            "expect": [
                {"merged": 1, "evidence": [8], "status": "open"},
                {"merged": 1, "evidence": [9], "status": "solved"},
                {"merged": 1, "evidence": [10], "status": "open"},
            ],
        },
    ]


def run_unit_dedupe() -> dict:
    """用构造样例跑 `_dedupe_future`，检查条数、证据并集、merged 与状态。"""
    cases_out: list[dict] = []
    for case in _unit_cases():
        raw_input = case["input"]
        ideas = [FutureIdea(**dict(item)) for item in raw_input]
        merged = _dedupe_future(ideas)
        output = [
            {
                "idea": item.idea,
                "status": item.status,
                "merged": item.merged,
                "evidence": list(item.evidence),
                "why": item.why,
            }
            for item in merged
        ]
        expect = case["expect"]
        mismatches: list[str] = []
        if len(output) != len(expect):
            mismatches.append(
                f"条数 {len(output)} != 期望 {len(expect)}"
            )
        for i, want in enumerate(expect):
            if i >= len(output):
                break
            got = output[i]
            for field in ("merged", "evidence", "status"):
                if got[field] != want[field]:
                    mismatches.append(
                        f"第 {i + 1} 条 {field}={got[field]!r} != 期望 {want[field]!r}"
                    )
        cases_out.append(
            {
                "name": case["name"],
                "description": case["description"],
                "input": raw_input,
                "output": output,
                "input_count": len(raw_input),
                "output_count": len(output),
                "expected_output_count": len(expect),
                "mismatches": mismatches,
                "passed": not mismatches,
            }
        )
    passed = sum(1 for case in cases_out if case["passed"])
    return {
        "threshold": DEDUPE_CONTAINMENT,
        "passed": passed,
        "total": len(cases_out),
        "cases": cases_out,
    }


def _parse_topics(raw: list[str] | None) -> list[str]:
    if not raw:
        return list(DEFAULT_TOPICS)
    topics: list[str] = []
    for value in raw:
        for part in value.replace("，", ",").split(","):
            part = part.strip()
            if part:
                topics.append(part)
    return topics or list(DEFAULT_TOPICS)


def main() -> int:
    # Windows 控制台默认 GBK，中文摘要可能编不出来并打断循环；显式切 UTF-8。
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description="Future Work 去重评测（真实模型 + 确定性对照）")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="线上服务地址")
    parser.add_argument(
        "--topics",
        nargs="+",
        default=None,
        help="覆盖默认主题；可用空格分隔多个，或逗号分隔",
    )
    parser.add_argument("--max-papers", type=int, default=DEFAULT_MAX_PAPERS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT), help="结果 JSON 路径；相对路径按仓库根解析"
    )
    args = parser.parse_args()

    server = args.server.rstrip("/")
    topics = _parse_topics(args.topics)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    # ------------------------------------------------------------ 确定性对照
    print("=== 确定性对照：_dedupe_future ===")
    unit = run_unit_dedupe()
    for i, case in enumerate(unit["cases"], start=1):
        mark = "通过" if case["passed"] else "未通过"
        print(
            f"[{i}] {case['name']}：{case['input_count']} -> {case['output_count']} 条，{mark}"
        )
        for j, item in enumerate(case["input"], start=1):
            print(
                f"    入 {j}: [{item['status']}] evidence={item['evidence']} {item['idea']}"
            )
        for j, item in enumerate(case["output"], start=1):
            print(
                f"    出 {j}: merged={item['merged']} evidence={item['evidence']} "
                f"[{item['status']}] {item['idea']}"
            )
        for mismatch in case["mismatches"]:
            print(f"    差异：{mismatch}")
    print(f"对照通过 {unit['passed']}/{unit['total']}")

    # ------------------------------------------------------------ 线上请求
    print()
    print(f"=== 线上 /api/review：{server}（max_papers={args.max_papers}）===")
    live: list[dict] = []
    url = f"{server}/api/review"
    for i, topic in enumerate(topics, start=1):
        print(f"[{i}/{len(topics)}] {topic}", flush=True)
        payload = {"topic": topic, "max_papers": args.max_papers}
        status, body, elapsed, error = _post_json(url, payload, args.timeout)
        row = _summarize_live(topic, status, body, elapsed, error)
        live.append(row)
        if body is None:
            print(f"    请求失败：{error}", flush=True)
            continue
        print(
            f"    HTTP {status} | {elapsed:.1f}s | degraded={row['degraded']} "
            f"| future={row['future_count']} | merged>1={row['merged_gt1_count']}",
            flush=True,
        )
        if row["note"]:
            print(f"    note：{row['note']}", flush=True)
        for item in row["future"]:
            idea = " ".join(item["idea"].split())
            if len(idea) > 70:
                idea = idea[:70] + "…"
            print(
                f"    - [{item['status']}] merged={item['merged']} "
                f"evidence={item['evidence_count']} {idea}",
                flush=True,
            )

    ok_rows = [row for row in live if row["http_status"] == 200 and not row["error"]]
    elapsed_values = [row["elapsed_sec"] for row in ok_rows]
    future_total = sum(row["future_count"] for row in live)
    merged_gt1_total = sum(row["merged_gt1_count"] for row in live)
    summary = {
        "runs": len(live),
        "http_200": sum(1 for row in live if row["http_status"] == 200),
        "degraded": sum(1 for row in live if row["degraded"] is True),
        "future_total": future_total,
        "merged_gt1_entries": merged_gt1_total,
        "elapsed_sec_total": round(sum(row["elapsed_sec"] for row in live), 3),
        "elapsed_sec_median": (
            round(statistics.median(elapsed_values), 3) if elapsed_values else None
        ),
        "all_merged_one": future_total > 0 and merged_gt1_total == 0,
    }
    print()
    print(
        f"汇总：请求 {summary['runs']} 次，200={summary['http_200']}，"
        f"降级={summary['degraded']}，future 共 {future_total} 条，"
        f"merged>1 共 {merged_gt1_total} 条"
    )
    if summary["all_merged_one"]:
        print(
            "说明：本次模型按新提示词没有产出重复方向，服务端合并为兜底，"
            "近重复合并的正确性由确定性对照与单测覆盖。"
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "server": server,
        "max_papers": args.max_papers,
        "topics": topics,
        "summary": summary,
        "live": live,
        "unit_dedupe": unit,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已写入 {out_path}")

    live_ok = summary["http_200"] == len(live) and all(
        row["error"] == "" for row in live
    )
    return 0 if live_ok and unit["passed"] == unit["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
