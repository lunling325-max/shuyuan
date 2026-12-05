"""长文档多跳评测：答案分布在两处时，能不能把两处都召回来。

为什么单独测：541 页那本的章节粗筛机制，在"单点问题"上验过（候选 780→22），
但真实科研提问常常跨章节 —— 「第 9 章的正则化针对第 8 章的哪类误差」这种题，
答案在两处，单轮检索容易只拿到一处，然后给出一个"看着对、其实只答了一半"的结论。

判据（全部来自题单，脚本不含题目特有分支）：
1. `chapters`：证据块覆盖的章号必须包含这里列出的**全部**章号；
2. `must_contain`：结论里出现期望关键词（"|"表示或）。

用法（项目根目录，服务已起）：

    uv run --directory apps/api python ../../scripts/eval_multihop.py \
        --base-url http://127.0.0.1:8017 --out build/eval-multihop.md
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

DEFAULT_TASKS = Path(__file__).with_name("multihop_tasks.json")


def chapter_of(section: str) -> int | None:
    """从 section 里取章号：`11.2 Residual connections` → 11。"""
    m = re.match(r"^\s*(\d+)(?:\.\d+)*\s", section or "")
    return int(m.group(1)) if m else None


def ask(base: str, paper_id: str, question: str, timeout: int):
    url = f"{base.rstrip('/')}/api/papers/{paper_id}/qa"
    body = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp), "", time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}", time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started


def find_paper(base: str, title: str) -> str | None:
    with urllib.request.urlopen(f"{base.rstrip('/')}/api/papers", timeout=60) as resp:
        papers = json.load(resp)
    for p in papers:
        if title.lower() in (p.get("title") or "").lower():
            return p["id"]
    return None


def judge(spec: dict, body: dict) -> tuple[bool, str]:
    evidence = body.get("evidence") or []
    chapters = {chapter_of(e.get("section") or "") for e in evidence}
    chapters.discard(None)
    need = set(spec.get("chapters") or [])
    missing = need - chapters
    answer = "".join((c.get("text") or "") for c in (body.get("claims") or [])) or (body.get("answer") or "")

    if missing:
        return False, f"证据只覆盖章节 {sorted(chapters)}，缺 {sorted(missing)}"

    variants = [v.strip() for p in (spec.get("must_contain") or []) for v in p.split("|") if v.strip()]
    if variants and not any(v in answer for v in variants):
        return False, f"结论里没有期望内容：{variants}"

    return True, f"覆盖章节 {sorted(chapters)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8017")
    ap.add_argument("--paper-id", default="")
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    payload = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    paper_id = args.paper_id or find_paper(args.base_url, payload["paper"])
    if not paper_id:
        print(f"库里没有《{payload['paper']}》，先在界面或接口里灌入。")
        return 2

    rows, passed = [], 0
    for i, spec in enumerate(payload["tasks"], start=1):
        body, error, took = ask(args.base_url, paper_id, spec["question"], args.timeout)
        if body is None:
            ok, note = False, f"请求失败：{error}"
        else:
            ok, note = judge(spec, body)
        passed += 1 if ok else 0
        rows.append((i, spec["question"], ok, took, note))
        print(f"[{i:>2}] {'✓' if ok else '✗'} {spec['question'][:30]:<30} {took:5.1f}s  {note}")

    total = len(payload["tasks"])
    print(f"\n通过 {passed}/{total} = {passed / total * 100:.1f}%")

    if args.out:
        lines = ["# 长文档多跳评测", "", "| # | 问题 | 结果 | 耗时 | 判定 |", "|---|---|---|---|---|"]
        for i, q, ok, took, note in rows:
            lines.append(f"| {i} | {q} | {'✓' if ok else '✗'} | {took:.1f}s | {note} |")
        lines += ["", f"通过 {passed}/{total} = {passed / total * 100:.1f}%"]
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"已写入 {args.out}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
