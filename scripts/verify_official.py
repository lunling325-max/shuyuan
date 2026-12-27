"""从空库验收官方四份样本，使用临时目录和本地随机端口，禁用外部模型。

在仓库根运行 uv run --project apps/api python scripts/verify_official.py。
可用 --dir 选择样本目录。扫描件会实际跑 OCR，首次运行需要数分钟。
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import load_testcases
from ui_smoke import start_local_server


def request(base: str, route: str, body: dict | None = None):
    req = urllib.request.Request(
        base + "/api/" + route,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def check(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def ingest(base: str, files: list[tuple[str, Path]]) -> list[dict]:
    check(request(base, "papers") == [], "验收目录必须为空")
    papers = []
    for purpose, path in files:
        start = time.perf_counter()
        ok, message, _, paper = load_testcases.upload(base, path, path.read_bytes(), timeout=1200)
        check(ok and bool(paper), f"{path.name} 上传失败 {message}")
        papers.append(paper)
        print(f"[OK] {purpose}  {paper['pages']} 页，{paper['chunks']} 块，"
              f"{time.perf_counter() - start:.1f} 秒", flush=True)
    v1, v7, scan, book = papers
    check((v1["arxiv_version"], v7["arxiv_version"]) == (1, 7), "版本号未识别")
    check(v7["duplicate_of"] == v1["id"] and v7["relation"] == "new_version", "缺少版本提示")
    check(scan["scanned"] and scan["pages"] == 15 and scan["chunks"] > 0, "扫描页解析异常")
    check(book["pages"] == 541 and book["chunks"] > 0, "长教材未完整导入")
    path = files[0][1]
    ok, _, _, again = load_testcases.upload(base, path, path.read_bytes())
    check(ok and again["id"] == v1["id"] and len(request(base, "papers")) == 4, "重复入库")
    print("[OK] 版本提示正确，同文件再次上传后仍为四篇", flush=True)
    return papers


def verify_after_restart(base: str, papers: list[dict]) -> None:
    library = request(base, "papers")
    check({p["id"] for p in library} == {p["id"] for p in papers}, "重启后文献 ID 不一致")
    v1, v7, scan, book = (p["id"] for p in papers)
    diff = request(base, f"papers/{v1}/compare/{v7}?summarize=false")
    check(diff["relation"] == "new_version" and bool(diff["changes"]), "未给出版本差异")
    print("[OK] 重启后版本差异", diff["stats"], flush=True)

    for pid, query in [
        (v7, "多头注意力的原理"),
        (scan, "attention"),
        (book, "Chapter 12 self-attention and Chapter 13 graph attention"),
    ]:
        result = request(base, f"papers/{pid}/qa", {"mode": "retrieve", "question": query})
        hits = result["evidence"]
        check(bool(hits) and all(0 < h["page_start"] <= h["page_end"] for h in hits), f"{query} 未返回带页码的证据")
        if pid == scan:
            blocks = {b["index"]: b for b in request(base, f"papers/{scan}/chunks")}
            check(result["scanned"] and any(
                "attention" in blocks[row["chunk_index"]]["text"].lower() for row in hits
            ), "扫描件未返回标注来源的 OCR 证据")
        if pid == book:
            check(0 < result["candidate_chunks"] < result["corpus_chunks"], "长教材未启用章节粗筛")
        print(f"[OK] {query}  {len(hits)} 块证据，首条位于第 {hits[0]['page_start']} 页", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=load_testcases.DEFAULT_DIR)
    folder = load_testcases._resolve_dir(parser.parse_args().dir)
    files, missing = load_testcases._locate(folder)
    check(not missing, f"样本不完整 {folder}  {missing}")
    os.environ.update(DEEPSEEK_API_KEY="", PAPER_TRACKING_SCHEDULER="0",
                      RETRIEVAL_DENSE="0", RATE_LIMIT_PER_MINUTE="0")
    with TemporaryDirectory(prefix="shuyuan-acceptance-") as tmp:
        store = Path(tmp) / "papers"
        base, stop = start_local_server(store, timeout=120)
        try:
            check(not request(base, "health")["llm_configured"], "未禁用模型")
            papers = ingest(base, files)
        finally:
            stop()
        base, stop = start_local_server(store, timeout=180)
        try:
            verify_after_restart(base, papers)
        finally:
            stop()
    print("官方四份样本的离线验收已完成")


if __name__ == "__main__":
    main()
