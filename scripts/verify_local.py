"""离线核对本机赛题库，禁用外部模型和定时调度。要求已导入官方样本。"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / "apps/api"))
    os.environ.update(
        DEEPSEEK_API_KEY="", PDF_AUTOLOAD="0", PAPER_TRACKING_SCHEDULER="0",
        RATE_LIMIT_PER_MINUTE="0", RETRIEVAL_DENSE="auto",
        PAPER_STORE_DIR=str(ROOT / "data/papers"),
    )
    from app.api.main import app

    client = TestClient(app)
    library = client.get("/api/papers").raise_for_status().json()
    print("文献数", len(library))
    versions = {p["arxiv_version"]: p for p in library if
                p["arxiv_id"] == "1706.03762" and not p["scanned"]}
    scan = next(p for p in library if p["scanned"])
    book = max(library, key=lambda p: p["pages"])
    assert book["pages"] >= 541
    v1, v7 = versions[1]["id"], versions[7]["id"]
    diff = client.get(f"/api/papers/{v1}/compare/{v7}?summarize=false").raise_for_status().json()
    print("版本", diff["relation"], diff["similarity"], diff["stats"])
    assert diff["relation"] == "new_version" and diff["changes"]
    chunks = client.get(f"/api/papers/{scan['id']}/chunks").raise_for_status().json()
    assert chunks and any("attention" in c["text"].lower() for c in chunks)
    print("扫描件", scan["pages"], "页，已入库的 OCR 文本", len(chunks), "块")

    start = time.monotonic()
    graph = client.get("/api/graph").raise_for_status().json()
    bridges = [n for n in graph["nodes"] if n["betweenness"] > 0]
    print("图谱", graph["stats"], "桥梁节点", len(bridges), "耗时", round(time.monotonic()-start, 2))
    assert graph["nodes"] and graph["edges"]
    start = time.monotonic()
    run = client.post("/api/agent/run", json={"task": "找基石论文和桥梁论文"}).raise_for_status().json()
    assert run["degraded"] and not run["evidence"]
    assert [step["args"]["metric"] for step in run["trace"]] == ["rank", "betweenness"]
    for step in run["trace"]:
        metric = step["args"]["metric"]
        rows = step["ranked_papers"]
        eligible = [n for n in graph["nodes"] if n["kind"] == "paper" and
                    (metric == "rank" or n[metric] > 0)]
        assert step["ok"] and len(rows) == min(3, len(eligible))
        assert [r[metric] for r in rows] == sorted((n[metric] for n in eligible), reverse=True)[:3]
    print("Agent 复用图谱后双榜与图谱一致，接口总耗时 ms", round((time.monotonic()-start)*1000))
    csv = 'method,score\n"baseline, A",21.1\nB,35.8\nC,40.9\n'
    chart = client.post("/api/dataviz/chart", data={"caption": "false", "kind": "bar"},
                        files={"file": ("demo.csv", csv, "text/csv")}).raise_for_status().json()
    assert chart["table"]["total_rows"] == 3 and "<svg" in chart["chart"]["svg"]
    for name in ["mermaid", "tikz", "matplotlib"]:
        source = chart["exports"][name]
        assert "35.8" in source, name
        print("CSV", name, len(source))

    def search(args):
        pid, question = args
        result = client.post(f"/api/papers/{pid}/qa", json={
            "mode": "retrieve", "expand": False, "question": question,
        }).raise_for_status().json()
        assert result["evidence"], question
        return (result["dense_channel"], result["candidate_chunks"], result["took_ms"])

    book_q = "Chapter 12 self-attention and Chapter 13 graph attention"
    questions = [(book["id"], book_q), (v7, "how many attention heads"),
                 (v1, "scaled dot product attention"), (v7, "attention mechanism")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(search, questions * 3))
    assert rows[0][1] and not rows[1][0]
    print("4 并发 12 请求（向量通道，章节候选块，毫秒）", rows)
    # 冷检索计时到此为止。单独等待后台索引完成，再验证融合通道确实启用。
    from app.api import deps

    if (ROOT / "models/bge-small-en-v1.5/onnx/model.onnx").is_file():
        start = time.monotonic()
        while not all(deps.registry.get(pid)._dense is not None for pid in (v1, v7)):
            if time.monotonic() - start > 120:
                raise RuntimeError("后台索引未在两分钟内准备好")
            time.sleep(0.1)
        warm = [search(q) for q in questions[2:]]
        print("后台索引另等待秒数", round(time.monotonic()-start, 2), "热查询", warm)
        assert all(row[0] for row in warm)
    print("离线检查完成")


if __name__ == "__main__":
    main()
