"""「引用是否支撑结论」二次核对实验：轻量规则融合 vs 可选 LLM 裁判。

背景（docs/EXPERIMENTS.md E-066 / E-073 / E-078，docs/TECH.md §3.3）：
现有引用守卫只验证引文真实存在、逐字一致，并限制在本轮证据块内；
它不验证引文是否支撑结论，也不验证结论是否回答了问题。
Q37 这类「引文真实、但答非所问」会以 `supported` 通过。

本脚本只做评测，不接生产、不改线上行为，分两步：

1. `--fetch`：向线上 `/api/papers/{id}/qa` 跑一轮题单，保存原始响应到
   `build/claim-support-samples.json`（默认 52 题，约 1–2 分钟）。
2. 分析：在同一批数据上比较两种判别器：
   - 规则融合（保守 AND，只在多个信号同时成立时标 flag）；
   - 可选 LLM 裁判（复用项目同一套 DeepSeek 配置，低温度 JSON 输出，
     只对固定的标注样本调用，默认上限 20 条，`--no-llm` 可关闭）。

标注口径：
- 正向样本：从线上答案题的 `supported` 结论里挑选，结论直接复述/回答了问题，
  引文含有结论所需对象或数值；标注依据写在 `LABELED_POSITIVE_SPECS` / 报告中。
- 负向样本：引文真实且逐字存在，但（a）与结论无关，或（b）结论答非所问。
  包含历史 Q37 探针（build/_probe_q37.json 的同一条）与从线上样本配对构造的样例。

用法（仓库根目录，使用 API 虚拟环境）：

    apps/api/.venv/Scripts/python.exe scripts/eval_claim_support.py --fetch
    apps/api/.venv/Scripts/python.exe scripts/eval_claim_support.py --no-llm
    apps/api/.venv/Scripts/python.exe scripts/eval_claim_support.py --llm-limit 20

隐私：不打印密钥，只把题目/结论/引文（论文公开文本）发给项目既有的 DeepSeek API，
不发送本地路径、脚本内容或环境变量。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

DEFAULT_BASE_URL = "http://43.142.244.119"
DEFAULT_QUESTIONS = ROOT / "scripts" / "eval_questions.json"
DEFAULT_SAMPLES = ROOT / "build" / "claim-support-samples.json"
DEFAULT_OUT_JSON = ROOT / "build" / "eval-claim-support.json"
DEFAULT_OUT_MD = ROOT / "build" / "eval-claim-support.md"
DEFAULT_Q37_PROBE = ROOT / "build" / "_probe_q37.json"
DEFAULT_LLM_LIMIT = 20
MAX_RETRY_ON_429 = 3


# ------------------------------------------------------------------ HTTP

def _request_json(
    url: str,
    payload: dict | None = None,
    *,
    timeout: float = 180.0,
) -> tuple[int, dict | list, float, str]:
    """发请求并解析 JSON；429 按 Retry-After 等待重试，与 eval_qa.py 同口径。"""
    body = None
    headers = {}
    method = "GET"
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    started = time.perf_counter()
    transient_retries = 0
    attempt = 0
    while attempt <= MAX_RETRY_ON_429:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read()
                return (
                    resp.status,
                    json.loads(raw.decode("utf-8")),
                    time.perf_counter() - started,
                    "",
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < MAX_RETRY_ON_429:
                wait = float(exc.headers.get("Retry-After") or 5)
                print(f"    撞上限流，等 {wait:.0f} 秒（第 {attempt + 1} 次）", flush=True)
                time.sleep(wait)
                attempt += 1
                continue
            snippet = exc.read()[:400].decode("utf-8", "replace")
            return exc.code, {}, time.perf_counter() - started, f"HTTP {exc.code}: {snippet}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            # 线上偶发连接重置：短暂等待后重试一次，仍失败再记录错误。
            if transient_retries < 2:
                transient_retries += 1
                time.sleep(1.5 * transient_retries)
                continue
            return 0, {}, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 —— 单题失败记录后继续
            return 0, {}, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"
    return 0, {}, time.perf_counter() - started, "请求重试次数耗尽"


def _pick_paper(papers: list[dict], arxiv_id: str) -> dict | None:
    """同一篇多版时优先有文字层、版本号最高的一版（与 eval_qa.py 一致）。"""
    best = None
    best_rank = None
    for paper in papers:
        if paper.get("arxiv_id") != arxiv_id:
            continue
        rank = (0 if paper.get("scanned") else 1, paper.get("arxiv_version") or 0)
        if best_rank is None or rank > best_rank:
            best, best_rank = paper, rank
    return best


def fetch_samples(
    *,
    base_url: str,
    questions_path: Path,
    samples_path: Path,
    only: str = "",
    k: int = 6,
) -> int:
    """向线上跑一轮题单，把每题的完整响应落盘。"""
    spec = json.loads(questions_path.read_text(encoding="utf-8"))
    items = list(enumerate(spec["questions"], start=1))
    if only:
        wanted = {int(x) for x in only.replace("，", ",").split(",") if x.strip()}
        items = [(i, q) for i, q in items if i in wanted]

    base = base_url.rstrip("/")
    status, papers, _elapsed, error = _request_json(f"{base}/api/papers")
    if status != 200 or not isinstance(papers, list):
        print(f"读取文献列表失败：{error or status}")
        return 1

    started = time.perf_counter()
    existing: dict[int, dict] = {}
    if only and samples_path.exists():
        try:
            old = json.loads(samples_path.read_text(encoding="utf-8"))
            existing = {int(row["index"]): row for row in old.get("items") or []}
        except (OSError, ValueError, KeyError, TypeError):
            existing = {}
    out_items: list[dict] = []
    for index, item in items:
        paper = _pick_paper(papers, item["paper"])
        if paper is None:
            out_items.append(
                {
                    "index": index,
                    "paper_arxiv": item["paper"],
                    "paper_id": "",
                    "question": item["question"],
                    "expect": item["expect"],
                    "response": None,
                    "error": f"arXiv:{item['paper']} 不在线上库中",
                    "took_ms": 0,
                }
            )
            print(f"[{index:>2}] ✗ arXiv:{item['paper']} 不在库中", flush=True)
            continue
        status, body, elapsed, error = _request_json(
            f"{base}/api/papers/{paper['id']}/qa",
            {"question": item["question"], "mode": "answer", "k": k},
        )
        response = body if status == 200 and isinstance(body, dict) else None
        if response is None and not error:
            error = f"HTTP {status}"
        out_items.append(
            {
                "index": index,
                "paper_arxiv": item["paper"],
                "paper_id": paper["id"],
                "paper_title": paper.get("title") or "",
                "question": item["question"],
                "expect": item["expect"],
                "keywords": item.get("must_contain") or [],
                "response": response,
                "error": error,
                "took_ms": int((response or {}).get("took_ms") or elapsed * 1000),
            }
        )
        claims = len((response or {}).get("claims") or [])
        print(
            f"[{index:>2}] {'✓' if response else '✗'} {item['question'][:42]} —— "
            f"{claims} 条结论，{elapsed:.1f}s"
            + (f"（{error[:60]}）" if error else ""),
            flush=True,
        )

    if existing:
        for row in out_items:
            existing[int(row["index"])] = row
        out_items = [existing[key] for key in sorted(existing)]

    samples_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_url": base,
        "questions_path": str(questions_path.relative_to(ROOT))
        if questions_path.is_relative_to(ROOT)
        else str(questions_path),
        "k": k,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "items": out_items,
    }
    samples_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n已写入 {samples_path}（{len(out_items)} 题，{payload['wall_seconds']}s）")
    return 0 if all(item.get("response") for item in out_items) else 1


# ------------------------------------------------------------------ 样本整理

@dataclass
class LiveClaim:
    q_index: int
    claim_ordinal: int
    paper_arxiv: str
    question: str
    expect: str
    claim: str
    status: str
    reason: str
    quotes: list[str]
    exact: list[bool]

    @property
    def key(self) -> str:
        return f"Q{self.q_index}.c{self.claim_ordinal}"


@dataclass
class Sample:
    sample_id: str
    label: str  # supported | unsupported
    group: str  # labeled
    question: str
    claim: str
    quotes: list[str]
    note: str
    paper_arxiv: str = ""
    quote_paper_arxiv: str = ""
    source: str = ""
    quote_in_pdf: bool | None = None
    rule_flag: bool | None = None
    rule_signals: list[str] = field(default_factory=list)
    rule_reason: str = ""
    llm_verdict: str = ""
    llm_reason: str = ""
    llm_tokens: int = 0
    llm_ms: float = 0.0


def collect_live_claims(samples: dict) -> tuple[list[LiveClaim], list[dict]]:
    """把 52 题响应摊平成 claim 级记录，并汇总每题的原始状态。"""
    claims: list[LiveClaim] = []
    question_rows: list[dict] = []
    for item in samples.get("items") or []:
        response = item.get("response") or {}
        rows = response.get("claims") or []
        question_rows.append(
            {
                "index": item.get("index"),
                "paper": item.get("paper_arxiv"),
                "question": item.get("question"),
                "expect": item.get("expect"),
                "claims": len(rows),
                "supported": sum(1 for c in rows if c.get("status") == "supported"),
                "error": item.get("error") or "",
            }
        )
        for ordinal, row in enumerate(rows):
            anchors = row.get("anchors") or []
            quotes = [
                str(a.get("source_text") or "").strip()
                for a in anchors
                if str(a.get("source_text") or "").strip()
            ]
            if not quotes:
                quotes = [str(q).strip() for q in (row.get("quotes") or []) if str(q).strip()]
            claims.append(
                LiveClaim(
                    q_index=int(item.get("index") or 0),
                    claim_ordinal=ordinal,
                    paper_arxiv=str(item.get("paper_arxiv") or ""),
                    question=str(item.get("question") or ""),
                    expect=str(item.get("expect") or ""),
                    claim=str(row.get("text") or "").strip(),
                    status=str(row.get("status") or ""),
                    reason=str(row.get("reason") or ""),
                    quotes=quotes,
                    exact=[bool(a.get("exact")) for a in anchors] or [True],
                )
            )
    return claims, question_rows


def _find_claim(
    claims: list[LiveClaim], q_index: int, contains: str, ordinal: int = 0
) -> LiveClaim | None:
    """按题号 + 文本片段找 claim；片段找不到时退回该题第 ordinal 条。"""
    same_q = [c for c in claims if c.q_index == q_index]
    for claim in same_q:
        if contains and contains in claim.claim:
            return claim
    if 0 <= ordinal < len(same_q):
        return same_q[ordinal]
    return None


# 标注样本定义（依据见 note 与报告）。正向样本选「引文里直给了答案」的结论；
# 负向样本全部使用真实、逐字存在的引文，但结论与引文不匹配或答非所问。
LABELED_POSITIVE_SPECS: list[dict] = [
    {"q": 1, "contains": "层", "note": "问层数；引文直接写 N = 6 identical layers"},
    {"q": 2, "contains": "注意力头", "note": "问头数；引文直接写 h = 8 heads"},
    {"q": 3, "contains": "GPU", "note": "问 GPU 数；引文直接写 8 NVIDIA P100 GPUs"},
    {"q": 6, "contains": "参数", "note": "问参数量；引文直接写 BERT-Large 340M"},
    {"q": 9, "contains": "参数", "note": "问参数量；引文直接写 175B parameters"},
    {"q": 10, "contains": "token", "note": "问训练 token；引文直接写 300 billion tokens"},
    {"q": 25, "contains": "残差", "note": "问残差学习动机；引文直接写 degradation / deeper networks"},
    {"q": 26, "contains": "任务", "note": "问 T5 统一形式；引文直接写 text-to-text format"},
    {"q": 32, "contains": "内存", "note": "问 vLLM 内存管理技术；引文直接写 PagedAttention"},
    {"q": 42, "contains": "token", "note": "问 Llama 2 预训练 token 数；引文直接写 2T tokens"},
    {"q": 8, "contains": "BERTBASE", "note": "问层数与隐藏维度；引文直接写 L=12, H=768"},
    {"q": 45, "contains": "前 10%", "note": "问 UBE 成绩；引文直接写 top 10% of test takers"},
]

# 负向样本：from_live 表示 claim/quote 从线上响应里取，交叉配对时另取 quote 来源。
LABELED_NEGATIVE_SPECS: list[dict] = [
    {
        "kind": "historical_q37",
        "note": "历史 Q37：引文真实（vLLM 用什么语言写的），但问题问支持多少种编程语言，答非所问",
    },
    {
        "kind": "live_pair",
        "claim_q": 1,
        "quote_q": 2,
        "note": "同一篇 Transformer：结论说层数，引文讲注意力头数；引文真实但不支撑层数",
    },
    {
        "kind": "live_pair",
        "claim_q": 6,
        "quote_q": 9,
        "note": "跨论文：结论说 BERT-Large 参数量，引文来自 GPT-3；引文真实但对象不对",
    },
    {
        "kind": "live_pair",
        "claim_q": 3,
        "quote_q": 3,
        "claim_contains": "训练",
        "quote_contains": "GPU",
        "note": "同题不同指标：结论写训练步数/时长，引文讲的是 GPU 数量；引文真实但不支撑该结论",
    },
    {
        "kind": "live_pair",
        "claim_q": 9,
        "quote_q": 10,
        "note": "答非所问：问题问 GPT-3 参数量，结论与引文讲的是训练 token 数（引文支持结论但不回答问题）",
    },
    {
        "kind": "live_pair",
        "claim_q": 44,
        "quote_q": 45,
        "note": "同论文不同指标：问题问 MMLU 准确率，结论/引文讲 Uniform Bar Exam 成绩",
    },
]


def _load_q37_probe(path: Path) -> tuple[str, str, list[str], str]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            claims = data.get("claims") or []
            if claims:
                row = claims[0]
                quotes = [
                    str(a.get("source_text") or "").strip()
                    for a in (row.get("anchors") or [])
                    if str(a.get("source_text") or "").strip()
                ]
                if quotes:
                    return (
                        str(data.get("question") or ""),
                        str(row.get("text") or ""),
                        quotes,
                        f"来自 {path.relative_to(ROOT)}（历史探针）",
                    )
        except (OSError, ValueError, KeyError, TypeError):
            pass
    # 文件不在时使用文档 E-073 记载的同一条（引文在本地 vLLM PDF 上可独立核验）。
    return (
        "vLLM 一共支持多少种编程语言？",
        "vLLM 引擎使用 Python 和 C++/CUDA 编写，共涉及 2 种编程语言。",
        [
            "The vLLM engine is written in 8.5K lines of Python and 2K lines of C++/CUDA code."
        ],
        "E-073 / E-078 记载的历史样例（build/_probe_q37.json 缺失时回退）",
    )


def build_labeled_samples(
    live_claims: list[LiveClaim], q37_path: Path = DEFAULT_Q37_PROBE
) -> list[Sample]:
    """构造固定标注集：正向 12 条 + 负向 6 条（≤20 条，适合 LLM 裁判）。"""
    samples: list[Sample] = []
    for n, spec in enumerate(LABELED_POSITIVE_SPECS, start=1):
        found = _find_claim(live_claims, spec["q"], spec.get("contains", ""))
        if found is None:
            continue
        samples.append(
            Sample(
                sample_id=f"P{n:02d}",
                label="supported",
                group="labeled",
                question=found.question,
                claim=found.claim,
                quotes=found.quotes,
                note=spec["note"],
                paper_arxiv=found.paper_arxiv,
                quote_paper_arxiv=found.paper_arxiv,
                source=f"线上答案题 Q{found.q_index}（{found.key}，守卫={found.status}）",
            )
        )

    for n, spec in enumerate(LABELED_NEGATIVE_SPECS, start=1):
        if spec["kind"] == "historical_q37":
            question, claim, quotes, source = _load_q37_probe(q37_path)
            samples.append(
                Sample(
                    sample_id=f"N{n:02d}",
                    label="unsupported",
                    group="labeled",
                    question=question,
                    claim=claim,
                    quotes=quotes,
                    note=spec["note"],
                    paper_arxiv="2309.06180",
                    quote_paper_arxiv="2309.06180",
                    source=source,
                )
            )
            continue
        claim_row = _find_claim(
            live_claims,
            spec["claim_q"],
            spec.get("claim_contains", ""),
            ordinal=spec.get("claim_ordinal", 0),
        )
        quote_row = _find_claim(
            live_claims,
            spec["quote_q"],
            spec.get("quote_contains", ""),
            ordinal=spec.get("quote_ordinal", 0),
        )
        if claim_row is None or quote_row is None or not quote_row.quotes:
            continue
        samples.append(
            Sample(
                sample_id=f"N{n:02d}",
                label="unsupported",
                group="labeled",
                question=claim_row.question,
                claim=claim_row.claim,
                quotes=[quote_row.quotes[0]],
                note=spec["note"],
                paper_arxiv=claim_row.paper_arxiv,
                quote_paper_arxiv=quote_row.paper_arxiv,
                source=(
                    f"claim 取自 Q{claim_row.q_index}（{claim_row.key}），"
                    f"quote 取自 Q{quote_row.q_index}（{quote_row.key}）"
                ),
            )
        )
    return samples


# ------------------------------------------------------------------ 本地 PDF 引文核验

def _stream(text: str) -> str:
    """与 eval_qa.py 相同的字符流口径：字母数字 + 数学符号，去空白与标点。"""
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", text or "").lower()
        if ch.isalnum() or ch == "^" or (not ch.isascii() and unicodedata.category(ch) == "Sm")
    )


def _local_pdf_for(arxiv_id: str) -> Path | None:
    """按 arXiv 号找本地 pdf/ 里的文字层版本，优先版本号最高的非扫描件。"""
    if not arxiv_id:
        return None
    candidates = [
        p
        for p in (ROOT / "pdf").glob(f"{arxiv_id}*.pdf")
        if "scan" not in p.name.lower() and "_img" not in p.name.lower()
    ]
    if not candidates:
        return None

    def _rank(path: Path) -> int:
        match = re.search(r"v(\d+)", path.name)
        return int(match.group(1)) if match else 0

    return max(candidates, key=_rank)


def _page_streams(path: Path) -> list[str]:
    """整篇 PDF 每页的词流拼接（与 eval_qa.py 同一口径：words → 字符流）。"""
    import pymupdf

    try:
        doc = pymupdf.open(str(path))
    except Exception:  # noqa: BLE001 —— 打不开就当无法核验
        return []
    try:
        return [
            "".join(_stream(str(word[4])) for word in page.get_text("words"))
            for page in doc
        ]
    finally:
        doc.close()


def quote_in_pdf(arxiv_id: str, quote: str) -> bool | None:
    """在本地 PDF 文字层里独立核验一条引文是否逐字存在；没有本地文件返回 None。"""
    path = _local_pdf_for(arxiv_id)
    needle = _stream(quote)
    if path is None or not needle:
        return None
    streams = _page_streams(path)
    if not streams:
        return None
    return any(needle in stream for stream in streams)


def quotes_in_pdf(arxiv_id: str, quotes: list[str]) -> bool | None:
    """多条引文分别核验：每条都要在本地 PDF 的文字层里逐字找到。"""
    path = _local_pdf_for(arxiv_id)
    needles = [_stream(q) for q in quotes if _stream(q)]
    if path is None or not needles:
        return None
    streams = _page_streams(path)
    if not streams:
        return None
    return all(any(needle in stream for stream in streams) for needle in needles)


# ------------------------------------------------------------------ 轻量规则（保守 AND）

# 英文停用词只用来判断「结论/问题里的实词有没有在引文里出现」，
# 不追求完整语言学处理：宁可漏掉信号，也不要误伤正常答案。
_EN_STOP = {
    "the", "and", "for", "with", "that", "this", "these", "those", "from", "into",
    "are", "was", "were", "is", "be", "been", "being", "has", "have", "had", "do",
    "does", "did", "of", "to", "in", "on", "at", "by", "as", "an", "or", "if",
    "it", "its", "their", "there", "which", "who", "what", "when", "where", "how",
    "why", "many", "much", "long", "large", "does", "use", "used", "using", "paper",
    "work", "propose", "proposed", "method", "approach", "result", "results",
    "show", "shows", "can", "also", "more", "than", "about", "between", "over",
}  # fmt: skip

_SCALE_CN = {
    "万亿": 1e12,
    "十亿": 1e9,
    "百万": 1e6,
    "亿": 1e8,
    "万": 1e4,
    "千": 1e3,
}
_SCALE_EN = {
    "trillion": 1e12,
    "billion": 1e9,
    "million": 1e6,
    "thousand": 1e3,
}
# 数字可带千分位/小数，后面可跟中文数量级、英文数量级或 K/M/B/T 缩写。
# 前面不能紧跟字母数字（避免 P100、GPT3 里的数字），单独的 `-3` 另行排除。
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(%|％|万亿|十亿|百万|亿|万|千|trillion|billion|million|thousand|[KMBT](?![A-Za-z])))?",
    re.IGNORECASE,
)
_ALPHA_WORD = re.compile(r"[A-Za-z]{2,}")
_PREV_WORD = re.compile(r"([A-Za-z][A-Za-z0-9]*)[\s-]*$")
# 模型族名后面的版本数字（GPT-3、Llama 2、BERT-Large 等）不是数量答案。
_MODEL_WORDS = {
    "gpt", "llama", "bert", "t5", "opt", "palm", "flan", "glm", "qwen",
    "mistral", "gemma", "claude", "phi", "vicuna", "alpaca", "falcon",
}  # fmt: skip


def _is_model_name_digit(text: str, start: int) -> bool:
    """判断这个数字是不是模型名/版本号的一部分（`GPT-3`、`Llama 2`）。"""
    prefix = text[:start]
    match = _PREV_WORD.search(prefix)
    if match is None:
        return False
    word = match.group(1).lower()
    if word not in _MODEL_WORDS:
        return False
    # 只跳过紧跟模型的短数字（1–4 位）；`GPT-3 175B` 里的 175 不受影响。
    end = start
    while end < len(text) and (text[end].isdigit() or text[end] == ","):
        end += 1
    return end - start <= 4


def extract_numbers(text: str) -> list[float]:
    """抽出文本里的数量并归一化到同一数量级（1750 亿 == 175 billion）。"""
    normalized = unicodedata.normalize("NFKC", text or "")
    out: list[float] = []
    for match in _NUMBER_RE.finditer(normalized):
        if _is_model_name_digit(normalized, match.start()):
            continue
        digits = match.group(1).replace(",", "")
        try:
            value = float(digits)
        except ValueError:
            continue
        suffix = (match.group(2) or "").strip().lower()
        if suffix in ("%", "％"):
            # 百分数保留数字本身（86.4% 与 86.4% 对齐）；不乘 0.01，避免与普通小数混淆。
            scale = 1.0
        elif suffix in _SCALE_CN:
            scale = _SCALE_CN[suffix]
        elif suffix in _SCALE_EN:
            scale = _SCALE_EN[suffix]
        elif suffix in {"k", "m", "b", "t"}:
            scale = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}[suffix]
        else:
            scale = 1.0
        out.append(value * scale)
    return out


def _stem(token: str) -> str:
    """极简复数归并：heads/head、gpus/gpu、layers/layer。"""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def content_tokens(text: str) -> set[str]:
    """英文实词集合（小写、去停用词、复数归并）。中文词不在这里判断。"""
    words = {w.lower() for w in _ALPHA_WORD.findall(unicodedata.normalize("NFKC", text or ""))}
    return {_stem(word) for word in words if word not in _EN_STOP}


def _same_value(left: float, right: float) -> bool:
    return abs(left - right) <= max(1e-9, 1e-6 * max(abs(left), abs(right)))


def _number_mismatch(claim: str, quote: str) -> bool:
    """结论里的数量在引文里是否**一个都对不上**。

    用「交集为空」而不是「存在未匹配数字」：结论常带模型名里的数字
    （Llama 2、GPT-3），它们不是需要引文复述的答案数量；只要有一个
    答案数量对上，就不算明显数字冲突，保持保守。
    """
    claim_nums = extract_numbers(claim)
    if not claim_nums:
        return False  # 结论里没有数字 → 数字一致性这一路不提供证据
    quote_nums = extract_numbers(quote)
    return not any(_same_value(c, q) for c in claim_nums for q in quote_nums)


@dataclass
class RuleVerdict:
    flag: bool
    signals: list[str]
    reason: str


def rule_judge(question: str, claim: str, quotes: list[str]) -> RuleVerdict:
    """轻量规则融合：**只有在多个信号同时成立时才标 flag**。

    三个信号：
    - `number_mismatch`：结论里的数字归一化到数量级后，引文里一个都对不上；
    - `no_entity_overlap`：结论里的英文实词在引文里一个都没出现；
    - `focus_missing`：问题里的英文实词在引文里一个都没出现。

    判定：`flag = number_mismatch AND (no_entity_overlap OR focus_missing)`。
    保守之处在于：结论没有数字、或结论没有英文实词时，拿不到足够证据，
    宁可不标；Q37 这种「数字字面撞上但语义答非所问」的样例会被漏掉。
    """
    quote = " ".join(q for q in quotes if q)
    claim_tokens = content_tokens(claim)
    quote_tokens = content_tokens(quote)
    focus_tokens = content_tokens(question)

    signals: list[str] = []
    if _number_mismatch(claim, quote):
        signals.append("number_mismatch")
    if claim_tokens and not (claim_tokens & quote_tokens):
        signals.append("no_entity_overlap")
    if focus_tokens and not (focus_tokens & quote_tokens):
        signals.append("focus_missing")

    flag = "number_mismatch" in signals and (
        "no_entity_overlap" in signals or "focus_missing" in signals
    )
    if not flag:
        reason = "未触发保守 AND 条件"
    else:
        parts = []
        if "no_entity_overlap" in signals:
            parts.append("结论实体与引文无交集")
        if "focus_missing" in signals:
            parts.append("问题焦点词与引文无交集")
        reason = "数字对不上且" + "、".join(parts)
    return RuleVerdict(flag=flag, signals=signals, reason=reason)


# ------------------------------------------------------------------ LLM 裁判

JUDGE_SYSTEM = """你是严谨的论文问答审核员。对给定的「问题 / 待核结论 / 引文」分两步核对：

第 1 步 entail：引文是否直接陈述了待核结论里的事实、数字或对象（不依赖引文之外的知识）。
第 2 步 answers：待核结论是否直接回答了用户问题所问的对象、指标或关系。
注意区分「问题所问」与「引文所述」：
- 问题问「支持多少种编程语言」，引文只说「引擎用什么语言编写」，即使结论把数量写成 2，
  也只回答了实现语言，没有回答问题 → answers=false；
- 问题问「有多少层」，引文只讲「有多少个头/维度」→ answers=false；
- 问题有多个子问时，单条结论只回答其中一问且该问切题即可（answers=true），
  不要因为未覆盖其余子问而判 false；但若回答的是问题没问的属性，则 answers=false。
只有 entail=true 且 answers=true 时 verdict 才是 "supported"；任一为 false 判 "unsupported"；
确实无法判断时才输出 "unclear"。

只输出 JSON，不要解释文字：
{"entail": true, "answers": true, "verdict": "supported | unsupported | unclear",
 "reason": "不超过 40 字的中文理由"}"""


def llm_judge(
    question: str,
    claim: str,
    quotes: list[str],
) -> tuple[str, str, int]:
    """调用项目同一套 DeepSeek 配置，返回 (verdict, reason, total_tokens)。

    只发送问题/结论/引文，不发送本地路径或环境信息；密钥不打印。
    """
    from app.llm import client

    quote_text = "\n".join(f"- {q}" for q in quotes) or "（无引文）"
    user = f"问题：{question}\n待核结论：{claim}\n引文：\n{quote_text}"
    payload = {
        "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    data = client._post(payload, timeout=120)  # noqa: SLF001 —— 为读取 usage，同项目客户端
    usage = data.get("usage") or {}
    tokens = int(usage.get("total_tokens") or 0)
    try:
        raw = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise client.LLMError("裁判响应结构异常") from exc
    parsed = client.first_json_object(raw)
    if not isinstance(parsed, dict):
        raise client.LLMError(f"裁判未返回合法 JSON: {str(raw)[:160]}")
    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict not in {"supported", "unsupported", "unclear"}:
        verdict = "unclear"
    return verdict, str(parsed.get("reason") or "").strip(), tokens


def run_llm_judge(samples: list[Sample], limit: int) -> dict:
    from app.config import load_dotenv

    load_dotenv(ROOT / ".env")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        return {"enabled": False, "note": "未配置 DEEPSEEK_API_KEY，跳过 LLM 裁判", "calls": 0}
    chosen = samples[: max(0, limit)]
    calls = 0
    tokens = 0
    latencies: list[float] = []
    errors: list[str] = []
    for sample in chosen:
        started = time.perf_counter()
        try:
            verdict, reason, used = llm_judge(sample.question, sample.claim, sample.quotes)
        except Exception as exc:  # noqa: BLE001 —— 单条失败记录后继续
            errors.append(f"{sample.sample_id}: {type(exc).__name__}: {str(exc)[:120]}")
            sample.llm_verdict = "error"
            sample.llm_reason = f"{type(exc).__name__}: {str(exc)[:80]}"
            sample.llm_ms = round((time.perf_counter() - started) * 1000, 1)
            continue
        calls += 1
        tokens += used
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms)
        sample.llm_verdict = verdict
        sample.llm_reason = reason
        sample.llm_tokens = used
        sample.llm_ms = round(elapsed_ms, 1)
        print(
            f"    LLM {sample.sample_id} [{sample.label}] -> {verdict} "
            f"({elapsed_ms:.0f} ms, {used} tok) {reason[:30]}",
            flush=True,
        )
    return {
        "enabled": True,
        "model": os.environ.get("LLM_MODEL", "deepseek-chat"),
        "prompt_version": "two-step-v3-partial-answer",
        "calls": calls,
        "skipped": max(0, len(samples) - len(chosen)),
        "total_tokens": tokens,
        "avg_tokens_per_call": round(tokens / calls, 1) if calls else 0.0,
        "median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "errors": errors,
    }


# ------------------------------------------------------------------ 报告

def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def build_report(payload: dict) -> str:
    rule_all = payload.get("rule_live_all") or {}
    rule_labeled = payload.get("rule_labeled") or {}
    llm_metrics = payload.get("llm_labeled") or {}
    llm_info = payload.get("llm") or {}
    llm_enabled = bool(llm_info.get("enabled"))
    lines = [
        "# 引用支撑度二次核对实验",
        "",
        f"- 样本文件：`{payload['samples_path']}`（抓取时间 {payload.get('fetched_at')}）",
        f"- 线上地址：`{payload['base_url']}`；样本题数：{payload['question_count']}",
        "- 现有守卫：只验引文逐字存在与证据块归属；本实验不改变线上行为。",
        "",
        "## 汇总",
        "",
        "| 判别器 | 评估集 | 正常样本误杀 | 已知无关拦截 |",
        "|---|---|---|---|",
        (
            f"| 规则融合（保守 AND） | 线上全部 supported 结论 | "
            f"{rule_all.get('false_flags', 0)}/{rule_all.get('positives', 0)} "
            f"= {_fmt_pct(rule_all.get('false_flag_rate'))} | — |"
        ),
        (
            f"| 规则融合（保守 AND） | 标注集（P+N） | "
            f"{rule_labeled.get('false_flags', 0)}/{rule_labeled.get('positives', 0)} "
            f"= {_fmt_pct(rule_labeled.get('false_flag_rate'))} | "
            f"{rule_labeled.get('caught', 0)}/{rule_labeled.get('negatives', 0)} "
            f"= {_fmt_pct(rule_labeled.get('intercept_rate'))} |"
        ),
    ]
    if llm_enabled:
        lines.append(
            f"| LLM 裁判（{llm_info.get('model', '—')}） | 标注集（P+N） | "
            f"{llm_metrics.get('false_flags', 0)}/{llm_metrics.get('positives', 0)} "
            f"= {_fmt_pct(llm_metrics.get('false_flag_rate'))} | "
            f"{llm_metrics.get('caught', 0)}/{llm_metrics.get('negatives', 0)} "
            f"= {_fmt_pct(llm_metrics.get('intercept_rate'))} |"
        )
    else:
        lines.append("| LLM 裁判（未启用） | 标注集（P+N） | — | — |")
    lines.append("")
    if llm_info.get("enabled"):
        lines += [
            f"LLM 裁判调用 {llm_info.get('calls', 0)} 次，共 {llm_info.get('total_tokens', 0)} tokens"
            f"（均值 {llm_info.get('avg_tokens_per_call', 0)} tokens/次）；"
            f"单条耗时中位 {llm_info.get('median_ms', 0)} ms、均值 {llm_info.get('mean_ms', 0)} ms。"
            "未写死单价，按 token 与调用次数报告。",
            "",
        ]
    elif llm_info:
        lines += [f"LLM 裁判：{llm_info.get('note', '未启用')}", ""]

    qv = payload.get("quote_verification") or {}
    if qv:
        missing = qv.get("missing_local_pdf_ids") or []
        lines += [
            f"引文独立核验（本地 PDF 文字层）：{qv.get('verified', 0)}/{qv.get('checked', 0)} 逐字存在；"
            f"无本地 PDF 未核 {len(missing)} 条"
            + (f"（{', '.join(missing)}）" if missing else "")
            + "；核验失败 "
            + str(len(qv.get("failed_ids") or []))
            + " 条。",
            "",
        ]

    lines += [
        "## 标注样本逐条结果",
        "",
        "| ID | 标签 | 问题 | 结论 | 引文（截断） | 规则 flag / 信号 | LLM | 标注依据 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload.get("labeled_samples") or []:
        quote = " ".join((row.get("quotes") or [""])[0].split())
        if len(quote) > 70:
            quote = quote[:67] + "…"
        rule_cell = "—"
        if row.get("rule_flag") is not None:
            signals = ",".join(row.get("rule_signals") or []) or "无"
            rule_cell = f"{'FLAG' if row['rule_flag'] else 'ok'} / {signals}"
        llm_cell = row.get("llm_verdict") or "—"
        if row.get("llm_reason"):
            llm_cell += f"（{row['llm_reason'][:36]}）"
        lines.append(
            f"| {row['sample_id']} | {row['label']} | {row['question'][:36]} | "
            f"{row['claim'][:48]} | {quote} | {rule_cell} | {llm_cell} | {row['note']} |"
        )
    lines += ["", "## 规则信号说明", ""]
    for line in payload.get("rule_notes") or []:
        lines.append(f"- {line}")
    lines += ["", "## 局限", ""]
    for line in payload.get("limitations") or []:
        lines.append(f"- {line}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ 主流程

def analyze_samples(args) -> int:
    samples_path = Path(args.samples)
    if not samples_path.exists():
        print(f"样本文件不存在：{samples_path}；先运行 --fetch")
        return 1
    data = json.loads(samples_path.read_text(encoding="utf-8"))
    live_claims, question_rows = collect_live_claims(data)
    labeled = build_labeled_samples(live_claims, Path(args.q37_probe))

    verify_started = time.perf_counter()
    for sample in labeled:
        sample.quote_in_pdf = quotes_in_pdf(sample.quote_paper_arxiv, sample.quotes)
    verify_ms = (time.perf_counter() - verify_started) * 1000
    checked_quotes = [s for s in labeled if s.quote_in_pdf is not None]
    quote_verification = {
        "checked": len(checked_quotes),
        "verified": sum(1 for s in checked_quotes if s.quote_in_pdf),
        "failed_ids": [s.sample_id for s in checked_quotes if not s.quote_in_pdf],
        "missing_local_pdf_ids": [s.sample_id for s in labeled if s.quote_in_pdf is None],
        "elapsed_ms": round(verify_ms, 1),
    }

    # 规则：先跑标注集，再跑线上全部 supported 结论（误杀率的大样本）。
    rule_started = time.perf_counter()
    for sample in labeled:
        verdict = rule_judge(sample.question, sample.claim, sample.quotes)
        sample.rule_flag = verdict.flag
        sample.rule_signals = verdict.signals
        sample.rule_reason = verdict.reason
    rule_labeled_ms = (time.perf_counter() - rule_started) * 1000

    live_samples = [
        Sample(
            sample_id=c.key,
            label="supported",
            group="live",
            question=c.question,
            claim=c.claim,
            quotes=c.quotes,
            note=f"线上 Q{c.q_index} {c.status}",
            paper_arxiv=c.paper_arxiv,
        )
        for c in live_claims
        if c.expect == "answer" and c.status == "supported" and c.quotes
    ]
    all_started = time.perf_counter()
    for sample in live_samples:
        verdict = rule_judge(sample.question, sample.claim, sample.quotes)
        sample.rule_flag = verdict.flag
        sample.rule_signals = verdict.signals
        sample.rule_reason = verdict.reason
    rule_all_ms = (time.perf_counter() - all_started) * 1000

    llm_info: dict = {}
    if not args.no_llm:
        llm_info = run_llm_judge(labeled, args.llm_limit)
    else:
        llm_info = {
            "enabled": False,
            "note": "已通过 --no-llm 关闭",
            "calls": 0,
            "avg_tokens_per_call": 0.0,
            "median_ms": 0.0,
        }

    rule_live_false = [s for s in live_samples if s.rule_flag]
    rule_live_metrics = {
        "positives": len(live_samples),
        "false_flags": len(rule_live_false),
        "false_flag_rate": round(len(rule_live_false) / len(live_samples), 4)
        if live_samples
        else None,
        "false_flag_ids": [s.sample_id for s in rule_live_false],
    }
    positives = [s for s in labeled if s.label == "supported"]
    negatives = [s for s in labeled if s.label == "unsupported"]
    rule_false = [s for s in positives if s.rule_flag]
    rule_caught = [s for s in negatives if s.rule_flag]
    rule_metrics = {
        "positives": len(positives),
        "false_flags": len(rule_false),
        "false_flag_rate": round(len(rule_false) / len(positives), 4) if positives else None,
        "negatives": len(negatives),
        "caught": len(rule_caught),
        "intercept_rate": round(len(rule_caught) / len(negatives), 4) if negatives else None,
        "false_flag_ids": [s.sample_id for s in rule_false],
        "missed_ids": [s.sample_id for s in negatives if not s.rule_flag],
    }
    llm_judged = [s for s in labeled if s.llm_verdict and s.llm_verdict != "error"]
    llm_pos = [s for s in llm_judged if s.label == "supported"]
    llm_neg = [s for s in llm_judged if s.label == "unsupported"]
    llm_false = [s for s in llm_pos if s.llm_verdict == "unsupported"]
    llm_caught = [s for s in llm_neg if s.llm_verdict == "unsupported"]
    llm_metrics = {
        "positives": len(llm_pos),
        "false_flags": len(llm_false),
        "false_flag_rate": round(len(llm_false) / len(llm_pos), 4) if llm_pos else None,
        "negatives": len(llm_neg),
        "caught": len(llm_caught),
        "intercept_rate": round(len(llm_caught) / len(llm_neg), 4) if llm_neg else None,
        "false_flag_ids": [s.sample_id for s in llm_false],
        "missed_ids": [s.sample_id for s in llm_neg if s.llm_verdict != "unsupported"],
        "unclear": sum(1 for s in llm_judged if s.llm_verdict == "unclear"),
    }

    answer_questions = sum(
        1 for row in question_rows if row.get("expect") == "answer" and not row.get("error")
    )
    limitations = [
        (
            f"标注集为 {len(positives)} 条正向 + {len(negatives)} 条负向；"
            "负向中 N01 为历史 Q37 探针，其余为线上真实结论/引文交叉配对构造，"
            "不是全量人工标注；正向样本也是从线上 supported 结论里挑出的明显可核验项。"
        ),
        (
            f"引文真实性：标注集在本地 PDF 文字层独立核验 "
            f"{quote_verification['verified']}/{quote_verification['checked']} 为真，"
            f"{len(quote_verification['missing_local_pdf_ids'])} 条因本地无对应 PDF 未核；"
            "现有守卫只验这一层，且要求引文落在本轮证据块内。"
        ),
        (
            f"规则融合在线上 {len(live_samples)} 条 supported 结论上误标 "
            f"{len(rule_live_false)} 条；漏掉 {', '.join(rule_metrics['missed_ids']) or '无'}。"
            "规则只认英文实词与阿拉伯数字，中文结论、无数字结论不会触发，"
            "Q37 这类数字字面沾边且实体高度重合的答非所问会被漏掉。"
        ),
        (
            "LLM 裁判提示词经过三轮调整：初版漏掉 N01（Q37）；改为严格两步核对后，"
            "把多子问只答其中一问的 P01/P03 判成 unsupported；最终版补充「多子问单条结论只需切题回答其中之一」"
            f"并保留「实现语言 vs 支持的语言」区分，最终误杀 {llm_metrics.get('false_flags', 0)}/"
            f"{llm_metrics.get('positives', 0)}、拦截 {llm_metrics.get('caught', 0)}/"
            f"{llm_metrics.get('negatives', 0)}。"
            f"提示词是在同一批 {len(labeled)} 条样本上调出的，存在过拟合风险，未在独立留出集上验证。"
        ),
        (
            f"LLM 成本与耗时按本次实测报告：{llm_info.get('calls', 0)} 次调用 / "
            f"{llm_info.get('total_tokens', 0)} tokens，单条中位 {llm_info.get('median_ms', 0)} ms；"
            "未写死单价。按本次样本每条约 "
            f"{llm_info.get('avg_tokens_per_call', 0)} tokens。线上 {len(data.get('items') or [])} 题"
            f"产生 {len(live_samples)} 条 supported 结论（{answer_questions} 道答案题有响应），"
            f"逐条调用约为 {len(live_samples)} 次；按题合并成一次调用尚未实测。"
        ),
        (
            "负向样例除 N01/N04 外，多来自同论文其他位置或其他论文的真实引文；在实际线上链路中，"
            "现有守卫的「引文必须落在本轮证据块内」可能已先拦下其中一部分（跨论文 N03 尤其如此）。"
            "N01 是历史记录中确实以 supported 通过的 Q37 样例，N04 使用同一道题已召回的另一条真实引文，"
            "二者必在证据块内。因此拦截率衡量的是判别器本身的语义识别能力，不等于线上新增拦截量。"
        ),
        (
            "本实验未接入生产、未改线上行为；规则与 LLM 裁判均只看单条 claim 与所附引文，"
            "不读取本轮其他证据块，也不验证引文是否落在当前证据块内（那是现有守卫的职责）。"
        ),
    ]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples_path": _display_path(samples_path),
        "fetched_at": data.get("fetched_at", ""),
        "base_url": data.get("base_url", ""),
        "question_count": len(data.get("items") or []),
        "live_claim_count": len(live_claims),
        "live_supported_answer_claims": len(live_samples),
        "question_rows": question_rows,
        "labeled_samples": [asdict(s) for s in labeled],
        "quote_verification": quote_verification,
        "rule_live_all": rule_live_metrics,
        "rule_labeled": rule_metrics,
        "rule_timing": {
            "labeled_ms": round(rule_labeled_ms, 3),
            "live_all_ms": round(rule_all_ms, 3),
            "per_claim_us": round(rule_all_ms * 1000 / max(len(live_samples), 1), 1),
        },
        "llm": llm_info,
        "llm_labeled": llm_metrics,
        "rule_notes": RULE_NOTES,
        "limitations": limitations,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = build_report(payload)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n已写入 {out_json}\n已写入 {out_md}")
    return 0


RULE_NOTES: list[str] = [
    "三个信号：number_mismatch（结论里的数量在引文里一个都对不上）、"
    "no_entity_overlap（结论里的英文实词在引文里一个都没出现）、"
    "focus_missing（问题里的英文实词在引文里一个都没出现）。",
    "判定为保守 AND：flag = number_mismatch AND (no_entity_overlap OR focus_missing)；"
    "结论没有数字、或结论没有任何英文实词时不提供足够证据，宁可不标。",
    "数字归一化支持中文数量级（万亿/十亿/百万/亿/万/千）、英文数量级"
    "（trillion/billion/million/thousand）与 K/M/B/T 缩写；百分数按数值本身比较；"
    "GPT-3、Llama 2 这类模型名里的版本数字会被跳过。",
    "英文实词抽取只取 [A-Za-z]{2,}，小写、去常见停用词、做极简复数归并；"
    "中文词不参与实体匹配（引文是英文，无法做词面交集）。",
    "规则融合在线上全部 supported 结论上逐条耗时为微秒级（见 rule_timing），"
    "成本可忽略，但只能捞明显不相关，不能代替语义判断。",
]


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description="引用支撑度二次核对实验")
    parser.add_argument("--fetch", action="store_true", help="先向线上抓一轮 QA 样本")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    parser.add_argument("--q37-probe", default=str(DEFAULT_Q37_PROBE))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--only", default="", help="--fetch 时只跑指定题号，逗号分隔")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--no-llm", action="store_true", help="关闭 LLM 裁判")
    parser.add_argument("--llm-limit", type=int, default=DEFAULT_LLM_LIMIT)
    args = parser.parse_args()

    # 相对路径按仓库根算，避免 cwd 不同时落错地方。
    for flag in ("questions", "samples", "q37_probe", "out_json", "out_md"):
        value = getattr(args, flag)
        if value and not Path(value).is_absolute():
            setattr(args, flag, str(ROOT / value))

    if args.fetch:
        code = fetch_samples(
            base_url=args.base_url,
            questions_path=Path(args.questions),
            samples_path=Path(args.samples),
            only=args.only,
            k=args.k,
        )
        if code != 0 and not Path(args.samples).exists():
            return code
    return analyze_samples(args)


if __name__ == "__main__":
    raise SystemExit(main())
