"""代码复现：从论文正文里抽取代码仓库链接、数据集/资源链接与复现声明。

代码仓库口径与推荐器 `extract_code_url` 一致：只认 `github.com/owner/repo` 这一种形态，
并把子页面收敛到仓库根（issues/blob 会随分支改名失效）。

在代码仓库之外，同一模块还做两张离线画像：
- `extract_data_links`：数据集 / 模型仓库 / 基准页面等资源链接；
- `extract_repro_statements`：包含「代码 / 数据可用性」措辞的声明句子；
- `reproducibility_profile`：按论文 id 缓存以上两项，供 `deps.paper_out` 使用。

三条约束：
1. **先排除参考文献块**（复用 `app.rag.evidence.is_reference_list`）—— 引文里的
   链接与声明属于被引论文，不计入这篇论文；
2. **只读已切好的块**，不额外回版面解析，20 篇文献全量抽取只是几十次正则；
3. **不联网校验** —— 评审环境可能无外网，展示复现线索不应依赖外部请求。
   仓库可达性核验是单独的按需端点（`repo_statuses` / `check_repo_status`），
   失败只返回 unknown / unreachable，不会被列表与画像抽取调用。

`context` 是链接前后各 70 字的原文片段，界面上 hover 能看到"作者原话怎么说的"。
`kind` 是链接归属：author（作者公开代码）/ third_party（第三方基线或依赖）/ unknown。
归属只看本地上下文里的措辞，不联网、不按仓库名猜，拿不准留在 unknown。
资源链接只认明确域名与路径形态；声明句子只认具体措辞，宁可少抓。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

_GITHUB = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/"
    r"([A-Za-z0-9][A-Za-z0-9-]{0,38})/([A-Za-z0-9_.-]{1,100})",
    re.IGNORECASE,
)
# github.com 的功能页不是仓库：/features、/topics 这类路径不该被当成代码
_SKIP_OWNERS = frozenset({
    "features", "topics", "marketplace", "sponsors", "orgs", "about", "pricing",
    "login", "join", "settings", "explore", "search", "trending", "enterprise",
    "site", "readme", "collections", "events", "customer-stories", "security",
})
_TRAILING = ".,;:!?)]}>\"'`，。；：）】」》"
MAX_LINKS = 6
CONTEXT_RADIUS = 70
MAX_CONTEXT_CHARS = 160

AUTHOR = "author"
THIRD_PARTY = "third_party"
UNKNOWN = "unknown"

# 判定归属前先把上下文裁成"这条链接自己的片段"：
# 其他 URL 当作分隔（否则上一条脚注的 "code available at" 会算到下一条链接头上），
# PDF 抽出的 "https: //github.com" 这类断行写法先拼回去。
_SCHEME_FIX = re.compile(r"https?\s*:\s*//\s*", re.IGNORECASE)
_URL_TOKEN = re.compile(r"(?:https?://|www\.)\S+|github\.com/\S+", re.IGNORECASE)
_TARGET = "__target__"
_OTHER_URL = "__url__"

# 否定/第三方措辞优先级高于作者措辞：同一句里既有 "our code" 又有 "baseline"
# 时不能判成作者代码。这里的模式刻意写得具体，避免 "compared to its alternatives"
# 这类描述自家结果的话把作者仓库误判成第三方。
_THIRD_PARTY_PATTERNS = (
    re.compile(r"\bbaselines?\b"),
    re.compile(r"\bwe\s+compare\b"),
    re.compile(r"\bcompared\s+(?:to|with|against)\b"),
    re.compile(r"\bimplemented\s+(?:based\s+on|on\s+top\s+of)\b"),
    re.compile(r"\bwe\s+follow\b"),
    re.compile(
        r"\bfollow(?:ing|s)?\s+(?:the\s+)?(?:\[\d+\]|work|paper|approach|implementation|"
        r"code|repo|repository|setup|training|method|baseline|prior|previous|original|"
        r"https?://|github\.com|__target__)\b"
    ),
    re.compile(r"\bborrow(?:ed|s|ing)?\b"),
    re.compile(r"\bpretrained\s+(?:model|models|checkpoint|weights)\s+from\b"),
    re.compile(r"\bdataset\b"),
    re.compile(r"\badopt(?:ed|s)?\s+code\b"),
    re.compile(r"\buses?\b.{0,60}\bcode\b"),
    re.compile(r"\bas\s+a\s+starting\s+point\b"),
    re.compile(r"\bstarting\s+point\b"),
    re.compile(r"\breproduction\s*\["),
    re.compile(r"\bas\s+mentioned\s+in\b"),
    re.compile(r"\bthird[- ]party\b"),
    re.compile(r"\bother\s+(?:work|works|repo|repository|implementation|code|method|methods)\b"),
    re.compile(r"\bexternal\s+(?:repo|repository|code|library|package)\b"),
    re.compile(r"\b(?:dependency|dependencies)\b"),
)

# 作者公开代码的常见发布措辞。仍需先过一遍第三方模式。
_AUTHOR_PATTERNS = (
    re.compile(r"\bour\s+(?:source\s+)?code\b"),
    re.compile(r"\bour\s+implementation\b"),
    re.compile(r"\bwe\s+(?:will\s+)?(?:release|open[- ]source|make\s+(?:our\s+)?code\s+available)\b"),
    re.compile(r"\b(?:source\s+)?code\s+(?:for|of)\s+this\s+paper\b"),
    re.compile(
        r"(?<![a-z])(?:source\s+)?code(?:\s+samples?)?\s+(?:is\s+|are\s+)?"
        r"(?:publicly\s+)?(?:available|released|open[- ]sourced)\b"
    ),
    re.compile(r"\bavailable\s+on\s+github\b"),
)


@dataclass(frozen=True, slots=True)
class CodeLink:
    url: str
    context: str = ""
    section: str = ""
    page: int = 0
    kind: str = UNKNOWN


def _link_segment(context: str, url: str = "") -> str:
    """裁出与当前链接同段、且被其他 URL 隔开的文本，供关键词匹配。"""
    text = _SCHEME_FIX.sub("https://", " ".join((context or "").split()))
    if not text:
        return ""
    target = (url or "").strip()
    if not target:
        matches = list(_URL_TOKEN.finditer(text))
        if matches:
            target = matches[-1].group(0)
    marked = False
    if target:
        candidates = [target]
        if "://" in target:
            candidates.append(target.split("://", 1)[1])
        lowered = text.lower()
        for cand in candidates:
            if not cand:
                continue
            idx = lowered.find(cand.lower())
            if idx >= 0:
                text = text[:idx] + f" {_TARGET} " + text[idx + len(cand):]
                marked = True
                break
    text = _URL_TOKEN.sub(f" {_OTHER_URL} ", text)
    if marked:
        pieces = [p for p in text.split(_OTHER_URL) if _TARGET in p]
        if pieces:
            return " ".join(pieces)
    return text


def classify_link(context: str, url: str = "") -> str:
    """判断链接归属：author / third_party / unknown，纯函数、不联网。"""
    segment = _link_segment(context, url).lower()
    if not segment:
        return UNKNOWN
    if any(p.search(segment) for p in _THIRD_PARTY_PATTERNS):
        return THIRD_PARTY
    if any(p.search(segment) for p in _AUTHOR_PATTERNS):
        return AUTHOR
    return UNKNOWN


def _clean_repo(repo: str) -> str:
    repo = repo.rstrip(_TRAILING)
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    return repo.rstrip(_TRAILING)


def _context(text: str, start: int, end: int) -> str:
    flat = " ".join(text[max(0, start - CONTEXT_RADIUS): end + CONTEXT_RADIUS].split())
    return flat[:MAX_CONTEXT_CHARS]


def extract_code_links(chunks) -> list[CodeLink]:
    """按出现顺序返回去重后的代码仓库链接；引文块里的链接不算。

    同一个仓库在正文里可能出现多次（脚注一次、实现细节一次）：展示仍用首次出现
    的位置与 context，归属判断则把各处上下文都看一遍，避免首处只是裸链接就漏判。
    """
    from app.rag.evidence import is_reference_list

    records: list[tuple[str, str, str, int]] = []
    occurrences: dict[str, list[str]] = {}
    seen: set[str] = set()
    for chunk in chunks:
        text = getattr(chunk, "text", "") or ""
        if "github" not in text.lower():
            continue
        if is_reference_list(chunk):
            continue
        for match in _GITHUB.finditer(text):
            owner, repo = match.group(1), _clean_repo(match.group(2))
            if owner.lower() in _SKIP_OWNERS or not repo or repo in {".", ".."}:
                continue
            url = f"https://github.com/{owner}/{repo}"
            key = url.lower()
            context = _context(text, match.start(), match.end())
            if key in seen:
                occurrences[key].append(context)
                continue
            if len(records) >= MAX_LINKS:
                continue
            seen.add(key)
            occurrences[key] = [context]
            records.append((
                url,
                context,
                getattr(chunk, "section", "") or "",
                int(getattr(chunk, "page_start", 0) or 0),
            ))

    links: list[CodeLink] = []
    for url, context, section, page in records:
        kinds = {classify_link(ctx, url) for ctx in occurrences[url.lower()]}
        if THIRD_PARTY in kinds:
            kind = THIRD_PARTY
        elif AUTHOR in kinds:
            kind = AUTHOR
        else:
            kind = UNKNOWN
        links.append(CodeLink(url=url, context=context, section=section, page=page, kind=kind))
    return links


# ---------------------------------------------------------------------------
# 数据集 / 资源链接
# ---------------------------------------------------------------------------

MAX_DATA_LINKS = 6
DATASET = "dataset"
MODEL = "model"
RESOURCE = "resource"

DATA = "data"
CODE = "code"

_DATA_TRAILING = _TRAILING + "”’、"

# 只认明确域名。github.com 归代码仓库抽取，这里不重复收。
_RESOURCE_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9.-])"
    r"(?:(?:https?://)?(?:www\.)?)"
    r"(?P<host>huggingface\.co|hf\.co|zenodo\.org|kaggle\.com|paperswithcode\.com|"
    r"osf\.io|figshare\.com|data\.mendeley\.com|codeocean\.com|modelscope\.cn)"
    r"(?P<path>/[^\s<>\"'`\]\)\}]*)?",
    re.IGNORECASE,
)
# Zenodo 的常见入口是 DOI 形式，规范化到 zenodo.org/records/<id>。
_ZENODO_DOI = re.compile(
    r"(?<![A-Za-z0-9.-])(?:https?://)?(?:dx\.)?doi\.org/10\.5281/zenodo\.(\d+)",
    re.IGNORECASE,
)

# huggingface.co 的功能页与文档页不是模型/数据集仓库。
_HF_SKIP = frozenset({
    "docs", "blog", "blogposts", "papers", "models", "datasets", "spaces", "tasks",
    "learn", "course", "pricing", "login", "join", "settings", "search", "orgs",
    "organizations", "new", "enterprise", "daily", "help", "terms", "privacy",
    "security", "api", "oauth", "autotrain", "jobs", "inference-endpoints",
})
_HF_SUBPAGES = frozenset({
    "tree", "blob", "resolve", "raw", "viewer", "src", "refs", "commits",
    "discussions", "blame", "history",
})
_PWC_SKIP = frozenset({"login", "signup", "about", "search", "api", "contact"})
_OSF_SKIP = frozenset({"login", "signup", "dashboard", "search", "settings", "about"})


@dataclass(frozen=True, slots=True)
class DataLink:
    """数据集 / 模型仓库 / 基准页面链接。"""

    url: str
    context: str = ""
    section: str = ""
    page: int = 0
    kind: str = RESOURCE


def _clean_resource_path(raw: str) -> list[str]:
    path = (raw or "").split("#", 1)[0].split("?", 1)[0]
    path = path.rstrip(_DATA_TRAILING).rstrip("/")
    return [p for p in path.split("/") if p]


def _hf_resource(parts: list[str]) -> tuple[str, str] | None:
    if not parts:
        return None
    head = parts[0].lower()
    if head == "datasets":
        rest = parts[1:]
        if not rest:
            return None
        # 现代形态 datasets/<owner>/<name>，旧形态 datasets/<name>；子页面收敛到根。
        if len(rest) >= 3 and rest[2].lower() in _HF_SUBPAGES:
            rest = rest[:2]
        elif len(rest) >= 2 and rest[1].lower() in _HF_SUBPAGES:
            rest = rest[:1]
        elif len(rest) > 2:
            rest = rest[:2]
        return "https://huggingface.co/datasets/" + "/".join(rest), DATASET
    if head == "spaces":
        if len(parts) >= 3:
            return "https://huggingface.co/spaces/" + "/".join(parts[1:3]), RESOURCE
        return None
    if head in _HF_SKIP:
        return None
    # 模型卡：/<owner>/<model>；单段路径可能是机构页，不猜。
    if len(parts) >= 2:
        return "https://huggingface.co/" + "/".join(parts[:2]), MODEL
    return None


def _classify_resource(host: str, parts: list[str]) -> tuple[str, str] | None:
    """把候选域名与路径收敛成规范 URL 与类别；认不出返回 None。"""
    host = host.lower()
    if host == "hf.co":
        host = "huggingface.co"
    if not parts:
        return None
    if host == "huggingface.co":
        return _hf_resource(parts)
    if host == "zenodo.org":
        if len(parts) >= 2 and parts[0].lower() in {"record", "records"} and parts[1].isdigit():
            return f"https://zenodo.org/records/{parts[1]}", RESOURCE
        return None
    if host == "kaggle.com":
        if parts[0].lower() == "datasets" and len(parts) >= 3:
            return f"https://kaggle.com/datasets/{parts[1]}/{parts[2]}", DATASET
        return None
    if host == "paperswithcode.com":
        if parts[0].lower() in _PWC_SKIP:
            return None
        return "https://paperswithcode.com/" + "/".join(parts), RESOURCE
    if host == "osf.io":
        if parts[0].lower() in _OSF_SKIP:
            return None
        return f"https://osf.io/{parts[0]}", RESOURCE
    if host == "figshare.com":
        kind = DATASET if any(p.lower() == "dataset" for p in parts) else RESOURCE
        return "https://figshare.com/" + "/".join(parts), kind
    if host == "data.mendeley.com":
        if parts[0].lower() == "datasets" and len(parts) >= 2:
            return f"https://data.mendeley.com/datasets/{parts[1]}", DATASET
        return None
    if host == "codeocean.com":
        if len(parts) >= 2 and parts[0].lower() in {"capsule", "capsules"}:
            return f"https://codeocean.com/capsule/{parts[1]}", RESOURCE
        return None
    if host == "modelscope.cn":
        head = parts[0].lower()
        if head == "datasets" and len(parts) >= 3:
            return "https://modelscope.cn/datasets/" + "/".join(parts[1:3]), DATASET
        if head == "models" and len(parts) >= 3:
            return "https://modelscope.cn/models/" + "/".join(parts[1:3]), MODEL
        return None
    return None


def extract_data_links(chunks) -> list[DataLink]:
    """按出现顺序返回去重后的数据集 / 模型 / 资源链接；引文块里的链接不算。"""
    from app.rag.evidence import is_reference_list

    links: list[DataLink] = []
    seen: set[str] = set()
    for chunk in chunks:
        text = getattr(chunk, "text", "") or ""
        if not text or is_reference_list(chunk):
            continue
        candidates: list[tuple[int, int, str, str]] = []
        for match in _RESOURCE_CANDIDATE.finditer(text):
            host = match.group("host") or ""
            parts = _clean_resource_path(match.group("path") or "")
            classified = _classify_resource(host, parts)
            if classified is not None:
                url, kind = classified
                candidates.append((match.start(), match.end(), url, kind))
        for match in _ZENODO_DOI.finditer(text):
            candidates.append((
                match.start(), match.end(),
                f"https://zenodo.org/records/{match.group(1)}", RESOURCE,
            ))
        candidates.sort(key=lambda item: item[0])
        for start, end, url, kind in candidates:
            key = url.lower()
            if key in seen:
                continue
            if len(links) >= MAX_DATA_LINKS:
                return links
            seen.add(key)
            links.append(DataLink(
                url=url,
                context=_context(text, start, end),
                section=getattr(chunk, "section", "") or "",
                page=int(getattr(chunk, "page_start", 0) or 0),
                kind=kind,
            ))
    return links


# ---------------------------------------------------------------------------
# 复现声明句子
# ---------------------------------------------------------------------------

MAX_STATEMENTS = 6
MAX_STATEMENT_CHARS = 240

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？])|(?<=[.!?])\s+|(?<=\.)(?=\d{1,2}\s)")

_EN_CODE_AVAIL = re.compile(
    r"\b(?:source\s+)?codes?(?:\s+samples?)?"
    r"(?:\s*(?:,\s*(?:and\s+)?|and\s+)(?:data(?:\s*sets?)?|datasets?|models?|weights?))*"
    r"\s*(?:is|are|will\s+be)?\s*"
    r"(?:publicly\s+|freely\s+|openly\s+|now\s+)?"
    r"(?:available|released|open[- ]?sourced|made\s+(?:publicly\s+)?available)\b",
    re.IGNORECASE,
)
_EN_DATA_AVAIL = re.compile(
    r"\b(?:data(?:\s*sets?)?|datasets?)\b\s*"
    r"(?:is|are|will\s+be)\s+"
    r"(?:publicly\s+|freely\s+|openly\s+|now\s+)?"
    r"(?:available|released|open(?:ly)?\s+available|made\s+(?:publicly\s+)?available)\b",
    re.IGNORECASE,
)
# 省略系动词的写法只认明确的公开位置，避免 "public dataset available on BigQuery" 这类泛述。
_EN_DATA_AVAIL_AT = re.compile(
    r"\b(?:data(?:\s*sets?)?|datasets?)\b\s+"
    r"(?:(?:publicly|freely|openly)\s+)?"
    r"(?:available\s+(?:at\s+https?://|on\s+(?:github|huggingface|zenodo|kaggle|gitlab)\b|"
    r"via\s+https?://|from\s+(?:the\s+)?authors?\b|upon\s+request|on\s+request|"
    r"in\s+the\s+supplementary)|released\s+(?:at\s+https?://|on\s+(?:github|huggingface|zenodo|kaggle)))\b",
    re.IGNORECASE,
)
_EN_WE_RELEASE = re.compile(
    r"\b(?:we|authors?|the\s+authors?)\s+(?:will\s+|also\s+|further\s+|hereby\s+)?"
    r"(?:release|open[- ]?source|publicly\s+(?:release|provide)|"
    r"make\s+(?:our\s+)?(?:source\s+)?(?:code|codes|data(?:\s*sets?)?|datasets?|models?|weights?)"
    r"\s+(?:publicly\s+)?available)\b",
    re.IGNORECASE,
)
_ZH_CODE = re.compile(
    r"(?:源)?代码(?:已|已经|将|将会|现)?(?:开源|公开|发布|开放|可获取|可用)"
    r"|(?:我们|本文|作者)(?:已|已经|将|会)?(?:开源|公开|发布|释出)(?:了)?(?:的)?(?:源)?代码"
)
_ZH_DATA = re.compile(
    r"数据(?:集)?(?:已|已经|将|将会|现)?(?:公开|开放|发布|共享|可获取|可用)"
    r"|(?:我们|本文|作者)(?:已|已经|将|会)?(?:开源|公开|发布|共享|释出)(?:了)?(?:的)?数据(?:集)?"
)
# 稀缺语境（"very little labeled data is available"）属于泛述，不作为可用性声明。
_SCARCITY = re.compile(
    r"\b(?:little|few|limited|scarce|insufficient|no)\s+(?:\w+\s+){0,4}(?:data|code)s?\b",
    re.IGNORECASE,
)
# 泛述："data is available from many different sources" / "available en masse"。
_DATA_GENERIC_AFTER = re.compile(
    r"\b(?:available|released)\s+(?:en\s+masse|"
    r"from\s+(?:many|multiple|different|various|other|third[- ]party))\b",
    re.IGNORECASE,
)

_CODE_HINT = re.compile(
    r"\b(?:source\s+)?codes?\b|\bgithub\b|\brepositor(?:y|ies)\b|\bimplementation\b|代码|源码",
    re.IGNORECASE,
)
_DATA_HINT = re.compile(
    r"\bdata(?:\s*sets?)?\b|\bdatasets?\b|\bcorpus\b|\bcorpora\b|数据",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ReproStatement:
    """正文里提到代码 / 数据可用性的句子。"""

    text: str
    section: str = ""
    page: int = 0
    kind: str = UNKNOWN


def _statement_kind(sentence: str) -> str | None:
    """命中声明返回 kind，未命中返回 None。kind 由命中的规则决定，不靠词袋猜。"""
    code_hit = bool(_EN_CODE_AVAIL.search(sentence) or _ZH_CODE.search(sentence))
    data_hit = bool(
        _EN_DATA_AVAIL.search(sentence)
        or _EN_DATA_AVAIL_AT.search(sentence)
        or _ZH_DATA.search(sentence)
    )
    release_hit = bool(_EN_WE_RELEASE.search(sentence))
    if not (code_hit or data_hit or release_hit):
        return None
    if not release_hit and (
        _SCARCITY.search(sentence)
        or (data_hit and not code_hit and _DATA_GENERIC_AFTER.search(sentence))
    ):
        return None
    if code_hit:
        return CODE
    if data_hit:
        return DATA
    # 仅 "we release" 措辞：按句子里的资源词归类，无法归类留 unknown（如发布模型）。
    if _CODE_HINT.search(sentence):
        return CODE
    if _DATA_HINT.search(sentence):
        return DATA
    return UNKNOWN


def _truncate_statement(sentence: str) -> str:
    if len(sentence) <= MAX_STATEMENT_CHARS:
        return sentence
    return sentence[: MAX_STATEMENT_CHARS - 1].rstrip() + "…"


def extract_repro_statements(chunks) -> list[ReproStatement]:
    """按出现顺序返回去重后的复现声明句子；引文块不算，最多 6 条。"""
    from app.rag.evidence import is_reference_list

    statements: list[ReproStatement] = []
    seen: set[str] = set()
    for chunk in chunks:
        text = getattr(chunk, "text", "") or ""
        if not text or is_reference_list(chunk):
            continue
        flat = " ".join(text.split())
        if not flat:
            continue
        for piece in _SENTENCE_SPLIT.split(flat):
            sentence = piece.strip()
            if not sentence:
                continue
            kind = _statement_kind(sentence)
            if kind is None:
                continue
            key = sentence.lower()
            if key in seen:
                continue
            if len(statements) >= MAX_STATEMENTS:
                return statements
            seen.add(key)
            statements.append(ReproStatement(
                text=_truncate_statement(sentence),
                section=getattr(chunk, "section", "") or "",
                page=int(getattr(chunk, "page_start", 0) or 0),
                kind=kind,
            ))
    return statements


# ---------------------------------------------------------------------------
# 按论文缓存画像
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ReproducibilityProfile:
    datasets: tuple[DataLink, ...] = ()
    statements: tuple[ReproStatement, ...] = ()


# registry.py 不在本模块的改动范围内，因此缓存留在模块级 dict；键为 (paper.id, 块数)，
# 论文 id 在库内唯一，块数用于避免同 id 不同切块内容的合成对象误命中。
_PROFILE_CACHE: dict[tuple[str, int], ReproducibilityProfile] = {}
_PROFILE_LOCK = threading.Lock()


def reproducibility_profile(paper) -> ReproducibilityProfile:
    """返回论文的离线复现画像（数据集/资源链接 + 声明句子），按论文缓存。"""
    chunks = getattr(paper, "chunks", None) or []
    paper_id = str(getattr(paper, "id", "") or "")
    if not paper_id:
        return ReproducibilityProfile(
            datasets=tuple(extract_data_links(chunks)),
            statements=tuple(extract_repro_statements(chunks)),
        )
    key = (paper_id, len(chunks))
    cached = _PROFILE_CACHE.get(key)
    if cached is not None:
        return cached
    with _PROFILE_LOCK:
        cached = _PROFILE_CACHE.get(key)
        if cached is None:
            cached = ReproducibilityProfile(
                datasets=tuple(extract_data_links(chunks)),
                statements=tuple(extract_repro_statements(chunks)),
            )
            _PROFILE_CACHE[key] = cached
    return cached


# ---------------------------------------------------------------------------
# 仓库可达性核验（按需、可选、离线降级）
# ---------------------------------------------------------------------------
#
# 画像抽取本身保持离线；这里只在用户点击「核验仓库」时请求 GitHub 公开 API。
# 约束：短超时、小并发、进程内 TTL 缓存；任何失败都收敛成状态枚举，不抛给路由。

REPO_OK = "ok"
REPO_NOT_FOUND = "not_found"
REPO_RATE_LIMITED = "rate_limited"
REPO_UNREACHABLE = "unreachable"
REPO_UNKNOWN = "unknown"

REPO_TIMEOUT_SECONDS = 4.0
REPO_CACHE_TTL = 3600.0
REPO_FAILURE_TTL = 300.0
REPO_MAX_WORKERS = 4
REPO_MAX_URLS = 12
_REPO_MAX_BODY_BYTES = 1_000_000


@dataclass(frozen=True, slots=True)
class RepoStatus:
    """一个仓库链接的核验结果；取不到的字段保持 None / 空串。"""

    url: str
    status: str = REPO_UNKNOWN
    archived: bool | None = None
    stars: int | None = None
    pushed_at: str = ""
    checked_at: str = ""
    error: str = ""


_REPO_CACHE: dict[str, tuple[RepoStatus, float]] = {}
_REPO_LOCK = threading.Lock()


def _repo_clock() -> float:
    return time.monotonic()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clear_repo_status_cache() -> None:
    """清空核验缓存（测试与手工重置用）。"""
    with _REPO_LOCK:
        _REPO_CACHE.clear()


def normalize_github_repo(url: str) -> tuple[str, str, str] | None:
    """把 GitHub 仓库链接收敛成 `(规范 URL, owner, repo)`；非仓库链接返回 None。

    只认 `github.com/<owner>/<repo>`，子页面（tree/blob/issues）也收敛到仓库根。
    其他域名一律跳过，避免把核验端点变成任意地址探测。
    """
    raw = (url or "").strip()
    if not raw:
        return None
    if not re.match(r"^https?://", raw, re.IGNORECASE):
        if raw.lower().startswith(("github.com/", "www.github.com/")):
            raw = "https://" + raw
        else:
            return None
    try:
        parsed = urllib.parse.urlsplit(raw)
        port = parsed.port
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"github.com", "www.github.com"}:
        return None
    if port not in (None, 80, 443):
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], _clean_repo(parts[1])
    if owner.lower() in _SKIP_OWNERS or not repo or repo in {".", ".."}:
        return None
    return f"https://github.com/{owner}/{repo}", owner, repo


def _repo_status_from_response(url: str, raw_body: bytes, checked_at: str) -> RepoStatus:
    try:
        data = json.loads(raw_body.decode("utf-8", "replace"))
    except ValueError:
        return RepoStatus(
            url=url, status=REPO_UNKNOWN, checked_at=checked_at,
            error="GitHub API 返回内容无法解析",
        )
    if not isinstance(data, dict):
        return RepoStatus(
            url=url, status=REPO_UNKNOWN, checked_at=checked_at,
            error="GitHub API 返回内容格式异常",
        )
    archived = data.get("archived")
    stars = data.get("stargazers_count")
    pushed_at = data.get("pushed_at")
    return RepoStatus(
        url=url,
        status=REPO_OK,
        archived=archived if isinstance(archived, bool) else None,
        stars=stars if isinstance(stars, int) and not isinstance(stars, bool) else None,
        pushed_at=pushed_at if isinstance(pushed_at, str) else "",
        checked_at=checked_at,
    )


def _fetch_repo_status(url: str, owner: str, repo: str) -> RepoStatus:
    """请求 GitHub 公开仓库 API。任何异常都收敛成状态，不向上抛出。"""
    checked_at = _now_iso()
    api_url = (
        "https://api.github.com/repos/"
        + urllib.parse.quote(owner, safe="")
        + "/"
        + urllib.parse.quote(repo, safe="")
    )
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "research-assistant-repro-check",
    }
    # 可选：配置了 GITHUB_TOKEN 时提高限流额度；绝不记录或回传该值。
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(api_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=REPO_TIMEOUT_SECONDS) as resp:
            body = resp.read(_REPO_MAX_BODY_BYTES)
        return _repo_status_from_response(url, body, checked_at)
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 0) or 0)
        if code == 404:
            status = REPO_NOT_FOUND
        elif code in (403, 429):
            status = REPO_RATE_LIMITED
        elif code >= 500:
            status = REPO_UNREACHABLE
        else:
            status = REPO_UNKNOWN
        return RepoStatus(
            url=url, status=status, checked_at=checked_at, error=f"GitHub API HTTP {code}"
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return RepoStatus(
            url=url, status=REPO_UNREACHABLE, checked_at=checked_at,
            error=f"请求失败：{type(reason).__name__}",
        )
    except Exception as exc:  # noqa: BLE001 —— 核验是可选增强，绝不能拖垮请求
        return RepoStatus(
            url=url, status=REPO_UNKNOWN, checked_at=checked_at,
            error=f"核验异常：{type(exc).__name__}",
        )


def _cache_ttl(status: str) -> float:
    if status in (REPO_OK, REPO_NOT_FOUND):
        return REPO_CACHE_TTL
    return REPO_FAILURE_TTL


def _cached_repo_status(canonical: str) -> RepoStatus | None:
    now = _repo_clock()
    with _REPO_LOCK:
        entry = _REPO_CACHE.get(canonical.lower())
        if entry is None:
            return None
        result, expires_at = entry
        if now >= expires_at:
            _REPO_CACHE.pop(canonical.lower(), None)
            return None
        return result


def _store_repo_status(canonical: str, result: RepoStatus) -> None:
    expires_at = _repo_clock() + _cache_ttl(result.status)
    with _REPO_LOCK:
        _REPO_CACHE[canonical.lower()] = (result, expires_at)


def check_repo_status(url: str) -> RepoStatus:
    """核验单个仓库链接；同一仓库在 TTL 内命中缓存，不发第二次请求。"""
    normalized = normalize_github_repo(url)
    if normalized is None:
        return RepoStatus(
            url=url, status=REPO_UNKNOWN, checked_at=_now_iso(),
            error="仅支持 GitHub 仓库链接",
        )
    canonical, owner, repo = normalized
    cached = _cached_repo_status(canonical)
    if cached is not None:
        return cached
    result = _fetch_repo_status(canonical, owner, repo)
    _store_repo_status(canonical, result)
    return result


def repo_statuses(urls: list[str]) -> list[RepoStatus]:
    """批量核验（按输入顺序返回、去重、小并发、非 GitHub 跳过）。"""
    cleaned = [u for u in (urls or []) if isinstance(u, str) and u.strip()]
    cleaned = cleaned[:REPO_MAX_URLS]
    if not cleaned:
        return []

    results: dict[str, RepoStatus] = {}
    pending: dict[str, tuple[str, str, str]] = {}
    for raw in cleaned:
        normalized = normalize_github_repo(raw)
        if normalized is None:
            results[raw] = RepoStatus(
                url=raw, status=REPO_UNKNOWN, checked_at=_now_iso(),
                error="仅支持 GitHub 仓库链接",
            )
            continue
        canonical, owner, repo = normalized
        if canonical in results or canonical in pending:
            continue
        cached = _cached_repo_status(canonical)
        if cached is not None:
            results[canonical] = cached
        else:
            pending[canonical] = (canonical, owner, repo)

    if pending:
        workers = min(REPO_MAX_WORKERS, len(pending))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="repo-check") as pool:
            futures = {
                pool.submit(_fetch_repo_status, canonical, owner, repo): canonical
                for canonical, owner, repo in pending.values()
            }
            for future, canonical in futures.items():
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = RepoStatus(
                        url=canonical, status=REPO_UNKNOWN, checked_at=_now_iso(),
                        error=f"核验异常：{type(exc).__name__}",
                    )
                _store_repo_status(canonical, result)
                results[canonical] = result

    out: list[RepoStatus] = []
    for raw in cleaned:
        normalized = normalize_github_repo(raw)
        if normalized is None:
            out.append(results[raw])
        else:
            out.append(results[normalized[0]])
    return out
