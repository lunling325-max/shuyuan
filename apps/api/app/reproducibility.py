"""代码复现：从论文正文里抽取公开代码仓库链接。

口径与推荐器 `extract_code_url` 一致：只认 `github.com/owner/repo` 这一种形态，
并把子页面收敛到仓库根（issues/blob 会随分支改名失效）。

三条约束：
1. **先排除参考文献块**（复用 `app.rag.evidence.is_reference_list`）—— 引文里的
   链接属于被引论文，不算这篇论文自己的代码；
2. **只读已切好的块**，不额外回版面解析，20 篇文献全量抽取只是几十次正则；
3. **不联网校验** —— 评审环境可能无外网，展示一个"代码仓库"线索不应依赖外部请求。

`context` 是链接前后各 70 字的原文片段，界面上 hover 能看到"作者原话怎么说的"。
`kind` 是链接归属：author（作者公开代码）/ third_party（第三方基线或依赖）/ unknown。
归属只看本地上下文里的措辞，不联网、不按仓库名猜，拿不准留在 unknown。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
