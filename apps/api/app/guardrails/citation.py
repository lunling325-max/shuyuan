"""引用校验守卫（Citation Guardrail）。

原则：**LLM 输出的每一条结论，都必须附带能在原文里逐字找到的引用；否则不予采信。**

这是整个系统对抗幻觉的最后一道闸门，也是"溯源锚点"的产出处：
校验通过的同时就拿到了 (页码, bbox)，前端据此高亮原文。

三级判定：
- supported   : 至少一条引用逐字命中，且所有命中的引用都逐字命中（未命中的引用被忽略并在 reason 中计数）
- weak        : 只有模糊命中（≥阈值），原文可用但需标注不确定性
- unsupported : 一条都对不上 —— 判定为幻觉，整条丢弃
"""

from __future__ import annotations

import difflib
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace

from app.parsing.text_index import Anchor, TextIndex


@dataclass(slots=True)
class Quote:
    """LLM 声称的原文引用。doc 用于多文档场景（如 v1 / v7 对比）。"""

    doc: str
    text: str


@dataclass(slots=True)
class Claim:
    """LLM 输出的一条结论 + 它自带的证据。"""

    text: str
    quotes: list[Quote] = field(default_factory=list)


@dataclass(slots=True)
class VerifiedClaim:
    claim: Claim
    status: str  # supported | weak | unsupported
    anchors: list[Anchor] = field(default_factory=list)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "supported"


# 词元级命中还不够：模型常把 "R^d" 写成 "Rd"、把连字符去掉、把数学符号换成普通字母。
# 这些差异在词元流里会消失，于是"逐字命中"名不副实 —— 实测有一条引文词元全中，
# 字符层面只重合 102/114。真按原文引用，字符相似度应当在 0.95 以上。
CHAR_EXACT_RATIO = 0.95


def _char_ratio(quote: str, source: str) -> float:
    """两段文本的字符相似度（空白折叠后比较）。"""
    left = " ".join((quote or "").split())
    right = " ".join((source or "").split())
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def _math_symbols(text: str) -> Counter[str]:
    """挑出会被词元切分丢掉、但逐字引用不能漏的数学符号。

    词元流只认 [a-z0-9]+，希腊字母、运算符、上标在切分时消失。字符相似度是
    按整句长度算的：一句 60 多字的引文漏掉「α =」仍能拿到 0.968，过了 0.95 的阈值
    （实测 GQA：引文 "For 0.05, ..."、原文 "For α = 0.05, ..."）。
    所以除了总相似度，还单独要求原文里的数学符号在引文中一个不少。

    收录范围：非 ASCII 字母（α/β/μ 等希腊字母与数学字母）、非 ASCII 的 `Sm`
    运算符（× ≤ ≥ ∞ − ± 等）、以及数学上标 `^`。ASCII 的 `=`、`+` 不在此列：
    实测模型常把 `N = 6` 抄成 `N 6`，把它判死会误伤正常问答；连字符、逗号、
    百分号也不在此列，它们本来就允许在词元匹配里被忽略（E-067 的既有行为）。
    """
    counts: Counter[str] = Counter()
    normalized = unicodedata.normalize("NFKC", text or "")
    for ch in normalized:
        category = unicodedata.category(ch)
        non_ascii_letter = not ch.isascii() and category.startswith("L")
        non_ascii_operator = not ch.isascii() and category == "Sm"
        if ch == "^" or non_ascii_letter or non_ascii_operator:
            counts[ch] += 1
    return counts


def _missing_math_symbols(quote: str, source: str) -> list[str]:
    """原文里有、引文里却少了的数学符号（按字符计数，重复出现也要对齐）。"""
    quoted = _math_symbols(quote)
    missing: list[str] = []
    for ch, count in _math_symbols(source).items():
        if quoted.get(ch, 0) < count:
            missing.append(ch)
    return sorted(missing)


def _evidence_rects(evidence) -> dict[str, list[tuple[int, tuple[float, float, float, float]]]]:
    """把本轮证据块摊成「每篇论文一批 (页, 框)」。

    允许传 `Hit` 或 `Chunk`：前者是检索返回的命中，后者是更底层的切块，
    两种在各个调用点都能拿到，不必让调用方先统一形状。
    """
    out: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for doc, items in (evidence or {}).items():
        rects: list[tuple[int, tuple[float, float, float, float]]] = []
        for item in items:
            chunk = getattr(item, "chunk", item)
            rects.extend(getattr(chunk, "rects", ()) or ())
        out[doc] = rects
    return out


def _anchor_in_rects(anchor: Anchor, rects) -> bool:
    """锚点落点是否在本轮证据覆盖的框里。

    用锚点中心点判归属：引用的矩形可能横跨两块的边界，用面积重叠会因为
    「压线一点点」被算成命中；中心点归属只有一种解释，且与界面上高亮的位置一致。
    容差 1pt：PDF 坐标换算有浮点误差，贴着边的情形不该被判成越界。
    """
    cx = (anchor.rect[0] + anchor.rect[2]) / 2
    cy = (anchor.rect[1] + anchor.rect[3]) / 2
    for page, box in rects:
        if page != anchor.page:
            continue
        x0, y0, x1, y1 = box
        if x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1:
            return True
    return False


def verify_claims(
    claims: list[Claim],
    indexes: dict[str, TextIndex],
    *,
    min_similarity: float = 0.90,
    evidence=None,
) -> list[VerifiedClaim]:
    """逐条校验结论。不改写、不补全，只做判定。

    `evidence` 是本轮召回的证据（`{paper_id: [Hit|Chunk, ...]}`）。传了它，
    「逐字命中」还要求引用的落点落在这些证据块的框内 —— 否则模型可以抄论文里
    任何位置的真实句子来支撑一条本轮根本没召回的结论，文字真实但不是证据。
    不传则保持旧行为（只做全文命中判定），供不按块召回的调用方使用。
    """
    results: list[VerifiedClaim] = []
    allowed = _evidence_rects(evidence) if evidence is not None else None

    for claim in claims:
        if not claim.quotes:
            results.append(
                VerifiedClaim(claim=claim, status="unsupported", reason="未提供任何引用")
            )
            continue

        anchors: list[Anchor] = []
        missing_docs: list[str] = []
        outside = 0
        char_mismatch = 0

        for quote in claim.quotes:
            index = indexes.get(quote.doc)
            if index is None:
                missing_docs.append(quote.doc)
                continue
            anchor = index.find(quote.text, min_similarity=min_similarity)
            if anchor is not None and allowed is not None:
                # 引文确实在这一篇里，但要问它在不在**这一轮给模型的证据**里。
                if not _anchor_in_rects(anchor, allowed.get(quote.doc, [])):
                    outside += 1
                    continue
            if anchor is not None and anchor.exact and not anchor.truncated:
                # 词元级已命中，再做一次字符级复核；差太多就按"模糊命中"处理，
                # 让界面标注"原文需人工确认"，而不是打上"逐字"的标签。
                ratio = _char_ratio(quote.text, anchor.source_text)
                missing_symbols = _missing_math_symbols(quote.text, anchor.source_text)
                if ratio < CHAR_EXACT_RATIO or missing_symbols:
                    # 与"逐字"这个宣称保持一致：字符层面不合的引文不采信。
                    # 它既不算命中，也不给出锚点 —— 否则界面上会显示一个
                    # 位置对得上、文字对不上的高亮框，比不给更误导。
                    # 漏掉 α/β/μ 这类数学符号即使总相似度 > 0.95 也按不合处理。
                    char_mismatch += 1
                    continue
            if anchor is not None:
                # 记下这句话出自哪个文档。单篇问答里它恒等于本篇 id，
                # 跨文献对比里才是关键信息：同一条结论的两条引用可能来自不同论文，
                # 界面上必须能分开显示（E-038）。
                # Anchor 是 frozen 的，只能换一个新对象 —— 直接赋值会抛
                # FrozenInstanceError，而调用方通常把异常收进"降级"分支，
                # 结果是所有引用都被判成校验失败（实测 E-038 红过一轮）。
                anchors.append(replace(anchor, doc=quote.doc))

        if not anchors:
            parts: list[str] = []
            if outside:
                parts.append(f"引用未落在本轮证据块内（{outside} 条引用均不在召回范围）")
            if char_mismatch:
                parts.append(f"{char_mismatch} 条引用未通过字符级复核（与原文不一致）")
            reason = "；".join(parts) if parts else "所有引用均未在原文中命中"
            if missing_docs:
                reason += f"（未知文档: {', '.join(missing_docs)}）"
            results.append(VerifiedClaim(claim=claim, status="unsupported", reason=reason))
        elif all(a.exact for a in anchors):
            reason = "逐字命中"
            if any(a.truncated for a in anchors):
                reason += "（引用尾部被截断，已按最长可验证前缀对齐）"
            if outside:
                reason += f"；另有 {outside} 条引用不在本轮证据块内，已忽略"
            if char_mismatch:
                reason += f"；另有 {char_mismatch} 条引用未通过字符级复核，已忽略"
            results.append(
                VerifiedClaim(claim=claim, status="supported", anchors=anchors, reason=reason)
            )
        else:
            worst = _format_similarity(min(a.similarity for a in anchors))
            notes = []
            if outside:
                notes.append(f"另有 {outside} 条引用不在本轮证据块内，已忽略")
            if char_mismatch:
                notes.append(f"另有 {char_mismatch} 条引用未通过字符级复核，已忽略")
            note = "；" + "；".join(notes) if notes else ""
            results.append(
                VerifiedClaim(
                    claim=claim,
                    status="weak",
                    anchors=anchors,
                    reason=f"仅模糊命中（最低相似度 {worst}），原文需人工确认{note}",
                )
            )

    return results


def _format_similarity(value: float) -> str:
    """相似度印到四位、去掉尾零。

    两位小数会把 0.9996 印成「1.00」，界面上就出现「仅模糊命中，相似度 1.00」
    这种自相矛盾的话 —— 用户看到 1.00 会以为这条通过了。
    """
    return f"{value:.4f}".rstrip("0").rstrip(".") or "0"


def summarize(results: list[VerifiedClaim]) -> dict[str, int]:
    """给日志/前端用的统计。"""
    counts = {"supported": 0, "weak": 0, "unsupported": 0}
    for r in results:
        counts[r.status] += 1
    return counts
