"""检索词扩展（query expansion）+ 多路召回。

为什么需要这一层？
用户用中文问 "为什么要除以 sqrt(dk)"，论文是英文的。
BM25 把中文切成 0 个 token，一条都召回不了 —— 词法通道对跨语言完全失明。

做法：先让 LLM 把问题改写成 2~3 条**英文检索式**（同义词、术语、缩写各来一条），
每条各召回一批，再用 RRF 融合。这比只查一次稳，也比上多语言向量模型便宜。

失败必须能降级：模型挂了就退回**内置术语表**（`app.rag.glossary`），表也查不到
才退回原始问题 —— 不能把问答整条链路拖死，也不能让"中文提问"这件事
单点依赖一次大模型调用。
"""

from __future__ import annotations


import os

from app.rag.glossary import expand_offline
from app.parsing.text_index import split_tokens
from app.retrieval.bm25 import Hit, reciprocal_rank_fusion, stem

EXPAND_SYSTEM = """You turn a research question into search queries for a keyword (BM25) index of an English paper.

Rules:
- Output 2-3 SHORT English queries (2-7 words each), not sentences.
- Use the paper's likely terminology (e.g. "scaled dot-product attention", "sqrt dk", "learning rate warmup").
- If the question is already English, give synonyms / alternate phrasings instead.
- Only output JSON: {"queries": ["...", "..."]}"""


def with_offline(question: str, queries: list[str]) -> list[str]:
    """把术语表的检索式并进已有的一组（去重、保持原顺序），空则退回原问题。

    为什么要**并**而不是"二选一"：两条通道错的地方不一样。
    模型改写擅长读懂"会影响吗"这种因果问法，术语表擅长钉住专有名词的精确词形。
    实测 18 题开发集上，模型单独 15/18、术语表单独 16/18，
    合并后 **16/18 且 Hit@3 补齐到 18/18**；留出集 13 题上合并也是 13/13。
    两条都不比对方差，就没有理由只留一条。
    """
    merged = list(queries)
    for extra in expand_offline(question):
        if extra not in merged:
            merged.append(extra)
    return merged or [question]


def expand_query(question: str, *, llm_call=None) -> list[str]:
    """把问题改写成若干条检索式；模型挂了也还有**离线术语表**兜着。"""
    if llm_call is None:
        from app.llm.client import chat_json as llm_call

    try:
        raw = llm_call(
            f"Question: {question}", system=EXPAND_SYSTEM, temperature=0.0
        )
        items = raw.get("queries")
        queries = list(dict.fromkeys(
            q.strip()[:180] for q in items[:6] if isinstance(q, str) and q.strip()
        ))[:3] if isinstance(items, list) else []
    except Exception:  # noqa: BLE001 —— 扩展是增强项，不能变成单点故障
        # 大模型挂了不等于跨语言检索要一起挂：内置术语表是不联网的那条备胎。
        # 纯英文问题表里查不到东西，`expand_offline` 返回空，退回原问题，
        # 行为与加表之前完全一致。
        return with_offline(question, [])

    return with_offline(question, queries)


# 低于这个块数不做两级检索：25 块的论文上，粗筛省的是毫秒，赔的是召回
MIN_CHUNKS_FOR_SECTIONS = 150


def _section_index(retriever):
    """取（或懒建）该检索器的章节索引；小文档返回 None，表示"不适用"。"""
    cached = getattr(retriever, "_section_index_cache", None)
    if cached is not None:
        return cached if cached is not False else None
    chunks = getattr(retriever, "chunks", None) or []
    if len(chunks) < MIN_CHUNKS_FOR_SECTIONS:
        retriever._section_index_cache = False
        return None
    from app.retrieval.sections import build

    index = build(chunks)
    retriever._section_index_cache = index
    return index


def _maybe_rerank(
    hits: list[Hit],
    queries: list[str],
    *,
    rerank: str | None,
    alpha: float,
    terms: int,
    retriever,
) -> list[Hit]:
    """可选重排；`rerank is None` 时原样返回，默认路径不产生任何额外计算。"""
    if rerank is None or not hits:
        return hits
    from app.retrieval.rerank import rerank_hits

    idf = getattr(retriever, "_idf", None) if retriever is not None else None
    return rerank_hits(
        hits, queries, signal=rerank, alpha=alpha, terms=terms, idf=idf
    )


# 章节粗筛每条检索式挑几节。默认 3 是单点问题上的取值；跨章节问题
# （"第 9 章的正则化针对第 8 章哪类误差"）答案分在两处，3 节常常只覆盖到一处。
# 可用环境变量调整，取值需同时看单点与跨章节两类评测，别只顾一头。
SECTION_TOP_K_ENV = "SECTION_TOP_K"


def _section_top_k() -> int:
    raw = os.environ.get(SECTION_TOP_K_ENV, "").strip()
    try:
        value = int(raw) if raw else 3
    except ValueError:
        value = 3
    return max(1, min(value, 20))


# 关系型问法：这类问题的答案常分布在两处（"针对哪类误差""相比有什么区别"）。
# 题面里不一定写章号，所以由服务端按首轮检索到的章节反推"另一处在哪"。
MULTIHOP_AUTO_ENV = "MULTIHOP_AUTO"

RELATIONAL_HINTS = (
    "针对", "相比", "区别", "差异", "各自", "分别", "为什么", "影响",
    "关系", "如何配合", "对比", "versus", "vs.",
)


def looks_relational(question: str) -> bool:
    text = (question or "").lower()
    return any(h in text for h in RELATIONAL_HINTS)


def _chapter_of(section: str) -> int | None:
    """取 section 所属章号；复用章节索引的解析规则，兼容「章标题 › 7.5 小节」。"""
    from app.retrieval.sections import chapter_of

    return chapter_of(section)


def _chapters_by_title(sections, queries: list[str], covered: set[int]) -> set[int] | None:
    """按**章节标题与检索词的重合度**挑章，避开已经覆盖的章号。

    为什么不用"打分前两名"：实测那样会把 19/20 章（伦理、展望）这类泛化度高的章节
    选进来，把真正需要的章挤掉。标题是章节主题的最强信号，用它选章更稳。
    """
    terms: set[str] = set()
    for q in queries:
        terms.update(stem(t) for t in split_tokens(q))
    terms.discard("")
    if not terms:
        return None

    best: list[tuple[float, int]] = []
    for name in sections.names:
        num = _chapter_of(name)
        if num is None or num in covered:
            continue
        title_terms = {stem(t) for t in split_tokens(name)}
        hits = len(terms & title_terms)
        if hits:
            best.append((hits, num))

    if not best:
        return None
    best.sort(key=lambda x: (-x[0], x[1]))
    top = best[0][0]
    picked = {num for hits, num in best if hits == top}
    return picked or None


def _hinted_hits(
    retriever, sections, queries: list[str], chapters: set[int], k: int
) -> list[Hit]:
    """按问题点名的章各取几块，返回（已按章轮转交错的）证据。

    为什么单独再检一次：把整章并进候选之后，块级 BM25 仍然只回分数最高的那一章 ——
    候选变宽了，但 k 条结果依旧被主题更相关的一章占满（实测 k 加到 20 也一样）。
    问题已经明确说了是哪几章，就按章分别取，确保每章都有代表。
    """
    per = max(1, k // max(1, len(chapters)))
    per_chapter: list[list[Hit]] = []
    for num in sorted(chapters):
        positions = sections.positions_of_chapters({num})
        if not positions:
            continue
        rankings = [retriever.search(q, k=per, restrict=positions) for q in queries]
        fused = reciprocal_rank_fusion([r for r in rankings if r], limit=per)
        if fused:
            per_chapter.append(fused)

    if not per_chapter:
        return []
    out: list[Hit] = []
    round_no = 0
    while len(out) < k:
        added = False
        for bucket in per_chapter:
            if round_no < len(bucket):
                out.append(bucket[round_no])
                added = True
                if len(out) >= k:
                    break
        if not added:
            break
        round_no += 1
    return out


def _fused_within(
    retriever, positions: set[int], queries: list[str], *, depth: int
) -> list[Hit]:
    """在给定块位置内做多检索式 RRF；每条检索式多取一点，留给跨检索式共识。"""
    rankings = [retriever.search(q, k=depth, restrict=positions) for q in queries]
    return reciprocal_rank_fusion([r for r in rankings if r], limit=depth)


def _hinted_fusion(
    retriever, sections, queries: list[str], chapters: set[int], k: int
) -> list[Hit]:
    """点名章节内的多路融合，并保证每个点名章节至少有一条证据。

    旧做法按章各取 `k // 章数` 条再轮转，凑满 k 条后完全覆盖全局融合结果。
    实测在「第 12 章注意力 vs 第 11 章循环网络」上，11 章内容与题意不匹配时
    仍占一半名额，模型对剩下证据给不出可溯源结论；同时按章截断 RRF 也丢掉了
    在跨检索式上共识更强的块。改为先在点名章节集合内统一融合，再只给缺席的
    章节补该章首位块，既不丢相关性，也不丢章节覆盖。
    """
    positions = sections.positions_of_chapters(chapters)
    if not positions:
        return []
    depth = max(k + 2, 8)
    fused = _fused_within(retriever, positions, queries, depth=depth)[:k]
    if not fused:
        return []
    out = list(fused)
    covered = {_chapter_of(h.chunk.section) for h in out}
    for num in sorted(chapters):
        if num in covered:
            continue
        chapter_positions = sections.positions_of_chapters({num})
        if not chapter_positions:
            continue
        bucket = _fused_within(retriever, chapter_positions, queries, depth=depth)
        if not bucket:
            continue
        top = bucket[0]
        if top.chunk.index in {h.chunk.index for h in out}:
            continue
        if len(out) >= k:
            out = out[: k - 1]
        out.append(top)
    return out[:k]


DIVERSITY_ENV = "RETRIEVAL_DIVERSITY"


def _diversity_enabled() -> bool:
    return os.environ.get(DIVERSITY_ENV, "").strip().lower() in {"1", "true", "on"}


def _diversify(hits: list[Hit], k: int) -> list[Hit]:
    """按章节轮转取块：避免 6 条证据被同一章占满。

    起因（2026-12-05 实测）：跨章节问题（"第 9 章的正则化针对第 8 章哪类误差"）
    只召回其中一章 —— 章节候选数从 3 加到 8 都没用，瓶颈在融合后只取 k 条、
    而同主题块彼此相似，把另一章整章挤了出去。

    做法：先按原分数取 3k 条候选，再按"章节"轮转挑，凑满 k 条。
    同章内部仍按分数排序，单主题问题本来就只有一章，几乎不受影响。
    """
    if len(hits) <= k:
        return hits
    pool = hits[: max(k * 3, k + 6)]
    buckets: dict[str, list[Hit]] = {}
    order: list[str] = []
    for hit in pool:
        key = (hit.chunk.section or "").strip()
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(hit)

    out: list[Hit] = []
    round_no = 0
    while len(out) < k:
        added = False
        for key in order:
            bucket = buckets[key]
            if round_no < len(bucket):
                out.append(bucket[round_no])
                added = True
                if len(out) >= k:
                    break
        if not added:
            break
        round_no += 1
    return out


def retrieve(
    question: str,
    *,
    retriever=None,
    dense=None,
    k: int = 6,
    llm_call=None,
    expand: bool = True,
    queries: list[str] | None = None,
    trace: dict | None = None,
    rerank: str | None = None,
    rerank_alpha: float = 1.0,
    rerank_terms: int = 1,
    hint_chapters: set[int] | None = None,
    relational: bool = False,
) -> list[Hit]:
    """多路召回 + RRF。词法通道与向量通道并行，各查每一条检索式。

    `dense` 是可选通道，**默认不传**：实测在这套语料上它让 Hit@3 从 100% 掉到 88.9%
    （docs/EXPERIMENTS.md E-004），所以只有显式做消融实验时才该打开。

    `queries` 允许调用方传入已经算好的检索式：CLI 要打印它们，
    不能让"屏幕上展示的那一套"和"真正检索用的那一套"是两次独立采样。

    `rerank` 是可选重排开关（默认 `None`，不改动现有行为）。取值见
    `app.retrieval.rerank.SIGNALS`；`rerank_alpha` 是信号相对名次分的权重，
    `rerank_terms` 指定用前几条检索式的词做重排。
    """
    if queries is None:
        queries = expand_query(question, llm_call=llm_call) if expand else [question]

    # 两级检索：大文档先在章节层粗筛，再只在候选章节内做块级检索。
    # 只在纯词法通道上做 —— 向量通道没有"章节"这个概念，混进来只会让两条路不一致。
    # 粗筛结果不够 k 条时**整条退回全局检索**：宁可多花时间，也不能让召回缩水。
    if trace is not None:
        trace.update({
            "narrowed": False, "candidates": 0, "corpus": 0,
            # 本次是否真的把向量通道接进来了（不等于"向量召回到了结果"）。
            "dense_channel": dense is not None,
        })
    if retriever is not None and dense is None:
        sections = _section_index(retriever)
        if sections is not None:
            corpus = len(retriever.chunks)
            candidates = sections.candidates(queries, top_sections=_section_top_k())
            span = hint_chapters
            # 题面没写章号时的自动反推**默认关闭**：实测不稳定 —— 按打分名次选章会把
            # 19/20 章（伦理、展望）选进来，按标题词面选章又把 6/7 章一起丢掉。
            # 结论：显式章号（题面写了"第 N 章"）才可依赖；自动反推留作可选，
            # 见 MULTIHOP_AUTO_ENV。详见 EXPERIMENTS.md E-068。
            relative_span = bool(
                relational
                and not span
                and os.environ.get(MULTIHOP_AUTO_ENV, "").strip().lower() in {"1", "true", "on"}
            )
            if hint_chapters:
                # 问题点名了章节：把这些章整章并进候选，再走后面的块级检索。
                extra = sections.positions_of_chapters(hint_chapters)
                if extra:
                    candidates = (candidates or set()) | extra
            if candidates:
                narrowed: list[list[Hit]] = []
                for q in queries:
                    hits = retriever.search(q, k=k, restrict=candidates)
                    if hits:
                        narrowed.append(hits)
                fused_narrow = reciprocal_rank_fusion(narrowed, limit=k) if narrowed else []
                extra_span = span
                if relative_span:
                    # 关系型问法没写章号：首轮结果覆盖了哪几章，就去标题最贴题的
                    # 其他章补一次取证，避免"只答一半"。
                    covered = {c for c in (_chapter_of(h.chunk.section) for h in fused_narrow) if c}
                    extra_span = _chapters_by_title(sections, queries, covered)
                if extra_span and sections is not None:
                    if relative_span:
                        hinted = _hinted_hits(
                            retriever, sections, queries, extra_span,
                            max(2, k // 2),
                        )
                    else:
                        hinted = _hinted_fusion(
                            retriever, sections, queries, extra_span, k
                        )
                    if hinted:
                        seen = {h.chunk.index for h in hinted}
                        fused_narrow = (
                            hinted
                            + [h for h in fused_narrow if h.chunk.index not in seen]
                        )[:k]
                if len(fused_narrow) >= k:
                    # 只有真的用了粗筛才记——退回去用全局时，别让界面说"粗筛过"
                    if trace is not None:
                        trace.update({"narrowed": True, "candidates": len(candidates),
                                      "corpus": corpus})
                    return _maybe_rerank(
                        fused_narrow, queries, rerank=rerank,
                        alpha=rerank_alpha, terms=rerank_terms, retriever=retriever,
                    )

    searchers = [s for s in (retriever, dense) if s is not None]
    rankings: list[list[Hit]] = []
    for q in queries:
        for searcher in searchers:
            try:
                hits = searcher.search(q, k=k)
            except Exception:
                if searcher is not dense or retriever is None:
                    raise
                if trace is not None:
                    trace["dense_status"] = "failed"
                # 丢弃部分融合结果，干净地重走词法路径（含长文档章节筛选）。
                return retrieve(
                    question, retriever=retriever, k=k, queries=queries, trace=trace,
                    hint_chapters=hint_chapters, relational=relational, rerank=rerank,
                    rerank_alpha=rerank_alpha, rerank_terms=rerank_terms,
                )
            if hits:
                rankings.append(hits)
    if not rankings:
        return []
    # 等权融合。给首条检索式加权（[1.0, 0.6, 0.6]）在固定检索式的对照实验里
    # 没有带来任何提升（两者都是 66.7%），所以保持最简单的等权。
    # 细节见 docs/EXPERIMENTS.md E-003。
    fused = reciprocal_rank_fusion(rankings, limit=k)
    ranked = _maybe_rerank(
        fused, queries, rerank=rerank,
        alpha=rerank_alpha, terms=rerank_terms, retriever=retriever,
    )
    return _diversify(ranked, k) if _diversity_enabled() else ranked
