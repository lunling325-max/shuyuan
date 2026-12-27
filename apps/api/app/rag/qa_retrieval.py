"""单篇问答共享的召回策略。历史只能提供检索线索，不能提供引文。"""

import os
import re

from app.rag.answer import augment_table_evidence, looks_quantitative
from app.rag.query import expand_query, looks_relational, retrieve, with_offline
from app.retrieval.dense_switch import dense_for

_CHAPTER = re.compile(r"第\s*(\d{1,2})\s*章|chapter\s+(\d{1,2})", re.I)
_FOLLOW = re.compile(
    r"^(?:那[么它这在对每个]|那呢|还有呢|具体呢|为什么呢|接着|上面|上述|前者|后者|"
    r"这个|这些|这种|该(?:方法|模型|算法|实验)|其[中它]|它|他们|它们|"
    r"(?:and |what about |how about |why\??$))|"
    r"\b(?:it|its|they|their|them|that method|this model)\b", re.I,
)
_EXACT = re.compile(r"公式|方程|表\s*\d|图\s*\d|\b(?:eq\.?|equation|figure|table)\s*\d|[=√∑]", re.I)


def contextual_question(req) -> str:
    q = req.question.strip()
    if not req.history or not req.expand or not _FOLLOW.search(q):
        return q
    # 跳过连续的省略句，最多回溯入口已清洗的四轮。禁止拼接先前生成的答案。
    for turn in reversed(req.history):
        topic = turn.question.strip()
        if topic and topic != q and not _FOLLOW.search(topic):
            return f"{topic[:200]} {q}"
    return q


def prepare_qa(paper, req, trace: dict, *, offline=False):
    context = contextual_question(req)
    trace["contextual"] = context != req.question.strip()
    # 仅检索模式绝不向外部模型发送用户问题。两种 API 都可以用内置术语表。
    queries = [context]
    if req.expand:
        if offline or getattr(req, "mode", None) == "retrieve":
            queries = with_offline(context, queries)
        else:
            queries = expand_query(context)
    chapters = {int(a or b) for a, b in _CHAPTER.findall(context)}
    auto = os.getenv("RETRIEVAL_DENSE", "").strip().lower() == "auto"
    exact = chapters or looks_quantitative(req.question) or _EXACT.search(req.question)
    if auto and exact:
        trace["dense_status"] = "precise"
        dense = None
    else:
        dense = dense_for(paper, trace=trace)
    hits = retrieve(
        context, retriever=paper.bm25, k=req.k, expand=req.expand,
        queries=queries, trace=trace, dense=dense, hint_chapters=chapters or None,
        relational=looks_relational(req.question),
    )
    return queries, augment_table_evidence(req.question, hits, paper.bm25.chunks)
