"""Multi-Agent 路由：按任务类型把工具集与提示词切给不同的专才 agent。

为什么需要路由，而不是让一个通用 agent 拿着 10 个工具硬做：
工具越多，模型选错的概率越大（10 个里挑 1 个 vs 3 个里挑 1 个），提示词也越难写准。
真实任务其实分得挺清 —— 问某篇论文的事实、查库内影响力排名、看外部有没有新论文、
诊断扫描件。把任务先分派给对口的专才，规划空间立刻小一圈。

路由是**确定性关键词匹配**，不调模型：
- 可解释：界面会显示"这次由哪个角色处理、命中哪个关键词"；
- 可复现：同一句话永远路由到同一个角色，评测结论不会被路由抖动污染；
- 可回退：没有命中任何角色时，交回通用 agent（10 个工具全开），行为与加路由之前一致。

代价也要说清楚：关键词路由认不了太绕的问法。绕的问法会落到通用角色，
能力不降级，只是没享受到"空间变小"的好处。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Role:
    name: str
    title: str
    keywords: tuple[str, ...]
    tools: tuple[str, ...]
    hint: str


# 四个专才 + 一个通用。工具集是"够用"而不是"相关"：
# 少给一个工具，模型就少一次选错的机会；但只要该角色真需要，就必须给全。
ROLES: tuple[Role, ...] = (
    Role(
        name="reader",
        title="阅读问答",
        keywords=("多少", "几个", "是什么", "为什么", "怎么", "如何", "依据", "原文",
                  "什么意思", "what", "how many", "why"),
        tools=("list_papers", "get_paper", "search_library", "answer_question", "find_code_repo"),
        hint="你负责在单篇或少数几篇论文里找事实、给原文依据。优先用 answer_question 取证。",
    ),
    Role(
        name="analyst",
        title="图谱与版本分析",
        keywords=("基石", "桥梁", "中介中心性", "核心", "引用", "被引", "排名", "影响力", "版本", "改动",
                  "区别", "对比", "哪些版本", "pageRank", "betweenness", "citation"),
        tools=("list_papers", "citation_graph", "find_main_papers", "compare_versions", "get_paper", "find_code_repo"),
        hint="你负责库内引用结构、基石论文与同一论文多版本之间的差异。",
    ),
    Role(
        name="explorer",
        title="外部检索",
        keywords=("arxiv", "最新", "新论文", "外面", "外部", "最近发表", "搜一下", "找找"),
        tools=("search_arxiv", "list_papers", "get_paper"),
        hint="你负责到 arXiv 上只读检索；这个工具不会下载或入库，别把它当成获取全文的手段。",
    ),
    Role(
        name="inspector",
        title="文档诊断",
        keywords=("扫描", "文字层", "ocr", "表格", "图片", "插图", "识别", "清晰"),
        tools=("list_papers", "get_paper", "scan_pdf", "find_tables"),
        hint="你负责诊断文档形态（扫描件、文字层）与表格结构。",
    ),
)

GENERAL = Role(
    name="general",
    title="通用",
    keywords=(),
    tools=(),          # 空表示"不限制"，沿用全部工具
    hint="",
)


def route(task: str) -> tuple[Role, str]:
    """返回 (角色, 命中的关键词)。没有命中返回通用角色，关键词为空串。

    最长匹配确定主角色，同长度按 ROLES 顺序。跨角色任务合并工具集。
    """
    text = (task or "").lower()
    best: tuple[Role, str] | None = None
    for role in ROLES:
        for kw in role.keywords:
            if kw.lower() in text:
                if best is None or len(kw) > len(best[1]):
                    best = (role, kw)
    if best is None:
        return GENERAL, ""
    # 一条任务可能同时要求查图谱、核对原文、找代码。保留主角色，合并所需工具权限。
    matched = [r for r in ROLES if any(k.lower() in text for k in r.keywords)]
    if len(matched) == 1:
        return best
    primary, keyword = best
    return Role(
        name=primary.name, title=" / ".join(r.title for r in matched),
        keywords=primary.keywords,
        tools=tuple(dict.fromkeys(tool for r in matched for tool in r.tools)),
        hint=" ".join(r.hint for r in matched),
    ), keyword


def tools_for(role: Role, registry):
    """按角色裁一个工具子集；通用角色返回原注册表。"""
    if not role.tools:
        return registry
    return registry.subset(role.tools)
