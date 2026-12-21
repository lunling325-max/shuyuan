"""图谱布局的回归测试。

20 篇论文 + 24 篇外部文献的场景下，旧布局只有 37 个环上位置，
多出来的节点全落到默认坐标 (0.5, 0.5)；同时外圈标签互相压住，
前端只能把 43 个标签里的 17 个藏起来。这里用真实图谱的同款输入
（19 篇库内论文 + 24 篇外部文献）做离线布局评估：不依赖 PDF 或 data/papers。
"""

from __future__ import annotations

import math

import pytest

from app.citegraph import (
    _CANVAS_CX,
    _CANVAS_CY,
    _CANVAS_H,
    _CANVAS_SIDE,
    _CANVAS_W,
    _MAX_SHIFT,
    _circle_rect_push,
    _label_box,
    _layout,
    _ring_positions,
)

# 与本地 21 篇文献建出的 43 节点 / 173 边图谱一致（19 个库内簇 + 24 篇外部文献）
PAPERS = [
    ("Deep Residual Learning for Image Recognition", 0.204596, 3),
    ("Attention Is All You Need", 0.19065, 11),
    ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 0.089651, 8),
    ("Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", 0.073183, 7),
    ("FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 0.05245, 5),
    ("Language Models are Few-Shot Learners", 0.043106, 5),
    ("Longformer: The Long-Document Transformer", 0.042689, 4),
    ("Big Bird: Transformers for Longer Sequences", 0.040741, 3),
    ("LLaMA: Open and Efficient Foundation Language Models", 0.038014, 4),
    ("ROFORMER: ENHANCED TRANSFORMER WITH ROTARY POSITION EMBEDDING", 0.03419, 4),
    ("GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 0.031018, 2),
    ("GPT-4 Technical Report", 0.02358, 1),
    ("Llama 2: Open Foundation and Fine-Tuned Chat Models", 0.019447, 0),
    ("Efficient Memory Management for Large Language Model Serving with PagedAttention", 0.019447, 0),
    ("visuals", 0.019447, 0),
    ("DISTFLASHATTN: Distributed Memory-efficient Attention for Long-context LLMs Training", 0.019447, 0),
    ("FSA: An Alternative Efficient Implementation of Native Sparse Attention Kernel", 0.019447, 0),
    ("Single Headed Attention RNN: Stop Thinking With Your Head", 0.019447, 0),
    ("Understanding Deep Learning", 0.019447, 0),
]

EXTERNALS = [
    ("Megatron-lm: Training multi-billion parameter language models using model parallelism", 7),
    ("Generating long sequences with sparse transformers", 7),
    ("TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension", 7),
    ("Language models are unsupervised multitask learners.", 7),
    ("Transformer-XL: Attentive language models beyond a fixed-length context", 6),
    ("RoBERTa: A robustly optimized bert pretraining approach", 6),
    ("Neural machine translation of rare words with subword units", 5),
    ("Sentencepiece: A simple and language independent subword tokenizer and detokenizer", 5),
    ("Palm: Scaling language modeling with pathways.", 5),
    ("Aligning books and movies: Towards story-like visual explanations by watching movies", 5),
    ("Winogrande: An adversarial winograd schema challenge at scale", 4),
    ("Decoupled weight decay regularization", 4),
    ("Outrageously large neural networks: The sparsely-gated mixture-of-experts layer", 4),
    ("Scaling laws for neural language models", 4),
    ("Think you have solved question answering? try arc, the ai2 reasoning challenge", 4),
    ("Training language models to follow instructions with human feedback", 4),
    ("Sequence to sequence learning with neural networks", 4),
    ("Layer normalization", 4),
    ("Adaptive attention span in transformers", 4),
    ("Natural questions: a benchmark for question answering research", 4),
    ("Character-level language modeling with deeper self-attention", 4),
    ("Distilling the knowledge in a neural network", 4),
    ("Semi-supervised sequence learning", 4),
    ("A simple method for commonsense reasoning", 4),
]


def _inputs():
    ranked: list[str] = []
    rank: dict[str, float] = {}
    labels: dict[str, str] = {}
    kinds: dict[str, str] = {}
    cited_by: dict[str, int] = {}
    for i, (title, r, cited) in enumerate(PAPERS):
        nid = f"paper:p{i}"
        ranked.append(nid)
        rank[nid] = r
        labels[nid] = title
        kinds[nid] = "paper"
        cited_by[nid] = cited
    for i, (title, cited) in enumerate(EXTERNALS):
        nid = f"ref:r{i}"
        ranked.append(nid)
        labels[nid] = title
        kinds[nid] = "external"
        cited_by[nid] = cited
    return ranked, rank, labels, kinds, cited_by


def _round_pos(pos):
    return {nid: (round(x, 4), round(y, 4)) for nid, (x, y) in pos.items()}


def _old_ring_layout(ranked: list[str]):
    """旧版固定环布局，留作对照：37 个位置之后全部落到圆心。"""
    rings = [1, 6, 12, 18]
    radii = [0.0, 0.24, 0.40, 0.47]
    pos: dict[str, tuple[float, float]] = {}
    i = 0
    for ring, (cap, r) in enumerate(zip(rings, radii)):
        members = ranked[i : i + cap]
        i += len(members)
        if not members:
            break
        if ring == 0:
            pos[members[0]] = (0.5, 0.5)
            continue
        step = 2 * math.pi / len(members)
        offset = -math.pi / 3 if ring == 1 else -math.pi / 2 + ring * 0.35 + math.pi / len(members)
        for k, node_id in enumerate(members):
            ang = offset + k * step
            pos[node_id] = (0.5 + r * math.cos(ang), 0.5 + r * math.sin(ang))
    # 旧实现在 build_graph 里对没有坐标的节点回落到圆心
    for node_id in ranked:
        pos.setdefault(node_id, (0.5, 0.5))
    return _round_pos(pos)


def _geometry(pos, rank, labels, kinds, cited_by):
    max_rank = max((rank.get(nid, 0.0) for nid in pos if kinds.get(nid) == "paper"), default=1.0) or 1.0
    items = []
    for nid, (nx, ny) in pos.items():
        x = _CANVAS_CX + (nx - 0.5) * _CANVAS_SIDE
        y = _CANVAS_CY + (ny - 0.5) * _CANVAS_SIDE
        if kinds.get(nid) == "paper":
            radius = 10 + 22 * math.sqrt(max(rank.get(nid, 0.0), 0.0) / max_rank)
        else:
            radius = 5 + 2.4 * math.sqrt(cited_by.get(nid, 0))
        box = _label_box(kinds.get(nid, "paper"), labels.get(nid, nid), x, y, radius)
        items.append({"id": nid, "x": x, "y": y, "r": radius, "box": box})
    return items


def _metrics(pos, rank, labels, kinds, cited_by):
    items = _geometry(pos, rank, labels, kinds, cited_by)
    label_label = 0
    label_node = 0
    node_node = 0
    min_node_dist = float("inf")
    out_of_bounds = 0
    for i, a in enumerate(items):
        ax0, ay0, ax1, ay1 = a["box"]
        if ax0 < 0 or ay0 < 0 or ax1 > _CANVAS_W or ay1 > _CANVAS_H:
            out_of_bounds += 1
        for b in items:
            if a is b:
                continue
            if _circle_rect_push(b["x"], b["y"], b["r"], a["box"]) is not None:
                label_node += 1
        for j in range(i + 1, len(items)):
            b = items[j]
            bx0, by0, bx1, by1 = b["box"]
            if ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0:
                label_label += 1
            dist = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            min_node_dist = min(min_node_dist, dist)
            if dist < a["r"] + b["r"]:
                node_node += 1
    return {
        "label_label": label_label,
        "label_node": label_node,
        "node_node": node_node,
        "min_node_dist": min_node_dist,
        "out_of_bounds": out_of_bounds,
    }


def test_label_box_matches_frontend_rules():
    """标签包围盒要和 apps/web/index.html renderGraph 的估算一致。"""
    # 圆心处的节点：标签写在正上方，水平居中
    box = _label_box("paper", "Short", 380.0, 280.0, 20.0)
    assert box == pytest.approx((364.75, 242.0, 395.25, 263.0))

    # 右侧节点：两行折行，anchor=start，从节点外侧向右铺
    box = _label_box("paper", "Attention Is All You Need", 510.0, 280.0, 20.0)
    assert box == pytest.approx((538.0, 268.5, 635.6, 308.5))

    # 贴右边界时翻到左侧，避免文字被裁掉
    box = _label_box("paper", "Attention Is All You Need", 630.0, 280.0, 20.0)
    assert box == pytest.approx((504.4, 268.5, 602.0, 308.5))

    # 外部文献只保留一行短名（14 字符含省略号），宽度按 6.1px/字
    box = _label_box("external", "A very long external reference title", 510.0, 280.0, 8.0)
    assert box[2] - box[0] == pytest.approx(14 * 6.1)
    assert box == pytest.approx((526.0, 274.5, 611.4, 295.5))


def test_ring_layout_places_nodes_beyond_37_without_piling_at_centre():
    """旧的 37 个位置上限会让第 38 个之后的节点全堆在圆心。"""
    ranked = [f"n{i}" for i in range(60)]
    rank = {nid: 1.0 / (i + 1) for i, nid in enumerate(ranked)}
    pos = _layout(ranked, rank)
    assert pos["n0"] == (0.5, 0.5)
    assert len(pos) == 60
    assert len(set(pos.values())) == 60
    for x, y in pos.values():
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def test_large_graph_layout_clears_label_overlaps_and_stays_deterministic():
    """43 节点图谱：标签互相重叠对数清零，坐标仍在 [0,1]，且结果可重复。"""
    ranked, rank, labels, kinds, cited_by = _inputs()

    before_pos = _old_ring_layout(ranked)
    before = _metrics(before_pos, rank, labels, kinds, cited_by)
    # 旧布局确实存在两类问题：圆心 6 个节点重合 + 大量标签相撞
    assert len(set(before_pos.values())) == 37
    assert before["min_node_dist"] == 0.0
    assert before["label_label"] >= 20
    assert before["node_node"] >= 10

    pos = _round_pos(
        _layout(ranked, rank, labels=labels, kinds=kinds, cited_by=cited_by)
    )
    after = _metrics(pos, rank, labels, kinds, cited_by)

    assert after["label_label"] == 0
    assert after["label_node"] == 0
    assert after["node_node"] == 0
    assert after["out_of_bounds"] == 0
    assert after["min_node_dist"] > 0
    assert len(set(pos.values())) == len(ranked) == 43
    assert pos[ranked[0]] == (0.5, 0.5)
    assert list(pos) == ranked
    for x, y in pos.values():
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

    # 相对新的初始环位置只做小幅松弛，不会把布局整体推乱
    base = _round_pos(_ring_positions(ranked))
    shifts = [
        math.hypot((pos[nid][0] - base[nid][0]) * _CANVAS_SIDE,
                   (pos[nid][1] - base[nid][1]) * _CANVAS_SIDE)
        for nid in ranked
    ]
    assert max(shifts) <= _MAX_SHIFT * _CANVAS_SIDE + 0.2
    assert sum(shifts) / len(shifts) < 20.0

    again = _round_pos(
        _layout(ranked, rank, labels=labels, kinds=kinds, cited_by=cited_by)
    )
    assert again == pos
