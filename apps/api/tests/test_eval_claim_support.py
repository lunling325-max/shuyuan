"""`scripts/eval_claim_support.py` 的离线单测：不联网、不调用模型。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_claim_support.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("eval_claim_support_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def test_extract_numbers_normalizes_chinese_and_english_scales():
    assert mod.extract_numbers("1750 亿参数") == [1.75e11]
    assert mod.extract_numbers("175 billion parameters") == [1.75e11]
    assert mod.extract_numbers("450 万句对") == [4.5e6]
    assert mod.extract_numbers("4.5 million sentence pairs") == [4.5e6]
    assert mod.extract_numbers("2 万亿 token") == [2e12]
    assert mod.extract_numbers("2 trillion tokens") == [2e12]


def test_extract_numbers_skips_model_version_digits_and_handles_percent():
    assert mod.extract_numbers("GPT-3 是 1750 亿参数的模型") == [1.75e11]
    assert mod.extract_numbers("Llama 2 有 34B 和 70B") == [34e9, 70e9]
    assert mod.extract_numbers("准确率为 86.4%") == [86.4]


def test_rule_judge_flags_cross_paper_number_and_entity_mismatch():
    verdict = mod.rule_judge(
        "BERT-Large 有多少参数？",
        "BERT-Large 共有 340M 个参数。",
        ["In this paper, we test this hypothesis by training a 175 billion parameter model."],
    )
    assert verdict.flag is True
    assert "number_mismatch" in verdict.signals
    assert "no_entity_overlap" in verdict.signals


def test_rule_judge_is_conservative_when_number_matches():
    """Q1 这类引文没有复述 Transformer/base，但数字 N=6 对得上，不应误杀。"""
    verdict = mod.rule_judge(
        "Transformer 的 base 模型编码器和解码器各有几层？",
        "Transformer 的编码器由 N = 6 个相同的层堆叠而成。",
        ["The encoder is composed of a stack of N = 6 identical layers."],
    )
    assert verdict.flag is False
    assert "number_mismatch" not in verdict.signals


def test_rule_judge_does_not_flag_when_claim_has_no_numbers():
    verdict = mod.rule_judge(
        "这篇论文提出了什么方法？",
        "论文提出 Flash Sparse Attention（FSA）。",
        ["In this work, we propose Flash Sparse Attention (FSA), an alternative kernel."],
    )
    assert verdict.flag is False


def test_rule_judge_known_gap_q37_is_not_flagged():
    """Q37 类答非所问是 E-073 记录过的已知漏检，这里把保守规则的边界钉住。"""
    verdict = mod.rule_judge(
        "vLLM 一共支持多少种编程语言？",
        "vLLM 引擎使用 Python 和 C++/CUDA 编写，共涉及 2 种编程语言。",
        ["The vLLM engine is written in 8.5K lines of Python and 2K lines of C++/CUDA code."],
    )
    assert verdict.flag is False
    assert "number_mismatch" in verdict.signals
