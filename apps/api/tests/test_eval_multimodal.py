"""`scripts/eval_multimodal.py` 的离线单测：不依赖 `pdf/` 文件、不跑分析。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_multimodal.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("eval_multimodal_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load_module()


def test_marker_re_matches_only_standalone_numeric_labels():
    assert mod.MARKER_RE.match("(1)")
    assert mod.MARKER_RE.match("(2.1)")
    assert mod.MARKER_RE.match("( 12 )")
    assert not mod.MARKER_RE.match("(A.1)")
    assert not mod.MARKER_RE.match("[1]")
    assert not mod.MARKER_RE.match("1.")
    assert not mod.MARKER_RE.match("Eq. (1)")


def test_compare_formula_manual_matches_transformer_v7_record():
    report = SimpleNamespace(
        formulas=[
            SimpleNamespace(page=4, number="1"),
            SimpleNamespace(page=5, number="2"),
            SimpleNamespace(page=7, number="3"),
        ]
    )
    result = mod._compare_formula_manual("1706.03762v7.pdf", report)
    assert result is not None
    assert result["all_ok"] is True
    assert result["count_ok"] and result["numbers_ok"] and result["pages_ok"]


def test_compare_formula_manual_detects_page_mismatch():
    report = SimpleNamespace(
        formulas=[
            SimpleNamespace(page=4, number="1"),
            SimpleNamespace(page=5, number="2"),
            SimpleNamespace(page=8, number="3"),
        ]
    )
    result = mod._compare_formula_manual("1706.03762v7.pdf", report)
    assert result is not None
    assert result["count_ok"] is True
    assert result["pages_ok"] is False
    assert result["all_ok"] is False


def test_compare_table_manual_matches_and_rejects_dimensions():
    tables = [
        {"label": "Table 1", "page": 6, "n_rows": 6, "n_cols": 4},
        {"label": "Table 2", "page": 8, "n_rows": 11, "n_cols": 4},
    ]
    ok = mod._compare_table_manual("1706.03762v7.pdf", tables)
    assert ok is not None and ok["all_ok"] is True

    wrong = [dict(tables[0]), {**tables[1], "n_cols": 5}]
    bad = mod._compare_table_manual("1706.03762v7.pdf", wrong)
    assert bad is not None and bad["all_ok"] is False


def test_word_marker_checks_full_label_and_excludes_oversized_crops():
    page = SimpleNamespace(get_text=lambda mode: [(548, 278, 559, 287, "(4)", 0, 0, 0)])
    assert mod._word_aligned_marker(page, "4", (344, 267, 531, 299))
    assert not mod._word_aligned_marker(page, "4", (344, 267, 560, 299))
    assert not mod._word_aligned_marker(page, "4", (344, 300, 531, 340))
    assert not mod._word_aligned_marker(page, "44", (344, 267, 531, 299))


def test_associate_marker_checks_vertical_band_and_right_side():
    import pymupdf

    class FakePage:
        def __init__(self, rects):
            self._rects = rects

        def search_for(self, text):
            assert text == "(1)"
            return self._rects

    bbox = (153.0, 341.0, 540.0, 392.0)
    assert mod._associate_marker(
        FakePage([pymupdf.Rect(524, 353, 540, 362)]), "1", bbox
    )
    # 垂直方向离 formula 太远
    assert not mod._associate_marker(
        FakePage([pymupdf.Rect(524, 500, 540, 510)]), "1", bbox
    )
    # 标记跑到公式左缘左边
    assert not mod._associate_marker(
        FakePage([pymupdf.Rect(10, 353, 26, 362)]), "1", bbox
    )
