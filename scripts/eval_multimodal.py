"""多模态解析精度基线：公式编号定位 + 表格检出（能自动验证的部分）。

现有扫描件 OCR 评测已由 `scripts/eval_ocr.py` 覆盖（docs/TECH.md §5.1、E-018），
本脚本不重复造轮子，只补两块缺的可自动核验指标：

1. **公式块**：对 `app.parsing.formulas.analyze` 的输出做独立核验：
   - 编号回显：解析出的 `(N)` 是否真的以单独一行的形式出现在它声称的页上；
   - 定位关联：页面独立搜索到的 `(N)` 标记框，是否与公式 bbox 处于同一垂直带
     且位于公式左缘右侧；
   - 编号召回：独立枚举前 40 页文本层里单独成行的 `(N)` 候选，与解析结果求交集；
   - 与 docs/EXPERIMENTS.md E-041 的人工记录逐项对照。
   注意：无编号公式不在任何指标范围内（解析器本来就不认，见 E-041）。

2. **表格**：通过包装 `Page.find_tables()` 记录底层调用耗时与原始检出表数，
   同时跑生产入口 `app.parsing.visuals.analyze` 记录最终保留的表数、标签、行列数
   与总耗时；与 E-032 / E-041 的人工记录对照。
   没有自动 ground truth 判断单元格内容是否正确，本脚本只报告可测项并写明局限。

所有分析使用新的冷缓存目录（build/eval-mm-cache-*），避免命中旧缓存少算耗时；
不修改生产代码、不删除旧文件。

用法（仓库根目录，使用 API 虚拟环境）：

    apps/api/.venv/Scripts/python.exe scripts/eval_multimodal.py
    apps/api/.venv/Scripts/python.exe scripts/eval_multimodal.py --only 1706.03762v7

输出：build/eval-multimodal.json 与 build/eval-multimodal.md。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

DEFAULT_PDF_DIR = ROOT / "pdf"
DEFAULT_OUT_JSON = ROOT / "build" / "eval-multimodal.json"
DEFAULT_OUT_MD = ROOT / "build" / "eval-multimodal.md"
MAX_PAGES_DEFAULT = 40

# 与 app.parsing.formulas.NUMBER 独立的正则：只用于脚本自身的候选枚举与核验。
MARKER_RE = re.compile(r"^\(\s*(\d{1,3}(?:\.\d{1,3})*)\s*\)$")

# docs/EXPERIMENTS.md E-041 的人工记录（七个样本）。
MANUAL_FORMULAS: dict[str, dict] = {
    "1706.03762v7.pdf": {
        "count": 3,
        "numbers": ["1", "2", "3"],
        "pages": [4, 5, 7],
        "source": "E-041",
    },
    "1706.03762v1.pdf": {
        "count": 3,
        "numbers": ["1", "2", "3"],
        "pages": [3, 5, 7],
        "source": "E-041",
    },
    "UnderstandingDeepLearning_02_09_26_C.pdf": {
        "count": 8,
        "numbers": ["2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2"],
        "page_range": [31, 39],
        "source": "E-041",
    },
    "1810.04805_BERT.pdf": {"count": 0, "source": "E-041"},
    "2005.14165_GPT-3.pdf": {"count": 0, "source": "E-041"},
    "2303.08774_GPT-4.pdf": {"count": 0, "source": "E-041"},
    "1706.03762v1_scan.pdf": {"count": 0, "source": "E-041"},
}

# E-032 验收记录（Transformer v7 的 Table 1/2 页码与网格）与 E-041 表格还原记录
# （GPT-3 Table 2.1 含表头 9 行 × 8 列）。
MANUAL_TABLES: dict[str, dict] = {
    "1706.03762v7.pdf": {
        "source": "E-032 验收记录 / E-041",
        "tables": [
            {"label": "Table 1", "page": 6, "rows": 6, "cols": 4},
            {"label": "Table 2", "page": 8, "rows": 11, "cols": 4},
        ],
    },
    "2005.14165_GPT-3.pdf": {
        "source": "E-041",
        "tables": [
            {"label": "Table 2.1", "rows": 9, "cols": 8},
        ],
    },
}

OCR_REFERENCE = {
    "note": "扫描件 OCR 指标已有 eval_ocr.py，本脚本不重跑；下列数字引自 docs/TECH.md §5.1",
    "dpi72_word_f1": 0.866,
    "dpi72_precision": 0.906,
    "dpi72_recall": 0.858,
    "dpi72_glue_rate": 0.002,
    "dpi72_unmatched_non_glued_word_rate": 0.092,
}


def _pct(part: int, whole: int) -> str:
    return "—" if not whole else f"{part / whole * 100:.1f}%"


def _standalone_candidates(doc, max_pages: int) -> list[tuple[int, str]]:
    """独立枚举文本层里单独成行的 `(N)`（不调用 formulas 的检测逻辑）。"""
    out: list[tuple[int, str]] = []
    for index in range(min(max_pages, doc.page_count)):
        page = doc[index]
        text = page.get_text("text")
        if not text.strip():
            continue
        for raw in text.splitlines():
            match = MARKER_RE.match(raw.strip())
            if match:
                out.append((index + 1, match.group(1)))
    return out


def _associate_marker(page, number: str, bbox: tuple[float, float, float, float]) -> bool:
    """页面独立搜索 `(N)`，看是否有标记框与公式 bbox 垂直同带且在左缘右侧。"""
    rects = page.search_for(f"({number})")
    x0, y0, _x1, y1 = bbox
    for rect in rects:
        vertical_overlap = min(rect.y1, y1) - max(rect.y0, y0)
        if vertical_overlap >= -4.0 and rect.x0 >= x0 - 2.0:
            return True
    return False


def _word_aligned_marker(page, number: str, bbox: tuple[float, float, float, float]) -> bool:
    """用完整词元的坐标复核。可发现整页搜索误定位或裁图吞进了右侧编号。"""
    _, y0, x1, y1 = bbox
    for left, top, _, bottom, text, *_ in page.get_text("words"):
        if text == f"({number})" and left >= x1 and y0 - 2 <= (top + bottom) / 2 <= y1 + 2:
            return True
    return False


def _compare_formula_manual(name: str, formula_report) -> dict | None:
    record = MANUAL_FORMULAS.get(name)
    if record is None:
        return None
    actual_pairs = sorted((f.page, f.number) for f in formula_report.formulas)
    count_ok = len(actual_pairs) == record["count"]
    numbers = [f.number for f in formula_report.formulas]
    pages = [f.page for f in formula_report.formulas]
    numbers_ok = True
    pages_ok = True
    if "numbers" in record:
        numbers_ok = sorted(numbers) == sorted(record["numbers"])
    if "pages" in record:
        pages_ok = sorted(pages) == sorted(record["pages"])
    if "page_range" in record:
        low, high = record["page_range"]
        pages_ok = all(low <= p <= high for p in pages)
    return {
        "source": record["source"],
        "expected_count": record["count"],
        "actual_count": len(actual_pairs),
        "count_ok": count_ok,
        "numbers_expected": record.get("numbers"),
        "numbers_actual": sorted(numbers),
        "numbers_ok": numbers_ok,
        "pages_expected": record.get("pages") or record.get("page_range"),
        "pages_actual": sorted(pages),
        "pages_ok": pages_ok,
        "all_ok": count_ok and numbers_ok and pages_ok,
    }


def measure_formulas(path: Path, max_pages: int) -> dict:
    """跑 formulas.analyze 并做独立核验。"""
    import pymupdf
    from app.parsing import formulas

    started = time.perf_counter()
    report = formulas.analyze(str(path), max_pages=max_pages)
    elapsed_ms = (time.perf_counter() - started) * 1000

    doc = pymupdf.open(str(path))
    try:
        candidates = _standalone_candidates(doc, max_pages)
        candidate_set = set(candidates)
        detected_set = {(f.page, f.number) for f in report.formulas}
        details = []
        for formula in report.formulas:
            page = doc[formula.page - 1]
            lines = {line.strip() for line in page.get_text("text").splitlines()}
            marker_line = f"({formula.number})" in lines
            associated = _associate_marker(page, formula.number, formula.bbox)
            details.append(
                {
                    "page": formula.page,
                    "number": formula.number,
                    "label": formula.label,
                    "bbox": [round(v, 1) for v in formula.bbox],
                    "math_ratio": formula.math_ratio,
                    "marker_line_on_page": marker_line,
                    "marker_associated": associated,
                    "marker_word_aligned": _word_aligned_marker(page, formula.number, formula.bbox),
                    "text_preview": formula.text[:120],
                }
            )
        matched_candidates = sorted(candidate_set & detected_set)
        missed_candidates = sorted(candidate_set - detected_set)
        extra_detected = sorted(detected_set - candidate_set)
        total_pages = doc.page_count
    finally:
        doc.close()

    return {
        "file": path.name,
        "pages": total_pages,
        "analyzed_pages": report.analyzed_pages,
        "elapsed_ms": round(elapsed_ms, 1),
        "cached": report.cached,
        "count": len(report.formulas),
        "formulas": details,
        "note": report.note,
        "scanned_pages": list(report.scanned_pages),
        "independent": {
            "candidate_markers": len(candidate_set),
            "matched": len(matched_candidates),
            "recall": round(len(matched_candidates) / len(candidate_set), 4)
            if candidate_set
            else None,
            "missed": [[page, number] for page, number in missed_candidates],
            "extra_detected": [[page, number] for page, number in extra_detected],
            "marker_line_ok": sum(1 for row in details if row["marker_line_on_page"]),
            "marker_associated_ok": sum(1 for row in details if row["marker_associated"]),
        },
        "manual": _compare_formula_manual(path.name, report),
    }


def _compare_table_manual(name: str, tables: list[dict]) -> dict | None:
    record = MANUAL_TABLES.get(name)
    if record is None:
        return None
    results = []
    for expected in record["tables"]:
        matches = [
            t
            for t in tables
            if t["label"] == expected["label"]
            and ("page" not in expected or t["page"] == expected["page"])
        ]
        actual = matches[0] if matches else None
        row_ok = actual is not None and actual["n_rows"] == expected["rows"]
        col_ok = actual is not None and actual["n_cols"] == expected["cols"]
        page_ok = actual is not None and (
            "page" not in expected or actual["page"] == expected["page"]
        )
        results.append(
            {
                "expected": expected,
                "actual": actual,
                "page_ok": page_ok,
                "rows_ok": row_ok,
                "cols_ok": col_ok,
                "all_ok": page_ok and row_ok and col_ok,
            }
        )
    return {
        "source": record["source"],
        "items": results,
        "all_ok": all(item["all_ok"] for item in results),
    }


def measure_tables(path: Path, max_pages: int) -> dict:
    """跑 visuals.analyze，同时记录底层 find_tables 调用耗时与原始检出数。"""
    import pymupdf
    from app.parsing import visuals

    calls: list[dict] = []
    original = pymupdf.Page.find_tables

    def timed_find_tables(self, *args, **kwargs):
        t0 = time.perf_counter()
        result = original(self, *args, **kwargs)
        elapsed = (time.perf_counter() - t0) * 1000
        try:
            raw_tables = len(result.tables)
        except Exception:  # noqa: BLE001 —— 统计包装不应影响正常解析
            raw_tables = 0
        calls.append(
            {"page": self.number + 1, "elapsed_ms": round(elapsed, 1), "tables": raw_tables}
        )
        return result

    pymupdf.Page.find_tables = timed_find_tables  # type: ignore[method-assign]
    try:
        started = time.perf_counter()
        report = visuals.analyze(str(path), max_pages=max_pages)
        analyze_ms = (time.perf_counter() - started) * 1000
    finally:
        pymupdf.Page.find_tables = original  # type: ignore[method-assign]

    tables = [
        {
            "page": table.page,
            "label": table.label,
            "caption": table.caption[:160],
            "n_rows": table.n_rows,
            "n_cols": table.n_cols,
            "bbox": [round(v, 1) for v in table.bbox],
        }
        for table in report.tables
    ]
    calls_with_tables = [row for row in calls if row["tables"]]
    find_tables_ms = sum(row["elapsed_ms"] for row in calls)
    return {
        "file": path.name,
        "pages": report.pages,
        "analyzed_pages": report.analyzed_pages,
        "cached": report.cached,
        "analyze_ms": round(analyze_ms, 1),
        "table_count": len(tables),
        "tables": tables,
        "figure_count": len(report.figures),
        "note": report.note,
        "scanned_pages": list(report.scanned_pages),
        "find_tables": {
            "calls": len(calls),
            "total_ms": round(find_tables_ms, 1),
            "mean_ms": round(find_tables_ms / len(calls), 1) if calls else None,
            "raw_tables_total": sum(row["tables"] for row in calls),
            "pages_with_raw_tables": [
                {"page": row["page"], "tables": row["tables"], "elapsed_ms": row["elapsed_ms"]}
                for row in calls_with_tables
            ],
        },
        "manual": _compare_table_manual(path.name, tables),
    }


def summarize(results: dict) -> dict:
    formula_rows = results.get("formulas") or []
    table_rows = results.get("tables") or []

    total_detected = sum(row["count"] for row in formula_rows)
    total_candidates = sum(row["independent"]["candidate_markers"] for row in formula_rows)
    total_matched = sum(row["independent"]["matched"] for row in formula_rows)
    total_formula_ms = sum(row["elapsed_ms"] for row in formula_rows)
    marker_ok = sum(row["independent"]["marker_line_ok"] for row in formula_rows)
    assoc_ok = sum(row["independent"]["marker_associated_ok"] for row in formula_rows)
    formula_manual = [row["manual"] for row in formula_rows if row["manual"]]
    formula_missed = [
        {"file": row["file"], "missed": row["independent"]["missed"]}
        for row in formula_rows
        if row["independent"]["missed"]
    ]

    total_tables = sum(row["table_count"] for row in table_rows)
    total_raw_tables = sum(row["find_tables"]["raw_tables_total"] for row in table_rows)
    total_ft_calls = sum(row["find_tables"]["calls"] for row in table_rows)
    total_ft_ms = sum(row["find_tables"]["total_ms"] for row in table_rows)
    total_analyze_ms = sum(row["analyze_ms"] for row in table_rows)
    table_manual = [row["manual"] for row in table_rows if row["manual"]]

    return {
        "formula": {
            "pdfs": len(formula_rows),
            "detected_total": total_detected,
            "candidate_total": total_candidates,
            "candidate_matched": total_matched,
            "recall": round(total_matched / total_candidates, 4) if total_candidates else None,
            "marker_line_ok": marker_ok,
            "marker_associated_ok": assoc_ok,
            "marker_word_aligned_ok": sum(
                item["marker_word_aligned"] for row in formula_rows for item in row["formulas"]
            ),
            "total_ms": round(total_formula_ms, 1),
            "manual_checks": len(formula_manual),
            "manual_all_ok": sum(1 for item in formula_manual if item["all_ok"]),
            "missed_by_file": formula_missed,
        },
        "tables": {
            "pdfs": len(table_rows),
            "kept_tables": total_tables,
            "raw_find_tables": total_raw_tables,
            "find_tables_calls": total_ft_calls,
            "find_tables_total_ms": round(total_ft_ms, 1),
            "find_tables_mean_ms": round(total_ft_ms / total_ft_calls, 1)
            if total_ft_calls
            else None,
            "analyze_total_ms": round(total_analyze_ms, 1),
            "manual_checks": len(table_manual),
            "manual_all_ok": sum(1 for item in table_manual if item["all_ok"]),
        },
    }


def build_markdown(payload: dict) -> str:
    summary = payload["summary"]
    fsum = summary["formula"]
    tsum = summary["tables"]
    lines = [
        "# 多模态解析精度基线（公式编号 / 表格检出）",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- PDF 目录：`{payload['pdf_dir']}`（{len(payload['formulas'])} 份），"
        f"每篇最多分析前 {payload['max_pages']} 页；冷缓存目录 `{payload['cache_dir']}`。",
        f"- 扫描件 OCR 不在本脚本重跑范围：{OCR_REFERENCE['note']}。",
        "",
        "## 汇总",
        "",
        "| 项目 | 指标 | 数值 |",
        "|---|---|---|",
        (
            f"| 公式块 | 解析出的编号公式总数 | {fsum['detected_total']} |"
        ),
        (
            f"| 公式块 | 编号回显（`(N)` 在声称页单独成行） | "
            f"{fsum['marker_line_ok']}/{fsum['detected_total']} = "
            f"{_pct(fsum['marker_line_ok'], fsum['detected_total'])} |"
        ),
        (
            f"| 公式块 | 定位关联（全文搜索，标记与公式同垂直带且不越过左缘） | "
            f"{fsum['marker_associated_ok']}/{fsum['detected_total']} = "
            f"{_pct(fsum['marker_associated_ok'], fsum['detected_total'])} |"
        ),
        (
            f"| 公式块 | 词框复核（编号完整词元位于公式右缘外，中心与公式同高，容差 2 pt） | "
            f"{fsum['marker_word_aligned_ok']}/{fsum['detected_total']} |"
        ),
        (
            f"| 公式块 | 独立编号候选召回（文本层单独成行 `(N)`） | "
            f"{fsum['candidate_matched']}/{fsum['candidate_total']} = "
            f"{_pct(fsum['candidate_matched'], fsum['candidate_total'])} |"
        ),
        (
            f"| 公式块 | 与 E-041 人工记录一致（7 份样本） | "
            f"{fsum['manual_all_ok']}/{fsum['manual_checks']} |"
        ),
        (
            f"| 公式块 | 全量解析总耗时 | {fsum['total_ms']} ms |"
        ),
        (
            f"| 表格 | `find_tables()` 原始调用 / 检出表数 | "
            f"{tsum['find_tables_calls']} 次 / {tsum['raw_find_tables']} 张 |"
        ),
        (
            f"| 表格 | 最终保留表数（经行列重建与过滤） | {tsum['kept_tables']} 张 |"
        ),
        (
            f"| 表格 | `find_tables()` 总耗时 / 均值 | "
            f"{tsum['find_tables_total_ms']} ms / {tsum['find_tables_mean_ms']} ms |"
        ),
        (
            f"| 表格 | `visuals.analyze` 总耗时（含表格+插图） | "
            f"{tsum['analyze_total_ms']} ms |"
        ),
        (
            f"| 表格 | 与 E-032/E-041 人工记录一致 | "
            f"{tsum['manual_all_ok']}/{tsum['manual_checks']} |"
        ),
        "",
        "## 逐篇公式块",
        "",
        "| PDF | 页数/分析页 | 编号公式 | 独立候选 | 召回 | 回显 | 定位 | 耗时 | 人工对照 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["formulas"]:
        ind = row["independent"]
        manual = row["manual"]
        manual_cell = "—"
        if manual:
            manual_cell = "✓" if manual["all_ok"] else "✗"
        lines.append(
            f"| {row['file']} | {row['pages']}/{row['analyzed_pages']} | {row['count']} | "
            f"{ind['candidate_markers']} | {_pct(ind['matched'], ind['candidate_markers'])} | "
            f"{ind['marker_line_ok']}/{row['count']} | "
            f"{ind['marker_associated_ok']}/{row['count']} | {row['elapsed_ms']} ms | "
            f"{manual_cell} |"
        )

    lines += [
        "",
        "## 公式编号未命中项",
        "",
    ]
    missed_any = False
    for group in fsum["missed_by_file"]:
        missed_any = True
        pairs = "、".join(f"p.{page} ({num})" for page, num in group["missed"])
        lines.append(f"- `{group['file']}`：{pairs}")
    if not missed_any:
        lines.append("- 无")

    lines += [
        "",
        "## 逐篇表格",
        "",
        "| PDF | 页数/分析页 | 最终表数 | 原始 find_tables 表数 | 调用次数 | find_tables 耗时 | analyze 耗时 | 人工对照 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["tables"]:
        ft = row["find_tables"]
        manual = row["manual"]
        manual_cell = "—"
        if manual:
            manual_cell = "✓" if manual["all_ok"] else "✗"
        lines.append(
            f"| {row['file']} | {row['pages']}/{row['analyzed_pages']} | {row['table_count']} | "
            f"{ft['raw_tables_total']} | {ft['calls']} | {ft['total_ms']} ms | "
            f"{row['analyze_ms']} ms | {manual_cell} |"
        )

    lines += ["", "## 人工记录对照明细", ""]
    for row in payload["formulas"]:
        manual = row["manual"]
        if not manual:
            continue
        lines.append(
            f"- 公式 `{row['file']}`（{manual['source']}）：期望 {manual['expected_count']} 个，"
            f"实测 {manual['actual_count']} 个，编号 {manual['numbers_actual']}，"
            f"页码 {manual['pages_actual']} → {'一致' if manual['all_ok'] else '不一致'}"
        )
    for row in payload["tables"]:
        manual = row["manual"]
        if not manual:
            continue
        lines.append(
            f"- 表格 `{row['file']}`（{manual['source']}）："
            + "；".join(
                f"{item['expected']['label']} 期望 "
                + (f"p.{item['expected']['page']} " if "page" in item["expected"] else "")
                + f"{item['expected']['rows']}×{item['expected']['cols']}，实测 "
                + (
                    f"p.{item['actual']['page']} {item['actual']['n_rows']}×{item['actual']['n_cols']}"
                    if item["actual"]
                    else "未检出"
                )
                + f" → {'一致' if item['all_ok'] else '不一致'}"
                for item in manual["items"]
            )
        )

    lines += ["", "## 局限", ""]
    for line in payload.get("limitations") or []:
        lines.append(f"- {line}")
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description="多模态解析精度基线（公式 / 表格）")
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES_DEFAULT)
    parser.add_argument("--only", default="", help="只跑文件名包含该子串的 PDF")
    args = parser.parse_args()

    for flag in ("pdf_dir", "out_json", "out_md"):
        value = getattr(args, flag)
        if value and not Path(value).is_absolute():
            setattr(args, flag, str(ROOT / value))

    pdf_dir = Path(args.pdf_dir)
    paths = sorted(Path(p) for p in glob.glob(str(pdf_dir / "*.pdf")))
    if args.only:
        paths = [p for p in paths if args.only in p.name]
    if not paths:
        print(f"没有找到 PDF：{pdf_dir}")
        return 1

    cache_dir = Path(tempfile.mkdtemp(prefix="eval-mm-cache-", dir=str(ROOT / "build")))
    # 公式与图表模块按 PAPER_STORE_DIR 的父目录落缓存；指到本轮新目录即冷启动。
    os.environ["PAPER_STORE_DIR"] = str(cache_dir / "papers")

    formula_rows: list[dict] = []
    table_rows: list[dict] = []
    started = time.perf_counter()
    for path in paths:
        print(f"公式 {path.name} ...", flush=True)
        formula_rows.append(measure_formulas(path, args.max_pages))
        print(f"表格 {path.name} ...", flush=True)
        table_rows.append(measure_tables(path, args.max_pages))
        row = formula_rows[-1]
        trow = table_rows[-1]
        print(
            f"  {path.name}: 公式 {row['count']}（候选 {row['independent']['candidate_markers']}，"
            f"召回 {_pct(row['independent']['matched'], row['independent']['candidate_markers'])}），"
            f"表格 {trow['table_count']}（find_tables {trow['find_tables']['raw_tables_total']}，"
            f"{trow['find_tables']['total_ms']} ms）",
            flush=True,
        )

    results = {"formulas": formula_rows, "tables": table_rows}
    summary = summarize(results)
    elapsed = round(time.perf_counter() - started, 2)

    limitations = [
        "公式指标只覆盖「作者写了编号、且编号单独成行的公式」；无编号居中公式不在解析器判据内，"
        "也不在召回分母内。",
        "独立候选口径是文本层里单独成行的 (N)，不等同于全量人工标注。",
        "表格没有自动 ground truth 判断单元格内容/行列是否正确；本脚本只测 `find_tables()` 调用耗时、"
        "原始检出数、最终保留表数及已知样本的人工记录对照，不宣称全库表格准确率。",
        "表格耗时受磁盘缓存影响：本脚本使用新的冷缓存目录；命中缓存后的接口耗时会更低（见 E-041）。",
        "扫描件 OCR 的现有指标（72 dpi 词级 F1 0.866 等）来自 eval_ocr.py 与 docs/TECH.md §5.1，"
        "本脚本未重跑。",
    ]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pdf_dir": str(pdf_dir.relative_to(ROOT)) if pdf_dir.is_relative_to(ROOT) else str(pdf_dir),
        "cache_dir": str(cache_dir.relative_to(ROOT)),
        "max_pages": args.max_pages,
        "wall_seconds": elapsed,
        "summary": summary,
        "formulas": formula_rows,
        "tables": table_rows,
        "ocr_reference": OCR_REFERENCE,
        "limitations": limitations,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = build_markdown(payload)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown, encoding="utf-8")
    print(f"\n{markdown}")
    print(f"已写入 {out_json}\n已写入 {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
