"""在仓库根运行。需要 Pandoc、Chrome/Edge 和 API 环境中的 PyMuPDF。

默认写入 build/docs/。--sync-toc 会把核验通过的页码同步回 docs/TECH.md。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf
from ui_smoke import find_browser

ROOT = Path(__file__).resolve().parents[1]
PAGE_NUMBER = re.compile(r'(?<=<span class="p">)\d+(?=</span>)')


def render(source: str, tmp: Path, browser: str, title: str) -> Path:
    html = tmp / "report.html"
    pdf = tmp / "report.pdf"
    subprocess.run([
        "pandoc", "-f", "gfm", "-t", "html5", "-s", "--embed-resources",
        "--resource-path=docs", "--css=docs/print.css", "--metadata", f"title={title}",
        "--fail-if-warnings", "-o", str(html),
    ], input=source, encoding="utf-8", cwd=ROOT, check=True)
    subprocess.run([
        browser, "--headless=new", "--disable-gpu", "--no-first-run",
        "--disable-extensions", "--disable-background-networking", "--no-pdf-header-footer",
        f"--user-data-dir={tmp / 'profile'}", f"--print-to-pdf={pdf}", html.as_uri(),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=True)
    return pdf


def compact(text: str) -> str:
    return "".join(text.split())


def headings(doc, source: str) -> list[list]:
    # 限定 h2/h3 印刷字号，避免正文提及标题或目录本身被误认。
    expected = [(len(tag) - 1, name) for tag, name in
                re.findall(r"^(#{2,3}) (.+)$", source, re.MULTILINE) if name != "目录"]
    actual = []
    for page in doc:
        for block in page.get_text("dict", flags=0)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                if not spans or not 11 <= spans[0]["size"] < 17:
                    continue
                name = "".join(s["text"] for s in spans).strip()
                if name and name != "目录":
                    actual.append((name, page.number + 1))
    if len(actual) != len(expected):
        raise ValueError(f"PDF 标题数 {len(actual)} 与源文档 {len(expected)} 不同，请检查分页或换行")
    result = []
    for (level, title), (printed, page) in zip(expected, actual):
        if compact(title) != compact(printed):
            raise ValueError(f"第 {page} 页标题不匹配 {title!r} / {printed!r}")
        result.append([level, title, page])
    return result


def link_rows(doc, toc: list[list]) -> None:
    page = doc[0]
    rows = [w for w in page.get_text("words")
            if w[0] > page.rect.width - 60 and w[1] < page.rect.height - 28 and w[4].isdigit()]
    rows.sort(key=lambda w: w[1])
    if [int(w[4]) for w in rows] != [number for _, _, number in toc]:
        raise ValueError("目录未完整排在首页或印刷页码有误")
    for row, (_, _, target) in zip(rows, toc):
        page.insert_link({
            "kind": pymupdf.LINK_GOTO, "page": target - 1, "to": pymupdf.Point(0, 0),
            "from": pymupdf.Rect(28, row[1], row[2], row[3]),
        })


def build(base: str, target: Path, browser: str, sync: bool) -> None:
    path = ROOT / "docs" / (base + ".md")
    original = source = path.read_text(encoding="utf-8")
    for _ in range(3):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pdf = render(source, Path(tmp), browser, source.splitlines()[0].lstrip("# "))
            with pymupdf.open(pdf) as doc:
                toc = headings(doc, source)
                if base == "TECH":
                    labels = re.findall(r'<span class="t">(.+?)</span>', source)
                    if labels != [item[1] for item in toc] or len(PAGE_NUMBER.findall(source)) != len(toc):
                        raise ValueError("请先同步目录标题与正文标题")
                    numbers = iter(str(item[2]) for item in toc)
                    updated = PAGE_NUMBER.sub(lambda _, values=numbers: next(values), source)
                    if updated != source:
                        source = updated
                        continue
                    link_rows(doc, toc)
                    if len(doc) > 30:
                        raise ValueError(f"技术文档共 {len(doc)} 页，超过 30 页")
                doc.set_toc(toc)
                result = doc.tobytes(garbage=3, deflate=True)
            with pymupdf.open(stream=result, filetype="pdf") as check:
                links = [link for link in check[0].get_links() if link["kind"] == pymupdf.LINK_GOTO]
                if check.get_toc() != toc or (base == "TECH" and len(links) != len(toc)):
                    raise ValueError("书签或内部链接与目录不一致")
                if any(not page.get_text().strip() for page in check):
                    raise ValueError("输出中存在空白页")
                print(f"{target.name}  {len(check)} 页，{len(toc)} 个书签，{len(links)} 条目录链接")
            target.write_bytes(result)
            if sync and source != original:
                path.write_text(source, encoding="utf-8", newline="\n")
            return
    raise ValueError("目录分页连续变化，需人工检查")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/docs")
    parser.add_argument("--sync-toc", action="store_true")
    args = parser.parse_args()
    browser_path = find_browser()
    if not browser_path:
        raise RuntimeError("未找到浏览器，请设置 CHROME_PATH")
    args.out.mkdir(exist_ok=True, parents=True)
    build("TECH", args.out / "01-技术文档.pdf", browser_path, args.sync_toc)
    build("INTRO", args.out / "04-作品介绍.pdf", browser_path, False)
