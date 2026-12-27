#!/usr/bin/env python3
"""轻量 UI 冒烟检查：只用标准库与本机 Chrome/Edge（不依赖 websockets）。

检查内容：
1. 首页可加载，静态 HTML 与渲染后 DOM 均有 11 个视图导航按钮；
2. 文献库、阅读器的关键静态元素存在（含「仅有代码」筛选按钮）；
3. 文献库非空时，渲染出的论文行数量与 /api/papers 一致，
   带 code_links 的文献在列表中显示「有代码」标记；
4. 文献库非空时，用 `#reader/<id>` 深链打开一篇带代码仓库的文献，
   核对阅读器已载入、#paper-code 显示代码仓库（有复现画像时再核对 #paper-repro）。

用法：
    # 自动启动本地后端（随机空闲端口；PAPER_STORE_DIR 默认仓库 data/papers，PDF_AUTOLOAD=0）
    python scripts/ui_smoke.py --start-server

    # 检查已经在运行的服务
    python scripts/ui_smoke.py --url http://127.0.0.1:8017

说明：
- 本机 Chrome 访问公网 IP 可能被客户端策略拦截（ERR_BLOCKED_BY_CLIENT）。
  脚本检测到空白 DOM 时会提示改用本地地址或 --start-server。
- 文献库为空时（例如 CI 干净克隆），导航与静态元素照常检查，
  依赖库内数据的检查记为 SKIP，退出码仍为 0。
- 退出码：0 全部通过（含 SKIP）；1 有检查失败；2 环境问题（找不到浏览器/后端未就绪）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VIEWS = [
    "library", "reader", "version", "compare", "cross", "graph",
    "retrieve", "recommend", "review", "agent", "copilot",
]
STATIC_IDS = [
    "rows", "empty-row", "lib-code-only", "view-library", "view-reader",
    "paper-pick", "paper-code", "paper-repro", "paper-abstract",
]
VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class DomSnapshot(HTMLParser):
    """收集冒烟检查需要的元素：导航按钮、指定 id 的元素、文献行。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nav_buttons: list[str] = []
        self.ids: set[str] = set()
        self.id_attrs: dict[str, dict[str, str | None]] = {}
        self.id_text: dict[str, list[str]] = {}
        self.rows: list[dict] = []
        self._stack: list[tuple[str, dict[str, str | None]]] = []
        self._open_ids: list[str] = []
        self._row: dict | None = None

    def _inside_nav(self) -> bool:
        return any(attrs.get("id") == "nav" for _, attrs in self._stack)

    def _record_element(self, attr_map: dict[str, str | None]) -> str | None:
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
            self.id_attrs[elem_id] = attr_map
            self.id_text.setdefault(elem_id, [])
        return elem_id

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key: value for key, value in attrs}
        if tag == "button" and "data-v" in attr_map and self._inside_nav():
            self.nav_buttons.append(attr_map.get("data-v") or "")
        elem_id = self._record_element(attr_map)
        if tag == "tr" and "data-has-code" in attr_map:
            self._row = {"has_code": attr_map.get("data-has-code") == "1", "text": []}
        if tag in VOID_TAGS:
            return
        self._stack.append((tag, attr_map))
        if elem_id:
            self._open_ids.append(elem_id)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key: value for key, value in attrs}
        if tag == "button" and "data-v" in attr_map and self._inside_nav():
            self.nav_buttons.append(attr_map.get("data-v") or "")
        self._record_element(attr_map)

    def handle_data(self, data: str) -> None:
        for elem_id in self._open_ids:
            self.id_text.setdefault(elem_id, []).append(data)
        if self._row is not None:
            self._row["text"].append(data)

    def handle_endtag(self, tag: str) -> None:
        idx = None
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                idx = i
                break
        if idx is None:
            return
        popped = self._stack[idx:]
        del self._stack[idx:]
        for _, attr_map in reversed(popped):
            elem_id = attr_map.get("id")
            if not elem_id:
                continue
            for j in range(len(self._open_ids) - 1, -1, -1):
                if self._open_ids[j] == elem_id:
                    del self._open_ids[j]
                    break
        if tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def parse_dom(html: str) -> DomSnapshot:
    snap = DomSnapshot()
    snap.feed(html)
    snap.close()
    return snap


def text_of(snap: DomSnapshot, elem_id: str) -> str:
    return " ".join("".join(snap.id_text.get(elem_id, [])).split())


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.skipped = 0

    def ok(self, name: str, detail: str = "") -> None:
        self.passed += 1
        print(f"PASS  {name}{'：' + detail if detail else ''}")

    def fail(self, name: str, detail: str = "") -> None:
        self.failed += 1
        print(f"FAIL  {name}{'：' + detail if detail else ''}")

    def skip(self, name: str, detail: str = "") -> None:
        self.skipped += 1
        print(f"SKIP  {name}{'：' + detail if detail else ''}")

    def finish(self) -> int:
        print()
        print(f"结果：{self.passed} 项 PASS，{self.failed} 项 FAIL，{self.skipped} 项 SKIP")
        return 1 if self.failed else 0


def _opener_for(url: str) -> urllib.request.OpenerDirector:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host in LOOPBACK_HOSTS:
        # 本地地址绕过系统代理，避免代理把 127.0.0.1 转发出去。
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def http_get(url: str, timeout: float = 15.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "ui-smoke/1.0"})
    with _opener_for(url).open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def is_loopback_url(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "") in LOOPBACK_HOSTS


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _has_uvicorn(python: str) -> bool:
    try:
        proc = subprocess.run(
            [python, "-c", "import uvicorn, fastapi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def find_server_python() -> str:
    candidates = [
        os.environ.get("UI_SMOKE_PYTHON", ""),
        sys.executable,
        str(ROOT / "apps" / "api" / ".venv" / "Scripts" / "python.exe"),
        str(ROOT / "apps" / "api" / ".venv" / "bin" / "python"),
    ]
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if candidate != sys.executable and not Path(candidate).exists():
            continue
        if _has_uvicorn(candidate):
            return candidate
    raise RuntimeError(
        "找不到装有 uvicorn 与 fastapi 的 Python；可设 UI_SMOKE_PYTHON 指定，"
        "或在 apps/api 下用 `uv run --frozen python ../../scripts/ui_smoke.py` 运行"
    )


def _tail(path: Path, limit: int = 1500) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:].strip()
    except OSError:
        return ""


def start_local_server(
    paper_dir: Path,
    *,
    autoload: bool = False,
    timeout: float = 30.0,
    port: int | None = None,
) -> tuple[str, Callable[[], None]]:
    port = port or free_port()
    base = f"http://127.0.0.1:{port}"
    python = find_server_python()
    env = os.environ.copy()
    env["PAPER_STORE_DIR"] = str(Path(paper_dir).resolve())
    env["PDF_AUTOLOAD"] = "1" if autoload else "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("RATE_LIMIT_PER_MINUTE", "0")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ui-smoke-srv-"))
    log_path = tmp_dir / "server.log"
    log_fh = open(log_path, "wb")
    proc = subprocess.Popen(
        [
            python, "-m", "uvicorn", "app.api.main:app",
            "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning",
        ],
        cwd=str(ROOT / "apps" / "api"),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    cleaned = False

    def cleanup() -> None:
        nonlocal cleaned
        if cleaned:
            return
        cleaned = True
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        try:
            log_fh.close()
        except OSError:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    try:
        deadline = time.time() + timeout
        last_error = ""
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"本地服务提前退出（退出码 {proc.returncode}）\n{_tail(log_path)}"
                )
            try:
                status, _ = http_get(f"{base}/api/health", timeout=2.0)
                if status == 200:
                    return base, cleanup
                last_error = f"HTTP {status}"
            except Exception as exc:  # noqa: BLE001 —— 服务还没起完，继续等
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.3)
        raise RuntimeError(
            f"等待 {base}/api/health 超时（{timeout:g}s）：{last_error}\n{_tail(log_path)}"
        )
    except Exception:
        cleanup()
        raise


def find_browser(explicit: str | None = None) -> str | None:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(explicit)
        if found:
            return found
        raise RuntimeError(f"--browser 指定的可执行文件不存在：{explicit}")

    for env_name in ("UI_SMOKE_BROWSER", "CHROME_PATH", "CHROME"):
        value = os.environ.get(env_name, "").strip()
        if value and Path(value).expanduser().is_file():
            return str(Path(value).expanduser())

    candidates: list[str] = []
    if os.name == "nt":
        roots = [
            os.environ.get("PROGRAMFILES", ""),
            os.environ.get("PROGRAMFILES(X86)", ""),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rels = [
            ("Google", "Chrome", "Application", "chrome.exe"),
            ("Microsoft", "Edge", "Application", "msedge.exe"),
        ]
        for root in roots:
            if not root:
                continue
            for rel in rels:
                candidates.append(str(Path(root).joinpath(*rel)))

    for cmd in (
        "google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
        "msedge", "microsoft-edge", "microsoft-edge-stable", "chrome",
    ):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    candidates.extend([
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/snap/bin/chromium",
        "/usr/bin/microsoft-edge",
        "/usr/bin/microsoft-edge-stable",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ])

    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


def dump_dom(browser: str, url: str, budget_ms: int, timeout: float = 90.0) -> tuple[str, str]:
    """用无头 Chrome/Edge 等待虚拟时间后导出渲染后的 DOM。"""
    with tempfile.TemporaryDirectory(prefix="ui-smoke-profile-", ignore_cleanup_errors=True) as profile:
        cmd = [
            browser, "--headless=new", "--disable-gpu", "--no-first-run",
            "--no-default-browser-check", "--disable-extensions",
            "--disable-background-networking", "--disable-sync", "--mute-audio",
            "--hide-scrollbars", f"--user-data-dir={profile}",
            f"--virtual-time-budget={budget_ms}", "--dump-dom", url,
        ]
        if sys.platform.startswith("linux"):
            cmd.insert(1, "--disable-dev-shm-usage")
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                cmd.insert(1, "--no-sandbox")
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return "", f"Chrome/Edge 在 {timeout:g}s 内未返回"
        except OSError as exc:
            return "", f"启动浏览器失败：{exc}"
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0 and not stdout.strip():
            return "", f"退出码 {proc.returncode}：{stderr.strip()[:500]}"
        return stdout, stderr


def check_nav(report: Report, found: list[str], label: str) -> None:
    missing = [view for view in EXPECTED_VIEWS if view not in found]
    extra = [view for view in found if view not in EXPECTED_VIEWS]
    if not missing and not extra and len(found) == len(EXPECTED_VIEWS):
        report.ok(label, f"{len(found)} 个视图按钮齐全")
        return
    parts = []
    if missing:
        parts.append("缺少 " + "、".join(missing))
    if extra:
        parts.append("多出 " + "、".join(extra))
    if not missing and not extra:
        parts.append(f"数量 {len(found)}，期望 {len(EXPECTED_VIEWS)}")
    report.fail(label, "；".join(parts))


def run_checks(
    base: str,
    browser: str,
    *,
    budget_ms: int,
    no_reader: bool,
) -> int:
    report = Report()

    # ------------------------------------------------------------ 1. 静态 HTML
    try:
        status, html = http_get(base + "/", timeout=15.0)
    except Exception as exc:  # noqa: BLE001
        report.fail("首页可加载", f"{type(exc).__name__}: {exc}")
        return report.finish()
    if status != 200:
        report.fail("首页可加载", f"HTTP {status}")
        return report.finish()
    report.ok("首页可加载", f"HTTP 200，{len(html.encode('utf-8'))} 字节")

    static = parse_dom(html)
    check_nav(report, static.nav_buttons, "导航按钮（静态 HTML）")

    missing_ids = [elem_id for elem_id in STATIC_IDS if elem_id not in static.ids]
    if missing_ids:
        report.fail("静态关键元素", "缺少 id：" + "、".join(missing_ids))
    else:
        report.ok("静态关键元素", "文献库与阅读器关键 id 齐全")
    if "仅有代码" in text_of(static, "lib-code-only"):
        report.ok("「仅有代码」筛选按钮（静态 HTML）", "#lib-code-only 文案正确")
    else:
        report.fail("「仅有代码」筛选按钮（静态 HTML）", "未找到 #lib-code-only 或文案不符")

    # ------------------------------------------------------------ 2. 接口数据
    papers: list[dict] = []
    try:
        status, body = http_get(base + "/api/papers", timeout=30.0)
        if status != 200:
            raise RuntimeError(f"HTTP {status}")
        data = json.loads(body)
        if not isinstance(data, list):
            raise RuntimeError("响应不是 JSON 列表")
        papers = [item for item in data if isinstance(item, dict)]
        report.ok("读取 /api/papers", f"{len(papers)} 篇文献")
    except Exception as exc:  # noqa: BLE001
        report.fail("读取 /api/papers", f"{type(exc).__name__}: {exc}")

    api_with_code = [
        paper for paper in papers
        if isinstance(paper.get("code_links"), list) and paper.get("code_links")
    ]

    # ------------------------------------------------------------ 3. 渲染 DOM（首页）
    if not is_loopback_url(base):
        print("提示：Chrome 访问公网 IP 可能被客户端策略拦截（ERR_BLOCKED_BY_CLIENT）；"
              "如遇空白 DOM，请改用 --url http://127.0.0.1:<端口> 或 --start-server。")
    dom, stderr = dump_dom(browser, base + "/", budget_ms)
    if not dom.strip() or "<html" not in dom.lower():
        detail = stderr.strip()[:300] or "空输出"
        if "ERR_BLOCKED_BY_CLIENT" in stderr:
            detail += "（ERR_BLOCKED_BY_CLIENT：改用本地地址或 --start-server）"
        report.fail("Chrome 渲染首页", f"未拿到 DOM：{detail}")
        return report.finish()
    report.ok("Chrome 渲染首页", f"DOM {len(dom)} 字符，浏览器 {Path(browser).name}")

    rendered = parse_dom(dom)
    check_nav(report, rendered.nav_buttons, "导航按钮（渲染 DOM）")
    if "rows" in rendered.ids:
        report.ok("文献库容器（渲染 DOM）", "#rows 存在")
    else:
        report.fail("文献库容器（渲染 DOM）", "缺少 #rows")
    if "仅有代码" in text_of(rendered, "lib-code-only"):
        report.ok("「仅有代码」筛选按钮（渲染 DOM）", "#lib-code-only 文案正确")
    else:
        report.fail("「仅有代码」筛选按钮（渲染 DOM）", "未找到 #lib-code-only 或文案不符")

    rows = rendered.rows
    rows_with_code = [row for row in rows if row["has_code"]]
    if not papers:
        report.skip("文献库论文行（渲染 DOM）", "文献库为空（CI 干净克隆属于正常情况）")
        report.skip("文献库「有代码」标记（渲染 DOM）", "文献库为空")
    else:
        if rows and len(rows) == len(papers):
            report.ok("文献库论文行（渲染 DOM）", f"{len(rows)} 行，与 /api/papers 一致")
        elif rows:
            report.fail(
                "文献库论文行（渲染 DOM）",
                f"渲染 {len(rows)} 行，/api/papers 返回 {len(papers)} 篇",
            )
        else:
            report.fail("文献库论文行（渲染 DOM）", "未渲染出论文行")
        if api_with_code:
            marked = all("有代码" in "".join(row["text"]) for row in rows_with_code)
            if len(rows_with_code) == len(api_with_code) and marked:
                report.ok("文献库「有代码」标记（渲染 DOM）",
                          f"{len(rows_with_code)} 行带标记，与接口一致")
            else:
                report.fail(
                    "文献库「有代码」标记（渲染 DOM）",
                    f"接口 {len(api_with_code)} 篇有 code_links，"
                    f"渲染带标记 {len(rows_with_code)} 行，文案一致={marked}",
                )
        else:
            report.skip("文献库「有代码」标记（渲染 DOM）", "库内文献均无 code_links")

    # ------------------------------------------------------------ 4. 阅读器深链
    if no_reader:
        report.skip("阅读器代码复现区（渲染 DOM）", "--no-reader 指定跳过")
    elif not papers:
        report.skip("阅读器代码复现区（渲染 DOM）", "文献库为空")
    else:
        target = api_with_code[0] if api_with_code else papers[0]
        paper_id = target.get("id")
        if not paper_id:
            report.skip("阅读器代码复现区（渲染 DOM）", "选中的论文缺少 id")
        else:
            reader_url = f"{base}/#reader/{paper_id}"
            rdom, rerr = dump_dom(browser, reader_url, budget_ms)
            if not rdom.strip() or "<html" not in rdom.lower():
                detail = rerr.strip()[:300] or "空输出"
                if "ERR_BLOCKED_BY_CLIENT" in rerr:
                    detail += "（ERR_BLOCKED_BY_CLIENT：改用本地地址或 --start-server）"
                report.fail("阅读器深链渲染", f"未拿到 DOM：{detail}")
            else:
                rsnap = parse_dom(rdom)
                view_attrs = rsnap.id_attrs.get("view-reader", {})
                is_active = "active" in (view_attrs.get("class") or "").split()
                meta = text_of(rsnap, "paper-meta")
                if is_active and meta:
                    report.ok("阅读器载入文献", f"#reader/{paper_id}，{meta[:48]}")
                else:
                    report.fail(
                        "阅读器载入文献",
                        f"view-reader.active={is_active}，paper-meta={meta!r}",
                    )

                if api_with_code:
                    code_attrs = rsnap.id_attrs.get("paper-code", {})
                    code_hidden = "hidden" in code_attrs
                    code_text = text_of(rsnap, "paper-code")
                    links = target.get("code_links") or []
                    first_url = ""
                    if links and isinstance(links[0], dict):
                        first_url = str(links[0].get("url") or "")
                    label = first_url.replace("https://", "").replace("http://", "")
                    if not code_hidden and "代码仓库" in code_text and (not label or label in code_text):
                        report.ok("阅读器代码仓库区", f"#paper-code 显示 {label or '代码仓库'}")
                    else:
                        report.fail(
                            "阅读器代码仓库区",
                            f"hidden={code_hidden}，text={code_text[:120]!r}",
                        )
                else:
                    report.skip("阅读器代码仓库区", "选中文档没有 code_links，仅确认 #paper-code 存在")

                repro = target.get("reproducibility") or {}
                has_repro = bool(
                    (isinstance(repro, dict) and (repro.get("datasets") or repro.get("statements")))
                )
                if has_repro:
                    repro_attrs = rsnap.id_attrs.get("paper-repro", {})
                    repro_hidden = "hidden" in repro_attrs
                    repro_text = text_of(rsnap, "paper-repro")
                    if not repro_hidden and ("复现声明" in repro_text or "数据资源" in repro_text):
                        report.ok("阅读器复现线索区", "#paper-repro 含复现声明/数据资源")
                    else:
                        report.fail(
                            "阅读器复现线索区",
                            f"hidden={repro_hidden}，text={repro_text[:120]!r}",
                        )
                else:
                    report.skip("阅读器复现线索区", "选中文档没有复现画像内容")

    return report.finish()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(
        description="轻量 UI 冒烟检查（标准库 + 无头 Chrome/Edge）",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--url", help="已运行服务的地址，如 http://127.0.0.1:8017")
    mode.add_argument("--start-server", action="store_true",
                      help="启动本地后端（未指定 --url 时的默认行为）")
    parser.add_argument("--paper-dir", default=str(ROOT / "data" / "papers"),
                        help="--start-server 使用的数据目录，默认仓库 data/papers")
    parser.add_argument("--autoload", action="store_true",
                        help="--start-server 时开启 pdf/ 自动加载（默认关闭，PDF_AUTOLOAD=0）")
    parser.add_argument("--port", type=int, default=0, help="--start-server 的端口，默认随机空闲端口")
    parser.add_argument("--timeout", type=float, default=30.0, help="等待本地服务就绪的秒数")
    parser.add_argument("--budget", type=int, default=12000,
                        help="Chrome 虚拟时间预算（毫秒），默认 12000")
    parser.add_argument("--browser", help="Chrome/Edge 可执行文件路径，默认自动查找")
    parser.add_argument("--no-reader", action="store_true", help="跳过阅读器深链检查")
    args = parser.parse_args(argv)

    cleanup = None
    try:
        if args.url:
            base = args.url.rstrip("/")
            print(f"UI 冒烟目标：{base}")
        else:
            try:
                base, cleanup = start_local_server(
                    Path(args.paper_dir),
                    autoload=args.autoload,
                    timeout=args.timeout,
                    port=args.port or None,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"FAIL  本地服务启动：{exc}")
                return 2
            print(f"UI 冒烟目标：{base}（本地服务，数据目录 {Path(args.paper_dir).resolve()}）")
        print()

        try:
            browser = find_browser(args.browser)
        except RuntimeError as exc:
            print(f"FAIL  查找浏览器：{exc}")
            return 2
        if not browser:
            print("FAIL  未找到 Chrome/Edge；可用 --browser 指定可执行文件路径")
            return 2
        print(f"浏览器：{browser}")
        print()

        return run_checks(
            base,
            browser,
            budget_ms=args.budget,
            no_reader=args.no_reader,
        )
    finally:
        if cleanup is not None:
            cleanup()


if __name__ == "__main__":
    sys.exit(main())
