#!/usr/bin/env bash
#
# 线上冒烟检查：按顺序核对健康数据、论文与代码链接、Agent 工具、首页与 KaTeX 静态资源。
#
#   bash scripts/smoke_remote.sh                                  # 默认 http://43.142.244.119
#   bash scripts/smoke_remote.sh http://127.0.0.1:8000            # 指定地址
#
# 逐项打印 PASS / FAIL；任何一项失败，退出码为非 0。
# 依赖 bash / curl / python（优先 python3，其次 python）。

set -uo pipefail

BASE_URL="${1:-http://43.142.244.119}"
BASE_URL="${BASE_URL%/}"

PY=""
for candidate in python3 python; do
  # Windows Git Bash 里 python3 可能是微软商店的占位程序：存在但执行失败，要实测。
  if command -v "$candidate" >/dev/null 2>&1 \
    && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "需要可用的 python3 或 python 来解析 JSON" >&2
  exit 2
fi
# Windows 下 stdout 是管道时默认按本地代码页（GBK）编码，中文会变乱码。
export PYTHONIOENCODING=utf-8

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS_COUNT=0
FAIL_COUNT=0

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf 'PASS  %s\n' "$1"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf 'FAIL  %s\n' "$1"
}

fetch() {
  local url="$1" out="$2" code
  : >"$TMP/curl.err"
  code=$(curl -sS --max-time 20 -o "$out" -w '%{http_code}' "$url" 2>"$TMP/curl.err") || code="000"
  if [ -z "$code" ]; then
    code="000"
  fi
  printf '%s' "$code"
}

curl_hint() {
  if [ -s "$TMP/curl.err" ]; then
    printf '（%s）' "$(tr '\n' ' ' <"$TMP/curl.err")"
  fi
}

printf '冒烟目标：%s\n\n' "$BASE_URL"

# ---------------------------------------------------------------- 1. /api/health
echo "== 1/5 /api/health =="
code=$(fetch "$BASE_URL/api/health" "$TMP/health.json")
if [ "$code" != "200" ]; then
  fail "/api/health：HTTP $code$(curl_hint)"
else
  out=$("$PY" - "$TMP/health.json" <<'PY' 2>&1
import json, sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
if not isinstance(data, dict):
    print("响应不是 JSON 对象")
    sys.exit(1)

problems = []
if data.get("ok") is not True:
    problems.append(f"ok={data.get('ok')!r}（期望 true）")
for key, expected in (("papers", 20), ("pages", 1139), ("chunks", 1863)):
    if data.get(key) != expected:
        problems.append(f"{key}={data.get(key)!r}（期望 {expected}）")

llm = data.get("llm_configured")
note = "" if llm is True else f"；提示：llm_configured={json.dumps(llm)}"
if problems:
    print("；".join(problems))
    sys.exit(1)
print(
    f"ok=true papers={data['papers']} pages={data['pages']} chunks={data['chunks']} "
    f"llm_configured={json.dumps(llm)}{note}"
)
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ]; then
    pass "/api/health：$out"
  else
    fail "/api/health：$out"
  fi
fi

# ---------------------------------------------------------------- 2. /api/papers
echo "== 2/5 /api/papers =="
code=$(fetch "$BASE_URL/api/papers" "$TMP/papers.json")
if [ "$code" != "200" ]; then
  fail "/api/papers：HTTP $code$(curl_hint)"
else
  out=$("$PY" - "$TMP/papers.json" <<'PY' 2>&1
import json, sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
if not isinstance(data, list) or not data:
    print("响应不是非空列表")
    sys.exit(1)

with_links = [p for p in data if isinstance(p, dict) and p.get("code_links")]
if not with_links:
    print(f"papers={len(data)}，但没有任何一篇的 code_links 非空")
    sys.exit(1)
print(f"papers={len(data)}，code_links 非空的有 {len(with_links)} 篇")
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ]; then
    pass "/api/papers：$out"
  else
    fail "/api/papers：$out"
  fi
fi

# ---------------------------------------------------------------- 3. /api/agent/tools
echo "== 3/5 /api/agent/tools =="
code=$(fetch "$BASE_URL/api/agent/tools" "$TMP/tools.json")
if [ "$code" != "200" ]; then
  fail "/api/agent/tools：HTTP $code$(curl_hint)"
else
  out=$("$PY" - "$TMP/tools.json" <<'PY' 2>&1
import json, sys

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
tools = data.get("tools") if isinstance(data, dict) else None
if not isinstance(tools, list):
    print("响应里没有 tools 列表")
    sys.exit(1)
names = [t.get("name") for t in tools if isinstance(t, dict)]
if "find_code_repo" not in names:
    print(f"tools={len(names)}，缺少 find_code_repo")
    sys.exit(1)
print(f"tools={len(names)}，含 find_code_repo")
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ]; then
    pass "/api/agent/tools：$out"
  else
    fail "/api/agent/tools：$out"
  fi
fi

# ---------------------------------------------------------------- 4. 首页
echo "== 4/5 / =="
code=$(fetch "$BASE_URL/" "$TMP/index.html")
if [ "$code" != "200" ]; then
  fail "/：HTTP $code$(curl_hint)"
else
  out=$("$PY" - "$TMP/index.html" <<'PY' 2>&1
import sys

with open(sys.argv[1], encoding="utf-8", errors="replace") as fh:
    html = fh.read()
missing = [word for word in ("溯源", "paper-code") if word not in html]
if missing:
    print("缺少关键字：" + "、".join(missing))
    sys.exit(1)
print("首页含 溯源 与 paper-code")
PY
  )
  rc=$?
  if [ "$rc" -eq 0 ]; then
    pass "/：$out"
  else
    fail "/：$out"
  fi
fi

# ---------------------------------------------------------------- 5. KaTeX
echo "== 5/5 /vendor/katex/katex.min.js =="
code=$(fetch "$BASE_URL/vendor/katex/katex.min.js" "$TMP/katex.min.js")
if [ "$code" != "200" ]; then
  fail "/vendor/katex/katex.min.js：HTTP $code$(curl_hint)"
else
  size=$(wc -c <"$TMP/katex.min.js" | tr -d ' ')
  pass "/vendor/katex/katex.min.js：HTTP 200，${size} 字节"
fi

echo
printf '结果：%d 项 PASS，%d 项 FAIL\n' "$PASS_COUNT" "$FAIL_COUNT"
if [ "$FAIL_COUNT" -ne 0 ]; then
  exit 1
fi
exit 0
