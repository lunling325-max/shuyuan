#!/usr/bin/env bash
#
# 备份论文库 data/papers（PDF 与 sidecar）为 tar.gz。
#
# 用法：
#   bash scripts/backup_data.sh
#   bash scripts/backup_data.sh --dir data/papers --out backups
#   bash scripts/backup_data.sh --include-cache
#
# 默认排除 *.chunks.json（切块缓存，可由 PDF 重新生成），--include-cache 一并打包。
# 归档内是数据目录下的文件（无顶层目录名），恢复时解压到 data/papers 即可。

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="$REPO_ROOT/data/papers"
OUT_DIR="$REPO_ROOT/backups"
INCLUDE_CACHE=0

usage() {
  cat <<'EOF'
用法：bash scripts/backup_data.sh [选项]

选项：
  --dir DIR        数据目录，默认 <仓库>/data/papers
  --out DIR        归档输出目录，默认 <仓库>/backups
  --include-cache  同时打包 *.chunks.json 切块缓存（默认排除）
  -h, --help       显示本帮助
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dir)
      [ $# -ge 2 ] || { echo "错误：--dir 缺少参数" >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --out)
      [ $# -ge 2 ] || { echo "错误：--out 缺少参数" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --include-cache)
      INCLUDE_CACHE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "错误：未知参数 $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ ! -d "$DATA_DIR" ]; then
  echo "错误：数据目录不存在：$DATA_DIR" >&2
  exit 1
fi
if ! mkdir -p "$OUT_DIR"; then
  echo "错误：无法创建输出目录：$OUT_DIR" >&2
  exit 1
fi

count_source_files() {
  if [ "$INCLUDE_CACHE" -eq 1 ]; then
    find "$DATA_DIR" -type f | wc -l | tr -d '[:space:]'
  else
    find "$DATA_DIR" -type f ! -name '*.chunks.json' | wc -l | tr -d '[:space:]'
  fi
}

EXPECTED_FILES="$(count_source_files)"
if [ "$EXPECTED_FILES" -eq 0 ]; then
  echo "错误：数据目录没有可打包文件：$DATA_DIR" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE="$OUT_DIR/papers-$STAMP.tar.gz"
SUFFIX=1
while [ -e "$ARCHIVE" ]; do
  ARCHIVE="$OUT_DIR/papers-$STAMP-$SUFFIX.tar.gz"
  SUFFIX=$((SUFFIX + 1))
done

TAR_EXCLUDES=()
if [ "$INCLUDE_CACHE" -eq 0 ]; then
  TAR_EXCLUDES+=(--exclude='*.chunks.json')
fi

# Windows Git Bash 的 GNU tar 会把 `X:/...` 里的冒号当作远程主机，需加 --force-local。
TAR_FORCE=()
if tar --force-local --version >/dev/null 2>&1; then
  TAR_FORCE+=(--force-local)
fi

if ! tar "${TAR_FORCE[@]}" -czf "$ARCHIVE" -C "$DATA_DIR" "${TAR_EXCLUDES[@]}" .; then
  echo "错误：tar 打包失败" >&2
  rm -f "$ARCHIVE"
  exit 1
fi

LIST_FILE="$(mktemp)"
ERR_FILE="$(mktemp)"
cleanup_tmp() {
  rm -f "$LIST_FILE" "$ERR_FILE"
}
trap cleanup_tmp EXIT

if ! tar "${TAR_FORCE[@]}" -tzf "$ARCHIVE" >"$LIST_FILE" 2>"$ERR_FILE"; then
  echo "错误：归档校验失败（tar -tzf 无法读取）" >&2
  cat "$ERR_FILE" >&2
  rm -f "$ARCHIVE"
  exit 1
fi

ENTRIES="$(wc -l <"$LIST_FILE" | tr -d '[:space:]')"
ARCHIVED_FILES="$(awk '$0 != "." && $0 !~ /\/$/ {n++} END {print n+0}' "$LIST_FILE")"
ARCHIVED_DIRS="$((ENTRIES - ARCHIVED_FILES))"
if [ "$ENTRIES" -lt 1 ] || [ "$ARCHIVED_FILES" -ne "$EXPECTED_FILES" ]; then
  echo "错误：归档校验不一致（条目 $ENTRIES，文件 $ARCHIVED_FILES，源目录文件 $EXPECTED_FILES）" >&2
  rm -f "$ARCHIVE"
  exit 1
fi

BYTES="$(wc -c <"$ARCHIVE" | tr -d '[:space:]')"
HUMAN="$(awk -v bytes="$BYTES" 'BEGIN {
  split("B KB MB GB TB", unit);
  i = 1;
  while (bytes >= 1024 && i < 5) { bytes /= 1024; i++ }
  printf (i == 1 ? "%.0f%s" : "%.1f%s"), bytes, unit[i];
}')"
CACHE_TOTAL="$(find "$DATA_DIR" -type f -name '*.chunks.json' | wc -l | tr -d '[:space:]')"

echo "数据目录：$DATA_DIR"
echo "归档文件：$ARCHIVE"
echo "归档大小：$HUMAN（$BYTES 字节）"
echo "归档条目：$ENTRIES（文件 $ARCHIVED_FILES，目录 $ARCHIVED_DIRS）"
if [ "$INCLUDE_CACHE" -eq 1 ]; then
  echo "切块缓存：已包含（$CACHE_TOTAL 个 *.chunks.json）"
else
  echo "切块缓存：已排除 $CACHE_TOTAL 个 *.chunks.json（加 --include-cache 可包含）"
fi
echo "校验结果：tar -tzf 读取通过，文件数与源目录一致"
