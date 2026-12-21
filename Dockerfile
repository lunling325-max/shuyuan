# syntax=docker/dockerfile:1
#
# 两阶段构建：
#   builder 只负责装依赖；runtime 只从 builder 搬 .venv，不把 pip 缓存、
#   编译工具链或测试依赖带进最终镜像。
#
# 基础镜像固定 python:3.11-slim，与本地开发版本一致。不用 alpine：
# alpine 用 musl libc，onnxruntime / pymupdf 的预编译 wheel 覆盖不全，
# 很可能退化成源码编译，反而需要装工具链、镜像更大。

FROM python:3.11-slim AS builder

# 国内网络现实：默认走清华镜像，构建时可用
#   docker build --build-arg PYPI_INDEX_URL=https://your.mirror/simple .
# 覆盖。默认值与 apps/api/pyproject.toml 里固定的索引一致，避免构建阶段
# 悄悄去连 pypi.org。
#
# 为什么用 `pip install uv` 而不是 COPY ghcr.io/astral-sh/uv 的二进制：
# ghcr.io 在国内经常拉不动，而 pip 可以走同一个可配置的 PyPI 镜像；
# uv 本身就是官方发布在 PyPI 上的包，版本可固定，来源也容易审计。
ARG PYPI_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG UV_VERSION=0.12.2

# 禁止 uv 自己下载 Python：基础镜像里已经有 3.11，下载既慢又绕过镜像。
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

RUN pip install --no-cache-dir -i "${PYPI_INDEX_URL}" "uv==${UV_VERSION}"

WORKDIR /app

# 先只拷依赖清单，让"依赖没变"时这一层能命中缓存（源码改动不会重装依赖）。
# 注意：没有 `COPY . .`，所以 models/（128MB）、pdf/、.git、.env、
# __pycache__ 都不会进入构建上下文或镜像。
COPY apps/api/pyproject.toml apps/api/uv.lock ./

# --no-install-project：此时 app/ 源码还没进来，只装第三方依赖。
# --frozen：严格按 uv.lock 装，保证可复现。
# --default-index：显式指定索引，和 pyproject.toml 里的清华源形成双保险。
#
# uv.lock 里记录了默认镜像的完整下载 URL。如果构建者把 PYPI_INDEX_URL 换成
# 别的源，frozen 同步仍会去读旧 URL，等于覆盖没生效；所以只在 ARG 与锁文件
# 一致时用 --frozen，否则重新解析。默认路径（清华源）仍然完全可复现。
RUN if grep -qF "${PYPI_INDEX_URL}" uv.lock; then \
        uv sync --frozen --no-dev --no-install-project --default-index "${PYPI_INDEX_URL}"; \
    else \
        uv sync --no-dev --no-install-project --default-index "${PYPI_INDEX_URL}"; \
    fi


FROM python:3.11-slim AS runtime

# 先换 Debian 源：python:3.11-slim 默认指向 deb.debian.org，从这台杭州机器实测
# 只有 31 KB/s，`apt-get update` 卡满 18 分钟没动静（0% CPU，纯等网络）。
# 换阿里云源后实测 3.0 MB/s —— 同一份 Release 文件快约 96 倍。
# 不需要时可以 --build-arg DEBIAN_MIRROR=http://deb.debian.org/debian 换回来。
# 兼容两种布局：bookworm 用 debian.sources（deb822），更早的用 sources.list。
ARG DEBIAN_MIRROR=http://mirrors.aliyun.com/debian
RUN for f in /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list; do \
        [ -f "$f" ] && sed -i \
            -e "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" \
            -e "s|http://security.debian.org/debian-security|${DEBIAN_MIRROR}-security|g" \
            "$f"; \
    done; true

# 只装运行时共享库，不装任何编译工具链。三个都缺一不可：
#   libgomp1 —— onnxruntime 的 Linux CPU wheel 依赖它（OpenMP 运行时），
#               缺了 import 失败，向量检索只能降级；
#   libgl1 / libglib2.0-0 / libxcb1 —— OpenCV（rapidocr 的依赖）加载
#               libGL.so.1 与 libxcb.so.1，slim 镜像里一个都没有。
#               实测缺 libxcb.so.1 时 `import cv2` 直接 ImportError，
#               OCR 整条链路降级成"本机没有可用的 OCR 引擎"（E-021）。
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# 非 root 运行：应用被攻破时拿不到容器 root 权限。
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

# PYTHONDONTWRITEBYTECODE：容器文件系统层不写 __pycache__，避免无谓膨胀；
# PYTHONUNBUFFERED：日志立刻刷出，docker logs 才能实时看到。
# PAPER_STORE_DIR 固定在数据卷挂载点内；compose 会把 ./data 挂到 /app/data。
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/app/.venv/bin:$PATH" \
    PAPER_STORE_DIR=/app/data/papers \
    PORT=8017

WORKDIR /app

# 只搬 venv。builder 里的 pip 缓存、uv 二进制、编译期临时文件都不进最终镜像。
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# 公式识别模型：构建期从国内镜像拉，逐个核对官方哈希（校验不过就让构建失败）。
# 为什么不进构建上下文：128 MB 的二进制不该走 git，也不该每次构建都上传一遍。
# 为什么必须校验：镜像内容无法验签，唯一能确认"这份就是官方那份"的办法是比哈希。
#
# 放在 COPY 应用源码**之前**：模型只依赖这个下载脚本，不依赖应用代码。
# 之前顺序反了，改一行 Python 都会让 COPY 层失效、连带重下 87 MB 的 encoder，
# 一次重建多花 20 分钟（2026-12-20 腾讯云实测总构建 33 分钟）。
#
# 用 BuildKit 缓存挂载存下载结果：缓存挂载不进入镜像层，但保留在构建机的
# BuildKit 缓存里，后面的层失效（脚本改动、apt 层变化）时模型文件仍在，
# 下载脚本对已存在的文件只做哈希校验、不重新下载，构建从十几分钟降到秒级。
# 缓存挂载本身不会出现在最终镜像中，所以校验通过后必须拷到 /app/models/mfr。
# sharing=locked 避免多个并发构建同时写同一个缓存目录。
# 中途被杀留下的半截文件会让哈希校验失败，而脚本对已存在文件只校验不重下；
# 失败时清空缓存目录再试一次，避免一次坏缓存导致之后每次构建都失败。
COPY --chown=appuser:appuser scripts/fetch_formula_model.py ./fetch_formula_model.py
RUN --mount=type=cache,target=/cache,sharing=locked \
    python ./fetch_formula_model.py /cache/mfr \
    || { rm -rf /cache/mfr && python ./fetch_formula_model.py /cache/mfr; } \
    && mkdir -p /app/models \
    && rm -rf /app/models/mfr \
    && cp -a /cache/mfr /app/models/mfr \
    && chown -R appuser:appuser /app/models
ENV FORMULA_OCR_DIR=/app/models/mfr

# 必须保持和仓库一致的层级：deps.py / main.py 用 `parents[4]` 推导仓库根。
# 源码放在 /app/apps/api/app 时，parents[4] 正好是 /app；
# 若放进 /app/app，parents[4] 会越界，WEB_DIR 与 data/papers 都会指错。
COPY --chown=appuser:appuser apps/api/app ./apps/api/app
COPY --chown=appuser:appuser apps/web ./apps/web

RUN mkdir -p /app/data/papers && chown -R appuser:appuser /app/data

# 以 apps/api 为工作目录，`uvicorn app.api.main:app` 才能导入 app 包；
# 同时 ROOT 仍然是 /app，静态前端与资料目录的位置都不变。
WORKDIR /app/apps/api

USER appuser

# 数据集目录声明为卷：不在镜像层里固化用户上传的 PDF。
VOLUME ["/app/data"]

# EXPOSE 只是文档性声明；真正监听端口由 CMD 里的 ${PORT:-8017} 决定。
EXPOSE 8017

# 用 Python 而不是 curl：slim 镜像没有 curl，少装一个包就少一处攻击面。
# /api/health 同时检查服务存活、文献数和是否配好模型。
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','8017') + '/api/health', timeout=3)"

# 应用代码不解析 PORT（main.py 只导出 app），所以必须由启动命令传给 uvicorn。
# exec 形式套 sh -c 有两个目的：让 ${PORT:-8017} 真的展开；
# 用 exec 让 uvicorn 成为 PID 1，docker stop 的信号能直接送达。
CMD ["sh", "-c", "exec uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8017}"]
