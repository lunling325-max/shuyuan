# 部署到云服务器（腾讯云轻量应用服务器 · Ubuntu 22.04）

本文件按 2026-12-20 实际部署的那台机器写成，命令可以直接复制。

> **当前状态（2026-12-20）**：<http://43.142.244.119/>
> `/api/health` 返回 `{"ok":true,"papers":20,"pages":1139,"chunks":1863,"memory_mb":890.3,"llm_configured":true}`，
> 轻量防火墙默认放行 80，无需额外开端口。容器内存约 890 MB / 3.6 GB。

| 项 | 值 |
|---|---|
| 实例 | 轻量应用服务器 `lhins-bn0emcum`（Ubuntu-BAUk） |
| 公网 IP | `43.142.244.119` |
| 地域 | 上海 |
| 规格 | 2 核 4 GiB / 60 GiB SSD / 5 Mbps 峰值带宽 / 500 GB 流量包 |
| 系统 | Ubuntu 22.04.5 LTS 64 位 |
| 计费 | 校园套餐 3 个月（到期 2027-03-19） |
| 访问端口 | `80`（宿主机 80 → 容器 8017） |
| 登录 | `ssh ubuntu@43.142.244.119`（SSH 公钥绑定，`ubuntu` 免密 sudo） |
| 部署目录 | `/home/ubuntu/research-agent` |

> **实例到期提醒**：校园套餐实例到期日为 **2027-03-19**。到期前在轻量应用服务器控制台完成续期或释放；到期后实例停止服务。

访问端口选 80：轻量应用服务器防火墙默认放行 22 / 80 / 443，8017 从外部不可达；
宿主机的 iptables 并没有拦 8017，限制在云侧防火墙。容器默认监听 8017，服务器上多放一个
`docker-compose.override.yml` 把宿主机 80 映射进去，仓库里的 `docker-compose.yml` 保持 8017 不变：

```yaml
services:
  api:
    ports:
      - "80:8017"
```

若之后在轻量控制台「防火墙」里添加 TCP 8017 规则，两个端口可同时访问。

---

## 0. 防火墙

轻量应用服务器控制台 → 实例 → 防火墙：默认模板已放行 22、80、443，演示入口走 80 即可。
需要 8017 时添加一条：协议 TCP / 端口 8017 / 来源 `0.0.0.0/0` / 策略允许。

## 1. 登录并安装 Docker

```bash
ssh ubuntu@43.142.244.119
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2
sudo usermod -aG docker ubuntu
```

本次装到 Docker 29.1.3、Compose 2.40.3，满足 `env_file` 的 `required: false` 长语法（需 v2.24+）。

国内服务器直连 Docker Hub 不通（实测 `registry-1.docker.io` 无响应），
先配镜像加速再拉基础镜像：

```bash
sudo mkdir -p /etc/docker
sudo tee /etc/docker/daemon.json <<'EOF'
{
  "registry-mirrors": ["https://docker.m.daocloud.io", "https://mirror.ccs.tencentyun.com"]
}
EOF
sudo systemctl enable --now docker
sudo systemctl restart docker
sudo docker pull python:3.11-slim
```

## 2. 上传应用代码与部署文件

在开发机仓库根目录执行（Git Bash）：

```bash
tar czf - --exclude=__pycache__ --exclude=.pytest_cache --exclude=node_modules \
    Dockerfile docker-compose.yml .dockerignore .env.example scripts \
    apps/api/pyproject.toml apps/api/uv.lock apps/api/app apps/web \
  | ssh ubuntu@43.142.244.119 "mkdir -p /home/ubuntu/research-agent && tar xzf - -C /home/ubuntu/research-agent"
```

上面的传输保留服务器已有的 `.env`、`data/`、`models/` 和端口覆盖配置。新服务器在第 4 步单独配置密钥，首次启动后按第 6 步导入资料，或按第 7.3 节恢复备份。容器构建会下载公式识别模型。

可选的向量检索需要在服务器上准备 `models/bge-small-en-v1.5/`。取消 `docker-compose.yml` 中该子目录的只读挂载注释，保留镜像内 `/app/models/mfr`。在 `.env` 中设置 `RETRIEVAL_DENSE=auto` 或 `1` 后重建容器。默认值 `0` 使用 BM25。

## 3. 加 2 GB swap（4 GiB 内存也建议加）

首次 `docker build` 要装依赖、解析大 PDF 时内存会冲高。swap 让它在最坏情况下变慢，
不会因 OOM 被杀。本次已于 2026-12-20 加上 2.0 GiB：

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

## 4. `.env`：密钥只放这里，别写进 Dockerfile

```bash
cd /home/ubuntu/research-agent
if [ ! -e .env ] && [ ! -L .env ]; then
  (umask 077 && cp -n .env.example .env)
fi
nano .env        # 填 DEEPSEEK_API_KEY=sk-...
```

不填 key 也能起服务，生成中文结论这一步会降级；检索、溯源校验、OCR、图表解析照常工作。
演示要完整效果就填上。`SEMANTIC_SCHOLAR_API_KEY` 是可选第二个 key，建议填：
不带 key 也能查，但公共配额全站共享，从机房 IP 出去容易拿到 429。

密钥只存在于 `.env` 这一个文件里。代码在启动时由 `app/config.py` 读进环境变量
（`os.environ.setdefault`，shell 里已设的同名变量优先），此后不再重读，所以改完必须重启进程。

| 场景 | 文件位置 | 生效命令 |
|---|---|---|
| 本地开发 | 仓库根 `.env` | 重启 `uvicorn`（`--reload` 不会重读 `.env`） |
| 本地 Docker | 仓库根 `.env`（Compose 通过 `env_file` 注入） | `docker compose up -d --force-recreate api` |
| 服务器 | `/home/ubuntu/research-agent/.env` | `cd /home/ubuntu/research-agent && sudo docker compose up -d --force-recreate api` |

服务器上改密钥的完整过程：

```bash
ssh ubuntu@43.142.244.119
nano /home/ubuntu/research-agent/.env      # 填 DEEPSEEK_API_KEY= 后 Ctrl+O 保存、Ctrl+X 退出
cd /home/ubuntu/research-agent && sudo docker compose up -d --force-recreate api
curl -s http://127.0.0.1/api/health        # 确认 "llm_configured": true
```

三条约束：

- `.env` 已在 `.gitignore`，不进仓库，也不进镜像；
- 不要写进 `Dockerfile`、不要 `COPY` 进镜像：镜像层里的内容对任何能 `docker history` 的人都可见；
- 密钥来源：`https://platform.deepseek.com` 的 API keys 页面。

### 4.1 可选：GITHUB_TOKEN

阅读器的「核验仓库」按钮调用 `GET /api/papers/{id}/code-status` 查询 GitHub 公开仓库状态。
该项为可选配置：留空时使用匿名请求，匿名请求限额为每 IP 每小时 60 次，多人同时核验可能收到 403 限流。
在 `.env` 增加以下一行可提升 GitHub API 限额，读取 `.env` 后需重建容器生效：

```
# GITHUB_TOKEN=
```

该令牌由 `app/reproducibility.py` 从环境变量读取，仅用于构造 GitHub API 的 `Authorization` 请求头，
不写入前端响应与日志。令牌可在 GitHub 账号设置中生成，权限保持只读。

`scripts/deploy_remote.sh` 为旧的阿里云 ECS 实例写成（默认地址与当前线上不同），
换到这台机器时以本文件的步骤为准。

## 5. 起服务

以下步骤适用于 Linux 宿主机与 Docker Compose v2.24 以上版本。容器内用户的 UID 为 10001。首次启动先创建新的数据目录，避免 Docker 以 root 身份自动创建后容器无法写入。已有数据目录或符号链接会跳过初始化。

```bash
cd /home/ubuntu/research-agent
if [ ! -e ./data ] && [ ! -L ./data ]; then
  sudo install -d -m 0750 -o 10001 -g 10001 ./data
fi
```

对已有数据卷先用 `sudo ls -ldn ./data ./data/papers` 核对属主与权限，确认 UID 10001 可读写目录、论文和缓存。按现有授权策略只调整确有需要的路径，保留已有文件的属主。

```bash
sudo docker compose config --quiet
sudo docker compose up -d --build
sudo docker compose ps                 # 等 STATUS 变成 healthy
curl -s http://127.0.0.1/api/health
```

2026-12-20 首次构建实测约 33 分钟：容器内 `apt-get` 拉 libgl / libllvm 等依赖约 9 分钟，
Dockerfile 第 10 步下载公式 OCR 模型约 20 分钟（encoder 87.5 MB，从 hf-mirror 约 70–150 KB/s）。
有构建缓存后重建会快很多。镜像大小 1.58 GB（基础镜像 `python:3.11-slim` 190 MB）。
容器重启到 healthy 约 24 秒。

期望输出：

```json
{"ok": true, "papers": 0, "pages": 0, "chunks": 0, "memory_mb": 0, "llm_configured": true}
```

浏览器打开 <http://43.142.244.119/> 即可看到界面。

## 6. 灌几篇文献（可选，但演示前必做）

Compose 已将宿主机 `./pdf` 以只读方式挂载到容器 `/app/pdf`，服务启动后自动扫描该目录并在后台灌入文献库，
不阻塞启动与 `/api/health`。把 PDF 放进服务器项目目录下的 `pdf/` 后重建或重启容器即触发自动加载：

```bash
mkdir -p pdf && cp /path/to/*.pdf pdf/
sudo docker compose up -d --force-recreate api
```

宿主机 `pdf/` 不存在时 Docker 会创建空目录，扫描结果为空，服务照常运行。
已入库的文件按内容哈希跳过，重复重启不会重复解析。
需要关闭自动加载时，在 `.env` 中写入以下一行后执行 `--force-recreate`：

```
PDF_AUTOLOAD=0
```

也可沿用以下两种手动方式：

- 界面上点击「＋ 上传 PDF」；
- 从开发机批量灌（`--server` 指向公网地址）：

```bash
uv run python scripts/seed_demo.py --server http://43.142.244.119/
```

上传的 PDF 落在服务器的 `./data/`，容器重建不丢。

> 重跑这个脚本时如果库里已经有这几篇，每次上传都是「已存在」的快路径（几十毫秒），
> 连着传会撞上限流（一次上传计 3 个令牌、突发额度 20）。脚本会按退避重试
> （2 秒、4 秒、6 秒，最多 4 次），所以看到「被限流，N 秒后重试」是正常的；
> 真失败会打「失败」并在最后统计篇数。

## 7. 日常运维

```bash
sudo docker compose logs -f api                  # 实时日志
sudo docker compose up -d --force-recreate api   # 改了 .env 之后必须用这个，不能用 restart
sudo docker compose up -d --build                # 拉了新代码后重建
sudo docker compose down                         # 停掉（数据保留在 ./data）
sudo docker stats                               # 看内存/CPU 占用
```

### 7.1 重新部署前先打一个回滚标签

`docker compose up -d --build` 会覆盖 `research-agent-api:local` 这个标签。
构建成功但新容器起不来时，旧镜像就只剩构建缓存里那一份了。重建之前先留一份：

```bash
sudo docker tag research-agent-api:local research-agent-api:prev-$(date +%Y%m%d)
```

回滚（30 秒，数据不动）：

```bash
sudo docker tag research-agent-api:prev-20261220 research-agent-api:local
sudo docker compose up -d --no-build --force-recreate api
curl -fsS http://127.0.0.1/api/health
```

> 2026-12-20 是这台机器的首次部署，尚无更早的本地镜像；下次重建前先打标签。

### 7.2 arXiv 追踪的定时器

服务里有一个后台任务，每 60 秒检查一次是否有到期的订阅（`app/tracking.py`）。
它只读写 `./data/tracking.json`，没有订阅时是空转。要关掉：

```
PAPER_TRACKING_SCHEDULER=0
```

写在 `.env` 里，然后 `--force-recreate`（`restart` 不重读 env_file）。
单测里默认关着。

### 7.3 数据备份

`scripts/backup_data.sh` 将 `data/papers` 下的 PDF 与 sidecar 打包为 tar.gz，默认排除可由 PDF
重新生成的 `*.chunks.json` 切块缓存（加 `--include-cache` 可一并打包）。打包后脚本调用
`tar -tzf` 校验归档可读，并核对归档内文件数与源目录一致。

本地演练（源目录只读，归档写入指定输出目录）：

```bash
bash scripts/backup_data.sh --dir data/papers --out /tmp/backup-test
```

本地默认用法（归档写入仓库 `backups/`，该目录已列入 `.gitignore`）：

```bash
bash scripts/backup_data.sh
```

服务器备份：

```bash
ssh ubuntu@43.142.244.119
cd /home/ubuntu/research-agent
sudo bash scripts/backup_data.sh --out /home/ubuntu/backups
ls -lh /home/ubuntu/backups/
```

参数：`--dir` 指定数据目录（默认仓库 `data/papers`），`--out` 指定输出目录（默认仓库 `backups/`）。
默认归档名为 `papers-YYYYMMDD-HHMMSS.tar.gz`，归档内为数据目录下的文件（无顶层目录名）。

恢复前先确认归档来源和内容。下列命令适用于已完成首次启动、`data/papers` 为空的目标实例。以容器用户解压并保留目录原有权限。若已有数据，请先保留原卷，在单独的空实例中恢复和检查。

```bash
ssh ubuntu@43.142.244.119
cd /home/ubuntu/research-agent
(
  set -euo pipefail
  archive=/home/ubuntu/backups/papers-YYYYMMDD-HHMMSS.tar.gz
  sudo tar tzf "$archive" >/dev/null
  sudo docker compose stop api
  sudo cat "$archive" | sudo docker compose run --rm -T --no-deps --entrypoint sh api -ec '
    cd /app/data/papers
    [ -z "$(ls -A)" ] || { echo "目标目录已有数据，停止恢复" >&2; exit 1; }
    tar --no-same-owner --no-overwrite-dir --keep-old-files -xzf -
  '
  sudo docker compose up -d --force-recreate api
)
```

恢复过程出错时服务会保持停止，核对错误并确认数据一致后再启动。恢复完成后等待容器健康，核对 `/api/health` 返回的 `papers`、`pages`、`chunks` 与备份时一致。
归档范围为 `data/papers`；`data/` 下其余文件（例如 `tracking.json`）需要时另行备份。

## 8. 已知限制与对策

| 现象 | 原因 | 对策 |
|---|---|---|
| 容器一直 `Restarting`，日志是 `PermissionError: '/app/data/papers'` | 绑定目录未给容器用户 UID 10001 所需权限 | 按第 5 步检查当前数据卷权限，确认可读写后执行 `sudo docker compose up -d --force-recreate api` |
| 上传扫描件返回 422「本机没有可用的 OCR 引擎」 | `python:3.11-slim` 缺 OpenCV 依赖的 `libxcb.so.1` / `libGL.so.1`，`import cv2` 直接 ImportError，被业务层当成没装 OCR | Dockerfile 的 runtime 层已补 `libgl1 libglib2.0-0 libxcb1`；自查：`sudo docker compose exec -T api python -c "import cv2; print(cv2.__version__)"` |
| 扫描件第一次识别很慢 | RapidOCR 是 CPU 推理，实测单页 13–27 秒 | 演示前先把要用的扫描件跑一遍，结果会落盘缓存，现场秒开 |
| 向量检索不可用 | 模型为可选挂载，且默认关闭。自动模式在索引就绪前只走 BM25 | 核对第 2 步的 BGE 子目录挂载与 `RETRIEVAL_DENSE` 设置。`auto` 在后台建索引，`1` 同步等待 |
| 首屏 3 秒以上才打开 | 首次访问要加载前端与建索引 | 演示前先访问一次预热 |
| 「订阅追踪」点「立即抓取」要等十几秒 | 一次性向 arXiv 拉 40 条（约 100 KB），服务器到 arXiv 实测 13 KB/s 上下 | 正常现象：按钮上带秒表，超过 90 秒会放弃并说明原因，订阅不受影响 |
| 外部访问 8017 超时 | 轻量防火墙只默认放行 22 / 80 / 443 | 走 <http://43.142.244.119/>（80）；或在控制台防火墙添加 TCP 8017 规则 |
| 公网流量被刷 | 校园套餐含 500 GB 流量包，超出按量计费 | 异常访问时在控制台防火墙临时收紧规则 |
| 首次构建慢（约 33 分钟） | 容器内 apt 拉 OpenCV 依赖 + 下载公式 OCR 模型（encoder 87.5 MB） | 耐心等；有构建缓存后重建较快 |

## 9. 停机与到期

这台机器是校园套餐 3 个月，到期日 2027-03-19，运行期间不另按小时计费。
不再使用时可先停容器，到期前在控制台决定续费或释放：

```bash
cd /home/ubuntu/research-agent && sudo docker compose down
```

旧的阿里云按量实例已停止对外服务，其数据已另行备份；请在阿里云控制台释放该实例，避免继续按量计费。
