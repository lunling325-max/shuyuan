# 溯源 · 科研助手 Agent

**参赛信息**　个人赛作品，项目仓库由 [lunling325-max](https://github.com/lunling325-max/shuyuan) 维护。项目涵盖文献解析、检索与问答、阅读交互、图谱分析、Agent 编排和全栈部署。

> 每条结论均可定位回原文精确位置的版本感知科研 Agent

**在线演示**：<http://43.142.244.119/>（20 篇文献，含 541 页教材；不配置密钥也能用）。
该地址打不开时（演示实例按周期续费），可按下节「快速开始」启动本地版本。演示实例与当前工作区可能处于不同版本。

一句话 → 检索 → 生成 → **逐条核对回原文**：核对得上的结论带页码与坐标框返回，
核对不上的直接拦下并说明原因。

## 2026-12-27 本地版验收入口

| 场景 | 操作与预期 |
| --- | --- |
| 确认引文能否支持结论 | 阅读器勾选“语义复核”再提问。已定位的结论会额外进行一次批量模型复核，疑点标为待确认。默认关闭。 |
| 追问同一篇论文 | 先问“Transformer 使用多少个注意力头？”，再问“那它的每个头是多少维？”。检索可借用上轮问题，最终依据仍须定位到本轮原文。 |
| 寻找桥梁论文 | 引用图谱切换“基石论文”和“桥梁论文”，沿节点详情查看引用关系。两榜分别使用库内 PageRank 和归一化中介中心性。 |
| 核对规划执行 | 任务 Agent 输入“找桥梁论文和原文依据”。检查角色、执行批次、前置依赖和证据。无密钥时只执行可行的规则计划。 |
| 中英对读 | 对照页拖动分隔条或用左右键调宽。悬停段落查看对应译文，点击“回到原文”打开当前块。 |

无密钥时可在 Agent 中输入「列出基石论文和桥梁论文」。系统按提问顺序调用本地图谱，分别返回两榜的前 3 篇。图谱取自已导入的文献，缺少引用关系时桥梁榜可以为空。

本地测试范围及限制见 [优化清单](docs/优化清单-2026-12-26.md) 和 [实验记录](docs/EXPERIMENTS.md)。历史评测和线上部署结果按各自记录日期引用。

## 快速开始

前置只有一个：[uv](https://docs.astral.sh/uv/)（一个可执行文件，管 Python 依赖与版本）。
机器上未安装 Python 亦可，uv 会自动选择一个可用的 Python 版本。

```bash
git clone https://github.com/lunling325-max/shuyuan.git
cd shuyuan
bash scripts/dev.sh       # macOS / Linux / Git Bash
.\scripts\dev.ps1         # Windows PowerShell
```

脚本依次执行四步：检查 uv 是否安装 → 若缺少 `.env` 则由 `.env.example` 生成一份 →
`uv sync` 安装依赖（走清华镜像）→ 启动服务。打开 <http://127.0.0.1:8017/>，
前端由同一个进程托管，不用另起。

> `127.0.0.1` 指**本机**，只有本机服务运行时才能打开。想直接看线上演示（库里已有 20 篇文献），
> 用 <http://43.142.244.119/>，不需要本地启动任何东西。该地址不可用时，按本节命令在本机启动即可。

不通过脚本启动时，使用以下三条命令：

```bash
cd apps/api && uv sync
if [ ! -e ../../.env ] && [ ! -L ../../.env ]; then
  (umask 077 && cp -n ../../.env.example ../../.env)
fi
uv run uvicorn app.api.main:app --reload --port 8017
```

**未配置 key 亦可运行。** 缺少 `DEEPSEEK_API_KEY` 时服务照常启动：检索（`mode=retrieve`）、
综述框架、图表、中译英、Agent 规划这些接口返回 200 + `degraded`，扫描件 OCR、
表格与插图解析照常工作。问答的 `answer` 模式返回 503，界面显示
「生成中断（llm）：大模型未配置（缺少 DEEPSEEK_API_KEY），以上为仅检索结果」，
本次召回的原文块随即列在下方（每一条均可跳转至阅读器对应段落）。这是有意设计——
演示现场断网不应白屏。

**中文提问也不依赖模型。** 内置一张"中文术语 → 英文检索词"的表（`app/rag/glossary.py`），
不联网、不调模型，18 题开发集 Hit@1 88.9% / Hit@3 94.4%，13 题留出集 92.3%；
和模型改写合并后开发集 Hit@3 100%、留出集 13/13（§4.3、E-028）。

手边先放几篇 PDF，有三种加进去的办法：

- 界面右上角「＋ 上传 PDF」，一篇篇加；
- 把 PDF 放进仓库根的 `pdf/`，服务启动后自动扫描该目录并在后台灌入（设 `PDF_AUTOLOAD=0` 可关闭）；
- 手动执行 `uv run python scripts/seed_demo.py` 批量灌入，或用 `uv run python scripts/load_testcases.py` 导入官方用例。默认上传到 `http://127.0.0.1:8017`，先用 `--dry-run` 核对目录和目标地址。若使用交付包，请将 `06-官方测试用例/` 保留在解压出的 `shuyuan/` 旁。

手边一篇论文都没有的话，从 arXiv 下任意一篇 PDF 即可；演示里用的那份是
`https://arxiv.org/pdf/1706.03762v7`（Transformer），扫描件对照用的是同一篇的
`1706.03762v1_scan.pdf`（与提交包 `06-官方测试用例/1706.03762v1_img.pdf` 为同一份文件，sha256 一致；仓库测试两种文件名都认）。

其它入口：

- `/docs`　自动生成的 OpenAPI 文档
- 演示深链：`/?paper=<文献 id>&ask=<问题>` 直接打开某篇并提问
- Docker 部署见下方「部署与运行（Docker）」。Linux 首次启动前先准备可写的数据目录。

## 技术架构

一句话：**单进程、磁盘即数据库**。浏览器只与一个 FastAPI 进程通信，前端静态文件由该进程一并托管；
没有数据库、没有消息队列、没有前端构建步骤。

| 层 | 位置 | 职责 |
|---|---|---|
| 前端 | `apps/web/index.html` 与 `reading-sync.js`（无构建） | 11 个视图，原生 JS |
| 接口 | `apps/api/app/api/routers/` | 每块功能一个 `APIRouter`，共享注册表在 `deps.py` |
| 解析 | `apps/api/app/parsing/` 与 `apps/api/app/reproducibility.py` | 切块、扫描件 OCR、表格 / 插图 / 公式还原、代码仓库链接抽取 |
| 检索 | `apps/api/app/retrieval/` | BM25 + 单复数归并 + 检索词扩展 + RRF（向量通道可选） |
| 生成与校验 | `apps/api/app/rag/` + `guardrails/` | 模型只写结论；引用由服务端校验并回填页码与 bbox |
| 编排 | `apps/api/app/agent/` | 两阶段规划 + 11 个工具，参数逐个过 Pydantic |
| 存储 | `data/papers/*.pdf` + `*.json` | PDF、sidecar、OCR/图表/公式/订阅等缓存 |

取舍与实测见 [docs/TECH.md](docs/TECH.md) 第 2 章；为什么不用 Next.js / LangGraph / PostgreSQL，
一张表写在第 2.2 节。

## 界面

全部截图由 CDP 驱动真实浏览器拍下（`scripts/shoot.py`）。

| 问答：每条结论都带页码与原文 | 流式：草稿区明写"尚未校验" |
|---|---|
| ![问答](docs/screenshots/live/14-qa-stream-final.png) | ![流式草稿](docs/screenshots/live/13-qa-stream-draft.png) |

| 上传冲突：说清哪一版更新，覆盖还是保留由人定 | Agent：计划、执行轨迹、可引用原文 |
|---|---|
| ![去重冲突](docs/screenshots/live/10-dup-conflict.png) | ![Agent](docs/screenshots/live/12-agent-live.png) |

| CSV → 图 + 数字核验过的图注 | 中译英：公式与引用标号原样保留 |
|---|---|
| ![数据可视化](docs/screenshots/live/15-dataviz-server.png) | ![中译英](docs/screenshots/live/16-translate-live.png) |

| 划词翻译：选中一句就地给中文 | 跨文献对比：每条锚点标注出自哪一篇 |
|---|---|
| ![划词翻译](docs/screenshots/live/18-seltr-live.png) | ![跨文献对比](docs/screenshots/live/19-cross-live.png) |

| 多来源检索：一条结果一个出处 | 引用含金量：被引数带出处，没有数的说清为什么不显示 |
|---|---|
| ![多来源检索](docs/screenshots/live/11-retrieve-results.png) | ![引用含金量](docs/screenshots/live/21-citations-live.png) |

更多（深色主题、窄屏、引用图谱、版本对比）在同目录 `docs/screenshots/live/`。

## 目录

```
apps/api/app/
  parsing/     chunker.py      结构感知切块（段落不切开，标题必开新块，去页眉页脚）
               text_index.py   词级索引，给任意引用文本落回页码 + bbox
               layout.py       首页版式底层读法（行还原、剔 arXiv 投稿戳）
               frontmatter.py  首页的作者与机构：只认版面，认不出就留空
               scan.py         扫描件 OCR（RapidOCR）：判扫描页、读序还原、磁盘缓存
               visuals.py      表格与插图：按行×列还原单元格、抓图注、缩略图重渲染
               formulas.py     带编号的公式：页码、编号、包围盒、明说有损的文本层
  retrieval/   bm25.py         词法检索 + 单复数归并 + RRF 融合
               embeddings.py   BGE 的 ONNX 推理（不引 torch）
               dense.py        向量检索（可选通道，见 E-004）
  rag/         query.py        检索词扩展 + 多路召回
               answer.py       证据 → 结论 → 校验 → 回填坐标
               streaming.py    流式问答的事件载荷与 JSON 草稿解析
               bilingual.py    逐段中英对照（段数守恒，对不上就降级）
               translate_zh.py 中译英：公式/代码/引用标号丢了就整段退回
               copilot.py      全库检索 → 编号证据 → 框架 + 真实引用
               review.py       综述生成 + Future Work（证据块先行、引用回填、近重复合并）
  guardrails/  citation.py     三级匹配（逐字 / 截断容错 / 模糊），给出 supported/weak/unsupported
  agent/       planner.py      两阶段规划 + 动态重规划，11 个可调用工具
               roles.py        四类专才角色路由（关键词确定性匹配）
               registry.py     工具注册表（名称、参数、返回契约）
  analysis/    csv_table.py    CSV 列类型识别 + 统计卡
               chart.py        纯手写 SVG：柱状/折线/散点/雷达，配色烘焙进属性
               export.py       TikZ / Mermaid / Matplotlib 源码导出
  reproducibility.py          正文 GitHub 仓库链接抽取（排除参考文献块，最多 6 条）
  versioning.py               版本谱系：关系判定 + 句级对齐 + 噪声过滤
  versioning_summary.py       把差异翻成中文（模型不可用时执行降级）
  references.py               参考文献解析：数字标记 / 字母标记 / ACL 无标记三种版面
  citegraph.py                引用图谱：版本聚类 → 标题匹配 → 手写 PageRank → 确定性布局
  api/         main.py         上传 / 列表 / 删除 / 单篇读取等核心路由
               deps.py         路由共享件（注册表、序列化），避免与 main.py 循环引用
               registry.py     文档注册表（内容哈希去重，重启自动恢复）
               routers/        按功能拆分的 APIRouter：agent / dataviz / review /
                               stream / tools / translate
apps/web/      index.html     前端主入口，直连上面的接口
               reading-sync.js 中英段落联动与分栏控制
prototype/     mockup.html    设计稿（对照用，不接数据）
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 存活、文献数、是否配好大模型 |
| GET | `/api/papers` | 文献列表：重复论文带 `duplicate_of` / `relation` / `recommendation`；每篇带 `code_links`（正文 GitHub 仓库链接） |
| POST | `/api/papers` | 上传 PDF（multipart），按内容哈希去重；`on_duplicate=warn\|keep\|replace` |
| POST | `/api/papers/batch` | 批量上传（≤20 个），逐条返回成功/失败/跳过及原因 |
| DELETE | `/api/papers/{id}` | 从库里删掉一篇：内存、sidecar、落盘副本一起删，返回 204；文件被占用时 409 并保持状态一致 |
| GET | `/api/papers/{id}/chunks` | 块列表，含全文与 bbox |
| GET | `/api/papers/{id}/references` | 参考文献条目（三种版面） |
| GET | `/api/papers/{id}/file` | 原始 PDF（可 `#page=N` 直达某页） |
| GET | `/api/papers/{id}/scan` | 扫描件判定与 OCR 状态 |
| GET | `/api/papers/{id}/tables` | 表格结构化：行×列单元格、标题、Markdown；首次解析逐页找网格线（约 0.29 秒/页，前 40 页），之后走磁盘缓存 |
| GET | `/api/papers/{id}/figures` | 插图清单：页码、坐标框、图注、原始像素尺寸，`thumb` 指向缩略图 |
| GET | `/api/papers/{id}/figures/{i}.png` | 按版面重渲染的缩略图（原图可能是 CMYK 或 4000px 宽，故重新渲染） |
| GET | `/api/papers/{id}/formulas` | 带编号的公式：页码、编号、包围盒、`note`（0 个时说清为什么）、一段明说有损的文本层 |
| GET | `/api/papers/{id}/formulas/{i}.png` | 按包围盒裁的公式图（200 dpi，公式字号只有正文一半，110 dpi 会糊） |
| POST | `/api/papers/{id}/qa` | 问答，返回结论 + 锚点 + 守卫统计 |
| POST | `/api/papers/{id}/qa/stream` | 同一链路的 SSE 版本：`meta → queries → evidence → token* → claims → done`，失败只发 `error` 不发 `done` |
| GET | `/api/papers/{id}/bilingual?chunk=N` | 某个块的中英逐段对照；大模型不可用或段数不符时 `degraded=true`，原文照常返回 |
| GET | `/api/papers/{id}/compare/{other}` | 两版差异（谁新谁旧按 arXiv 版本号 → PDF 生成日期 → 上传时间判；`old` / `new` 各带 `code_links`）；`?summarize=false` 跳过中文归纳 |
| GET | `/api/graph` | 引用图谱：节点 + 边 + 库内 PageRank、中介中心性与归一化坐标；`?max_external=N` 控制库外文献数（夹在 0–60） |
| POST | `/api/copilot/outline` | 论文框架：全库检索 → 编号证据 → 框架；引用由服务端回填，模型编的编号直接丢弃 |
| POST | `/api/review` | 综述 + Future Work：多查询扩展召回，参考文献表与目录页永不进证据；`future` 每条带 `merged`（服务端近重复合并条数） |
| GET | `/api/recommend` | arXiv 最新提交 × 本地库相关性 × 开源代码的推荐，带逐条推荐理由；`?fresh=true` 绕过 15 分钟缓存 |
| POST | `/api/recommend/vote` | 点赞/踩（再投同一票=取消），按用户分开落盘 |
| GET | `/api/papers/{id}/bibtex` | 该篇参考文献导出 BibTeX；`/api/bibtex` 导整个库（1257 条实测 307 KB） |
| GET / POST | `/api/tracking` | arXiv 订阅：列表 / 新建（关键词 + 分类 + 间隔）；`/{id}/run` 立即抓取、`/run` 处理已到期的、`/ack` 标记已读 |
| GET | `/api/tools/search` | 多来源检索：arXiv / OpenAlex / Crossref / Semantic Scholar / Zenodo 并发查、跨站去重，每站各自 `degraded`，`?sources=` 选站；每条带 `citations` 与 `citations_source`（0 = 这个站未给计数） |
| GET | `/api/tools/arxiv/search` | 只查 arXiv（断网时 `degraded=true`，不报 500） |
| POST | `/api/tools/arxiv/ingest` | 检索结果直接入库：下载 → 解析 → 去重 |
| GET | `/api/agent/tools` | 11 个工具（含 `find_code_repo`）的名称、参数与返回契约 |
| POST | `/api/agent/plan` | 只规划不执行：步骤 + 每步理由 |
| POST | `/api/agent/run` | 规划 → 执行 → 观察 → 重规划，返回完整轨迹与可引用原文 |
| POST | `/api/dataviz/chart` | CSV → 统计表 + SVG + TikZ/Mermaid/Matplotlib + 图注（数字逐个核验） |
| POST | `/api/dataviz/preview` | 只解析不画图：列类型、统计量、前 100 行 |
| POST | `/api/translate/zh-en` | 中文 → 英文逐段翻译；公式/代码/`[n]` 没保住的那段退回原文 |
| POST | `/api/translate/en-zh` | 划词翻译：选中片段英译中（≤1200 字符），浮层就地显示 |
| POST | `/api/papers/compare` | 跨文献对比：2–3 篇各召回一批证据、一次生成，每条锚点标注出自哪一篇 |

问答的 `mode` 有两种：

- `answer`：走大模型，返回带锚点的结论（默认）
- `retrieve`：只返回召回的证据块，**不依赖大模型成功** —— 断网/欠费时仍能演示检索
  （会尽力做检索词扩展，失败就退回原始问题）

单篇问答可传入最近 4 轮 `history` 和可选 `review_support`。流式事件 `token` 仅供展示草稿，生成结束后核验引用。开启语义复核且有已定位结论时，先收到 `review`，再由 `claims` 返回结论、依据及状态。收到 `error` 时丢弃草稿。

## 测试

**先做独立验收**　下列命令在本机随机端口启动临时服务，四份样本会经历导入、重复上传、重启与检索。扫描件从空缓存做 OCR，耗时较长。脚本禁用外部模型，退出后释放临时目录，现有文献库保持原样。可加 `--dir` 指向四份样本所在的目录。

```bash
uv run --project apps/api python scripts/verify_official.py
```

**运行后端回归**

```bash
cd apps/api && uv run pytest -q     # 本地含 17 份 PDF 时 890 项
```

其中一部分用例要读真实的演示论文（`pdf/` 不进仓库，见 `.gitignore`，本轮 17 份约 65 MB；
用例按文件名找，需要哪几个写在各测试模块顶部的路径常量里）。
缺少这些文件时，相应用例自动 skip 并写明缺少的文件，不会整体失败；
2026-12-27 本机含全部 17 份样本时为 **890 passed**。以下检查在仓库根目录执行，交互测试需要 Chrome 和已导入多篇互相引用的论文，问答及译文界面测试使用模拟返回值。

```bash
node --test scripts/test_reading_sync.cjs
uv run --directory apps/api python ../../scripts/verify_local.py
uv run --directory apps/api python ../../scripts/verify_interactions.py
```

干净克隆缺少 `pdf/` 时，运行下面的脚本下载 arXiv 公开论文：

```bash
uv run python scripts/fetch_demo_pdfs.py --list      # 打印可下载清单
uv run python scripts/fetch_demo_pdfs.py --dry-run   # 只列出下载计划
uv run python scripts/fetch_demo_pdfs.py             # 下载并校验，默认写入仓库根 pdf/
```

脚本读取 `docs/PAPER-SOURCES.md` 中记录了 arXiv 来源与 sha256 的 15 份论文，逐份核对
sha256、`%PDF-` 文件头与尾部 `%%EOF` 后原子写入；已存在且哈希一致的文件跳过，哈希
不一致的文件保留原样并报错退出。自动下载清单覆盖 arXiv 来源的 15 份；
`1706.03762v1_scan.pdf`（来源待确认）与 `UnderstandingDeepLearning_02_09_26_C.pdf`
（GitHub release 来源）需要手动放入 `pdf/`。

CI 配置在 `.github/workflows/ci.yml`：每次 push 与 pull request 运行 `ruff check app tests`
（`select = E4/E7/E9/F/I`，`line-length = 100`）与 `pytest -q`；测试前先运行
`scripts/fetch_demo_pdfs.py` 下载演示 PDF，该步骤失败时继续执行测试，缺失 PDF 的用例自动 skip。

本轮新增的运维与评测脚本：

- `scripts/smoke_remote.sh`：线上冒烟 5 项（`/api/health` 数据、`/api/papers` 的 `code_links`、`/api/agent/tools` 含 `find_code_repo`、首页关键字、KaTeX 静态资源）；
- `scripts/load_testcases.py`：把 `06-官方测试用例/` 的四份文件逐份上传并调用 `scripts/check_testcases.py` 核对，`--dry-run` 只列文件；
- `scripts/eval_review_dedupe.py`：综述 Future Work 去重评测（线上 3 个主题 + 4 组确定性对照）；
- `scripts/run_evals.py`：一条命令依次跑检索、QA、Agent、多跳、综述去重五类评测（默认线上地址，可 `--skip-*`）；
- `scripts/eval_fusion.py`：BM25 与向量通道的 RRF / 加权融合对照（18 题，结果文件 `build/eval-fusion.*`）；
- `scripts/eval_repeat.py`：多轮重复采样评测（QA / Agent / 多跳，可配轮数），输出各轮通过数与不稳定题清单；
- `scripts/eval_claim_support.py`：引文是否支撑结论的规则 / LLM 裁判实验（默认不接入生产）；
- `scripts/eval_multimodal.py`：公式编号召回与表格检出基线；
- `scripts/ui_smoke.py`：无额外依赖的无头浏览器前端冒烟（11 个视图、文献库与阅读器数据检查）；
- `scripts/backup_data.sh`：`data/papers` 备份与条目校验（默认排除切块缓存）。

覆盖：切块的边界条件、BM25 排序与单复数归并、RRF 去重、守卫的三级匹配、
Q&A 的"编造引用必须被丢弃"、HTTP 层的降级与去重、重启后资料库恢复、
版本谱系的降噪与"投稿戳不许混进正文"、对比接口的新旧顺序与大模型断供降级、
参考文献解析（三种版面 + 年份不许取自 arXiv 号）、PageRank 的方向与权威传递、
版本合并成单个节点、图谱坐标的确定性、中英对照的段数守恒与降级、
框架生成丢弃不存在的证据编号、删除接口的三处同步（内存、sidecar、落盘副本，
少删一处就会"删了又回来"），以及 **541 页教材**这条最难的路：
带页码的隔页页眉、页码引用、Bibliography、只能靠字号保住的一级标题。

这一轮新增的部分：

- **去重策略**：warn/keep/replace 三种策略、同文件重传是无操作（不删原件）、
  "哪一版更新"只看 PDF 生成日期且两版都取不到日期时拒绝猜、批量上传的部分成功、
  21 个文件在读之前就被拦下。
- **流式问答**：基础事件和可选复核事件的顺序、`error` 绝不伴随 `done`、无召回时不发 token、
  模型逐 token 吐 JSON 时的解析、断连时不泄漏生成器。
- **综述**：0 召回时不再退回首页作者名单、多条检索式合并去重、单条检索式坏掉不影响整批、
  参考文献表永不进证据、Future Work 只从正文里找。
- **Agent**：工具的入参校验、`plan` 与 `run` 的计划一致性、执行失败后重规划、
  步骤上限、轨迹里每个工具调用的 `took_ms` 与观察摘要。
- **数据可视化**：列类型识别与统计卡、四类图的 SVG 结构、图注数字逐个核验
  （编造的替换成 `[未核实]`、大面积编造退回模板）、模型不可用返回 200 + `degraded`、
  导出源码与图共用同一份清洗后数据、错误码分级（400/413/422）。
- **中译英**：公式/代码/`[n]` 丢了就整段退回原文、段数守恒、超长输入 413、空输入 400。
- **扫描件 OCR**：扫描页判定与混合文档逐页标注、引擎缺失时返回不可用状态、
  损坏 PDF 退化成报告、竖排投稿戳不许混进正文、同行作者按 x 排、双栏整栏读完再读右栏、
  模型给的空格原样保留、识别结果落盘后重启仍可用、缓存文件损坏不影响解析、
  `References` 独立成块（否则整份文献 0 条引文）、编号与标题粘连仍能认出、
  墨迹高度不许冒充字号、OCR 块按行拆开以保住 `[n]` 标记。
- **表格与插图**：数字必须留在原来的单元格内（`24.6` 不得被拆成 `246` + `.`）、
  词间空格与小数点碎片分得开、表题在上图题在下且只取标题不吃正文、
  面积过小的是图标、整页大小的是扫描位图，两者均不计入、
  目录页被误认成 32×3 的表要挡掉、扫描件标注为"提不出来"、
  缓存损坏时重新解析、缩略图必须是 PNG 字节。
- **引用跳转**：跳转落点必须是**含这句引文的那一块**（不能只按页码取同页第一块）、
  高亮要盖住整句（引文丢了 `=` 之类符号时按前缀对齐延长）、引用卡片上的节名与正文一致。
- **口味排序（多用户）**：点赞满两篇才生效、口味最多抬高 15%、踩过的只压到 0 不压成负数、
  理由里写清"像哪几篇"、老格式 feedback.json 读得出来并自动升级。
- **定期追踪**：首轮算基线不算新增、同一批再抓一次必须报 0、关键词"至少两个词"、
  抓取失败也要推进 `last_run_at`（否则每分钟重试）、同一时刻只许一个抓取、
  订阅表读坏了另存 `.bad`、GET 不改状态（连读两次徽标不变）。
- **公式块**：只认右边缘那个 `(N)`（无编号的居中公式会把表格里的 `6.0 × 10−4` 认成公式）、
  两栏页面不许串栏、求和的上下限与分式的分子分母要接进框里、数学字体占比不许算出 1.15、
  没有编号公式的论文说"没有找到"、扫描件说"提不出"、
  裁图必须是 PNG 字节、越界索引 404 且说清共有几个。
- **综述去重**：提示词第 6 条与服务端 `_dedupe_future`（字符二元组包含系数 ≥ 0.8，证据取并集、任一 open 即 open、`merged` 记条数）；线上 3 主题 12 条 `future` 的 `merged` 全为 1，确定性对照 4/4（E-069）。
- **代码复现**：正文 GitHub 仓库链接抽取（排除参考文献块、最多 6 条）；文献库「有代码」徽标与「仅有代码」筛选、阅读器「代码仓库」行、版本对比「代码复现」块；Agent `get_paper` / `list_papers` 带 `code_links`，新增只读工具 `find_code_repo`。

## 实验记录

所有"哪个方案更好"的结论都带数字，写在 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)，
包括**被数据推翻的假设**（检索式加权、密集检索融合）。没有数字的取舍不写进去。

## 文档索引

| 文件 | 内容 |
|---|---|
| [`docs/TECH.md`](docs/TECH.md) | 技术文档正文：架构、五个关键技术、评测、局限性；含 16 张图（15 张实机截图 + 1 张系统架构图）与创新点说明（PDF 30 页，`build/技术文档.pdf`） |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | 实验记录（E-001–E-085），每条带实测数字 |
| [`docs/PLAN.md`](docs/PLAN.md) | 设计与取舍记录：原计划砍掉了什么、为什么 |
| [`docs/PROMPT-AUDIT.md`](docs/PROMPT-AUDIT.md) | **Prompt 审计记录**：13 份系统提示词的调用点、温度、输出契约、服务端校验与降级路径，附带前后数字的调优记录与现存风险 |
| [`docs/DEFENSE.md`](docs/DEFENSE.md) | **答辩材料**：20 页 PPT 逐页大纲、讲稿提示、5 个必答问题口径、3 分钟架构讲解、2 分钟 Prompt 审计要点与数字出处；草稿 PPT 为 `build/答辩PPT-草稿.pptx` |
| [`docs/DEMO-12.md`](docs/DEMO-12.md) | **12 月版演示脚本**：视频分镜与逐段口播、现场 Demo 精简版、异常降级方案与录制前检查清单 |
| [`docs/ACCEPTANCE-RUN-2026-11-16.md`](docs/ACCEPTANCE-RUN-2026-11-16.md) | **线上验收记录**：在真实部署上按清单执行一遍的原始证据（含复现命令与已知局限） |
| [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md) | **五分钟验收清单**：点击位置 → 预期结果 → 结果缺失时的含义（给评审或临时接手的人） |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | 部署到云服务器的完整步骤（含已知坑、回滚标签与对策） |
| [`docs/VIDEO.md`](docs/VIDEO.md) | 演示视频脚本：13 段时间轴、逐段口播、后期做法与两个必须记住的约束。成片 `build/溯源科研助手-演示视频-省赛.mp4`（7 分 47 秒、18 段，1920×1080，不进仓库） |
| [`docs/print.css`](docs/print.css) | 技术文档打印样式，配 pandoc 导出 PDF（文件头有完整命令） |

## 配置

| 环境变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | 模型生成、翻译、语义复核与模型改写需要。仅查证据可用本地术语表。 |
| `DEEPSEEK_BASE_URL` | 可选，默认 `https://api.deepseek.com` |
| `LLM_MODEL` | 可选，默认 `deepseek-chat` |
| `PAPER_STORE_DIR` | 可选，PDF 落盘目录，默认 `data/papers`（OCR 缓存置于同级 `ocr_cache/`） |
| `RAG_OCR` | 可选，设 `off` 关掉扫描件识别。关闭时扫描页不会被视为识别成功，接口返回 `ocr_available=false`（见 `docs/EXPERIMENTS.md` E-018） |
| `RESEARCH_PROXY` | 可选。默认**直连、不走系统代理**（这台机器的注册表代理会让每次请求多绕一跳，实测直连 1.7 秒、走代理 3 秒起）；填 `system` 时使用系统代理，填 `http://host:port` 时使用指定代理（见 `docs/EXPERIMENTS.md` E-016） |
| `ARXIV_TLS13` | 可选，设 `1` 就只用默认协议、不退回 TLS 1.2。不设时按主机自动选：连接建立失败时改用另一种协议重发一次，并记录成功的那一种（见 `docs/EXPERIMENTS.md` E-013、E-016） |
| `PAPER_TRACKING_SCHEDULER` | 可选，设 `0` 关掉 arXiv 追踪的后台定时器（每 60 秒检查一次是否有到期的订阅）。单测里默认关着（见 `docs/EXPERIMENTS.md` E-042） |
| `SEMANTIC_SCHOLAR_API_KEY` | 可选。不配时 Semantic Scholar 作为一个来源会被限流（429），界面标注为「暂不可用」，其余来源不受影响 |
| `RETRIEVAL_DENSE` | 默认 `0` 仅用 BM25。`auto` 按问题选择，首次建索引时仅用 BM25。`1` 同步等待向量索引。向量检索需要本地 `models/bge-small-en-v1.5`。 |

`.env` 已在 `.gitignore` 里，密钥不进仓库。

## 部署与运行（Docker）

> 说明：仓库提供了 `Dockerfile`、`.dockerignore`、`docker-compose.yml` 与 `.env.example`。
> 云服务器（腾讯云轻量 2C4G · Ubuntu 22.04）上的完整步骤见 **[docs/DEPLOY.md](docs/DEPLOY.md)**——
> 从放行端口到 `docker compose up -d --build`，命令可以直接复制。

### 构建与启动（Compose v2.24 及以上）

在仓库根目录执行。以下 Bash 命令只在缺少配置时复制模板，在 Linux 上仅为全新的数据目录设置容器用户权限。已有 `data/` 请先确认 UID 10001 能读写该目录及已有的 `papers/` 与缓存目录。Docker Desktop 使用桌面端的目录共享设置。

```bash
if [ ! -e .env ] && [ ! -L .env ]; then
  (umask 077 && cp -n .env.example .env)
fi
if [ "$(uname -s)" = Linux ] && [ ! -e ./data ] && [ ! -L ./data ]; then
  sudo install -d -m 0750 -o 10001 -g 10001 ./data
fi
```

如需生成式功能，在 `.env` 中填写 `DEEPSEEK_API_KEY`。完成以上准备后启动服务。

```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps             # 等 health 变成 healthy
curl http://127.0.0.1:8017/api/health
```

打开 <http://127.0.0.1:8017/>（本机容器），前端仍由同一个容器托管。

仅用 Docker 时，先按上文准备 `.env` 和数据目录，再执行以下命令。

```bash
docker build -t research-agent-api:local .
docker run --rm -p 8017:8017 \
  --env-file .env \
  -v "$PWD/data:/app/data" \
  research-agent-api:local
```

### 端口说明

应用代码本身不解析端口（`app/api/main.py` 只导出 `app` 对象），所以端口必须由启动命令传给 uvicorn：

- Dockerfile 的 `CMD` 是 `sh -c "exec uvicorn ... --port ${PORT:-8017}"`，默认 8017；
- Compose 里 `ports` 与 `environment.PORT` 都使用 `${PORT:-8017}`，两边一起变，避免映射错位；
- 直接在本机开发/手动启动时，仍然要显式写 `--port 8017`（与「快速开始」一致）。

只设置 `PORT=9000` 而不经过 Dockerfile 的 CMD 或 Compose，**不会**改变 uvicorn 的监听端口。

### 环境变量

| 变量 | 必填 | 默认值 | 用途 |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | 按需 | 空 | 模型生成、翻译、语义复核、检索词改写 |
| `DEEPSEEK_BASE_URL` | 否 | `https://api.deepseek.com` | DeepSeek API 地址 |
| `LLM_MODEL` | 否 | `deepseek-chat` | 模型名 |
| `LLM_STREAM_TIMEOUT` | 否 | `60` | 流式响应两次 token 之间的最长等待（秒） |
| `PAPER_STORE_DIR` | 否 | 本地 `<仓库根>/data/papers`；容器内 `/app/data/papers` | PDF 与 sidecar 落盘目录 |
| `RESEARCH_PROXY` | 否 | 空（直连） | 默认绕开系统代理；填 `system` 时使用系统代理，填 `http://host:port` 时使用指定代理 |
| `ARXIV_TLS13` | 否 | 空（按主机自动在 1.3 / 1.2 之间试） | 设 `1` 只走默认协议，不再退回 TLS 1.2 |
| `SEMANTIC_SCHOLAR_API_KEY` | 否 | 空 | 填了才走 Semantic Scholar；不填则这一路稳定 429，界面标为「暂不可用」 |
| `PAPER_TRACKING_SCHEDULER` | 否 | 开（每 60 秒一跳） | 设 `0` 关掉 arXiv 追踪的后台定时器 |
| `RETRIEVAL_DENSE` | 否 | `0`（纯词法） | `1` 同步建索引，`auto` 按问题选择并在后台建索引。容器需挂载 BGE 子目录。 |
| `PORT` | 否 | `8017` | 仅 Docker 启动命令使用；应用代码不直接读取 |

`.env.example` 只含占位符。密钥通过 `env_file` / `--env-file` / `-e` 注入，**不要写进 Dockerfile、
不要提交到仓库、也不要 `COPY` 进镜像**。

### 数据卷

- Compose 挂载 `./data:/app/data`，上传的 PDF、sidecar 与解析缓存都在宿主机上，容器重建不丢。
- 镜像内声明了 `VOLUME ["/app/data"]`，即使不用 Compose 也不会把资料写进镜像层。
- Linux 容器以 UID 10001 运行。已有卷出现权限错误时，用 `ls -ldn ./data ./data/papers` 核对属主和权限，按现有数据的访问策略仅授权需要读写的路径。请保留已有文件的属主。

### 可选向量检索

默认 `RETRIEVAL_DENSE=0` 使用 BM25。启用时准备 `models/bge-small-en-v1.5/`，取消 Compose 中该子目录的只读挂载注释，然后修改 `.env` 并执行 `docker compose up -d --force-recreate api`。只挂 BGE 子目录即可保留镜像内 `/app/models/mfr` 的公式识别模型。

- `auto` 对数量、指定章节和显式公式等问题优先走词法。适合向量检索的文献在索引尚未就绪时，本次请求只用 BM25。每个服务进程有 1 个后台建索引线程，同时最多接收 4 篇文献（含在建）。已有任务的同篇请求复用该任务，队列已满时本次直接用 BM25。索引就绪后，后续合适的问题才融合词法与向量结果。
- `1` 在文档大小允许时同步等待索引，首次请求可能较慢。模型不可用或文档超过 200 块时保留词法检索。问答响应中的 `dense_channel` 表示该请求是否实际使用向量。

### 健康检查

- 镜像内 `HEALTHCHECK` 与 Compose `healthcheck` 都请求 `/api/health`，默认每 30 秒一次；
- 查看状态：`docker inspect --format '{{.State.Health.Status}}' <container>`；
- `/api/health` 返回 `ok`、文献数、`llm_configured`，可用来判断是服务没起来还是没配 key。

### 常见问题

- **基础镜像拉不动**：`python:3.11-slim` 来自 Docker Hub。可在 Docker Desktop 的
  Settings → Docker Engine 里配置 `registry-mirrors`（例如所在网络可用的国内加速地址），
  或先 `docker pull <可用镜像源>/library/python:3.11-slim` 再 `docker tag` 成 `python:3.11-slim`。
  注意 `registry-mirrors` 只作用于 Docker Hub，不会自动加速 ghcr.io 等其他 registry ——
  这也是 Dockerfile 用 `pip install uv` 装 uv 的原因。
- **依赖下载失败或太慢**：构建时默认用清华源；可覆盖：
  `docker build --build-arg PYPI_INDEX_URL=https://<镜像源地址>/simple -t research-agent-api:local .`。
  `uv.lock` 记录了清华源的下载地址；Dockerfile 检测到 `PYPI_INDEX_URL` 与锁文件不一致时，
  会自动改为重新解析依赖（默认清华源路径仍严格按锁文件安装，保持可复现）。
- **接口返回 `degraded=true` 或提示缺少 key**：先确认 `.env` 存在并被注入
  （用 `docker compose config --quiet` 检查配置，用 `/api/health` 的 `llm_configured` 核对服务状态）。不要将密钥写入 Dockerfile 或镜像历史。
- **容器 healthy 但写 PDF 报权限错误**：见上面「数据卷」的 UID/权限说明。
- **端口被占用**：改 `.env` 里的 `PORT`，或直接 `PORT=8018 docker compose up -d`；
  Compose 的宿主机端口与容器端口会一起变。

### 镜像体积

多阶段构建，最终镜像包含 `python:3.11-slim` 运行时、`/app/.venv`、源码、前端和构建时下载的公式识别模型。
`models/`（约 128MB）、`pdf/`、`data/`、`.git`、`__pycache__`、`.env` 均由 `.dockerignore` 排除。
依赖里刻意没有 torch，主要体积来自 onnxruntime、numpy、pymupdf 与运行时 apt 依赖；
2026-12-20 腾讯云轻量实测镜像 **1.58 GB**（基础镜像 `python:3.11-slim` 190 MB，`docs/DEPLOY.md`）。
