# VideoKB 视频知识库（v1.0.0）

把视频（口播/教程类）转成可检索、可溯源的本地知识库。双目标：
1. **工具**：个人日常使用（导入 → 处理 → 检索问答 → Obsidian 双向同步 / MCP 接入）
2. **论文试验台**：为「证据增强分块（evidence-enriched chunking）」检索方法实验提供数据与基线（目标 Applied Intelligence）

参考思路：TokBrain 类视频知识库项目（数据模型骨架思路参考，不涉及其合规/配额层）。

## 命令

```powershell
cd <本仓库目录>
# 软件入口：双击 启动知识库.bat，或：
.venv\Scripts\python.exe -m videokb.server       # 起本地服务 127.0.0.1:8765 并自动开浏览器
.venv\Scripts\videokb.exe serve --no-browser     # CLI 启动服务（不自动开浏览器）
# CLI（脚本/调试用）
.venv\Scripts\videokb.exe --version
.venv\Scripts\videokb.exe add <文件或目录或URL>
.venv\Scripts\videokb.exe process <work_id>
.venv\Scripts\videokb.exe ask "问题"
.venv\Scripts\videokb.exe search "检索词"
.venv\Scripts\videokb.exe export --out <输出目录> [--link-mode external|local|plain] [--no-incremental] [--no-moc]
.venv\Scripts\videokb.exe mcp [--transport stdio|streamable-http] [--host 127.0.0.1] [--port 8766]
.venv\Scripts\videokb-mcp.exe --transport stdio
.venv\Scripts\videokb.exe status
```

- `run_server.bat`（项目根）：带崩溃自动重启循环的服务启动器（计划任务用；退出=关窗口或杀进程树）。

## 软件形态与日志

- 用户入口 = 本地网页（`videokb/static/index.html` + `app.js` + `styles.css` + `vue.esm-browser.prod.js`，零构建 Vue 3 ESM 工作台，严禁 `v-html`）：提交链接、处理 inbox、流式多轮提问（按标签/勾选过滤）、视频详情抽屉（秒级回看播放器与原平台时间戳外链降级、支持 `#work=<id>&t=<sec>` Hash 直达回看、标题/标签/知识卡片 CRUD、转写时间轴搜索、关键帧画廊）、Obsidian 导出弹窗、看队列、配置设置、看实时日志；后台单 `PriorityQueue` 串行处理（`videokb/pipeline.py`），**双优先级**：新提交/用户重试走 `HIGH = 0`，自愈补洞走 `LOW = 1`，避免低优先空队列阻塞或高优任务饿死。
- **界面规范**：深蓝黑侧边栏 + 浅暖灰工作区 + 钴蓝强调（`#2563EB`）+ 等宽时间戳/编号。硬规则：正文零 em-dash、中文小标签不加字距、按钮要有 `active:` 下压态、加载态用骨架屏不用转圈、状态文案用白话（已转写 not 转写讫）、状态圆点仅限语义色。
- Tailwind Play CDN 已本地化为 `videokb/static/tailwind.js`，经 `/static/{name}` 本地引用；界面改动可通过刷新验证。
- **日志**：`data/videokb.log`（`RotatingFileHandler` 5MB×3），出问题优先查看该文件定位。
- B 站/直链/inbox 全自动处理；抖音链接在界面提交后进入 `pending_link` 状态，待解析直链或本地文件补入。

## 抖音队列解析 SOP

0. **前置：浏览器需具备登录态**。未登录时部分播放器走 `blob:`/MSE 加密流或标题渲染为空。
1. `SELECT id, source_ref FROM works WHERE status='pending_link'` 读队列。
2. 解析直链（通用 DASH 分轨捕获法）：页面注入 fetch/XHR 钩子捕获含 `douyinvod`/`media-video`/`media-audio` 的 URL，静音播放并分段 seek 触发分片加载后提取 `media-video-*` 与 `media-audio-*`。
3. 下载合流：分轨直链通过 `httpx` 下载完整轨道后用 `ffmpeg -i v.mp4 -i a.mp4 -c copy -movflags +faststart out.mp4` 合流至 `data/sources/`。
4. 回填该行：`source_type='url', source_ref=canonical, file_path=下载路径, status='new'`，再调用 `POST /api/retry/<id>` 入队。
4.5 **B 站批量自采语料**：走 `eval/harvest_bilibili.py`（三领域关键词搜索，带 `buvid3` 换 Cookie 重试）。
5. **已知限制**：走 `blob:`/MSE 加密流且脚本无法提取直链时保留 `pending_link` 并记录原因。

## 处理状态机

`pending_link（抖音待解析）→ new → transcribed → keyed → visioned → chunked → done`，任意阶段失败进 `error`，重跑时从库内容推断真实进度续跑。

## 结构约定

- `videokb/` 核心包源码；`docs/` GitHub Pages 静态交互 Demo（`docs/index.html` + `docs/assets/`）；`eval/` 评测脚本（`run_eval.py`、`harvest_bilibili.py`）；`tests/` 单元测试（含 `test_v10_release.py` 发布门禁）；`.github/workflows/ci.yml` CI；`Dockerfile` / `docker-compose.yml`；`install.ps1` Windows 引导安装；`data/` 运行产物（SQLite + 资产 + `settings.json`），**不进 git**
- 模块划分：`transcribe`（ASR）/ `subtitles`（平台字幕解析与优先拉取）/ `ffmpeg`（分段抽帧、dHash 去重与 480p 转码）/ `ocr`（可选本地 RapidOCR ONNX 预筛）/ `vision`（`hybrid`/`local_ocr`/`vlm_all` 视觉理解）/ `chunking`（分块）/ `embedder`（向量化）/ `summarize`（总结）/ `notes`（知识卡片）/ `fts`（中英轻量分词与 FTS5 安全查询）/ `retrieve`（内存矩阵 + FTS5 BM25 + RRF 混合检索与流式问答）/ `llm`（OpenAI 兼容纯 `httpx` 客户端，含 `chat_stream`）/ `media_links`（B站/YouTube 时间戳外链与本地媒体校验）/ `pipeline`（单优先级队列与 SSE 进度广播）/ `export_obsidian`（增量安全导出、保护区、MOC 与相关视频双链）/ `mcp_server`（原生 MCP Server，`stdio` 零 stdout 污染与 `streamable-http`）
- 配置三层优先级：环境变量 > `data/settings.json` > 默认值（向下兼容 `ZHIPU_API_KEY`），密钥永不打印进日志、永不回传明文。
- 数据目录解析：`VIDEOKB_DATA_DIR` > 源码/editable 模式 `PACKAGE_ROOT/data` > wheel 安装模式 `Path.cwd()/data`。

## 技术决策（已定，勿反复）

- **FFmpeg 用 `imageio-ffmpeg` 自带二进制**，不强依赖系统 PATH
- **ASR 用 `faster-whisper`（可选 `[whisper]` extra）**：优先 GPU（CTranslate2 + nvidia pip 轮子），失败自动降级 CPU int8；默认模型 `small`
- **向量化用 `fastembed`（纯 ONNXRuntime，零 PyTorch）加载 `BAAI/bge-small-zh-v1.5`（512 维）**，默认走 `HF_ENDPOINT=https://hf-mirror.com` 并缓存在 `MODELS_DIR`
- **LLM/视觉接入用 `videokb/llm.py`（纯 `httpx` OpenAI 兼容客户端）**：云端请求带全局 AIMD 自适应限速器（防 429 拥堵）+ 串行视觉单并发 + 512px/q70 压缩；本地环回端点（Ollama）免密并绕过系统代理；Zero-Key 纯本地模式可正常走完导入管线并降级输出本地检索摘要
- **存储用 stdlib `sqlite3` + FTS5**：`chunks_fts` / `notes_fts` 自动同步回填，配合线程安全内存 NumPy 矩阵缓存与 RRF 混合融合
- **OCR 预筛与纯音频**：可选 `[ocr]`（`rapidocr-onnxruntime`）复用 ONNXRuntime 预筛关键帧减少 VLM 调用；纯音频（`.mp3`/`.m4a`/`.wav`/`.flac`/`.ogg`/`.opus`/`.aac`）自动跳过抽帧与识图
- **存储生命周期**：支持 `media_retention`（`keep` / `compress_480p` / `audio_only`）与 `/api/storage`治理，严格只处理 `status='done'` 且位于 `SOURCES_DIR` 内的受管文件
- 分块策略集中在 `chunking.py`，**方法名 = 证据增强分块（evidence-enriched chunking）**，因子化策略：`asr` / `asr+ocr` / `asr+visual` / `asr+ts` / `full`（默认，兼容旧名 `aligned`）/ `uniform`（旧名 `asr_only` 兼容 `asr`）
- **两层检索架构**：`notes` 表 = 知识卡片层 + `chunks` 表 = 原文片段层；检索 = 卡片优先作答 + 片段时间戳溯源
- **回声降权**（`retrieve.search` 的 `echo_prior`）：开场段、结尾套话段及复述标题 ≥70% 的段降权

## 自愈机制（勿删）

- **done 作品可 retry 补空帧**：在视觉/文本模型已配置时生效，补完级联重建分块→重嵌入→重总结；Zero-Key 模式下不触发无效循环自愈
- **启动自愈**：`_resume_pending` 将中断中间态以及符合补洞条件的 `done` 作品低优先入队（带 1 小时 UTC 冷却）
- **源视频只在早期阶段必需**（`new`/`transcribed`）；补空帧仅用已抽好的关键帧图
- 直链下载写 `.part` 再改名，中断不留半截成品
- B 站下载读 `info.json` 回填真实标题
- 删除作品连带清理子表及 `assets/` 关键帧目录（只删 `sources/` 内本软件下载的源文件）

## 论文实验约定

- 评测集 `data/eval/queries.jsonl`，标注页路由 `/static/annotate.html`（源码位于 `videokb/static/annotate.html`）：支持单源 / 跨视频 / 库外标注及「盲标模式」（`GET /api/eval/textsearch`）
- 消融跑批：`python eval/run_eval.py --include-pilot`（默认只跑 `human` 标注）。`eval` 库带主库指纹（`done` 作品数+块数），不匹配自动重建；标准指标：**MRR 未命中计 0**、`success@k`、`gold_coverage@10`
- **卡片时间锚已校验**：越界时间吸附到关键词最匹配的转写句起点，低重合丢卡（`notes._validate_anchors`）
- `POST /api/search` 是纯检索接口；`POST /api/ask/stream` 提供 SSE 流式问答；`GET /api/media/{id}` 提供安全校验与合规 Range 视频流；`GET /api/assets/{id}/{filename}` 提供安全关键帧访问；`GET/PATCH /api/works/{id}` 与 `/api/works/{id}/notes`、`/api/notes/{id}`、`/api/queries` 提供详情、编辑与历史管理；`GET /api/eval/context/{id}` 提供时间戳上下文核对
