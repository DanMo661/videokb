# VideoKB 视频知识库

把视频（口播 / 教程类）转成**可检索、可溯源**的本地知识库：导入 → ASR / 关键帧处理 → 本地检索问答 → Obsidian 导出。

## 功能

- **导入**：本地视频/音频文件、目录、网页或直链 URL；支持平台字幕优先（VTT/SRT/json3 跳过 Whisper）、分段配额抽帧 + dHash 去重、本地 RapidOCR 预筛（可选 `[ocr]`）、语音转写（可选 `[whisper]`）与可选视觉大模型理解
- **Web 拖拽上传与实时 SSE 进度**：支持在页面直接拖拽视频/音频上传（`POST /api/upload`），后台任务通过 `GET /api/events` SSE 实时推送细粒度阶段与百分比
- **高速混合检索**：Zero-Key 纯本地默认即用，使用内存 NumPy 矩阵缓存 + SQLite FTS5 BM25 + RRF 混合检索（中英文型号与语义同时高精度召回，兼容 `chunks` 与 `notes` 两层）
- **存储瘦身与空间治理**：支持 `media_retention` 策略（`keep` / `compress_480p` / `audio_only`）与设置弹窗一键统计/压缩/清理受管原片
- **开放模型接入**：支持任意 OpenAI 兼容云端 API、免密本地 Ollama（自动绕过系统代理）以及智谱 `ZHIPU_API_KEY` 向下兼容；支持在 Web「设置」弹窗中配置与测试连通性
- **Web UI**：零构建 Vue 3 ESM 本地工作台（默认 `127.0.0.1:8765`），支持链接收录、拖拽上传、inbox 编目、流式多轮问答（按标签/勾选范围过滤）、视频/音频详情抽屉、秒级回看播放器（含 B站/YouTube 时间戳外链降级）、标题/标签/知识卡片编辑、设置配置与实时日志查看
- **Obsidian 双向工作流与知识图谱导出**：支持手写批注保护区（`<!-- videokb:auto-start -->` / `<!-- videokb:auto-end -->`）、自定义 frontmatter 保留、改标题安全迁移、SHA-256 增量跳过、三档时间戳链接模式（`external` / `local` / `plain`）、基于归一化均值向量的 `## 相关视频` `[[双链]]`，以及 `_VideoKB_Index.md` 总目录与 `Tags/*.md` 标签 MOC
- **原生 MCP Server（`[mcp]` 可选依赖）**：通过 `videokb mcp` 或 `videokb-mcp` 将本地视频知识库直接暴露给 Claude Code / Cursor / Claude Desktop 等 AI 客户端（支持 `stdio` 与 `streamable-http`）
- **评测工具**：`eval/` 下提供消融跑批脚本与标注界面（`/static/annotate.html`）

## 快速开始

要求 Python `>=3.11,<3.14`（推荐用 `uv` 管理虚拟环境）。

### Windows (PowerShell)

```powershell
# 1. 创建虚拟环境并安装核心包（纯本地向量检索，不含 PyTorch）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
# 如需本机语音转写 / 本地 OCR 预筛 / 原生 MCP 服务，按需安装可选依赖：
# uv pip install --python .venv\Scripts\python.exe -e ".[whisper,ocr,mcp]"

# 2. 可选配置（Zero-Key 模式可跳过此步）
copy .env.example .env

# 3. 启动 Web 服务（默认 127.0.0.1:8765）
.venv\Scripts\videokb.exe serve

# 4. 常用 CLI 命令
.venv\Scripts\videokb.exe --version
.venv\Scripts\videokb.exe add <文件或目录或URL>
.venv\Scripts\videokb.exe process <work_id>
.venv\Scripts\videokb.exe ask "问题"
.venv\Scripts\videokb.exe search "检索词"
.venv\Scripts\videokb.exe export --out <输出目录> --link-mode external
.venv\Scripts\videokb.exe mcp --transport stdio
.venv\Scripts\videokb.exe status
```

### Linux / macOS

```bash
# 1. 创建虚拟环境并安装（或使用 python -m venv .venv && .venv/bin/pip install -e .）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# 可选语音转写 / 本地 OCR / MCP 服务：uv pip install --python .venv/bin/python -e ".[whisper,ocr,mcp]"

# 2. 可选配置（Zero-Key 模式可跳过此步）
cp .env.example .env

# 3. 启动 Web 服务
.venv/bin/videokb serve

# 4. 常用 CLI 命令
.venv/bin/videokb --version
.venv/bin/videokb add <文件或目录或URL>
.venv/bin/videokb process <work_id>
.venv/bin/videokb ask "问题"
.venv/bin/videokb search "检索词"
.venv/bin/videokb export --out <输出目录> --link-mode external
.venv/bin/videokb mcp --transport stdio
.venv/bin/videokb status
```

## 原生 MCP Server 接入（Claude Code / Cursor / Claude Desktop）

先安装可选 `[mcp]` 依赖：

```bash
uv pip install -e ".[mcp]"
```

提供 5 个工具与 1 个只读资源：
- **Tools**：`search_video_knowledge`（主推，毫秒级混合检索）、`ask_videokb`、`list_videos`、`get_video_detail`、`ingest_video`
- **Resource**：`videokb://library/overview`（知识库统计、热门标签、最近入库视频）

在 Claude Code、Cursor（`.cursor/mcp.json`）或 Claude Desktop（`claude_desktop_config.json`）中添加以下 `mcpServers` 配置（Windows 示例，macOS/Linux 将 `python.exe` 替换为 `.venv/bin/python`）：

```json
{
  "mcpServers": {
    "videokb": {
      "command": "<项目路径>/.venv/Scripts/python.exe",
      "args": ["-m", "videokb", "mcp", "--transport", "stdio"],
      "env": {
        "VIDEOKB_DATA_DIR": "<项目路径>/data"
      }
    }
  }
}
```

如需以 HTTP 服务形式暴露（默认 `http://127.0.0.1:8766/mcp`）：

```bash
.venv/bin/videokb mcp --transport streamable-http --host 127.0.0.1 --port 8766
# 或直接使用入口脚本：videokb-mcp --transport streamable-http --port 8766
```

## Obsidian 深度双向导出

- **手写批注保护区**：自动生成内容由 `<!-- videokb:auto-start -->` 与 `<!-- videokb:auto-end -->` 包裹；再次导出仅更新 frontmatter 系统键与保护区内正文，完整保留保护区外的手写批注、`[[双链]]` 及自定义 frontmatter 属性（如 `aliases`、`cssclasses`）；视频改名换目录时先迁移手写区再清理旧目录。
- **增量跳过**：基于标题、摘要、标签、卡片、分块、关键帧、相关视频与链接模式计算 SHA-256 `videokb_hash`，未变更条目自动跳过。
- **三档时间戳链接模式**（`--link-mode` / `--local-base-url` / Web 导出弹窗）：
  - `external`（默认）：B站/YouTube 输出精确时间戳跳转外链，无外链优雅回退 `**[mm:ss]**`
  - `local`：生成 `http://127.0.0.1:8765/#work=<id>&t=<sec>`（可用 `--local-base-url` 自定义端口/地址），在 Obsidian 中点击可直接打开本地 Web 工作台抽屉并定位播放
  - `plain`：纯文本 `**[mm:ss]**`
- **知识图谱化**：全库导出默认生成 `_VideoKB_Index.md` 总目录、`Tags/<tag>.md` 标签 MOC（通过 `.videokb_export_state.json` 安全清理过期标签页，不碰用户自建文件），并为每篇笔记计算向量余弦相似度生成 `## 相关视频` `[[slug|title]]` 双链。

## 目录结构

```
videokb/        核心包：导入管线 / 分块 / ONNX 嵌入 / 检索 / 服务 / Web UI
eval/           论文评测工具：run_eval.py（消融跑批）、harvest_bilibili.py（B站语料采集）
tests/          pytest 单元测试（使用 tmp_path 隔离）
data/           本地运行数据（sources 源视频、videokb.db、模型缓存、settings.json，不入库）
```

- 检索方案核心为**证据增强分块（evidence-enriched chunking）**：把「拼入哪些证据」（ASR / OCR / 画面描述 / 时间戳）因子化为可测策略变量，兼顾语义召回与溯源精度
- **两层检索**：知识卡片层（转写浓缩为带时间锚的要点卡）优先作答 + 片段级溯源引用，配合开场/结尾回声降权
- `.env`、`data/` 与 `data/settings.json` 永不入库；支持 `VIDEOKB_DATA_DIR` 指定数据目录

## License

MIT
