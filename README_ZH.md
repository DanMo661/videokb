[English](README.md) | 简体中文

# VideoKB 视频知识库

**把教程、口播与播客视频转化为可毫秒级检索、可溯源到秒、可双向同步至 Obsidian、并原生接入 Claude / Cursor 的本地视频知识库。**

[![Release](https://img.shields.io/badge/release-v1.0.0-2563EB.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-10B981.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Zero PyTorch](https://img.shields.io/badge/runtime-Zero%20PyTorch%20%2F%20ONNX-0EA5E9.svg)](pyproject.toml)
[![Local-First](https://img.shields.io/badge/privacy-Local--First%20%26%20Zero--Key-171B2D.svg)](#3-步快速开始)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-8B5CF6.svg)](#原生-mcp-server-接入)

> **免安装在线交互体验版（GitHub Pages）：**
> 点击直达 **[https://danmo661.github.io/videokb/](https://danmo661.github.io/videokb/)**（源码位于 [`docs/index.html`](docs/index.html)）。
> 内置 6 条公开编程/AI 教学演示数据，开箱体验流式引用问答、详情抽屉秒级回看、MCP 对话演示与 Obsidian 双链笔记实时预览。

---

## 为什么选择 VideoKB？

市面上的视频总结插件大多只能看单个视频且无法跨库召回，云端工具依赖上传且缺乏本地结构化沉淀，而开源 Video-RAG Demo 往往捆绑数 GB 的 PyTorch 与外部向量库。VideoKB 坚持**轻量、可溯源、本地优先**：

| 对比维度 | VideoKB (`v1.0.0`) | 单视频总结浏览器插件 | 重型 Video-RAG Demo | 云端 NotebookLM |
| :--- | :--- | :--- | :--- | :--- |
| **跨视频两层检索** | 知识卡片优先 + 片段级时间戳溯源 `[标题 mm:ss]` | 仅限单视频摘要 | 仅片段级向量检索 | 云端检索（无本地数据库） |
| **语音 + 画面 OCR 证据** | 平台字幕优先 / Whisper + 分段抽帧 + dHash 去重 + RapidOCR/VLM | 仅拉取文本字幕 | 重度全帧采样 | 字幕为主 / 有限识图 |
| **存储与检索底座** | 单文件 SQLite（`FTS5` BM25 + 内存 NumPy 矩阵缓存） | 云端 SaaS / 无持久索引 | 需部署 Qdrant / Milvus / Chroma | 云端闭源存储 |
| **本地依赖体积** | **零 PyTorch**（全新核心仅约 267.8 MB，纯 ONNX `fastembed`，较旧版 4.9 GB 瘦身 90%+） | 浏览器扩展 | 数 GB PyTorch + CUDA | 仅云端 |
| **原生 MCP 协议** | 内置 `stdio` 与 `streamable-http`（5 Tools + 1 Resource） | 无 | 通常无 | 无 |
| **Obsidian 双向工作流** | 手写批注保护区、三档链接、`#work=` 回链、标签 MOC | 一次性复制 Markdown | 无 | 手动复制粘贴 |

---

## 系统架构

```mermaid
flowchart LR
    In["网页链接 / 拖拽上传 / inbox/<br/>（支持视频与纯音频）"] --> Sub["平台字幕优先 (VTT/SRT/json3)<br/>或可选本地 Whisper 转写"]
    In --> KF["分段配额抽帧 + dHash 去重<br/>+ RapidOCR 预筛 / 可选 VLM"]
    Sub --> Chunk["证据增强分块<br/>(语音 + OCR + 画面 + 时间戳)"]
    KF --> Chunk
    Chunk --> Store["SQLite (videokb.db)<br/>FTS5 BM25 + 512维 ONNX 矩阵"]
    Store --> Web["Web 工作台 (:8765)<br/>SSE 流式问答 + 抽屉秒级定位"]
    Store --> Obs["Obsidian 笔记库<br/>保护区增量同步 + MOC + 双链"]
    Store --> MCP["原生 MCP Server<br/>Claude Code / Cursor / Desktop"]
```

---

## 3 步快速开始

环境要求：**Python `>=3.11,<3.14`**（纯核心安装**零 PyTorch**）。

### 第 1 步：安装

<details open>
<summary><b>Windows（PowerShell 一键安装脚本）</b></summary>

```powershell
# 自动检测 uv（无则回退系统 Python 3.11-3.13），创建 .venv，默认启用 HF_ENDPOINT 镜像加速
powershell -ExecutionPolicy Bypass -File .\install.ps1

# 仅安装纯核心环境（纯本地检索 + Web 工作台，不含 Whisper/OCR/MCP）：
# powershell -ExecutionPolicy Bypass -File .\install.ps1 -Extras core

# 关闭 HF 镜像加速（使用官方 huggingface.co）：
# powershell -ExecutionPolicy Bypass -File .\install.ps1 -NoMirror
```

或手动使用 [`uv`](https://docs.astral.sh/uv/)：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[whisper,ocr,mcp]"
```

</details>

<details>
<summary><b>Linux / macOS（uv）</b></summary>

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# 按需安装可选语音转写 / 本地 OCR 预筛 / 原生 MCP 服务：
# uv pip install --python .venv/bin/python -e ".[whisper,ocr,mcp]"
```

</details>

<details>
<summary><b>Docker Compose（轻量零 PyTorch 镜像）</b></summary>

```bash
# 需 Docker Compose >= v2.24.0（使用 env_file.required: false 可选读取 .env）
# 挂载 ./data 与 ./inbox，支持读取可选 .env
docker compose up -d --build
# 访问 Web 工作台: http://127.0.0.1:8765
```

</details>

### 第 2 步：可选配置（Zero-Key 默认直接可用）

留空所有密钥即可使用 **Zero-Key 纯本地模式**（本地 ONNX 向量 + SQLite FTS5 混合检索并输出带时间戳的原文线索）。若需大模型总结、知识卡片提炼与流式问答归纳，可在 Web「设置」弹窗配置，或复制 [`.env.example`](.env.example) 为 `.env`：

- **任意 OpenAI 兼容 API**：配置 `TEXT_BASE_URL`、`TEXT_API_KEY`、`TEXT_MODEL`（及可选 `VISION_*`）
- **免密本地 Ollama**：设置 `TEXT_BASE_URL=http://localhost:11434/v1` 与 `TEXT_MODEL=qwen2.5:7b`（本地环回地址自动绕过系统代理）
- **智谱快捷兼容**：设置 `ZHIPU_API_KEY` 且未显式覆盖 `TEXT_*`/`VISION_*` 时自动映射智谱端点与默认模型

### 第 3 步：启动工作台

```powershell
# Windows 双击或命令行启动（自动检测 .venv 并打开 http://127.0.0.1:8765）：
.\启动知识库.bat

# 或通过 CLI 启动：
.venv\Scripts\videokb.exe serve        # Windows
.venv/bin/videokb serve                # Linux / macOS
```

---

## 原生 MCP Server 接入

安装可选 `[mcp]` 依赖（`uv pip install -e ".[mcp]"`）后，即可通过 **`stdio`**（严格零 stdout 污染的 JSON-RPC 2.0）或 **`streamable-http`**（`http://127.0.0.1:8766/mcp`）暴露给主流 AI 客户端。

### 5 个工具与 1 个资源

| 类型 | 名称 | 功能说明 |
| :--- | :--- | :--- |
| Tool | `search_video_knowledge` | 核心毫秒级混合检索（返回知识卡片 `cards` + 证据片段 `hits`，支持 `tags` / `work_ids` / `include_cards`） |
| Tool | `ask_videokb` | 带来源检索问答（同时兼容 Zero-Key 纯本地模式与已配置大模型模式） |
| Tool | `list_videos` | 按 `query`、`tag`、`status` 筛选馆藏视频并返回全库标签计数 |
| Tool | `get_video_detail` | 获取单篇视频元数据、摘要、全部知识卡片与可选带时间戳转写段 |
| Tool | `ingest_video` | 收录在线链接或本地音视频（支持 `process_now=True` 同步处理或推送至本地运行中的 Web 队列） |
| Resource | `videokb://library/overview` | 返回馆藏统计、热门标签与最近入库视频概览 JSON |

### Claude Desktop / Claude Code / Cursor 配置模板

在 `claude_desktop_config.json`、`.cursor/mcp.json` 或 Claude Code MCP 配置中加入（请将 `/path/to/videokb` 替换为你的本地仓库路径；Windows 使用 `.venv/Scripts/python.exe`）：

```json
{
  "mcpServers": {
    "videokb": {
      "command": "/path/to/videokb/.venv/bin/python",
      "args": ["-m", "videokb", "mcp", "--transport", "stdio"],
      "env": {
        "VIDEOKB_DATA_DIR": "/path/to/videokb/data"
      }
    }
  }
}
```

如需以 HTTP 服务形式提供连接：

```bash
videokb mcp --transport streamable-http --host 127.0.0.1 --port 8766
# 或直接使用入口命令：videokb-mcp --transport streamable-http --port 8766
```

---

## Obsidian 双向图谱工作流

通过 Web「导出 Obsidian」弹窗或 `videokb export` 导出：

- **手写批注保护区**：自动生成区域由 `<!-- videokb:auto-start -->` 与 `<!-- videokb:auto-end -->` 包裹；再次导出仅更新系统 frontmatter 字段与保护区内正文，完整保留保护区外的手写笔记、`[[双链]]` 及自定义属性（如 `aliases`、`cssclasses`），视频改名换目录时先迁移手写区再清理旧目录。
- **确定性增量跳过**：基于标题、摘要、标签、卡片、分块、关键帧、相关视频与链接模式计算 SHA-256 `videokb_hash`，未变更条目直接跳过。
- **三档时间戳链接模式（`--link-mode`）**：
  - `external`（默认）：B站（`?t=sec`）/ YouTube（`&t=secs`）精确秒级跳转外链，本地文件优雅回退 `**[mm:ss]**`。
  - `local`：生成 `http://127.0.0.1:8765/#work=<id>&t=<sec>`（可用 `--local-base-url` 自定义），在 Obsidian 中点击可直接拉起本地 Web 工作台抽屉并定位到对应秒数。
  - `plain`：纯文本 `**[mm:ss]**`。
- **MOC 总目录与向量相似双链**：自动生成 `_VideoKB_Index.md` 总目录与 `Tags/<tag>.md` 标签 MOC（通过 `.videokb_export_state.json` 精准清理过期托管文件，绝不碰用户自建页面），并基于归一化均值向量余弦相似度生成 `## 相关视频` `[[slug|title]]` 双链。

---

## CLI 命令速查表

| 命令 | 说明 |
| :--- | :--- |
| `videokb --version` | 查看当前版本号（`1.0.0`） |
| `videokb serve [--host 127.0.0.1] [--port 8765] [--no-browser]` | 启动本地 FastAPI + Vue 3 工作台（同 `videokb-server`） |
| `videokb add <target> [--title TITLE] [--strategy full\|asr\|asr+ocr\|asr+visual\|asr+ts\|uniform]` | 导入并处理本地音视频、目录或网页/直链 URL |
| `videokb process <work_id> [--strategy ...]` | 处理或断点续跑指定作品（含 `error` 恢复） |
| `videokb search "<query>" [--top-k 8] [--no-vector] [--no-lexical]` | 纯检索不调用生成模型（快速定位片段） |
| `videokb ask "<question>" [--top-k 6] [--no-vector] [--no-lexical]` | 带来源时间戳的检索问答 |
| `videokb export [--out DIR] [--work-id ID] [--link-mode external\|local\|plain] [--local-base-url URL] [--no-incremental] [--no-moc]` | 增量安全导出至 Obsidian Vault |
| `videokb mcp [--transport stdio\|streamable-http] [--host 127.0.0.1] [--port 8766]` | 启动原生 MCP 服务（同 `videokb-mcp`） |
| `videokb status` | 查看当前馆藏统计与各作品处理状态 |

---

## Benchmarks & Research（实测基准与实验数据）

<details>
<summary><b>展开查看实测依赖体积、毫秒级检索延迟与消融跑批数据</b></summary>

以下数据均在本机 Python 3.12（Windows x64，未安装 PyTorch）隔离副本上实测获得。

### 1. 依赖与存储体积实测

| 组件 | 实测占用 | 说明 |
| :--- | :--- | :--- |
| **核心依赖**（46 个包，2026-12-30 全新 wheel 解析） | **约 267.8 MB** | 含 `imageio-ffmpeg` 自带 FFmpeg 二进制、`onnxruntime`、`numpy`、`fastembed`、`fastapi`、`yt-dlp`、`pillow`（0 PyTorch；较旧版 4.9 GB PyTorch 环境瘦身 90%+） |
| **+ `[mcp]` 可选扩展**（14 个包） | **+18.9 MB** | 官方 `mcp` SDK（支持 `stdio` 与 `streamable-http`） |
| **+ `[ocr]` 可选扩展**（6 个包） | **+147.8 MB** | `rapidocr-onnxruntime` + `opencv-python` 本地关键帧 OCR 预筛 |
| **嵌入模型缓存** | **90.8 MB** | `BAAI/bge-small-zh-v1.5` 512 维 ONNX 模型（`data/models/`） |
| **完整开发 `.venv`**（核心 + `[ocr,mcp,dev]`） | **488.2 MB** | 零 PyTorch（`torch` 未安装） |
| **SQLite 知识库（`videokb.db`）** | **4.64 MB** | 含 37 个已入库作品、628 个知识块、276 张知识卡片、1,186 个关键帧、7,655 条转写段 |

### 2. 混合检索延迟实测（`BAAI/bge-small-zh-v1.5` + NumPy 矩阵 + SQLite FTS5 + RRF）

| 测试场景 | 热查询中位数 | 均值 | 口径说明 |
| :--- | :--- | :--- | :--- |
| **37 作品 / 628 知识块**（`retrieve.search()`，端到端含查询向量化） | **18.86 ms** | 18.97 ms | 只读库副本上 10 条跨主题查询 × 2 轮实测 |
| **37 作品 / 276 知识卡片**（`retrieve.search_notes()`，端到端含查询向量化） | **7.22 ms** | 7.26 ms | 只读库副本上 10 条跨主题查询 × 2 轮实测 |
| **2,000 合成知识块**（`retrieve.search()`，端到端含查询向量化） | **7.99 ms** | 8.27 ms | 512 维向量，单作品基准库 |
| **2,000 合成知识块**（纯 NumPy 矩阵 + FTS5 核心，不含模型前向） | **4.15 ms** | 4.13 ms | 单次 `embed()` 向量化中位数 2.77 ms |

### 3. 证据增强分块 Pilot 消融实验（`eval/run_eval.py`）

> **口径说明**：在 37 作品 / 628 知识块的隔离副本上执行 `python eval/run_eval.py --strategies full,asr,asr+ocr,asr+visual,asr+ts,uniform --include-pilot --force-rebuild`。当前评测集为 **7 条 Pilot 开发验证集**（5 条 `single` 正例 + 2 条 `ooc` 库外拒答，`source="pilot"`），属于小规模开发冒烟基准而非大规模学术全量评测；标准 MRR 严格将未命中计为 `0`。

| 策略与检索配置 | 块数 | `MRR(span)` | `S@1(span)` | `S@5(span)` | `S@5(work)` | `goldCov@10` | `正例均分` / `库外均分` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full+both`**（`asr+ocr+visual+ts` + 混合） | **628** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.9081 / 0.5287 |
| `full+vector`（仅向量） | 628 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.5838 / 0.4648 |
| `full+lexical`（仅 FTS5 BM25） | 628 | 0.900 | 0.800 | 1.000 | 1.000 | 1.000 | 1.1050 / 0.6726 |
| `asr+ocr+both` | 628 | 0.840 | 0.800 | 1.000 | 1.000 | 1.000 | 0.8706 / 0.5438 |
| `asr+visual+both` | 628 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.9422 / 0.5407 |
| `asr+both` | 627 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9064 / 0.5517 |
| `asr+ts+both` | 627 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9051 / 0.5422 |
| `uniform+both`（固定 30s 基线） | 587 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9072 / 0.5564 |

</details>

---

## 目录结构

```text
videokb/        核心包（导入管线、字幕、抽帧、OCR、视觉、分块、ONNX 嵌入、FTS5、检索、Obsidian 导出、MCP 服务、Web UI）
docs/           GitHub Pages 纯静态交互体验版（docs/index.html + docs/assets/）
eval/           消融实验跑批脚本（run_eval.py）与 B站语料采集（harvest_bilibili.py）
tests/          全隔离 pytest 单元测试（基于 tmp_path，不触碰 data/ 与 inbox/）
install.ps1     Windows PowerShell 5.1+ 一键安装引导脚本（支持 -Extras 与 -NoMirror）
Dockerfile      轻量零 PyTorch 容器镜像（默认暴露 8765）
```

## 参与贡献与开源协议

欢迎提交 Issue 或 Pull Request！开发环境、代码规范与安全约束详见 [CONTRIBUTING.md](CONTRIBUTING.md)。
本项目基于 [MIT License](LICENSE) 开源。
