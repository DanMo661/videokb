# VideoKB 视频知识库

把视频（口播 / 教程类）转成**可检索、可溯源**的本地知识库：导入 → ASR / 关键帧处理 → 本地检索问答 → Obsidian 导出。

## 功能

- **导入**：本地视频文件、目录、或视频 URL，自动抽帧 + 语音转写（可选 `faster-whisper`）+ 可选关键帧视觉理解
- **Zero-Key 纯本地模式**：默认无需任何 API Key，使用 `fastembed`（ONNXRuntime，`BAAI/bge-small-zh-v1.5`，零 PyTorch）+ 关键词混合检索，即可本地编目与检索溯源
- **开放模型接入**：支持任意 OpenAI 兼容云端 API、免密本地 Ollama（自动绕过系统代理）以及智谱 `ZHIPU_API_KEY` 向下兼容；支持在 Web「设置」弹窗中配置与测试连通性
- **Web UI**：零构建 Vue 3 ESM 本地工作台（默认 `127.0.0.1:8765`），支持链接收录、inbox 编目、流式多轮问答（按标签/勾选范围过滤）、视频详情抽屉、秒级回看播放器（含 B站/YouTube 时间戳外链降级）、标题/标签/知识卡片编辑、设置配置与实时日志查看
- **Obsidian 导出**：一条命令或界面按钮把知识库导出为带时间戳链接的 Markdown 笔记树
- **评测工具**：`eval/` 下提供消融跑批脚本与标注界面（`/static/annotate.html`）

## 快速开始

要求 Python `>=3.11,<3.14`（推荐用 `uv` 管理虚拟环境）。

### Windows (PowerShell)

```powershell
# 1. 创建虚拟环境并安装核心包（纯本地向量检索，不含 PyTorch）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
# 如需本机语音转写，安装 whisper 可选依赖：
# uv pip install --python .venv\Scripts\python.exe -e ".[whisper]"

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
.venv\Scripts\videokb.exe export --out <输出目录>
.venv\Scripts\videokb.exe status
```

### Linux / macOS

```bash
# 1. 创建虚拟环境并安装（或使用 python -m venv .venv && .venv/bin/pip install -e .）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# 可选语音转写：uv pip install --python .venv/bin/python -e ".[whisper]"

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
.venv/bin/videokb export --out <输出目录>
.venv/bin/videokb status
```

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
