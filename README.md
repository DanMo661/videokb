# VideoKB 视频知识库

把视频（口播 / 教程类）转成**可检索、可溯源**的本地知识库：导入 → ASR/OCR 处理 → 本地检索问答 → Obsidian 导出。

## 功能

- **导入**：本地视频文件、目录、或视频 URL，自动抽帧 + 语音转写（faster-whisper）+ 关键帧 OCR
- **检索问答**：语义检索（bge-small-zh 向量）+ 关键词混合检索，答案带视频时间戳溯源，点击跳转原片位置
- **Web UI**：本地起服务（默认 `127.0.0.1:8765`），浏览器操作，不上传任何数据到云端
- **Obsidian 导出**：一条命令把知识库导出为带时间戳链接的 Markdown 笔记树
- **评测工具**：内置检索质量评测脚本（时间对齐多证据分块实验基线）

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖（Python 3.11+）
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # 如无 requirements，按 videokb/ 内 import 自行安装

# 2. 配置（参考 .env.example 填入模型路径 / API Key）
copy .env.example .env

# 3. 起服务
.venv/Scripts/python -m videokb.server

# 4. CLI 用法
.venv/Scripts/python -m videokb add <文件或目录或URL>
.venv/Scripts/python -m videokb ask "问题"
.venv/Scripts/python -m videokb export --out <输出目录>
.venv/Scripts/python -m videokb status
```

## 架构

```
videokb/        核心包：导入管线 / 分块 / 索引 / 检索 / 服务
scripts/        辅助工具（含 douyin 会话 cookie 提取等）
data/           本地数据（sources 源视频、db、模型缓存，均不入库）
```

- 检索方案核心为**证据增强分块（evidence-enriched chunking）**：把"拼入哪些证据"（ASR/OCR/画面描述/时间戳）因子化为可测策略变量，兼顾语义召回与溯源精度（配套消融评测脚本）
- **两层检索**：知识卡片层（转写浓缩为带时间锚的要点卡）优先作答 + 片段级溯源引用，开场白回声降权
- 所有处理本地完成；`.env` 与 `data/` 永不入库

## License

MIT
