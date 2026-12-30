English | [简体中文](README_ZH.md)

# VideoKB

**Turn videos and podcasts into a verifiable, cross-video local knowledge base — searchable in milliseconds, synced two-way with Obsidian, and natively exposed to AI agents via MCP.**

[![Release](https://img.shields.io/badge/release-v1.0.0-2563EB.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-10B981.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Zero PyTorch](https://img.shields.io/badge/runtime-Zero%20PyTorch%20%2F%20ONNX-0EA5E9.svg)](pyproject.toml)
[![Local-First](https://img.shields.io/badge/privacy-Local--First%20%26%20Zero--Key-171B2D.svg)](#3-step-quick-start)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-8B5CF6.svg)](#native-mcp-server)

> **Interactive Online Demo (Zero Install):**
> Try the self-contained Vue 3 workbench directly on GitHub Pages: **[https://danmo661.github.io/videokb/](https://danmo661.github.io/videokb/)** (source: [`docs/index.html`](docs/index.html)).
> Includes 6 preloaded programming/AI tutorials, cited search & drawer seeking, MCP JSON-RPC dialogue simulator, and Obsidian Markdown + MOC live preview.

---

## Why VideoKB?

Most video tools either summarize one video at a time without cross-library recall, lock your data in a cloud silo, or require gigabytes of PyTorch and external vector databases. VideoKB is built to be **lightweight, verifiable, and local-first**:

| Capability | VideoKB (`v1.0.0`) | Single-Video Browser Extensions | Heavy Video-RAG Demos | Cloud NotebookLM |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-Video 2-Tier Retrieval** | Knowledge Cards first + Chunk timestamps (`[title mm:ss]`) | Single-video summary only | Chunk-level only | Cloud library (no local SQL) |
| **Speech + Screen OCR Evidence** | Subtitle-first / Whisper + segmented keyframes + dHash + RapidOCR/VLM | Transcript only | Heavy frame sampling | Transcript / limited visual |
| **Storage & Vector Engine** | Single-file SQLite (`FTS5` + in-memory NumPy matrix cache) | Ephemeral / SaaS | Qdrant / Milvus / Chroma | Cloud proprietary |
| **Local Footprint (Core)** | **Zero PyTorch** (~267.8 MB fresh core via ONNX `fastembed`, >90% smaller than legacy 4.9 GB PyTorch env) | Browser extension | Multi-GB PyTorch + CUDA | N/A (cloud only) |
| **Native MCP Server** | Built-in (`stdio` & `streamable-http`, 5 Tools + 1 Resource) | None | Usually absent | None |
| **Obsidian Two-Way Sync** | Protected annotation zone, 3 link modes, `#work=` backlinks, MOCs | One-shot Markdown copy | None | Manual copy-paste |

---

## Architecture

```mermaid
flowchart LR
    In["URLs / Drag-Drop / inbox/<br/>(Video & Audio)"] --> Sub["Subtitle-First (VTT/SRT/json3)<br/>or Optional Whisper ASR"]
    In --> KF["Segmented Keyframes + dHash Dedup<br/>+ RapidOCR Pre-Filter / VLM"]
    Sub --> Chunk["Evidence-Enriched Chunking<br/>(ASR + OCR + Visual + Timestamp)"]
    KF --> Chunk
    Chunk --> Store["SQLite (videokb.db)<br/>FTS5 BM25 + 512d ONNX Matrix"]
    Store --> Web["Web Workbench (:8765)<br/>SSE QA + Second-Level Seek Drawer"]
    Store --> Obs["Obsidian Vault<br/>Protected Zone + MOC + Wikilinks"]
    Store --> MCP["Native MCP Server<br/>Claude Code / Cursor / Desktop"]
```

---

## 3-Step Quick Start

Requirements: **Python `>=3.11,<3.14`** (core dependencies run with **Zero PyTorch**).

### Step 1: Install

<details open>
<summary><b>Windows (PowerShell 5.1+ / One-Click Installer)</b></summary>

```powershell
# Interactive installer: detects uv (or Python 3.11-3.13), creates .venv, enables HF_ENDPOINT mirror by default
powershell -ExecutionPolicy Bypass -File .\install.ps1

# Core-only (lightweight search + Web UI, no Whisper/OCR/MCP):
# powershell -ExecutionPolicy Bypass -File .\install.ps1 -Extras core

# Disable HF mirror (use official huggingface.co):
# powershell -ExecutionPolicy Bypass -File .\install.ps1 -NoMirror
```

Or manually with [`uv`](https://docs.astral.sh/uv/):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[whisper,ocr,mcp]"
```

</details>

<details>
<summary><b>Linux / macOS (uv)</b></summary>

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# Optional extras (speech transcription, local OCR pre-filtering, native MCP):
# uv pip install --python .venv/bin/python -e ".[whisper,ocr,mcp]"
```

</details>

<details>
<summary><b>Docker Compose (Slim Zero-PyTorch Image)</b></summary>

```bash
# Requires Docker Compose >= v2.24.0 (uses env_file.required: false)
# Copies no PyTorch; mounts ./data and ./inbox and reads optional .env
docker compose up -d --build
# Web UI: http://127.0.0.1:8765
```

</details>

### Step 2: Configure (Optional — Zero-Key Works Out of the Box)

VideoKB works immediately in **Zero-Key pure-local mode** (local ONNX embeddings + SQLite FTS5 hybrid search + readable source snippets). To enable LLM summarization, knowledge cards, and synthesized streaming answers, either open **Settings** in the Web UI or copy [`.env.example`](.env.example) to `.env`:

- **Any OpenAI-compatible API**: set `TEXT_BASE_URL`, `TEXT_API_KEY`, `TEXT_MODEL` (and optional `VISION_*`)
- **Passwordless Local Ollama**: set `TEXT_BASE_URL=http://localhost:11434/v1` and `TEXT_MODEL=qwen2.5:7b` (loopback URLs bypass system proxies automatically)
- **Zhipu Compatibility**: setting `ZHIPU_API_KEY` automatically maps to Zhipu OpenAI-compatible defaults when `TEXT_*`/`VISION_*` are unset

### Step 3: Launch

```powershell
# Windows launcher (checks .venv and opens http://127.0.0.1:8765):
.\启动知识库.bat

# Or via CLI on Windows / Linux / macOS:
.venv\Scripts\videokb.exe serve        # Windows
.venv/bin/videokb serve                # Linux / macOS
```

---

## Native MCP Server

Install the optional `[mcp]` extra (`uv pip install -e ".[mcp]"`). VideoKB implements MCP over stdout-clean **`stdio`** (JSON-RPC 2.0) and **`streamable-http`** (`http://127.0.0.1:8766/mcp`).

### Tools & Resource

| Kind | Name | Purpose |
| :--- | :--- | :--- |
| Tool | `search_video_knowledge` | Primary millisecond-level hybrid search (`cards` + `hits`, supports `tags`, `work_ids`, `include_cards`) |
| Tool | `ask_videokb` | Retrieval-augmented QA (supports Zero-Key local mode and configured LLMs) |
| Tool | `list_videos` | Browse/filter library works by `query`, `tag`, or `status` with full tag counts |
| Tool | `get_video_detail` | Fetch metadata, summary, all knowledge cards, and optional timestamped transcript |
| Tool | `ingest_video` | Register URL or local media (`process_now=True` or enqueue to running local server) |
| Resource | `videokb://library/overview` | Library JSON overview (counts, top tags, recent videos) |

### Client Configuration (Claude Desktop / Claude Code / Cursor)

Add to `claude_desktop_config.json`, `.cursor/mcp.json`, or Claude Code MCP settings (replace `/path/to/videokb` with your repository path; on Windows use `.venv/Scripts/python.exe`):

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

For remote/shared HTTP transport:

```bash
videokb mcp --transport streamable-http --host 127.0.0.1 --port 8766
# Or standalone entrypoint: videokb-mcp --transport streamable-http --port 8766
```

---

## Obsidian Two-Way Knowledge Graph

Export your library via the Web **Export Obsidian** modal or `videokb export`:

- **Protected User Annotation Zone**: Machine-generated content is fenced by `<!-- videokb:auto-start -->` and `<!-- videokb:auto-end -->`. Re-exporting updates only system frontmatter keys and the fenced body while preserving handwritten notes, custom frontmatter properties (e.g., `aliases`, `cssclasses`), and pre-marker content — even across video renames.
- **Deterministic Incremental Skip**: Computes a SHA-256 `videokb_hash` over title, summary, cards, chunks, keyframes, related links, and link mode; unchanged notes are skipped untouched.
- **3 Timestamp Link Modes (`--link-mode`)**:
  - `external` (default): Deep links directly to Bilibili (`?t=sec`) or YouTube (`&t=secs`), gracefully falling back to `**[mm:ss]**` for local files.
  - `local`: Emits `http://127.0.0.1:8765/#work=<id>&t=<sec>` (customizable via `--local-base-url`). Clicking in Obsidian opens the local Web drawer directly at that second.
  - `plain`: Plain `**[mm:ss]**` markers.
- **Knowledge Graph MOCs & Similarity Wikilinks**: Generates `_VideoKB_Index.md`, `Tags/<tag>.md` MOCs (tracking VideoKB-owned files in `.videokb_export_state.json` so user-created tag pages are never deleted), and `## 相关视频` `[[slug|title]]` links using L2-normalized mean-vector cosine similarity.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `videokb --version` | Print installed VideoKB version (`1.0.0`) |
| `videokb serve [--host 127.0.0.1] [--port 8765] [--no-browser]` | Start local FastAPI + Vue 3 workbench (`videokb-server` alias) |
| `videokb add <target> [--title TITLE] [--strategy full\|asr\|asr+ocr\|asr+visual\|asr+ts\|uniform]` | Ingest and process a local media file, directory, or URL |
| `videokb process <work_id> [--strategy ...]` | Process or resume an imported work (including `error` recovery) |
| `videokb search "<query>" [--top-k 8] [--no-vector] [--no-lexical]` | Pure hybrid retrieval without LLM generation |
| `videokb ask "<question>" [--top-k 6] [--no-vector] [--no-lexical]` | Retrieval-augmented QA with cited timestamps |
| `videokb export [--out DIR] [--work-id ID] [--link-mode external\|local\|plain] [--local-base-url URL] [--no-incremental] [--no-moc]` | Two-way incremental export to an Obsidian vault |
| `videokb mcp [--transport stdio\|streamable-http] [--host 127.0.0.1] [--port 8766]` | Start native MCP server (`videokb-mcp` alias) |
| `videokb status` | Print library summary (`works`, `chunks`, `keyframes`) |

---

## Benchmarks & Research

<details>
<summary><b>Verified Footprint, Retrieval Latency & Pilot Ablation Results (Measured on Local Copy)</b></summary>

All numbers below were measured on Python 3.12 (Windows x64) with `torch` uninstalled (`torch` = `False`).

### 1. Dependency & Storage Footprint

| Component | Measured Footprint | Notes |
| :--- | :--- | :--- |
| **Core dependencies** (46 packages, 2026-12-30 fresh wheel resolution) | **~267.8 MB** | Includes `imageio-ffmpeg` bundled FFmpeg binary, `onnxruntime`, `numpy`, `fastembed`, `fastapi`, `yt-dlp`, `pillow` (0 PyTorch; >90% smaller than legacy 4.9 GB PyTorch env) |
| **+ `[mcp]` extra** (14 packages) | **+18.9 MB** | Official `mcp` SDK for `stdio` & `streamable-http` |
| **+ `[ocr]` extra** (6 packages) | **+147.8 MB** | `rapidocr-onnxruntime` + `opencv-python` for local frame pre-filtering |
| **Embedding model cache** | **90.8 MB** | `BAAI/bge-small-zh-v1.5` 512-dim ONNX model (`data/models/`) |
| **Full dev `.venv`** (`core + [ocr,mcp,dev]`) | **488.2 MB** | Zero PyTorch installed |
| **SQLite library (`videokb.db`)** | **4.64 MB** | 37 completed works, 628 chunks, 276 cards, 1,186 keyframes, 7,655 segments |

### 2. Hybrid Retrieval Latency (`BAAI/bge-small-zh-v1.5` + NumPy Matrix + SQLite FTS5 + RRF)

| Benchmark Workload | Warm Median | Mean | Scope |
| :--- | :--- | :--- | :--- |
| **37 works / 628 chunks** (`retrieve.search()`, end-to-end incl. query embed) | **18.86 ms** | 18.97 ms | 10 multi-topic queries x 2 passes on read-only DB copy |
| **37 works / 276 cards** (`retrieve.search_notes()`, end-to-end incl. query embed) | **7.22 ms** | 7.26 ms | 10 multi-topic queries x 2 passes on read-only DB copy |
| **2,000 synthetic chunks** (`retrieve.search()`, end-to-end incl. query embed) | **7.99 ms** | 8.27 ms | 512-dim vectors, single-work synthetic DB |
| **2,000 synthetic chunks** (NumPy matrix + FTS5 core, excl. query embed) | **4.15 ms** | 4.13 ms | Query `embed()` alone: 2.77 ms median |

### 3. Evidence-Enriched Chunking Pilot Ablation (`eval/run_eval.py`)

> **Methodology Scope Notice**: Measured via `python eval/run_eval.py --strategies full,asr,asr+ocr,asr+visual,asr+ts,uniform --include-pilot --force-rebuild` against an isolated copy of the 37-work / 628-chunk library using the **7-query pilot development set** (`5` positive `single` queries + `2` out-of-corpus `ooc` queries, `source="pilot"`). This is a small smoke/development ablation set rather than a large-scale benchmark; standard MRR counts misses as `0`.

| Configuration | Chunks | `MRR(span)` | `S@1(span)` | `S@5(span)` | `S@5(work)` | `goldCov@10` | `Pos Top` / `OOC Top` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full+both`** (`asr+ocr+visual+ts` + hybrid) | **628** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.9081 / 0.5287 |
| `full+vector` (vector only) | 628 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.5838 / 0.4648 |
| `full+lexical` (FTS5 BM25 only) | 628 | 0.900 | 0.800 | 1.000 | 1.000 | 1.000 | 1.1050 / 0.6726 |
| `asr+ocr+both` | 628 | 0.840 | 0.800 | 1.000 | 1.000 | 1.000 | 0.8706 / 0.5438 |
| `asr+visual+both` | 628 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.9422 / 0.5407 |
| `asr+both` | 627 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9064 / 0.5517 |
| `asr+ts+both` | 627 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9051 / 0.5422 |
| `uniform+both` (fixed 30s baseline) | 587 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.9072 / 0.5564 |

</details>

---

## Project Layout

```text
videokb/        Core package (ingest, subtitles, ffmpeg, ocr, vision, chunking, embedder, fts, retrieve, export_obsidian, mcp_server, server, static/)
docs/           Self-contained GitHub Pages static demo (docs/index.html + docs/assets/)
eval/           Evaluation ablation runner (run_eval.py) & Bilibili corpus harvester (harvest_bilibili.py)
tests/          Isolated pytest suite (runs in tmp_path without modifying data/ or inbox/)
install.ps1     Windows PowerShell 5.1+ installer (-Extras, -NoMirror)
Dockerfile      Slim zero-PyTorch container image (port 8765)
```

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, lint/test commands, and security guidelines.
Released under the [MIT License](LICENSE).
