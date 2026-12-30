# Changelog

## v1.0.1 (2026-12-30)

Patch release focused on Web UI offline/disconnect resilience, URL hash & drawer state synchronization, concurrency safety, and HTML cache correctness.

### Fixed
- **Offline Banner & Friendly Network Errors**: Added automatic backend disconnect detection (`serverOffline` banner with one-click `重新连接` and 4s self-healing recovery) plus `formatRequestError()` translating raw browser network errors (`Failed to fetch`, `NetworkError`, `network error`, `terminated`) into actionable messages.
- **Drawer Title, Retry & URL Hash Sync**: Replaced hardcoded `载入中…` fallback with computed `drawerTitle` (falls back to cached title or `加载失败`), added a `重新加载` button inside drawer errors (preserving original seek target without unintended autoplay), synced `#work=<id>` / `#work=<id>&t=<sec>` via `history.replaceState` before fetch and on seek, and cleaned up any valid work hash format on drawer close / browser Back.
- **Concurrency, SSE & Fetch Hardening**: Added `safeJson()`, `resp.ok` validation across all Web UI and `annotate.html` fetches (preventing false-success toasts on failed delete/retry), cross-work saving-flag isolation and stale mutation guards, `AbortController` drawer cancellation, SSE `CLOSED` reconnect loop cooldown, mid-stream truncated EOF detection (`sawDone`), and `Cache-Control: no-cache` headers on `/` and `/static/annotate.html`.
- **404 Error Messages & Tests**: Added localized `"message"` fields to 404 responses on `/api/retry/{id}`, `/api/delete/{id}`, and `/api/eval/annotations/{qid}`, and added `tests/test_v10_ui_resilience.py` with full Node.js runtime state simulations.

## v1.0.0 (2026-12-30)

First stable open-source release of **VideoKB**, consolidating the full v0.2–v0.5 local-first architecture with production packaging, bilingual documentation, an interactive zero-install web demo, CI automation, and container/Windows installers.

### Highlights
- **Full Local-First Video Knowledge Pipeline (v0.2–v0.5)**:
  - **Zero-PyTorch Hybrid Core**: `fastembed` (`BAAI/bge-small-zh-v1.5`, 512-dim ONNXRuntime), `imageio-ffmpeg` bundled FFmpeg, `yt-dlp` unified webpage capture, and pure-`httpx` OpenAI-compatible client supporting Zero-Key local mode, passwordless local Ollama (proxy-bypassed), cloud APIs, and `ZHIPU_API_KEY` backward compatibility.
  - **Subtitle-First & Audio/Video Ingestion**: Platform subtitles first (`VTT`/`SRT`/`json3`) skipping Whisper when available, optional `[whisper]` GPU/CPU int8 ASR, pure audio media support, drag-and-drop Web upload (`POST /api/upload`), and realtime SSE progress (`GET /api/events`).
  - **Segmented Keyframes & Local RapidOCR Pre-Filtering**: Duration-bucketed keyframe extraction with pure-Pillow dHash deduplication, optional `[ocr]` (`rapidocr-onnxruntime`) pre-filtering (`hybrid` / `local_ocr` / `vlm_all`), and `media_retention` lifecycle management (`keep` / `compress_480p` / `audio_only`).
  - **Sub-20ms Hybrid Retrieval & Two-Tier Architecture**: Evidence-enriched chunking (`full` / `asr` / `asr+ocr` / `asr+visual` / `asr+ts` / `uniform`), SQLite FTS5 bilingual BM25 (`chunks_fts` / `notes_fts`), thread-safe in-memory NumPy matrix cache with `PRAGMA data_version` cross-connection invalidation, and RRF fusion across knowledge cards and transcript chunks.
  - **No-Build Vue 3 Consumption Workbench**: Zero-`v-html` XSS-safe ESM UI with SSE streaming multi-turn Q&A, clickable `[title mm:ss]` citation pills, slide-over detail drawer, second-level HTML5 `<video>`/`<audio>` playback with external platform timestamp fallback, card/tag CRUD, and `#work=<id>&t=<sec>` deep linking.
  - **Obsidian Two-Way Sync & Native MCP Server**: Protected user annotation zones (`<!-- videokb:auto-start/end -->`), custom frontmatter & rename migration, SHA-256 incremental skips, 3 timestamp link modes (`external` / `local` / `plain`), `_VideoKB_Index.md` + `Tags/*.md` MOCs, similarity-based `[[wikilinks]]`, and native `[mcp]` server (`stdio` & `streamable-http`, 5 tools + 1 resource).
- **v1.0.0 Open-Source Release Infrastructure**:
  - **Zero-Install GitHub Pages Demo (`docs/index.html`)**: Self-contained Vue 3 ESM interactive showcase with 6 public programming/AI tutorials, local hybrid search simulation, video detail drawer, MCP JSON-RPC dialogue simulator, and Obsidian note/MOC live preview.
  - **Bilingual Documentation**: Rewritten `README.md` (English) and `README_ZH.md` (Simplified Chinese) with Mermaid architecture diagram, competitor comparison matrix, 3-step Quick Start, MCP & Obsidian workflows, CLI reference, and verified benchmarks; plus `CONTRIBUTING.md` and GitHub issue templates.
  - **CI, Docker & Windows Installer**: Added `.github/workflows/ci.yml` (`lint-and-core` without optional extras + `full-mcp` with Node `Vue.compile()`), slim zero-PyTorch `Dockerfile` / `docker-compose.yml` / `.dockerignore`, PowerShell 5.1-compatible `install.ps1` (with `-Extras` & `-NoMirror`), hardened `.bat` launchers, and `tests/test_v10_release.py` release gate checks.

## v0.5.0 (2026-12-30)

### Highlights
- **Native MCP Server (`videokb mcp` / `videokb-mcp`)**: Added optional `[mcp]` extra (`mcp>=1.0`) and `videokb/mcp_server.py` supporting both `stdio` (strictly stdout-clean JSON-RPC 2.0) and `streamable-http` (`--host 127.0.0.1 --port 8766`) transports, exposing 5 structured tools (`search_video_knowledge`, `ask_videokb`, `list_videos`, `get_video_detail`, `ingest_video`) and 1 resource (`videokb://library/overview`). Core-only installs exit cleanly (`exit 1`) with an explicit install hint when MCP commands are invoked without `[mcp]`.
- **Obsidian Two-Way Workflow & Knowledge Graph MOCs**: Upgraded `videokb/export_obsidian.py` (`export_vault` + backward-compatible `export_all`) with protected user annotation zones (`<!-- videokb:auto-start -->` / `<!-- videokb:auto-end -->`), custom frontmatter key preservation, safe slug-rename migration, deterministic SHA-256 `videokb_hash` incremental skipping, 3 timestamp link modes (`external` / `local` / `plain`), normalized mean-vector cosine similarity `## 相关视频` `[[slug|title]]` wikilinks, `_VideoKB_Index.md` total index, and `Tags/<safe_tag>.md` MOCs with `.videokb_export_state.json` safe stale cleanup.
- **Web Workbench Two-Way Deep Linking & Export Modal**: Added `#work=<id>&t=<sec>` URL hash direct drawer + timestamp seek playback (`parseHashTarget` on mount & `hashchange`) to receive Obsidian `local` backlinks, and replaced `window.prompt()` with an interactive Obsidian Export modal displaying `written` / `skipped` / `moc_count` results (`POST /api/export` & `videokb export` new flags).

## v0.4.0 (2026-12-29)

### Highlights
- **Platform Subtitles First & Unified `yt-dlp` Ingestion**: Added `videokb/subtitles.py` (VTT / SRT / YouTube `json3` parsers with tag cleanup and rolling-cue deduplication) and unified webpage downloads through `yt-dlp` (`subtitle_first = true` skips Whisper when valid platform subtitles exist).
- **Pure Audio Support & Web Drag-and-Drop Upload**: Added `AUDIO_EXTS` / `MEDIA_EXTS` support across ingest, `/api/media`, and the Web UI (`POST /api/upload` with streaming `.part` size enforcement and `python-multipart` dependency); audio items automatically skip keyframe extraction and vision analysis.
- **Segmented-Quota Keyframes, dHash Dedup & Local RapidOCR Pre-Filtering**: Replaced front-loaded `-frames:v 40` keyframe extraction with duration-bucketed full-video coverage and pure-Pillow `dhash` deduplication (`ffmpeg.py`). Added optional `[ocr]` extra (`rapidocr-onnxruntime>=1.3`, `videokb/ocr.py`) with `vision_mode` (`hybrid` / `local_ocr` / `vlm_all`) to pre-filter low-information frames before VLM calls.
- **High-Speed Matrix + SQLite FTS5 Hybrid Retrieval**: Added `videokb/fts.py` (zero-dep CJK unigram/bigram + English identifier tokenizer and FTS5-safe query builder), `chunks_fts` / `notes_fts` tables with automatic backfill on legacy DBs, thread-safe in-memory NumPy matrix cache with cross-connection invalidation, and RRF hybrid scoring for both `search()` and `search_notes()`.
- **Media Retention Governance & Realtime SSE Progress**: Added `media_retention` (`keep` / `compress_480p` / `audio_only`), `ffmpeg.transcode_480p()`, `GET /api/storage`, `POST /api/storage/cleanup` (strictly scoped to completed files inside `SOURCES_DIR`), `GET /api/events` realtime progress SSE, and Settings/Upload UI controls.

## v0.3.0 (2026-12-29)

### Highlights
- **Zero-Build Vue 3 Consumption Workbench**: Rewrote `videokb/static/` into a modular, offline-ready Vue 3 ESM frontend (`index.html`, `app.js`, `styles.css`, and vendored `vue.esm-browser.prod.js`) with zero `v-html` usage (pure token-array citation rendering to eliminate XSS).
- **Video Detail Drawer & Second-Level Playback**: Added Slide-over Video Detail Drawer with inline title/tag editing (`PATCH /api/works/{id}`), HTML5 `<video>` timestamp seeking (`/api/media/{id}`), graceful fallback to keyframe preview + timestamped original-platform external links (`videokb/media_links.py`), and 3 right-hand tabs (Knowledge Cards CRUD, searchable Transcript Timeline, and Keyframe Gallery via `GET /api/assets/{id}/{file}`).
- **SSE Streaming QA, Scoped Retrieval & Multi-Turn Follow-Ups**: Added `llm.chat_stream()`, `retrieve.ask_stream()`, and `POST /api/ask/stream` delivering instant context cards/evidence tags (`asr` / `ocr` / `visual`) followed by live text deltas, scope filtering (`work_ids` & `tags` intersection), 3-turn conversational history (`history`), and persistent query history endpoints (`GET /api/queries`, `DELETE /api/queries/{id}`).

## v0.2.0 (2026-12-29)

### Highlights
- **Zero PyTorch / ONNXRuntime Embedding**: Replaced `sentence-transformers` and `torch` with `fastembed` (`BAAI/bge-small-zh-v1.5` 512-dim ONNX model), keeping vector dimensions 100% compatible with existing `videokb.db` blobs while cutting `.venv` footprint dramatically.
- **Pure-`httpx` OpenAI-Compatible Client & Zero-Key Mode**: Added `videokb/llm.py` replacing hardcoded Zhipu/`openai` SDK calls. Supports any OpenAI-compatible endpoint, passwordless local Ollama (`localhost` / `127.0.0.1` with proxy bypass), and full Zero-Key pure-local operation (`ingest` completes end-to-end without cloud keys, and `retrieve.ask()` returns readable local search hits + setup guidance).
- **3-Layer Settings, Web Settings UI & Health API**: Rewrote `videokb/config.py` with `env > data/settings.json > defaults` priority, `VIDEOKB_DATA_DIR` / wheel-safe `DATA_DIR` resolution, `ZHIPU_API_KEY` backward compatibility, API key masking (`get_public_settings`) with mask-preserving `save_settings()`, corrupt JSON backup protection, and removed all personal hardcoded paths. Added `GET /api/health`, `GET /api/settings`, `PUT /api/settings`, `POST /api/settings/test`, and an interactive Settings modal in the Web UI.
- **Single PriorityQueue Pipeline**: Added `videokb/pipeline.py` (`TaskPipeline`) using a single `queue.PriorityQueue` with deduplication and priority promotion (`HIGH = 0`, `LOW = 1`), eliminating the dual-queue blocking deadlock in `server.py`.
- **Key Bug Fixes & Security Hardening**:
  - Fixed `videokb/notes.py` `_build_transcript` so keyframe OCR and visual descriptions attach by segment interval containment (and nearest segment within 15s across pauses) with deduplication, instead of exact `round(t_s) == round(start)` matching.
  - Hardened `GET /api/media/{work_id}` (regular file + `VIDEO_EXTS` + managed `SOURCES_DIR` checks for non-local entries, and RFC-compliant `416 Range Not Satisfiable` responses) and `POST /api/submit` URL validation.
  - Hardened `export_obsidian.py` `_slugify()` against trailing dots after truncation and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`).
  - Guarded `retrieve.py` vector scoring against mismatched embedding dimensions.
  - Changed `ingest.process()` default strategy from `"aligned"` to `"full"` (keeping `"aligned"` / `"asr_only"` compatibility in `chunking.py`).
  - Added early `faster-whisper` availability check in `videokb/transcribe.py` with clear `[whisper]` install hint.
- **Packaging, Cleanup & Eval Reorganization**:
  - Added `pyproject.toml` (`videokb` / `videokb-server` entry points, optional extras `[whisper]`, `[dev]`) and slim `requirements.txt`.
  - Moved evaluation scripts (`run_eval.py`, `harvest_bilibili.py`) into `eval/`, packaged `videokb/static/annotate.html` inside `videokb/static/`, and cleaned up legacy scripts and scratch artifacts.
  - Added `videokb serve` subcommand, `--version` flag, and port-conflict probing in `videokb/cli.py` / `videokb/server.py`.
  - Added isolated `pytest` suite under `tests/`.
