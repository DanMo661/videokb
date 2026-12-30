# Changelog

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
