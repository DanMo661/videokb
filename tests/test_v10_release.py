"""Release gate tests for VideoKB v1.0.0: metadata, docs, CI/Docker, install.ps1, and static demo."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from videokb import __version__, mcp_server

ROOT = Path(__file__).resolve().parents[1]


def _find_real_node() -> str | None:
    if os.name != "nt":
        return shutil.which("node")
    found_exe = shutil.which("node.exe")
    if found_exe:
        return found_exe
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        cand = Path(local_app) / "nodejs" / "node.exe"
        if cand.is_file():
            return str(cand)
    prog_files = os.environ.get("ProgramFiles", "")
    if prog_files:
        cand = Path(prog_files) / "nodejs" / "node.exe"
        if cand.is_file():
            return str(cand)
    found = shutil.which("node")
    if found and found.lower().endswith(".exe"):
        return found
    return None


def test_v10_version_metadata_and_docs_consistency():
    assert __version__ == "1.0.0"

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["version"] == "1.0.0"
    assert proj["requires-python"] == ">=3.11,<3.14"
    assert len(proj["description"].strip()) >= 20
    assert {"video-rag", "knowledge-base", "obsidian", "mcp", "local-first"} <= set(proj["keywords"])
    assert proj["license"] == "MIT"
    assert proj["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in proj["classifiers"])
    assert any("Python :: 3.12" in c for c in proj["classifiers"])
    assert proj["urls"]["Repository"] == "https://github.com/DanMo661/videokb"
    assert proj["urls"]["Homepage"] == "https://github.com/DanMo661/videokb"

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.lstrip().startswith("# Changelog\n\n## v1.0.0 (2026-12-30)")

    readme_en = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (ROOT / "README_ZH.md").read_text(encoding="utf-8")
    assert "[简体中文](README_ZH.md)" in readme_en
    assert "[English](README.md)" in readme_zh
    assert "v1.0.0" in readme_en
    assert "v1.0.0" in readme_zh
    assert "https://danmo661.github.io/videokb/" in readme_en
    assert "https://danmo661.github.io/videokb/" in readme_zh

    # Verify CLI commands & MCP tool/resource names match source code
    cli_src = (ROOT / "videokb" / "cli.py").read_text(encoding="utf-8")
    expected_cli_cmds = ("add", "process", "ask", "search", "export", "serve", "mcp", "status")
    for cmd in expected_cli_cmds:
        assert f'add_parser("{cmd}"' in cli_src
        assert f"videokb {cmd}" in readme_en
        assert f"videokb {cmd}" in readme_zh

    mcp_tools = (
        "search_video_knowledge",
        "ask_videokb",
        "list_videos",
        "get_video_detail",
        "ingest_video",
    )
    for tool_name in mcp_tools:
        assert hasattr(mcp_server, tool_name)
        assert tool_name in readme_en
        assert tool_name in readme_zh
    assert "videokb://library/overview" in readme_en
    assert "videokb://library/overview" in readme_zh


def test_release_privacy_secrets_and_no_dead_links():
    forbidden_paths = re.compile(
        r"(?:\.claude|\.zcode|vision-support|D:\\Apps\\Obsidian|C:/Users/|C:\\Users\\|/Users/|Administrator|d:\\Work_Project|D:/Work_Project)",
        re.IGNORECASE,
    )
    secret_patterns = re.compile(
        r"(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
    )

    scan_targets: list[Path] = []
    for folder in ("videokb", "eval", "docs", ".github"):
        base = ROOT / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            if p.name in {"tailwind.js", "vue.esm-browser.prod.js"}:
                continue
            if p.suffix.lower() in {".py", ".html", ".js", ".css", ".md", ".yml", ".yaml", ".json"}:
                scan_targets.append(p)

    root_files = (
        "README.md",
        "README_ZH.md",
        "CLAUDE.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "pyproject.toml",
        ".env.example",
        "requirements.txt",
        "Dockerfile",
        "docker-compose.yml",
        ".dockerignore",
        "install.ps1",
        "启动知识库.bat",
        "run_server.bat",
    )
    for fname in root_files:
        p = ROOT / fname
        assert p.is_file(), f"Missing expected release file: {fname}"
        scan_targets.append(p)

    offenders: list[str] = []
    for path in scan_targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        m_priv = forbidden_paths.search(text)
        if m_priv:
            offenders.append(f"{path.relative_to(ROOT)} private-path={m_priv.group(0)!r}")
        m_sec = secret_patterns.search(text)
        if m_sec:
            offenders.append(f"{path.relative_to(ROOT)} secret-like={m_sec.group(0)[:10]!r}...")
    assert not offenders, f"Privacy/secret scan failed: {offenders}"

    # Verify every relative markdown link in docs resolves to a real file
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
    dead_links: list[str] = []
    for doc_name in ("README.md", "README_ZH.md", "CONTRIBUTING.md", "CHANGELOG.md"):
        doc_path = ROOT / doc_name
        doc_text = doc_path.read_text(encoding="utf-8")
        for m in link_re.finditer(doc_text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            resolved = (doc_path.parent / rel).resolve()
            if not resolved.exists():
                dead_links.append(f"{doc_name} -> {target}")
    assert not dead_links, f"Dead relative links found: {dead_links}"


def test_docs_static_demo_assets_safety_and_vue_compile(tmp_path):
    docs_dir = ROOT / "docs"
    demo_html = docs_dir / "index.html"
    vue_lib = docs_dir / "assets" / "vue.esm-browser.prod.js"
    tw_lib = docs_dir / "assets" / "tailwind.js"

    assert demo_html.is_file()
    assert vue_lib.is_file() and vue_lib.stat().st_size > 100_000
    assert tw_lib.is_file() and tw_lib.stat().st_size > 100_000

    raw = demo_html.read_text(encoding="utf-8")
    assert "./assets/tailwind.js" in raw
    assert "./assets/vue.esm-browser.prod.js" in raw
    assert "/static/" not in raw
    assert '"/assets/' not in raw

    for forbidden in ("v-html", "innerHTML", "\u2014"):
        assert forbidden not in raw, f"Forbidden pattern {forbidden!r} in docs/index.html"

    for m in re.finditer(r"<button\b[^>]*>", raw, re.DOTALL):
        assert "active:" in m.group(0), f"Button missing active: in docs/index.html: {m.group(0)}"

    node_exe = _find_real_node()
    if node_exe:
        app_start = raw.index('<div id="app"')
        script_start = raw.index('<script type="module">', app_start)
        script_end = raw.index("</script>", script_start)
        js_code = raw[script_start + len('<script type="module">'):script_end]

        js_tmp = tmp_path / "docs_demo.mjs"
        js_tmp.write_text(js_code, encoding="utf-8")
        chk = subprocess.run([node_exe, "--check", str(js_tmp)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"docs/index.html script syntax error: {chk.stderr}"

        runner = tmp_path / "compile_docs_demo.mjs"
        vue_uri = vue_lib.resolve().as_uri()
        runner.write_text(
            f"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {{ compile }} from {json.dumps(vue_uri)};
const raw = fs.readFileSync({json.dumps(str(demo_html.resolve()))}, 'utf8');
const start = raw.indexOf('<div id="app"');
const end = raw.indexOf('<script type="module">', start);
const tpl = raw.slice(start, end);
const decodeEntities = (s) => s
  .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
  .replace(/&quot;/g, '"').replace(/&#10;/g, '\\n');
const warnings = [];
const fn = compile(tpl, {{ decodeEntities, onWarn(w) {{ warnings.push(w.message || String(w)); }} }});
assert.equal(typeof fn, 'function');
assert.equal(warnings.length, 0, 'Vue compile warnings: ' + warnings.join('; '));
console.log('DOCS_DEMO_COMPILE_OK');
""",
            encoding="utf-8",
        )
        res = subprocess.run([node_exe, str(runner)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"docs/index.html Vue.compile failed: {res.stderr}\n{res.stdout}"
        assert "DOCS_DEMO_COMPILE_OK" in res.stdout


def test_ci_docker_and_windows_scripts():
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "astral-sh/setup-uv" in ci_yml
    assert "lint-and-core" in ci_yml
    assert "full-mcp" in ci_yml
    assert "ruff check videokb tests eval" in ci_yml
    assert "uv build --wheel" in ci_yml
    assert "actions/setup-node" in ci_yml

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.12-slim" in dockerfile
    assert "libgomp1" in dockerfile
    assert "ProxyHandler" in dockerfile
    assert "VIDEOKB_DATA_DIR=/app/data" in dockerfile
    assert "8765" in dockerfile
    assert "--no-browser" in dockerfile
    assert "torch" not in dockerfile.lower()

    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./data:/app/data" in compose
    assert "./inbox:/app/inbox" in compose
    assert ".env" in compose

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for entry in (".git", ".venv", "data", "inbox", "tests", "docs", "__pycache__", ".pytest_cache"):
        assert entry in dockerignore

    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").is_file()
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "feature_request.md").is_file()

    # Bat launchers check .venv existence & CRLF
    for bat_name in ("启动知识库.bat", "run_server.bat"):
        bat_bytes = (ROOT / bat_name).read_bytes()
        assert b"\r\n" in bat_bytes
        bat_txt = bat_bytes.decode("ascii")
        assert ".venv\\Scripts\\python.exe" in bat_txt
        assert "install.ps1" in bat_txt

    # install.ps1 checks: CRLF, UTF-8 BOM for PowerShell 5.1, no &&/||, valid PS syntax
    ps1_bytes = (ROOT / "install.ps1").read_bytes()
    assert ps1_bytes.startswith(b"\xef\xbb\xbf"), "install.ps1 must have UTF-8 BOM for PowerShell 5.1"
    assert b"\r\n" in ps1_bytes, "install.ps1 must use CRLF line endings"
    ps1_text = ps1_bytes.decode("utf-8-sig")
    assert "&&" not in ps1_text
    assert "||" not in ps1_text
    assert "$Extras" in ps1_text
    assert "whisper,ocr,mcp" in ps1_text
    assert "$NoMirror" in ps1_text
    assert "--link-mode=copy" in ps1_text
    assert "https://hf-mirror.com" in ps1_text

    ps_exe = shutil.which("powershell.exe") or shutil.which("pwsh")
    if ps_exe:
        ps_cmd = (
            "$errs=$null; "
            f"$null=[System.Management.Automation.Language.Parser]::ParseFile('{ROOT / 'install.ps1'}', [ref]$null, [ref]$errs); "
            "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        res = subprocess.run([ps_exe, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"PowerShell syntax parse failed: {res.stderr}\n{res.stdout}"
    else:
        pytest.skip("powershell/pwsh not available on this platform")
