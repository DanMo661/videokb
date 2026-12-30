"""Tests for VideoKB v1.0.x UI resilience, offline handling, hash sync, and HTML no-cache headers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from videokb import server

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


def test_html_no_cache_headers_and_not_found_messages():
    with TestClient(server.app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert r_index.headers["content-type"].startswith("text/html")
        assert r_index.headers.get("cache-control") == "no-cache"

        r_ann = client.get("/static/annotate.html")
        assert r_ann.status_code == 200
        assert r_ann.headers["content-type"].startswith("text/html")
        assert r_ann.headers.get("cache-control") == "no-cache"

        r_app = client.get("/static/app.js")
        assert r_app.status_code == 200
        assert r_app.headers.get("cache-control") == "no-cache"

        r_retry_404 = client.post("/api/retry/99999")
        assert r_retry_404.status_code == 404
        assert r_retry_404.json() == {"ok": False, "message": "作品不存在"}

        r_del_404 = client.post("/api/delete/99999")
        assert r_del_404.status_code == 404
        assert r_del_404.json() == {"ok": False, "message": "作品不存在"}

        r_eval_del_404 = client.delete("/api/eval/annotations/q999")
        assert r_eval_del_404.status_code == 404
        assert r_eval_del_404.json() == {"ok": False, "message": "标注记录不存在"}


def test_ui_resilience_static_checks_and_node_helpers(tmp_path):
    static_dir = ROOT / "videokb" / "static"
    index_text = (static_dir / "index.html").read_text(encoding="utf-8")
    app_text = (static_dir / "app.js").read_text(encoding="utf-8")
    styles_text = (static_dir / "styles.css").read_text(encoding="utf-8")
    ann_text = (static_dir / "annotate.html").read_text(encoding="utf-8")

    for content in (index_text, app_text, styles_text):
        assert "v-html" not in content
        assert "innerHTML" not in content
        assert "\u2014" not in content

    assert "v-html" not in ann_text
    assert "\u2014" not in ann_text

    for html_name, html_txt in (("index.html", index_text), ("annotate.html", ann_text)):
        for m in re.finditer(r"<button\b[^>]*>", html_txt, re.DOTALL):
            assert "active:" in m.group(0), f"Button missing active: in {html_name}: {m.group(0)}"

    # All JSON parsing in app.js and annotate.html must go through safeJson(resp)
    assert app_text.count(".json(") == 1
    assert "async function safeJson(resp)" in app_text
    assert ann_text.count(".json(") == 1
    assert "const safeJson = async (resp)" in ann_text
    assert "openWorkDrawer(drawerWorkId.value, pendingSeek.value)" in app_text

    # annotate.html blind search & lifecycle fetches must have resp.ok + try/catch
    for fn_sig in (
        "async function doSearch()",
        "async function contextHit(btn, a)",
        "async function save(btn)",
        "async function init()",
        "async function refresh()",
        "async function del(qid)",
        "async function loadLog()",
    ):
        assert fn_sig in ann_text

    # Required UI resilience bindings & helpers
    for token in (
        'v-if="serverOffline"',
        "无法连接到本地服务（{{ hostPort }}），请确认 VideoKB 后端正在运行（若更换了端口请访问新地址）。",
        "reconnectServer()",
        "{{ drawerTitle }}",
        "retryOpenDrawer()",
    ):
        assert token in index_text, f"Missing expected token in index.html: {token}"

    for token in (
        "buildWorkHash",
        "formatRequestError",
        "isNetworkRequestError",
        "safeJson",
        "serverOffline",
        "worksHealthy",
        "needsWorksSync",
        "reconnectServer",
        "drawerTitle",
        "retryOpenDrawer",
        "onHashChange",
        "parseHashTarget(window.location.hash)",
        "EventSource.CLOSED",
    ):
        assert token in app_text, f"Missing expected token in app.js: {token}"

    node_exe = _find_real_node()
    assert node_exe is not None, "Real Node.js executable is required to verify frontend JS/Vue"

    chk = subprocess.run(
        [node_exe, "--check", str(static_dir / "app.js")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, f"node --check failed on app.js: {chk.stderr}"

    # Syntax-check inline app <script> inside annotate.html
    ann_script_start = ann_text.rindex("<script>") + len("<script>")
    ann_script_end = ann_text.index("</script>", ann_script_start)
    ann_js = tmp_path / "annotate_inline.js"
    ann_js.write_text(ann_text[ann_script_start:ann_script_end], encoding="utf-8")
    chk_ann = subprocess.run(
        [node_exe, "--check", str(ann_js)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert chk_ann.returncode == 0, f"node --check failed on annotate.html script: {chk_ann.stderr}"

    vue_uri = (static_dir / "vue.esm-browser.prod.js").resolve().as_uri()
    testable_app = tmp_path / "app_resilience_testable.mjs"
    testable_app.write_text(
        app_text.replace("'/static/vue.esm-browser.prod.js'", json.dumps(vue_uri)),
        encoding="utf-8",
    )

    runner = tmp_path / "run_ui_resilience_checks.mjs"
    runner.write_text(
        f"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {{ compile }} from {json.dumps(vue_uri)};
import {{
  buildWorkHash,
  formatRequestError,
  isNetworkRequestError,
  parseHashTarget,
  safeJson,
}} from {json.dumps(testable_app.resolve().as_uri())};

// 1) Vue 3 template compile check on updated index.html with zero warnings
const htmlRaw = fs.readFileSync({json.dumps(str((static_dir / "index.html").resolve()))}, 'utf8');
const appStart = htmlRaw.indexOf('<div id="app"');
const scriptStart = htmlRaw.indexOf('<script type="module"', appStart);
assert.ok(appStart >= 0 && scriptStart > appStart, 'index.html #app template bounds missing');
const appTemplate = htmlRaw.slice(appStart, scriptStart);
const decodeEntities = (raw) => raw
  .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
  .replace(/&quot;/g, '"').replace(/&#10;/g, '\\n');
const warnings = [];
const renderFn = compile(appTemplate, {{
  decodeEntities,
  onWarn(w) {{ warnings.push(w && w.message ? w.message : String(w)); }},
}});
assert.equal(typeof renderFn, 'function');
assert.equal(warnings.length, 0, 'Unexpected Vue template warnings: ' + warnings.join('; '));

// 2) buildWorkHash pure helper
assert.equal(buildWorkHash(37, null), '#work=37');
assert.equal(buildWorkHash(37, undefined), '#work=37');
assert.equal(buildWorkHash(37, 0), '#work=37');
assert.equal(buildWorkHash(37, -12), '#work=37');
assert.equal(buildWorkHash(37, Number.NaN), '#work=37');
assert.equal(buildWorkHash(37, Infinity), '#work=37');
assert.equal(buildWorkHash(37, false), '#work=37');
assert.equal(buildWorkHash(37, true), '#work=37');
assert.equal(buildWorkHash(37, 0.9), '#work=37');
assert.equal(buildWorkHash(37, 60), '#work=37&t=60');
assert.equal(buildWorkHash(37, 60.95), '#work=37&t=60');
for (const badId of [0, -1, Number.NaN, null, undefined, true, false, 1.5, 'abc']) {{
  assert.equal(buildWorkHash(badId, 30), '', `Expected empty hash for workId=${{String(badId)}}`);
}}

// 3) isNetworkRequestError + formatRequestError pure helpers (incl. 'network error' & 'terminated')
for (const netErr of [
  new TypeError('Failed to fetch'),
  new TypeError('NetworkError when attempting to fetch resource.'),
  new TypeError('network error'),
  new TypeError('Load failed'),
  new TypeError('fetch failed'),
  new TypeError('terminated'),
  'network error',
  'terminated',
  'TypeError: Failed to fetch',
]) {{
  assert.equal(isNetworkRequestError(netErr), true, `Expected true for ${{String(netErr)}}`);
  const msg = formatRequestError(netErr, '加载视频详情失败', '127.0.0.1:18805');
  assert.ok(msg.includes('加载视频详情失败'), msg);
  assert.ok(msg.includes('无法连接到本地服务'), msg);
  assert.ok(msg.includes('127.0.0.1:18805'), msg);
  assert.ok(!msg.includes('TypeError'), msg);
  assert.ok(!msg.includes('Failed to fetch'), msg);
}}
assert.equal(isNetworkRequestError(new Error('HTTP 502')), false);
assert.equal(isNetworkRequestError(new Error('作品不存在')), false);

const bareNet = formatRequestError(new TypeError('Failed to fetch'), '', '127.0.0.1:8765');
assert.ok(bareNet.startsWith('无法连接到本地服务'), bareNet);
assert.ok(bareNet.includes('127.0.0.1:8765'), bareNet);

const httpErr = formatRequestError(new Error('HTTP 502'), '问讯失败', '127.0.0.1:8765');
assert.equal(httpErr, '问讯失败：HTTP 502');
assert.ok(!httpErr.includes('无法连接到本地服务'));

const srvMsg = formatRequestError(new Error('作品不存在'), '加载视频详情失败', '127.0.0.1:8765');
assert.equal(srvMsg, '加载视频详情失败：作品不存在');

assert.equal(formatRequestError(null, '请求超时', '127.0.0.1:8765'), '请求超时');

// 4) safeJson helper
assert.deepEqual(await safeJson({{ json: async () => ({{ ok: true, id: 7 }}) }}), {{ ok: true, id: 7 }});
assert.deepEqual(
  await safeJson({{ json: async () => {{ throw new SyntaxError('Unexpected token <'); }} }}),
  {{}},
);
assert.deepEqual(await safeJson({{ json: async () => null }}), {{}});
assert.deepEqual(await safeJson(null), {{}});

// 5) parseHashTarget edge cases
assert.deepEqual(parseHashTarget('#work=37&t=60'), {{ workId: 37, t_s: 60 }});
assert.deepEqual(parseHashTarget('#t=60&work=37'), {{ workId: 37, t_s: 60 }});
assert.deepEqual(parseHashTarget('#work=37&t='), {{ workId: 37, t_s: 0 }});
assert.deepEqual(parseHashTarget('#foo=bar&work=37&t=12.5'), {{ workId: 37, t_s: 12.5 }});
for (const badHash of [
  '',
  '#sec-works',
  '#work=0',
  '#work=0037',
  '#work=-37',
  '#work=37&t=-1',
  '#work=37&t=NaN',
  '#work=37&t=Infinity',
  '#work=37&t=1e500',
  '#work=37&work=38',
  '#work=37&t=1&t=2',
  '#work=99999999999999999999',
  '#work=37<script>alert(1)</script>',
]) {{
  assert.equal(parseHashTarget(badHash), null, `Expected null for ${{badHash}}`);
}}

console.log('UI_RESILIENCE_NODE_OK');
""",
        encoding="utf-8",
    )

    res = subprocess.run([node_exe, str(runner)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, f"Node UI resilience test failed: {res.stderr}\n{res.stdout}"
    assert "UI_RESILIENCE_NODE_OK" in res.stdout


def test_app_runtime_resilience_simulations_in_node(tmp_path):
    """Execute app.js setup() in Node with mocked fetch/EventSource/history to verify #1-#7."""
    node_exe = _find_real_node()
    assert node_exe is not None, "Real Node.js executable is required"

    static_dir = ROOT / "videokb" / "static"
    vue_uri = (static_dir / "vue.esm-browser.prod.js").resolve().as_uri()
    app_text = (static_dir / "app.js").read_text(encoding="utf-8")

    # Lightweight Vue harness re-exporting real Vue 3 reactivity while exposing setup() state & lifecycle
    harness_path = tmp_path / "vue_runtime_harness.mjs"
    harness_path.write_text(
        f"""
export {{ computed, nextTick, reactive, ref }} from {json.dumps(vue_uri)};
const mounted = [];
const unmounted = [];
let capturedSetup = null;
export function onMounted(fn) {{ mounted.push(fn); }}
export function onUnmounted(fn) {{ unmounted.push(fn); }}
export function createApp(comp) {{
  return {{
    mount() {{
      capturedSetup = comp.setup();
      for (const fn of mounted) fn();
      return capturedSetup;
    }},
  }};
}}
export function getExposed() {{ return capturedSetup; }}
export function runUnmounted() {{ for (const fn of unmounted) fn(); }}
""",
        encoding="utf-8",
    )

    app_sim = tmp_path / "app_runtime_sim.mjs"
    app_sim.write_text(
        app_text.replace("'/static/vue.esm-browser.prod.js'", json.dumps(harness_path.resolve().as_uri())),
        encoding="utf-8",
    )

    sim_runner = tmp_path / "run_runtime_sims.mjs"
    sim_runner.write_text(
        f"""
import assert from 'node:assert/strict';

const docListeners = new Map();
const winListeners = new Map();
const storage = new Map();

globalThis.document = {{
  createElement() {{ return {{}}; }},
  addEventListener(type, fn) {{ docListeners.set(type, fn); }},
  removeEventListener(type) {{ docListeners.delete(type); }},
}};
globalThis.window = {{
  location: {{
    host: '127.0.0.1:18805',
    pathname: '/',
    search: '',
    hash: '',
  }},
  history: {{
    replaceState(_state, _title, url) {{
      const hashIdx = url.indexOf('#');
      globalThis.window.location.hash = hashIdx >= 0 ? url.slice(hashIdx) : '';
    }},
  }},
  addEventListener(type, fn) {{ winListeners.set(type, fn); }},
  removeEventListener(type) {{ winListeners.delete(type); }},
}};
globalThis.localStorage = {{
  getItem(k) {{ return storage.has(k) ? storage.get(k) : null; }},
  setItem(k, v) {{ storage.set(k, String(v)); }},
  removeItem(k) {{ storage.delete(k); }},
}};
globalThis.confirm = () => true;

const eventSources = [];
class FakeEventSource {{
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 2;
  constructor(url) {{
    this.url = url;
    this.readyState = FakeEventSource.CONNECTING;
    this.listeners = new Map();
    this.closed = false;
    eventSources.push(this);
  }}
  addEventListener(type, fn) {{
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }}
  emit(type, dataObj) {{
    if (this.closed) return;
    const ev = dataObj !== undefined ? {{ data: JSON.stringify(dataObj) }} : {{}};
    for (const fn of (this.listeners.get(type) || [])) {{
      fn(ev);
    }}
  }}
  close() {{
    this.closed = true;
    this.readyState = FakeEventSource.CLOSED;
  }}
}}
globalThis.EventSource = FakeEventSource;

const intervals = [];
const realSetInterval = globalThis.setInterval;
const realClearInterval = globalThis.clearInterval;
globalThis.setInterval = (fn, ms) => {{
  const id = realSetInterval(fn, ms);
  intervals.push({{ id, fn, ms }});
  return id;
}};
globalThis.clearInterval = (id) => realClearInterval(id);

let fetchImpl = async () => {{ throw new TypeError('Failed to fetch'); }};
const fetchLog = [];
globalThis.fetch = async (url, opts) => {{
  fetchLog.push({{ url: String(url), method: (opts && opts.method) || 'GET', signal: opts && opts.signal }});
  return fetchImpl(String(url), opts || {{}});
}};

const jsonResp = (data, status = 200) => ({{
  ok: status >= 200 && status < 300,
  status,
  async json() {{ return data; }},
}});

const makeWork = (id, title) => ({{
  id,
  status: 'done',
  title,
  source_type: 'url',
  source_ref: 'https://b23.tv/x',
  duration_s: 120,
  error: null,
  chunks: 1,
  keyframes: 1,
  notes: 1,
  tags: ['tagA'],
  one_sentence: 'summary',
  has_local_media: false,
  is_audio: false,
}});

const makeDetail = (id, title) => ({{
  work: {{
    id,
    title,
    author: 'up',
    source_type: 'url',
    source_ref: 'https://b23.tv/x',
    duration_s: 120,
    status: 'done',
    error: null,
    has_local_media: false,
    is_audio: false,
    summary: {{ one_sentence: 'summary', key_points: [], tags: ['tagA'] }},
    chunks: 1,
    keyframes: 1,
    notes: 1,
  }},
  notes: [{{ id: id * 100 + 1, idx: 0, t_s: 10, point: `point-${{id}}`, detail: 'd', external_url: '' }}],
  segments: [],
  keyframes: [],
}});

const flushMicrotasks = async () => {{
  for (let i = 0; i < 6; i += 1) {{
    await Promise.resolve();
  }}
}};

const harness = await import({json.dumps(harness_path.resolve().as_uri())});
const appMod = await import({json.dumps(app_sim.resolve().as_uri())});
const vm = harness.getExposed();
await flushMicrotasks();

try {{
  // ---- #1 & #2: initial /api/works failed -> offline, pollLog/settings 200 cannot clear serverOffline ----
  assert.equal(vm.initialLoaded.value, false);
  assert.equal(vm.serverOffline.value, true);

  // Return 500 on /api/works while /api/logs and /api/settings succeed with 200
  fetchImpl = async (url) => {{
    if (url.startsWith('/api/works')) return jsonResp({{ detail: 'err' }}, 500);
    if (url.startsWith('/api/logs')) return jsonResp({{ lines: ['line1'], log_name: 'videokb.log' }}, 200);
    if (url.startsWith('/api/settings')) return jsonResp({{ ok: true, settings: {{}}, text_configured: false, vision_configured: false }}, 200);
    return jsonResp({{}}, 404);
  }};

  await vm.reconnectServer();
  assert.equal(vm.serverOffline.value, true, '#2: reconnectServer must stay offline when /api/works fails');

  // Invalid non-VideoKB JSON on /api/works + healthy /api/logs must stay offline
  fetchImpl = async (url) => {{
    if (url.startsWith('/api/works')) return jsonResp({{ hello: 'not-videokb' }}, 200);
    if (url.startsWith('/api/logs')) return jsonResp({{ lines: ['line2'], log_name: 'videokb.log' }}, 200);
    return jsonResp({{ ok: true }}, 200);
  }};
  await vm.reconnectServer();
  assert.equal(vm.serverOffline.value, true, '#2: invalid /api/works shape keeps serverOffline=true');

  // #1: SSE error -> open -> status with unchanged current=null & done=0 must resync /api/works
  const es1 = eventSources[eventSources.length - 1];
  es1.emit('error');
  assert.equal(vm.serverOffline.value, true);

  // Even if SSE 'open' fires while /api/works still unhealthy, serverOffline stays true until /api/works recovers
  es1.readyState = FakeEventSource.OPEN;
  es1.emit('open');
  await flushMicrotasks();
  assert.equal(vm.serverOffline.value, true);

  // Now backend /api/works recovers; SSE status with unchanged current=null, done=0 triggers refreshWorks()
  fetchImpl = async (url) => {{
    if (url === '/api/works') {{
      return jsonResp({{
        works: [makeWork(36, 'Video 36'), makeWork(37, 'Video 37')],
        queue: {{ waiting: 0, current: null, done: 0, failed: 0, backfilling: 0, progress: null }},
      }});
    }}
    if (url.startsWith('/api/works/')) {{
      const id = Number(url.split('/').pop());
      return jsonResp(makeDetail(id, `Video ${{id}}`));
    }}
    return jsonResp({{ ok: true }}, 200);
  }};
  es1.emit('status', {{ waiting: 0, current: null, done: 0, failed: 0, backfilling: 0, progress: null }});
  await flushMicrotasks();
  assert.equal(vm.initialLoaded.value, true, '#1: initialLoaded synced on SSE reconnect');
  assert.equal(vm.works.value.length, 2, '#1: works populated on SSE reconnect');
  assert.equal(vm.serverOffline.value, false, '#1: serverOffline cleared after healthy refreshWorks');

  // ---- #3 & #7: retryOpenDrawer preserves null vs 60 & reconnectServer auto-retries drawerError ----
  fetchImpl = async () => {{ throw new TypeError('Failed to fetch'); }};
  await vm.openWorkDrawer(36);
  assert.equal(vm.drawerOpen.value, true);
  assert.equal(vm.drawerWorkId.value, 36);
  assert.equal(globalThis.window.location.hash, '#work=36', 'hash synced before fetch failure');
  assert.equal(vm.drawerTitle.value, 'Video 36', 'drawerTitle uses cached title instead of loading');
  assert.ok(vm.drawerError.value.includes('无法连接到本地服务'));
  assert.equal(vm.serverOffline.value, true);

  // Restore backend and reconnect -> #7 auto-reloads open drawerError, and #3 preserves null seek (no autoplay)
  fetchImpl = async (url) => {{
    if (url === '/api/works') {{
      return jsonResp({{
        works: [makeWork(36, 'Video 36'), makeWork(37, 'Video 37')],
        queue: {{ waiting: 0, current: null, done: 0, failed: 0, backfilling: 0, progress: null }},
      }});
    }}
    if (url === '/api/works/36') return jsonResp(makeDetail(36, 'Video 36'));
    if (url === '/api/works/37') return jsonResp(makeDetail(37, 'Video 37'));
    if (url.startsWith('/api/logs')) return jsonResp({{ lines: [], log_name: 'videokb.log' }});
    if (url.startsWith('/api/settings')) return jsonResp({{ ok: true, settings: {{}} }});
    return jsonResp({{ ok: true }});
  }};
  await vm.reconnectServer();
  await flushMicrotasks();
  assert.equal(vm.serverOffline.value, false);
  assert.equal(vm.drawerError.value, '', '#7: reconnectServer auto-retried drawerError');
  assert.equal(vm.drawerDetail.value.work.id, 36, '#7: drawerDetail loaded after reconnect');
  assert.equal(globalThis.window.location.hash, '#work=36', '#3: unseeked retry stayed #work=36');
  assert.equal(vm.currentTime.value, 0);

  // Now fail with seek=60 and retry -> preserves 60
  fetchImpl = async () => {{ throw new TypeError('Failed to fetch'); }};
  await vm.openWorkDrawer(37, 60);
  assert.equal(globalThis.window.location.hash, '#work=37&t=60');
  fetchImpl = async (url) => (url === '/api/works/37' ? jsonResp(makeDetail(37, 'Video 37')) : jsonResp({{ ok: true }}));
  await vm.retryOpenDrawer();
  assert.equal(vm.drawerDetail.value.work.id, 37);
  assert.equal(globalThis.window.location.hash, '#work=37&t=60', '#3: seeked retry preserved t=60');
  assert.equal(vm.currentTime.value, 60);

  // ---- #4: sendQuestion truncated EOF without event:done & mid-stream 'terminated' ----
  const enc = new TextEncoder();
  fetchImpl = async (url) => {{
    if (url === '/api/ask/stream') {{
      return {{
        ok: true,
        status: 200,
        body: new ReadableStream({{
          start(controller) {{
            controller.enqueue(enc.encode('event: context\\ndata: {{"cards":[],"hits":[],"weak_hit":false,"mode":"llm"}}\\n\\n'));
            controller.enqueue(enc.encode('event: delta\\ndata: {{"text":"半截回答"}}\\n\\n'));
            controller.close();
          }},
        }}),
      }};
    }}
    return jsonResp({{ ok: true }});
  }};
  vm.questionInput.value = '测试截断问题';
  await vm.sendQuestion();
  assert.equal(vm.chatMessages.value[0].failed, true, '#4: truncated EOF marks user message failed');
  assert.ok(vm.chatMessages.value[1].error.includes('意外中断'), '#4: truncated EOF sets incomplete error');
  assert.deepEqual(
    appMod.selectPairedHistory(vm.chatMessages.value),
    [],
    '#4: truncated answer excluded from history',
  );

  // Mid-stream ReadableStream TypeError: terminated
  vm.newConversation();
  fetchImpl = async (url) => {{
    if (url === '/api/ask/stream') {{
      return {{
        ok: true,
        status: 200,
        body: new ReadableStream({{
          pull() {{
            return Promise.reject(new TypeError('terminated'));
          }},
        }}),
      }};
    }}
    return jsonResp({{ ok: true }});
  }};
  vm.questionInput.value = '测试断流问题';
  await vm.sendQuestion();
  assert.equal(vm.serverOffline.value, true, '#4: mid-stream terminated sets serverOffline');
  assert.ok(vm.chatMessages.value[1].error.includes('无法连接到本地服务'));

  // ---- #5: Stale drawer mutation guards when switching work while request is in flight ----
  fetchImpl = async (url) => {{
    if (url === '/api/works') {{
      return jsonResp({{
        works: [makeWork(1, 'Work 1'), makeWork(2, 'Work 2')],
        queue: {{ waiting: 0, current: null, done: 2, failed: 0, backfilling: 0, progress: null }},
      }});
    }}
    if (url === '/api/works/1') return jsonResp(makeDetail(1, 'Work 1'));
    if (url === '/api/works/2') return jsonResp(makeDetail(2, 'Work 2'));
    return jsonResp({{ ok: true }});
  }};
  await vm.reconnectServer();
  await vm.openWorkDrawer(1);
  assert.equal(vm.drawerDetail.value.work.id, 1);

  const deferred = [];
  const deferFetch = (respObj) => new Promise((resolve) => {{
    deferred.push(() => resolve(jsonResp(respObj)));
  }});

  // Kick off saveTitle, addTag, createNote, saveEditNote, deleteNote on work 1 with suspended responses
  fetchImpl = (url, opts) => {{
    if (url === '/api/works/1' && opts.method === 'PATCH') {{
      const b = JSON.parse(opts.body);
      if ('title' in b) return deferFetch({{ ok: true, work: {{ ...makeDetail(1, b.title).work }} }});
      return deferFetch({{ ok: true, work: {{ ...makeDetail(1, 'Work 1').work, summary: {{ one_sentence: 's', key_points: [], tags: b.tags }} }} }});
    }}
    if (url === '/api/works/1/notes' && opts.method === 'POST') {{
      return deferFetch({{ ok: true, note: {{ id: 999, idx: 1, t_s: 5, point: 'stale-note', detail: '' }} }});
    }}
    if (url === '/api/notes/101' && opts.method === 'PATCH') {{
      return deferFetch({{ ok: true, note: {{ id: 101, idx: 0, t_s: 5, point: 'stale-edited', detail: '' }} }});
    }}
    if (url === '/api/notes/101' && opts.method === 'DELETE') {{
      return deferFetch({{ ok: true }});
    }}
    if (url === '/api/works/2') return Promise.resolve(jsonResp(makeDetail(2, 'Work 2')));
    return Promise.resolve(jsonResp({{ ok: true }}));
  }};

  vm.startEditTitle();
  vm.titleDraft.value = 'Work 1 Renamed';
  const pTitle = vm.saveTitle();
  vm.newTagInput.value = 'newtag';
  const pTag = vm.addTag();
  vm.toggleNewNoteForm();
  vm.newNoteForm.point = 'stale-note';
  const pCreate = vm.createNote();
  vm.startEditNote(vm.drawerDetail.value.notes[0]);
  vm.editNoteForm.point = 'stale-edited';
  const pEdit = vm.saveEditNote();
  const pDel = vm.deleteNote(101);

  // Switch drawer to work 2 BEFORE any work 1 mutation resolves
  await vm.openWorkDrawer(2);
  assert.equal(vm.drawerDetail.value.work.id, 2);
  // Start editing note 201 on work 2 to verify saveEditNote for note 101 doesn't clear editingNoteId=201
  vm.startEditNote(vm.drawerDetail.value.notes[0]);
  assert.equal(vm.editingNoteId.value, 201);

  for (const fn of deferred) fn();
  await Promise.all([pTitle, pTag, pCreate, pEdit, pDel]);

  assert.equal(vm.drawerDetail.value.work.id, 2, '#5: active drawer remains work 2');
  assert.equal(vm.drawerDetail.value.work.title, 'Work 2', '#5: work 2 title not overwritten by work 1');
  assert.deepEqual(vm.drawerDetail.value.work.summary.tags, ['tagA'], '#5: work 2 tags not overwritten');
  assert.equal(vm.drawerDetail.value.notes.length, 1, '#5: work 2 notes not mutated by work 1 create/delete');
  assert.equal(vm.drawerDetail.value.notes[0].point, 'point-2', '#5: work 2 note not mutated by work 1 edit');
  assert.equal(vm.editingNoteId.value, 201, '#5: work 2 editingNoteId preserved');

  // ---- Round 2 #3: cross-work saving flags reset cleanly & stale finally does not clear new work flag ----
  fetchImpl = (url, opts) => {{
    if (url === '/api/works/1' && opts.method === 'PATCH') {{
      return deferFetch({{ ok: true, work: makeDetail(1, 'W1-Done').work }});
    }}
    if (url === '/api/works/2' && opts.method === 'PATCH') {{
      return deferFetch({{ ok: true, work: makeDetail(2, 'W2-Done').work }});
    }}
    if (url === '/api/works/1') return Promise.resolve(jsonResp(makeDetail(1, 'Work 1')));
    if (url === '/api/works/2') return Promise.resolve(jsonResp(makeDetail(2, 'Work 2')));
    return Promise.resolve(jsonResp({{ ok: true }}));
  }};
  deferred.length = 0;
  await vm.openWorkDrawer(1);
  vm.startEditTitle();
  vm.titleDraft.value = 'W1-Done';
  const pSave1 = vm.saveTitle();
  assert.equal(vm.savingTitle.value, true);

  await vm.openWorkDrawer(2);
  assert.equal(vm.savingTitle.value, false, 'R2-#3: switching works resets savingTitle');
  assert.equal(vm.savingTags.value, false, 'R2-#3: switching works resets savingTags');
  assert.equal(vm.savingNewNote.value, false, 'R2-#3: switching works resets savingNewNote');
  assert.equal(vm.savingEditNote.value, false, 'R2-#3: switching works resets savingEditNote');

  vm.startEditTitle();
  vm.titleDraft.value = 'W2-Done';
  const pSave2 = vm.saveTitle();
  assert.equal(vm.savingTitle.value, true);

  // Resolve work 1's suspended save FIRST; work 2's savingTitle MUST remain true!
  deferred[0]();
  await pSave1;
  assert.equal(vm.savingTitle.value, true, 'R2-#3: stale finally must not clear active work 2 savingTitle');

  deferred[1]();
  await pSave2;
  assert.equal(vm.savingTitle.value, false);

  // ---- Round 2 #4: abort previous openWorkDrawer fetch, dedup same-work loading, conditional newTagInput clear ----
  deferred.length = 0;
  const abortedSignals = [];
  let work2Fetches = 0;
  fetchImpl = (url, opts) => {{
    if (url === '/api/works/1') {{
      if (opts && opts.signal) {{
        opts.signal.addEventListener('abort', () => abortedSignals.push(1));
      }}
      return new Promise((_resolve, reject) => {{
        if (opts && opts.signal) {{
          opts.signal.addEventListener('abort', () => {{
            const err = new Error('The operation was aborted');
            err.name = 'AbortError';
            reject(err);
          }});
        }}
      }});
    }}
    if (url === '/api/works/2') {{
      work2Fetches += 1;
      return deferFetch(makeDetail(2, 'Work 2'));
    }}
    if (url === '/api/works/2' || (url === '/api/works/2' && opts.method === 'PATCH')) {{
      return Promise.resolve(jsonResp({{ ok: true }}));
    }}
    return Promise.resolve(jsonResp({{ ok: true }}));
  }};

  const pOpen1 = vm.openWorkDrawer(1);
  // Switch to work 2 while work 1 fetch is suspended
  const pOpen2a = vm.openWorkDrawer(2);
  // Duplicate call on work 2 with updated seek while work 2 is still loading -> must NOT fire duplicate fetch
  const pOpen2b = vm.openWorkDrawer(2, 10);
  assert.equal(abortedSignals.length, 1, 'R2-#4: work 1 fetch aborted on switch');
  assert.equal(work2Fetches, 1, 'R2-#4: duplicate same-work fetch suppressed while loading');
  assert.equal(globalThis.window.location.hash, '#work=2&t=10', 'R2-#4: updated seek synced in hash');

  deferred[0]();
  await Promise.all([pOpen1, pOpen2a, pOpen2b]);
  assert.equal(vm.drawerError.value, '', 'R2-#4: aborted work 1 does not set drawerError');
  assert.equal(vm.serverOffline.value, false, 'R2-#4: aborted work 1 does not set serverOffline');
  assert.equal(vm.drawerDetail.value.work.id, 2);
  assert.equal(vm.currentTime.value, 10, 'R2-#4: updated pendingSeek applied once single fetch resolved');

  // newTagInput conditional clear
  deferred.length = 0;
  fetchImpl = (url, opts) => {{
    if (url === '/api/works/2' && opts.method === 'PATCH') {{
      const b = JSON.parse(opts.body);
      return deferFetch({{ ok: true, work: {{ ...makeDetail(2, 'Work 2').work, summary: {{ one_sentence: 's', key_points: [], tags: b.tags }} }} }});
    }}
    return Promise.resolve(jsonResp({{ ok: true }}));
  }};
  vm.newTagInput.value = 'tag1';
  const pAdd1 = vm.addTag();
  vm.newTagInput.value = 'tag2';
  deferred[0]();
  await pAdd1;
  assert.equal(vm.newTagInput.value, 'tag2', 'R2-#4: mid-flight typing in newTagInput preserved');

  const pAdd2 = vm.addTag();
  deferred[1]();
  await pAdd2;
  assert.equal(vm.newTagInput.value, '', 'R2-#4: unchanged newTagInput cleared on success');

  // ---- Round 2 #2: worksTimer heals serverOffline even when SSE stays open and queue is idle ----
  const worksTimerObj = intervals.find((it) => it.ms === 4000);
  assert.ok(worksTimerObj, 'R2-#2: 4000ms worksTimer registered');
  const activeEs = eventSources[eventSources.length - 1];
  activeEs.readyState = FakeEventSource.OPEN;
  activeEs.emit('status', {{ waiting: 0, current: null, done: 2, failed: 0, backfilling: 0, progress: null }});
  await flushMicrotasks();
  assert.equal(vm.serverOffline.value, false);

  // Trigger HTTP 500 on /api/ask/stream while SSE remains open
  fetchImpl = async (url) => (url === '/api/ask/stream' ? jsonResp({{ message: 'err' }}, 500) : jsonResp({{ ok: true }}));
  vm.newConversation();
  vm.questionInput.value = '触发500';
  await vm.sendQuestion();
  assert.equal(vm.serverOffline.value, true, 'R2-#2: ask 500 sets serverOffline while SSE open');

  fetchImpl = async (url) => (url === '/api/works'
    ? jsonResp({{ works: [makeWork(2, 'Work 2')], queue: {{ waiting: 0, current: null, done: 1, failed: 0, backfilling: 0, progress: null }} }})
    : jsonResp({{ ok: true }}));
  worksTimerObj.fn();
  await flushMicrotasks();
  assert.equal(vm.serverOffline.value, false, 'R2-#2: worksTimer heals serverOffline when SSE stayed open');

  // ---- Round 2 #1: SSE CLOSED <-> /api/works 200 cooldown prevents tight reconnect loop ----
  fetchImpl = async (url) => (url === '/api/works'
    ? jsonResp({{ works: [makeWork(2, 'Work 2')], queue: {{ waiting: 0, current: null, done: 1, failed: 0, backfilling: 0, progress: null }} }})
    : jsonResp({{ ok: true }}));
  const esCountBeforeLoop = eventSources.length;
  const worksFetchesBeforeLoop = fetchLog.filter((f) => f.url === '/api/works').length;

  // Simulate immediate CLOSED error storm within cooldown window
  for (let i = 0; i < 5; i += 1) {{
    const curEs = eventSources[eventSources.length - 1];
    curEs.readyState = FakeEventSource.CLOSED;
    curEs.emit('error');
    await flushMicrotasks();
  }}
  const esCountAfterStorm = eventSources.length;
  const worksFetchesAfterStorm = fetchLog.filter((f) => f.url === '/api/works').length;
  assert.equal(esCountAfterStorm, esCountBeforeLoop, 'R2-#1: cooldown blocks auto EventSource reconnect storm');
  assert.ok(worksFetchesAfterStorm - worksFetchesBeforeLoop <= 1, 'R2-#1: cooldown bounds error-triggered refreshWorks');

  // Manual reconnectServer() bypasses cooldown cleanly
  await vm.reconnectServer();
  assert.equal(eventSources.length, esCountBeforeLoop + 1, 'R2-#1: manual reconnectServer bypasses cooldown');

  console.log('APP_RUNTIME_SIM_OK');
}} finally {{
  harness.runUnmounted();
}}
""",
        encoding="utf-8",
    )

    res = subprocess.run([node_exe, str(sim_runner)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, f"Runtime simulation failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
    assert "APP_RUNTIME_SIM_OK" in res.stdout


def test_annotate_runtime_error_handling_in_node(tmp_path):
    """Execute annotate.html script in Node with mocked DOM/fetch to verify #6."""
    node_exe = _find_real_node()
    assert node_exe is not None, "Real Node.js executable is required"

    ann_text = (ROOT / "videokb" / "static" / "annotate.html").read_text(encoding="utf-8")
    start = ann_text.rindex("<script>") + len("<script>")
    end = ann_text.index("</script>", start)
    script_src = ann_text[start:end]

    runner = tmp_path / "run_annotate_sim.mjs"
    runner.write_text(
        f"""
import assert from 'node:assert/strict';
import vm from 'node:vm';

const makeEl = () => ({{
  value: '',
  textContent: '',
  innerHTML: '',
  checked: false,
  classList: {{
    add() {{}},
    remove() {{}},
    toggle() {{}},
  }},
  addEventListener() {{}},
}});

const els = new Map([
  ['#q', makeEl()],
  ['#query', makeEl()],
  ['#qtype', makeEl()],
  ['#follow', makeEl()],
  ['#blind', makeEl()],
  ['#hits', makeEl()],
  ['#qlog', makeEl()],
  ['#saved', makeEl()],
  ['#progress', makeEl()],
  ['#toast', makeEl()],
  ['#goldCount', makeEl()],
  ['#goldList', makeEl()],
  ['#typeHint', makeEl()],
  ['#typeHintCross', makeEl()],
  ['#typeHintOoc', makeEl()],
]);

let fetchImpl = async () => ({{ ok: false, status: 500, async json() {{ return {{}}; }} }});
const ctx = vm.createContext({{
  console,
  setTimeout,
  clearTimeout,
  encodeURIComponent,
  confirm: () => true,
  prompt: () => null,
  document: {{
    querySelector: (s) => els.get(s) || makeEl(),
    querySelectorAll: () => [],
  }},
  fetch: (...args) => fetchImpl(...args),
}});

// Strip trailing `init();` so we control init timing cleanly
const runnable = {json.dumps(script_src)}.replace(/init\\(\\);\\s*$/, '');
vm.runInContext(runnable, ctx);

// 1) init/refresh/loadLog handle network failure without unhandled rejection
fetchImpl = async () => {{ throw new TypeError('Failed to fetch'); }};
await ctx.init();
await new Promise((r) => setTimeout(r, 20));
assert.ok(els.get('#toast').textContent.includes('无法连接到本地服务'), '#6: init offline toast');
assert.ok(els.get('#qlog').innerHTML.includes('无法连接到本地服务'), '#6: loadLog offline error');

// 2) Blind search HTTP 500 clears "原文直查中…" and displays error instead of hanging
els.get('#q').value = 'Transformer';
els.get('#blind').checked = true;
fetchImpl = async () => ({{ ok: false, status: 502, async json() {{ throw new SyntaxError('html'); }} }});
await ctx.doSearch();
assert.ok(!els.get('#hits').innerHTML.includes('原文直查中'), '#6: blind search cleared spinner');
assert.ok(els.get('#hits').innerHTML.includes('HTTP 502'), '#6: blind search shows HTTP 502 error');

// 3) Blind search network error clears "原文直查中…" and shows friendly message
fetchImpl = async () => {{ throw new TypeError('Failed to fetch'); }};
await ctx.doSearch();
assert.ok(els.get('#hits').innerHTML.includes('无法连接到本地服务'), '#6: blind search shows offline msg');

// 4) del() checks resp.ok and toasts failure without calling refresh
fetchImpl = async () => ({{ ok: false, status: 404, async json() {{ return {{ ok: false, message: '不存在' }}; }} }});
await ctx.del('q999');
assert.equal(els.get('#toast').textContent, '不存在', '#6: del 404 shows server message');

// 5) R2-#5: esc() escapes single quotes as &#39; and blind search deduplicates short queries
assert.equal(vm.runInContext("esc(\\"a'b\\\\\\"<>&\\")", ctx), 'a&#39;b&quot;&lt;&gt;&amp;', 'R2-#5: single quote escaped');
const blindUrls = [];
els.get('#q').value = 'AI';
els.get('#blind').checked = true;
fetchImpl = async (url) => {{
  blindUrls.push(String(url));
  return {{ ok: true, status: 200, async json() {{ return {{ hits: [] }}; }} }};
}};
await ctx.doSearch();
assert.deepEqual(blindUrls, ['/api/eval/textsearch?q=AI'], 'R2-#5: blind search deduplicates short terms');

console.log('ANNOTATE_RUNTIME_OK');
""",
        encoding="utf-8",
    )

    res = subprocess.run([node_exe, str(runner)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, f"annotate.html runtime test failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
    assert "ANNOTATE_RUNTIME_OK" in res.stdout
