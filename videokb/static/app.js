import {
  computed,
  createApp,
  nextTick,
  onMounted,
  onUnmounted,
  reactive,
  ref,
} from '/static/vue.esm-browser.prod.js';

const SETTING_KEYS = [
  'text_base_url', 'text_api_key', 'text_model',
  'vision_base_url', 'vision_api_key', 'vision_model',
  'embed_mode', 'embed_model', 'embed_base_url', 'embed_api_key',
  'whisper_model', 'vision_mode', 'subtitle_first', 'media_retention',
  'export_dir',
];

const STAGE_LABELS = {
  starting: '准备中',
  subtitle: '拉取字幕',
  download: '下载媒体',
  transcribe: '语音转写',
  keyframes: '提取关键帧',
  ocr: '本地OCR',
  vision: '视觉理解',
  chunk: '分块向量化',
  summarize: '生成摘要',
  done: '处理完成',
};

const BASE_WHISPER_MODELS = [
  'tiny', 'tiny.en',
  'base', 'base.en',
  'small', 'small.en',
  'medium', 'medium.en',
  'large-v1', 'large-v2', 'large-v3', 'large-v3-turbo', 'turbo',
  'distil-small.en', 'distil-medium.en', 'distil-large-v2', 'distil-large-v3',
];

const MAX_CITE_SPAN = 340;

const BADGE_MAP = {
  done: { label: '已入库', dotCls: 'bg-emerald-500', textCls: 'text-mutefg' },
  error: { label: '出错', dotCls: 'bg-danger', textCls: 'text-danger' },
  pending_link: { label: '待解析', dotCls: 'bg-amber-500', textCls: 'text-amber-700' },
  new: { label: '排队中', dotCls: 'bg-stone-400', textCls: 'text-mutefg' },
  transcribed: { label: '已转写', dotCls: 'bg-sky-500', textCls: 'text-mutefg' },
  keyed: { label: '已抽帧', dotCls: 'bg-sky-500', textCls: 'text-mutefg' },
  visioned: { label: '已识图', dotCls: 'bg-sky-500', textCls: 'text-mutefg' },
  chunked: { label: '已分块', dotCls: 'bg-sky-500', textCls: 'text-mutefg' },
  processing: { label: '处理中', dotCls: 'bg-accent motion-safe:animate-pulse', textCls: 'text-accent font-medium' },
};

function fmtT(seconds) {
  const raw = typeof seconds === 'boolean' ? 0 : Number(seconds);
  const s = Number.isFinite(raw) ? Math.max(0, Math.floor(raw)) : 0;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) {
    return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0') + ':' + String(sec).padStart(2, '0');
  }
  return String(m).padStart(2, '0') + ':' + String(sec).padStart(2, '0');
}

function isValidTimeParts(timeStr) {
  const parts = String(timeStr || '').split(':').map(Number);
  if (parts.some((n) => Number.isNaN(n) || n < 0)) return false;
  if (parts.length === 2) return parts[1] < 60;
  if (parts.length === 3) return parts[1] < 60 && parts[2] < 60;
  return false;
}

function parseTimeStr(str) {
  const parts = String(str || '').split(':').map(Number);
  if (parts.some((n) => Number.isNaN(n) || n < 0)) return 0;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return 0;
}

function buildExternalUrl(sourceRef, tSeconds) {
  const ref = String(sourceRef || '').trim();
  if (!/^https?:\/\//i.test(ref)) return '';
  try {
    const u = new URL(ref);
    const host = u.hostname.toLowerCase();
    const rawSec = typeof tSeconds === 'boolean' ? 0 : Number(tSeconds);
    const sec = Number.isFinite(rawSec) ? Math.max(0, Math.floor(rawSec)) : 0;
    const isBili = host === 'b23.tv' || host.endsWith('.b23.tv')
      || ((host === 'bilibili.com' || host.endsWith('.bilibili.com'))
          && /\/(?:video\/|BV[\w]+|av\d+)/i.test(u.pathname));
    if (isBili) {
      u.searchParams.set('t', String(sec));
      return u.toString();
    }
    const isYt = host === 'youtu.be' || host.endsWith('.youtu.be')
      || host === 'youtube.com' || host.endsWith('.youtube.com');
    if (isYt) {
      u.searchParams.set('t', `${sec}s`);
      return u.toString();
    }
    return ref;
  } catch {
    return '';
  }
}

function matchCandidateWork(citeTitle, tSeconds, hits, cards, worksList) {
  const candidates = [];
  for (const h of (hits || [])) {
    candidates.push({ work_id: h.work_id, title: String(h.title || ''), t: Number(h.start_s || 0) });
  }
  for (const c of (cards || [])) {
    candidates.push({ work_id: c.work_id, title: String(c.title || ''), t: Number(c.t_s || 0) });
  }

  const target = String(citeTitle || '').trim();
  if (!target) {
    if (!candidates.length) return { workId: null, title: '' };
    let best = candidates[0];
    let bestDiff = Math.abs(best.t - tSeconds);
    for (const cand of candidates) {
      const diff = Math.abs(cand.t - tSeconds);
      if (diff < bestDiff) {
        best = cand;
        bestDiff = diff;
      }
    }
    return { workId: best.work_id, title: best.title };
  }

  const pickBest = (list) => {
    if (!list.length) return null;
    let best = list[0];
    let bestDiff = Math.abs(best.t - tSeconds);
    for (const item of list) {
      const diff = Math.abs(item.t - tSeconds);
      if (diff < bestDiff) {
        best = item;
        bestDiff = diff;
      }
    }
    return best;
  };

  const exact = pickBest(candidates.filter((c) => c.title.trim() === target));
  if (exact) return { workId: exact.work_id, title: exact.title };

  const normWorks = (worksList || [])
    .map((w) => ({ id: w.id, title: String(w.title || '').trim() }))
    .filter((w) => w.title);

  const exactW = normWorks.find((w) => w.title === target);
  if (exactW) return { workId: exactW.id, title: exactW.title };

  const prefix = pickBest(candidates.filter(
    (c) => c.title && (c.title.trim().startsWith(target) || target.startsWith(c.title.trim())),
  ));
  if (prefix) return { workId: prefix.work_id, title: prefix.title };

  const incl = pickBest(candidates.filter(
    (c) => c.title && (c.title.trim().includes(target) || target.includes(c.title.trim())),
  ));
  if (incl) return { workId: incl.work_id, title: incl.title };

  const prefixW = normWorks.find((w) => w.title.startsWith(target) || target.startsWith(w.title));
  if (prefixW) return { workId: prefixW.id, title: prefixW.title };

  const inclW = normWorks.find((w) => w.title.includes(target) || target.includes(w.title));
  if (inclW) return { workId: inclW.id, title: inclW.title };

  return { workId: null, title: target };
}

function matchKnownTitleAt(text, pos, knownTitles, knownFirstChars) {
  if (text[pos] !== '[' || pos + 2 >= text.length) return null;
  if (!knownTitles.length || !knownFirstChars.has(text[pos + 1])) return null;
  const quickClose = text.indexOf(']', pos + 1);
  if (quickClose === -1 || quickClose - pos > MAX_CITE_SPAN) return null;
  for (const title of knownTitles) {
    if (!title || !text.startsWith(title, pos + 1)) continue;
    const afterOffset = pos + 1 + title.length;
    const tail = text.slice(afterOffset, Math.min(text.length, afterOffset + 24));
    const tm = tail.match(/^[ \t]+(\d{1,3}:\d{2}(?::\d{2})?)\]/);
    if (tm && isValidTimeParts(tm[1])) {
      return { title, timeStr: tm[1], endPos: afterOffset + tm[0].length };
    }
  }
  return null;
}

function buildBracketPairs(text) {
  const closeMap = new Int32Array(text.length);
  closeMap.fill(-1);
  const stack = [];
  for (let idx = 0; idx < text.length; idx += 1) {
    const ch = text[idx];
    if (ch === '\n' || ch === '\r') {
      stack.length = 0;
    } else if (ch === '[') {
      stack.push(idx);
    } else if (ch === ']') {
      if (stack.length > 0) {
        const openIdx = stack.pop();
        if (idx - openIdx <= MAX_CITE_SPAN) {
          closeMap[openIdx] = idx;
        }
      }
    }
  }
  return closeMap;
}

function parseAnswerSegments(answerText, hits, cards, worksList = []) {
  const text = String(answerText || '');
  if (!text) return [];

  const titleSet = new Set();
  for (const h of (hits || [])) {
    if (h && h.title) titleSet.add(String(h.title).trim());
  }
  for (const c of (cards || [])) {
    if (c && c.title) titleSet.add(String(c.title).trim());
  }
  for (const w of (worksList || [])) {
    if (w && w.title) titleSet.add(String(w.title).trim());
  }
  const knownTitles = Array.from(titleSet)
    .filter(Boolean)
    .sort((a, b) => b.length - a.length);
  const knownFirstChars = new Set(knownTitles.map((t) => t[0]));
  const closeMap = buildBracketPairs(text);

  const out = [];
  let textStart = 0;
  let i = 0;

  const pushText = (endIdx) => {
    if (endIdx > textStart) {
      const chunk = text.slice(textStart, endIdx);
      if (out.length && out[out.length - 1].type === 'text') {
        out[out.length - 1].text += chunk;
      } else {
        out.push({ type: 'text', text: chunk });
      }
    }
  };

  while (i < text.length) {
    if (text[i] !== '[') {
      i += 1;
      continue;
    }

    let citeTitle = '';
    let timeStr = '';
    let endPos = -1;

    const knownMatch = matchKnownTitleAt(text, i, knownTitles, knownFirstChars);
    if (knownMatch) {
      citeTitle = knownMatch.title;
      timeStr = knownMatch.timeStr;
      endPos = knownMatch.endPos;
    } else {
      const closePos = closeMap[i];
      if (closePos > i) {
        const inner = text.slice(i + 1, closePos);
        const mTitleTime = inner.match(/^(.+?)[ \t]+(\d{1,3}:\d{2}(?::\d{2})?)$/);
        const mOnlyTime = inner.match(/^(\d{1,3}:\d{2}(?::\d{2})?)$/);
        if (mTitleTime && isValidTimeParts(mTitleTime[2])) {
          citeTitle = mTitleTime[1].trim();
          timeStr = mTitleTime[2];
          endPos = closePos + 1;
        } else if (mOnlyTime && isValidTimeParts(mOnlyTime[1])) {
          citeTitle = '';
          timeStr = mOnlyTime[1];
          endPos = closePos + 1;
        }
      }
    }

    if (endPos > i) {
      pushText(i);
      const t_s = parseTimeStr(timeStr);
      const matched = matchCandidateWork(citeTitle, t_s, hits, cards, worksList);
      out.push({
        type: 'cite',
        label: text.slice(i, endPos),
        title: matched.title || citeTitle,
        t_s,
        workId: matched.workId,
      });
      i = endPos;
      textStart = endPos;
    } else {
      i += 1;
    }
  }

  pushText(text.length);
  return out;
}

function selectPairedHistory(messages, maxMessages = 6) {
  const list = Array.isArray(messages) ? messages : [];
  const valid = [];
  for (let i = 0; i < list.length - 1; i += 1) {
    const u = list[i];
    const a = list[i + 1];
    if (
      u && u.role === 'user' && !u.failed && u.answer
      && a && a.role === 'assistant' && !a.streaming && !a.error && !a.aborted && a.answer
    ) {
      valid.push({ role: 'user', content: u.answer });
      valid.push({ role: 'assistant', content: a.answer });
      i += 1;
    }
  }
  return valid.slice(-maxMessages);
}

function parseHashTarget(hashStr) {
  const raw = String(hashStr || '').trim();
  if (!raw) return null;
  const query = raw.startsWith('#') ? raw.slice(1) : raw;
  if (!query || !query.includes('work=')) return null;
  let params;
  try {
    params = new URLSearchParams(query);
  } catch {
    return null;
  }
  const workVals = params.getAll('work');
  if (workVals.length !== 1 || !/^[1-9]\d*$/.test(workVals[0])) return null;
  const workId = Number(workVals[0]);
  if (!Number.isSafeInteger(workId) || workId <= 0) return null;

  const tVals = params.getAll('t');
  if (tVals.length > 1) return null;
  let t_s = 0;
  if (tVals.length === 1 && tVals[0] !== '') {
    if (!/^\d+(?:\.\d+)?$/.test(tVals[0])) return null;
    const parsedT = Number(tVals[0]);
    if (!Number.isFinite(parsedT) || parsedT < 0) return null;
    t_s = parsedT;
  }
  return { workId, t_s };
}

function buildWorkHash(workId, seekSeconds = null) {
  const rawId = typeof workId === 'boolean' ? Number.NaN : Number(workId);
  if (!Number.isSafeInteger(rawId) || rawId <= 0) return '';
  if (seekSeconds == null || typeof seekSeconds === 'boolean') {
    return `#work=${rawId}`;
  }
  const rawSec = Number(seekSeconds);
  if (!Number.isFinite(rawSec) || rawSec <= 0) {
    return `#work=${rawId}`;
  }
  const floorSec = Math.floor(rawSec);
  if (floorSec <= 0) {
    return `#work=${rawId}`;
  }
  return `#work=${rawId}&t=${floorSec}`;
}

function isNetworkRequestError(err) {
  if (!err) return false;
  const msg = typeof err === 'string'
    ? err
    : String((err && err.message) || err || '');
  return /failed to fetch|networkerror|network error|load failed|fetch failed|network request failed|err_connection_refused|econnrefused|err_network|\bterminated\b/i.test(msg);
}

function formatRequestError(err, fallback = '请求失败', hostPort = '') {
  const baseFallback = String(fallback || '').trim() || '请求失败';
  if (isNetworkRequestError(err)) {
    const hostSuffix = hostPort ? `（${hostPort}）` : '';
    const offlineMsg = `无法连接到本地服务${hostSuffix}，请确认 VideoKB 后端正在运行`;
    return fallback ? `${baseFallback}：${offlineMsg}` : offlineMsg;
  }
  let msg = '';
  if (typeof err === 'string') {
    msg = err.trim();
  } else if (err && typeof err.message === 'string') {
    msg = err.message.trim();
  } else if (err != null) {
    msg = String(err).trim();
  }
  if (!msg || msg === '[object Object]') {
    return baseFallback;
  }
  if (!fallback) return msg;
  if (msg === baseFallback || msg.startsWith(`${baseFallback}：`)) {
    return msg;
  }
  return `${baseFallback}：${msg}`;
}

async function safeJson(resp) {
  if (!resp || typeof resp.json !== 'function') return {};
  try {
    const data = await resp.json();
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

export {
  buildExternalUrl,
  buildWorkHash,
  formatRequestError,
  isNetworkRequestError,
  matchCandidateWork,
  parseAnswerSegments,
  parseHashTarget,
  parseTimeStr,
  safeJson,
  selectPairedHistory,
};

if (typeof document !== 'undefined') {
  createApp({
    setup() {
      const hostPort = window.location.host || '127.0.0.1:8765';
      const initialLoaded = ref(false);
      const serverOffline = ref(false);
      const reconnecting = ref(false);
      let worksHealthy = true;
      let needsWorksSync = false;

      function markBackendHealthyIfWorksOk() {
        if (worksHealthy) {
          serverOffline.value = false;
        }
      }

      function markBackendOffline() {
        worksHealthy = false;
        needsWorksSync = true;
        serverOffline.value = true;
      }

      const works = ref([]);
      const queue = ref({ waiting: 0, current: null, done: 0, failed: 0, backfilling: 0 });

      const textConfigured = ref(false);
      const visionConfigured = ref(false);
      const defaultExportDir = ref('data/export');
      const envOverridden = ref([]);
      const isModelConfigured = computed(() => textConfigured.value || visionConfigured.value);

      const toastMsg = ref('');
      let toastTimer = null;
      const toast = (msg) => {
        toastMsg.value = msg;
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => { toastMsg.value = ''; }, 4000);
      };

      const padId = (id) => (id == null ? '0000' : String(id).padStart(4, '0'));
      const badgeInfo = (status, running) => {
        const key = running ? 'processing' : status;
        return BADGE_MAP[key] || { label: String(status || ''), dotCls: 'bg-stone-400', textCls: 'text-mutefg' };
      };

      const stats = computed(() => {
        const list = works.value;
        return {
          works: list.length,
          chunks: list.reduce((a, w) => a + (w.chunks || 0), 0),
          notes: list.reduce((a, w) => a + (w.notes || 0), 0),
          keyframes: list.reduce((a, w) => a + (w.keyframes || 0), 0),
          done: list.filter((w) => w.status === 'done').length,
          error: list.filter((w) => w.status === 'error').length,
        };
      });

      // ---- 知识库筛选 / 排序 / 勾选 ----
      const workSearch = ref('');
      const workTagFilter = ref('');
      const workStatusFilter = ref('all');
      const workSort = ref('newest');
      const selectedWorkIds = ref([]);

      const allTags = computed(() => {
        const counts = new Map();
        for (const w of works.value) {
          for (const t of (w.tags || [])) {
            counts.set(t, (counts.get(t) || 0) + 1);
          }
        }
        return Array.from(counts.entries())
          .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
          .map(([tag, count]) => ({ tag, count }));
      });

      const filteredWorks = computed(() => {
        const q = workSearch.value.trim().toLowerCase();
        const tag = workTagFilter.value;
        const st = workStatusFilter.value;
        let list = works.value.filter((w) => {
          if (tag && !(w.tags || []).includes(tag)) return false;
          if (st === 'done' && w.status !== 'done') return false;
          if (st === 'error' && w.status !== 'error') return false;
          if (st === 'pending_link' && w.status !== 'pending_link') return false;
          if (st === 'processing' && !['new', 'transcribed', 'keyed', 'visioned', 'chunked'].includes(w.status) && queue.value.current !== w.id) {
            return false;
          }
          if (q) {
            const hay = [
              String(w.id),
              padId(w.id),
              w.title || '',
              w.one_sentence || '',
              ...(w.tags || []),
            ].join('\n').toLowerCase();
            if (!hay.includes(q)) return false;
          }
          return true;
        });
        if (workSort.value === 'duration') {
          list = [...list].sort((a, b) => (b.duration_s || 0) - (a.duration_s || 0));
        } else if (workSort.value === 'chunks') {
          list = [...list].sort((a, b) => (b.chunks || 0) - (a.chunks || 0));
        } else {
          list = [...list].sort((a, b) => b.id - a.id);
        }
        return list;
      });

      const allVisibleSelected = computed(() => {
        if (!filteredWorks.value.length) return false;
        const sel = new Set(selectedWorkIds.value);
        return filteredWorks.value.every((w) => sel.has(w.id));
      });

      const toggleSelectAllVisible = () => {
        const visibleIds = filteredWorks.value.map((w) => w.id);
        if (allVisibleSelected.value) {
          const drop = new Set(visibleIds);
          selectedWorkIds.value = selectedWorkIds.value.filter((id) => !drop.has(id));
        } else {
          const merged = new Set([...selectedWorkIds.value, ...visibleIds]);
          selectedWorkIds.value = Array.from(merged);
        }
      };

      const toggleWorkSelected = (id) => {
        if (selectedWorkIds.value.includes(id)) {
          selectedWorkIds.value = selectedWorkIds.value.filter((x) => x !== id);
        } else {
          selectedWorkIds.value = [...selectedWorkIds.value, id];
        }
      };

      // ---- 收录 ----
      const linksText = ref('');
      const submittingLinks = ref(false);
      const processingInbox = ref(false);
      const uploadInputRef = ref(null);
      const dragOver = ref(false);
      const uploadingFiles = ref(false);
      const uploadStatusText = ref('');

      function formatBytes(bytes) {
        const b = Number(bytes) || 0;
        if (b < 1024) return `${b} B`;
        if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
        if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
        return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
      }

      function triggerFileUpload() {
        if (uploadInputRef.value) {
          uploadInputRef.value.value = '';
          uploadInputRef.value.click();
        }
      }

      async function uploadMediaFiles(fileList) {
        const files = Array.from(fileList || []).filter(Boolean);
        if (!files.length || uploadingFiles.value) return;
        uploadingFiles.value = true;
        uploadStatusText.value = `正在上传 ${files.length} 个文件…`;
        const fd = new FormData();
        for (const f of files) {
          fd.append('files', f);
        }
        try {
          const resp = await fetch('/api/upload', { method: 'POST', body: fd });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            const msg = `上传完成：入队 ${r.queued} 个${r.skipped ? `，去重跳过 ${r.skipped} 个` : ''}`;
            uploadStatusText.value = msg;
            toast(msg);
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            const errMsg = r.message || `上传失败 (HTTP ${resp.status})`;
            uploadStatusText.value = errMsg;
            toast(errMsg);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          const errMsg = formatRequestError(e, '上传失败', hostPort);
          uploadStatusText.value = errMsg;
          toast(errMsg);
        } finally {
          uploadingFiles.value = false;
          refreshWorks();
        }
      }

      function onFileInputChange(ev) {
        const list = ev?.target?.files;
        if (list && list.length) {
          uploadMediaFiles(list);
        }
      }

      function onFileDrop(ev) {
        dragOver.value = false;
        const list = ev?.dataTransfer?.files;
        if (list && list.length) {
          uploadMediaFiles(list);
        }
      }

      async function submitLinks() {
        const text = linksText.value.trim();
        if (!text) return toast('先粘贴链接');
        submittingLinks.value = true;
        try {
          const resp = await fetch('/api/submit', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
          });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            toast(`已收录：自动处理 ${r.queued} 件，抖音待解析 ${r.douyin} 件`);
            linksText.value = '';
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `提交失败 (HTTP ${resp.status})`);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '提交失败', hostPort));
        } finally {
          submittingLinks.value = false;
          refreshWorks();
        }
      }

      async function processInbox() {
        processingInbox.value = true;
        try {
          const resp = await fetch('/api/process-inbox', { method: 'POST' });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            toast(r.message || `已排队 ${r.queued ?? 0} 件`);
            refreshWorks();
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `编目 inbox 失败 (HTTP ${resp.status})`);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '编目 inbox 失败', hostPort));
        } finally {
          processingInbox.value = false;
        }
      }

      // ---- 对话式流式问答 ----
      const questionInput = ref('');
      const scopeMode = ref('all');
      const scopeTags = ref([]);
      const chatMessages = ref([]);
      const isStreaming = ref(false);
      const chatScrollRef = ref(null);
      let streamController = null;
      let msgSeq = 1;

      const historyOpen = ref(false);
      const queryHistory = ref([]);
      const historyLoading = ref(false);

      const activeScopePlaceholder = computed(() => {
        if (scopeMode.value === 'tags' && scopeTags.value.length) {
          return `在标签 [${scopeTags.value.join(', ')}] 内提问，支持连续追问…`;
        }
        if (scopeMode.value === 'selected' && selectedWorkIds.value.length) {
          return `在已勾选的 ${selectedWorkIds.value.length} 个视频内提问，支持连续追问…`;
        }
        return '向知识库提问，支持连续追问…';
      });

      const toggleScopeTag = (tag) => {
        if (scopeTags.value.includes(tag)) {
          scopeTags.value = scopeTags.value.filter((t) => t !== tag);
        } else {
          scopeTags.value = [...scopeTags.value, tag];
        }
      };

      const evidenceLabel = (ev) => ({ asr: '语音', ocr: '画面文字', visual: '画面' }[ev] || ev);
      const evidenceClass = (ev) => {
        if (ev === 'asr') return 'bg-accentsoft text-accent';
        if (ev === 'ocr') return 'bg-amber-50 text-amber-800 border border-amber-200/70';
        if (ev === 'visual') return 'bg-emerald-50 text-emerald-700 border border-emerald-200/70';
        return 'bg-canvas text-mutefg border border-line';
      };

      const scrollChatBottom = () => {
        nextTick(() => {
          if (chatScrollRef.value) {
            chatScrollRef.value.scrollTop = chatScrollRef.value.scrollHeight;
          }
        });
      };

      function newConversation() {
        if (streamController) {
          streamController.abort();
          streamController = null;
        }
        isStreaming.value = false;
        chatMessages.value = [];
      }

      async function loadQueryHistory() {
        historyLoading.value = true;
        try {
          const resp = await fetch('/api/queries?limit=30');
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            queryHistory.value = r.queries || [];
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `载入历史记录失败 (HTTP ${resp.status})`);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '载入历史记录失败', hostPort));
        } finally {
          historyLoading.value = false;
        }
      }

      function toggleHistoryPanel() {
        historyOpen.value = !historyOpen.value;
        if (historyOpen.value) {
          loadQueryHistory();
        }
      }

      function loadHistoryItem(item) {
        newConversation();
        chatMessages.value = [
          { id: msgSeq++, role: 'user', answer: item.question, failed: false },
          {
            id: msgSeq++,
            role: 'assistant',
            answer: item.answer || '',
            cards: [],
            hits: [],
            weakHit: false,
            mode: 'history',
            streaming: false,
            error: '',
            aborted: false,
            queryId: item.id,
          },
        ];
        historyOpen.value = false;
        scrollChatBottom();
      }

      async function deleteHistoryItem(id) {
        try {
          const resp = await fetch(`/api/queries/${id}`, { method: 'DELETE' });
          if (!resp.ok) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            const r = await safeJson(resp);
            toast(r.message || `删除提问记录失败 (HTTP ${resp.status})`);
            return;
          }
          markBackendHealthyIfWorksOk();
          queryHistory.value = queryHistory.value.filter((q) => q.id !== id);
          toast('已删除提问记录');
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '删除提问记录失败', hostPort));
        }
      }

      function parseMsgAnswerSegments(answerText, hits, cards) {
        return parseAnswerSegments(answerText, hits, cards, works.value);
      }

      function jumpToCitation(seg, msg) {
        if (seg.workId) {
          openWorkDrawer(seg.workId, seg.t_s);
        } else if (msg.hits && msg.hits.length) {
          openWorkDrawer(msg.hits[0].work_id, seg.t_s);
        } else {
          toast('未找到对应的库内视频');
        }
      }

      async function sendQuestion() {
        const q = questionInput.value.trim();
        if (!q || isStreaming.value) return;

        if (scopeMode.value === 'selected' && !selectedWorkIds.value.length) {
          return toast('请先在知识库勾选至少一个视频');
        }
        if (scopeMode.value === 'tags' && !scopeTags.value.length) {
          return toast('请先选择至少一个标签');
        }

        const historyPayload = selectPairedHistory(chatMessages.value);
        const payload = {
          question: q,
          work_ids: scopeMode.value === 'selected' ? [...selectedWorkIds.value] : null,
          tags: scopeMode.value === 'tags' ? [...scopeTags.value] : null,
          history: historyPayload.length ? historyPayload : null,
        };

        chatMessages.value.push({ id: msgSeq++, role: 'user', answer: q, failed: false });
        const userMsg = chatMessages.value[chatMessages.value.length - 1];
        chatMessages.value.push({
          id: msgSeq++,
          role: 'assistant',
          answer: '',
          cards: [],
          hits: [],
          weakHit: false,
          mode: '',
          streaming: true,
          error: '',
          aborted: false,
          queryId: null,
        });
        const targetMsg = chatMessages.value[chatMessages.value.length - 1];
        questionInput.value = '';
        isStreaming.value = true;
        scrollChatBottom();

        const localController = new AbortController();
        streamController = localController;
        let sawDone = false;

        const processSseFrame = (frame) => {
          if (localController.signal.aborted || !frame.trim()) return;
          let eventName = 'message';
          const dataLines = [];
          for (const rawLine of frame.split(/\r?\n/)) {
            if (rawLine.startsWith('event:')) {
              eventName = rawLine.slice(6).trim();
            } else if (rawLine.startsWith('data:')) {
              dataLines.push(rawLine.slice(5).trimStart());
            }
          }
          if (!dataLines.length) return;
          let data;
          try {
            data = JSON.parse(dataLines.join('\n'));
          } catch {
            return;
          }
          if (eventName === 'context') {
            targetMsg.cards = data.cards || [];
            targetMsg.hits = data.hits || [];
            targetMsg.weakHit = Boolean(data.weak_hit);
            targetMsg.mode = data.mode || '';
            scrollChatBottom();
          } else if (eventName === 'delta') {
            targetMsg.answer += data.text || '';
            scrollChatBottom();
          } else if (eventName === 'done') {
            sawDone = true;
            targetMsg.queryId = data.query_id ?? null;
            if (typeof data.answer === 'string' && data.answer) {
              targetMsg.answer = data.answer;
            }
            targetMsg.weakHit = Boolean(data.weak_hit);
            targetMsg.mode = data.mode || targetMsg.mode;
            targetMsg.streaming = false;
            if (!targetMsg.answer) {
              userMsg.failed = true;
            }
            scrollChatBottom();
          } else if (eventName === 'error') {
            targetMsg.error = data.message || '流式问答出错';
            targetMsg.streaming = false;
            userMsg.failed = true;
          }
        };

        try {
          const resp = await fetch('/api/ask/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: localController.signal,
          });
          if (!resp.ok) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            const errData = await safeJson(resp);
            throw new Error(errData.message || `HTTP ${resp.status}`);
          }
          if (!resp.body) {
            throw new Error('响应流为空');
          }
          markBackendHealthyIfWorksOk();
          const reader = resp.body.getReader();
          const decoder = new TextDecoder('utf-8');
          let buffer = '';
          while (true) {
            const { value, done } = await reader.read();
            if (value) {
              buffer += decoder.decode(value, { stream: !done });
              const frames = buffer.split(/\r?\n\r?\n/);
              buffer = frames.pop() || '';
              for (const frame of frames) {
                processSseFrame(frame);
              }
            }
            if (done) {
              if (buffer.trim()) {
                processSseFrame(buffer);
              }
              break;
            }
          }
          if (!localController.signal.aborted && !sawDone && !targetMsg.error) {
            userMsg.failed = true;
            targetMsg.error = '流式回答意外中断，结果可能不完整，请重试。';
          } else if (!targetMsg.answer && !targetMsg.error) {
            userMsg.failed = true;
          }
        } catch (e) {
          userMsg.failed = true;
          if (e && e.name === 'AbortError') {
            targetMsg.aborted = true;
          } else {
            if (isNetworkRequestError(e)) markBackendOffline();
            targetMsg.error = formatRequestError(e, '问讯失败', hostPort);
          }
        } finally {
          targetMsg.streaming = false;
          if (streamController === localController) {
            isStreaming.value = false;
            streamController = null;
          }
          if (historyOpen.value) {
            loadQueryHistory();
          }
        }
      }

      // ---- 知识库管理操作 ----
      async function retryWork(id) {
        try {
          const resp = await fetch(`/api/retry/${id}`, { method: 'POST' });
          const r = await safeJson(resp);
          if (!resp.ok || r.ok === false) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `重试失败 (HTTP ${resp.status})`);
            return;
          }
          markBackendHealthyIfWorksOk();
          toast('已重新排队');
          refreshWorks();
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '重试失败', hostPort));
        }
      }

      async function deleteWork(id) {
        if (!confirm('确定删除该条目？sources/ 内由本工具下载的源文件会一并清除。')) return;
        try {
          const resp = await fetch(`/api/delete/${id}`, { method: 'POST' });
          const r = await safeJson(resp);
          if (!resp.ok || r.ok === false) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `删除失败 (HTTP ${resp.status})`);
            return;
          }
          markBackendHealthyIfWorksOk();
          selectedWorkIds.value = selectedWorkIds.value.filter((x) => x !== id);
          if (drawerOpen.value && drawerWorkId.value === id) {
            closeDrawer();
          }
          toast('已删除');
          refreshWorks();
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '删除失败', hostPort));
        }
      }

      const exportOpen = ref(false);
      const exportingObsidian = ref(false);
      const exportResult = ref(null);
      const exportForm = reactive({
        out: '',
        link_mode: 'external',
        incremental: true,
        generate_moc: true,
      });

      function openExportModal() {
        exportForm.out = localStorage.getItem('vkExportDir') || defaultExportDir.value || '';
        exportResult.value = null;
        exportOpen.value = true;
      }

      function closeExportModal() {
        exportOpen.value = false;
      }

      async function runExportObsidian() {
        if (exportingObsidian.value) return;
        const out = String(exportForm.out || '').trim();
        if (!out) return toast('请先填写 Obsidian 导出目录');
        localStorage.setItem('vkExportDir', out);
        exportingObsidian.value = true;
        exportResult.value = null;
        try {
          const origin = window.location && /^https?:\/\//i.test(window.location.origin || '')
            ? window.location.origin
            : 'http://127.0.0.1:8765';
          const payload = {
            out,
            link_mode: exportForm.link_mode,
            incremental: Boolean(exportForm.incremental),
            generate_moc: Boolean(exportForm.generate_moc),
          };
          if (exportForm.link_mode === 'local') {
            payload.local_base_url = origin;
          }
          const resp = await fetch('/api/export', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            exportResult.value = {
              ok: true,
              written: r.written ?? r.count ?? 0,
              skipped: r.skipped ?? 0,
              moc_count: r.moc_count ?? 0,
              count: r.count ?? 0,
              out: r.out || out,
            };
            toast(`导出完成：新增/更新 ${exportResult.value.written} 篇、跳过未变更 ${exportResult.value.skipped} 篇、MOC ${exportResult.value.moc_count} 份`);
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            const msg = r.message || `导出失败 (HTTP ${resp.status})`;
            exportResult.value = { ok: false, message: msg };
            toast(msg);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          const msg = formatRequestError(e, '导出失败', hostPort);
          exportResult.value = { ok: false, message: msg };
          toast(msg);
        } finally {
          exportingObsidian.value = false;
        }
      }

      // ---- 视频详情抽屉 ----
      const drawerOpen = ref(false);
      const drawerLoading = ref(false);
      const drawerError = ref('');
      const drawerWorkId = ref(null);
      const drawerDetail = ref(null);
      const drawerTab = ref('notes');
      let drawerReqSeq = 0;
      let drawerAbortController = null;

      const drawerTitle = computed(() => {
        if (drawerDetail.value && drawerDetail.value.work) {
          return drawerDetail.value.work.title || '（未命名）';
        }
        if (drawerLoading.value) {
          return '载入中…';
        }
        const cached = works.value.find((w) => w.id === drawerWorkId.value);
        return (cached && cached.title) ? cached.title : '加载失败';
      });

      const videoRef = ref(null);
      const currentTime = ref(0);
      const pendingSeek = ref(null);
      const videoLoadFailed = ref(false);
      const forceFallbackView = ref(false);

      const editingTitle = ref(false);
      const titleDraft = ref('');
      const savingTitle = ref(false);
      const newTagInput = ref('');
      const savingTags = ref(false);

      const showNewNoteForm = ref(false);
      const newNoteForm = reactive({ t_s: 0, point: '', detail: '' });
      const savingNewNote = ref(false);

      const editingNoteId = ref(null);
      const editNoteForm = reactive({ t_s: 0, point: '', detail: '' });
      const savingEditNote = ref(false);

      const transcriptFilter = ref('');

      const nearestKeyframe = computed(() => {
        const kfs = drawerDetail.value?.keyframes || [];
        if (!kfs.length) return null;
        const withUrl = kfs.filter((k) => Boolean(k.url));
        const pool = withUrl.length ? withUrl : kfs;
        let best = pool[0];
        let bestDiff = Math.abs((best.t_s || 0) - currentTime.value);
        for (const k of pool) {
          const diff = Math.abs((k.t_s || 0) - currentTime.value);
          if (diff < bestDiff) {
            best = k;
            bestDiff = diff;
          }
        }
        return best;
      });

      const drawerExternalJumpUrl = computed(() => {
        const refUrl = drawerDetail.value?.work?.source_ref;
        return buildExternalUrl(refUrl, currentTime.value);
      });

      const filteredSegments = computed(() => {
        const segs = drawerDetail.value?.segments || [];
        const kw = transcriptFilter.value.trim().toLowerCase();
        if (!kw) return segs;
        return segs.filter((s) => String(s.text || '').toLowerCase().includes(kw));
      });

      const activeSegmentIdx = computed(() => {
        const segs = drawerDetail.value?.segments || [];
        const t = currentTime.value;
        for (const s of segs) {
          if (t >= s.start_s && t <= s.end_s) return s.idx;
        }
        return -1;
      });

      const activeNoteId = computed(() => {
        const notes = drawerDetail.value?.notes || [];
        if (!notes.length) return null;
        let best = null;
        let bestDiff = 16;
        for (const n of notes) {
          const diff = Math.abs((n.t_s || 0) - currentTime.value);
          if (diff < bestDiff) {
            best = n.id;
            bestDiff = diff;
          }
        }
        return best;
      });

      function highlightTokens(text, query) {
        const raw = String(text || '');
        const kw = String(query || '').trim();
        if (!kw) return [{ text: raw, match: false }];
        const lowerRaw = raw.toLowerCase();
        const lowerKw = kw.toLowerCase();
        const tokens = [];
        let pos = 0;
        while (pos < raw.length) {
          const hitIdx = lowerRaw.indexOf(lowerKw, pos);
          if (hitIdx === -1) {
            tokens.push({ text: raw.slice(pos), match: false });
            break;
          }
          if (hitIdx > pos) {
            tokens.push({ text: raw.slice(pos, hitIdx), match: false });
          }
          tokens.push({ text: raw.slice(hitIdx, hitIdx + kw.length), match: true });
          pos = hitIdx + kw.length;
        }
        return tokens;
      }

      function applySeekToVideo(t) {
        const sec = Math.max(0, Number(t) || 0);
        currentTime.value = sec;
        const vid = videoRef.value;
        if (!vid || !drawerDetail.value?.work?.has_local_media || videoLoadFailed.value || forceFallbackView.value) {
          return;
        }
        if (vid.readyState >= 1) {
          vid.currentTime = sec;
          vid.play().catch(() => {});
        } else {
          pendingSeek.value = sec;
        }
      }

      function syncWorkUrlHash(workId, seekSeconds = null) {
        const hash = buildWorkHash(workId, seekSeconds);
        if (!hash) return;
        try {
          if (window.location.hash !== hash) {
            window.history.replaceState(
              null,
              '',
              window.location.pathname + window.location.search + hash,
            );
          }
        } catch {}
      }

      function seekTo(t) {
        applySeekToVideo(t);
        if (drawerOpen.value && drawerWorkId.value != null) {
          syncWorkUrlHash(drawerWorkId.value, Math.max(0, Number(t) || 0));
        }
      }

      function retryLocalPlayback() {
        pendingSeek.value = Math.max(0, Number(currentTime.value) || 0);
        videoLoadFailed.value = false;
        forceFallbackView.value = false;
        nextTick(() => {
          if (pendingSeek.value != null && videoRef.value && videoRef.value.readyState >= 1) {
            applySeekToVideo(pendingSeek.value);
          }
        });
      }

      function onVideoLoadedMetadata() {
        if (pendingSeek.value != null && videoRef.value) {
          const sec = pendingSeek.value;
          pendingSeek.value = null;
          videoRef.value.currentTime = sec;
          currentTime.value = sec;
          videoRef.value.play().catch(() => {});
        }
      }

      function onVideoTimeUpdate() {
        if (videoRef.value) {
          currentTime.value = videoRef.value.currentTime || 0;
        }
      }

      function onVideoError() {
        videoLoadFailed.value = true;
      }

      async function openWorkDrawer(workId, seekSeconds = null) {
        if (!workId || Number(workId) <= 0) return;
        const targetSeek = seekSeconds !== null ? Math.max(0, Number(seekSeconds) || 0) : null;
        if (drawerOpen.value && drawerWorkId.value === workId && !drawerLoading.value && drawerDetail.value) {
          if (targetSeek !== null) {
            seekTo(targetSeek);
          } else {
            syncWorkUrlHash(workId, currentTime.value);
          }
          return;
        }
        if (drawerOpen.value && drawerWorkId.value === workId && drawerLoading.value) {
          if (targetSeek !== null && targetSeek !== pendingSeek.value) {
            pendingSeek.value = targetSeek;
            currentTime.value = targetSeek;
            syncWorkUrlHash(workId, targetSeek);
          } else {
            syncWorkUrlHash(workId, pendingSeek.value);
          }
          return;
        }

        if (drawerAbortController) {
          drawerAbortController.abort();
          drawerAbortController = null;
        }
        const localAbort = new AbortController();
        drawerAbortController = localAbort;
        const reqId = ++drawerReqSeq;
        drawerOpen.value = true;
        drawerWorkId.value = workId;
        drawerLoading.value = true;
        drawerError.value = '';
        drawerDetail.value = null;
        drawerTab.value = 'notes';
        editingTitle.value = false;
        savingTitle.value = false;
        newTagInput.value = '';
        savingTags.value = false;
        showNewNoteForm.value = false;
        savingNewNote.value = false;
        editingNoteId.value = null;
        savingEditNote.value = false;
        transcriptFilter.value = '';
        videoLoadFailed.value = false;
        forceFallbackView.value = false;
        pendingSeek.value = targetSeek;
        currentTime.value = targetSeek ?? 0;
        syncWorkUrlHash(workId, targetSeek);

        try {
          const resp = await fetch(`/api/works/${workId}`, { signal: localAbort.signal });
          const data = await safeJson(resp);
          if (reqId !== drawerReqSeq || !drawerOpen.value) {
            return;
          }
          if (!resp.ok || !data || !data.work) {
            if (resp.status >= 500 || (resp.ok && (!data || !data.work))) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            drawerError.value = (data && data.message) || `加载视频详情失败 (HTTP ${resp.status})`;
            drawerLoading.value = false;
            return;
          }
          markBackendHealthyIfWorksOk();
          drawerDetail.value = data;
          drawerLoading.value = false;
          if (!worksHealthy) refreshWorks();
          await nextTick();
          if (reqId === drawerReqSeq && drawerOpen.value && pendingSeek.value !== null) {
            applySeekToVideo(pendingSeek.value);
          }
        } catch (e) {
          if (e && e.name === 'AbortError') {
            return;
          }
          if (reqId === drawerReqSeq) {
            if (isNetworkRequestError(e)) markBackendOffline();
            drawerError.value = formatRequestError(e, '加载视频详情失败', hostPort);
            drawerLoading.value = false;
          }
        } finally {
          if (drawerAbortController === localAbort) {
            drawerAbortController = null;
          }
          if (reqId === drawerReqSeq) {
            drawerLoading.value = false;
          }
        }
      }

      function retryOpenDrawer() {
        if (drawerWorkId.value == null) return null;
        return openWorkDrawer(drawerWorkId.value, pendingSeek.value);
      }

      function closeDrawer() {
        drawerReqSeq += 1;
        if (drawerAbortController) {
          drawerAbortController.abort();
          drawerAbortController = null;
        }
        if (videoRef.value) {
          try { videoRef.value.pause(); } catch {}
        }
        editingTitle.value = false;
        savingTitle.value = false;
        savingTags.value = false;
        showNewNoteForm.value = false;
        savingNewNote.value = false;
        editingNoteId.value = null;
        savingEditNote.value = false;
        drawerOpen.value = false;
        if (window.location.hash && Boolean(parseHashTarget(window.location.hash))) {
          try {
            window.history.replaceState(null, '', window.location.pathname + window.location.search);
          } catch {}
        }
      }

      function syncWorkSummaryInList(updatedWork) {
        const idx = works.value.findIndex((w) => w.id === updatedWork.id);
        if (idx >= 0) {
          works.value[idx] = {
            ...works.value[idx],
            title: updatedWork.title,
            tags: updatedWork.summary?.tags || [],
            one_sentence: updatedWork.summary?.one_sentence || '',
            notes: updatedWork.notes,
          };
        }
      }

      function startEditTitle() {
        if (!drawerDetail.value) return;
        titleDraft.value = drawerDetail.value.work.title || '';
        editingTitle.value = true;
      }

      async function saveTitle() {
        const targetWorkId = drawerWorkId.value;
        const reqSeq = drawerReqSeq;
        if (savingTitle.value || targetWorkId == null) return;
        const next = titleDraft.value.trim();
        if (!next) return toast('标题不能为空');
        if (next.length > 300) return toast('标题长度不能超过 300 字符');
        savingTitle.value = true;
        try {
          const resp = await fetch(`/api/works/${targetWorkId}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title: next }),
          });
          const r = await safeJson(resp);
          if (!resp.ok || !r.work) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            return toast(r.message || `保存标题失败 (HTTP ${resp.status})`);
          }
          markBackendHealthyIfWorksOk();
          syncWorkSummaryInList(r.work);
          if (drawerDetail.value?.work?.id === targetWorkId) {
            drawerDetail.value.work = r.work;
            editingTitle.value = false;
          }
          toast('标题已更新');
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '保存标题失败', hostPort));
        } finally {
          if (reqSeq === drawerReqSeq) {
            savingTitle.value = false;
          }
        }
      }

      async function updateTags(nextTags) {
        const targetWorkId = drawerWorkId.value;
        const reqSeq = drawerReqSeq;
        if (savingTags.value || targetWorkId == null) return false;
        savingTags.value = true;
        try {
          const resp = await fetch(`/api/works/${targetWorkId}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ tags: nextTags }),
          });
          const r = await safeJson(resp);
          if (!resp.ok || !r.work) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `更新标签失败 (HTTP ${resp.status})`);
            return false;
          }
          markBackendHealthyIfWorksOk();
          syncWorkSummaryInList(r.work);
          if (drawerDetail.value?.work?.id === targetWorkId) {
            drawerDetail.value.work = r.work;
          }
          return true;
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '更新标签失败', hostPort));
          return false;
        } finally {
          if (reqSeq === drawerReqSeq) {
            savingTags.value = false;
          }
        }
      }

      async function addTag() {
        const tag = newTagInput.value.trim();
        const targetWorkId = drawerWorkId.value;
        if (!tag || !drawerDetail.value || savingTags.value || targetWorkId == null) return;
        const cur = drawerDetail.value.work.summary.tags || [];
        if (cur.includes(tag)) {
          newTagInput.value = '';
          return;
        }
        if (cur.length >= 20) return toast('每个视频最多 20 个标签');
        const ok = await updateTags([...cur, tag]);
        if (ok && drawerWorkId.value === targetWorkId && newTagInput.value.trim() === tag) {
          newTagInput.value = '';
        }
      }

      function removeTag(tag) {
        if (!drawerDetail.value || savingTags.value) return;
        const cur = drawerDetail.value.work.summary.tags || [];
        updateTags(cur.filter((t) => t !== tag));
      }

      function toggleNewNoteForm() {
        showNewNoteForm.value = !showNewNoteForm.value;
        if (showNewNoteForm.value) {
          newNoteForm.t_s = Math.floor(currentTime.value || 0);
          newNoteForm.point = '';
          newNoteForm.detail = '';
        }
      }

      async function createNote() {
        const targetWorkId = drawerWorkId.value;
        const reqSeq = drawerReqSeq;
        if (savingNewNote.value || targetWorkId == null) return;
        const point = newNoteForm.point.trim();
        if (!point) return toast('卡片要点不能为空');
        savingNewNote.value = true;
        try {
          const resp = await fetch(`/api/works/${targetWorkId}/notes`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              t_s: Number(newNoteForm.t_s) || 0,
              point,
              detail: newNoteForm.detail.trim(),
            }),
          });
          const r = await safeJson(resp);
          if (!resp.ok || !r.note) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            return toast(r.message || `新增卡片失败 (HTTP ${resp.status})`);
          }
          markBackendHealthyIfWorksOk();
          if (drawerDetail.value?.work?.id === targetWorkId) {
            if (!Array.isArray(drawerDetail.value.notes)) {
              drawerDetail.value.notes = [];
            }
            drawerDetail.value.notes.push(r.note);
            drawerDetail.value.work.notes = drawerDetail.value.notes.length;
            syncWorkSummaryInList(drawerDetail.value.work);
            showNewNoteForm.value = false;
          } else {
            const idx = works.value.findIndex((w) => w.id === targetWorkId);
            if (idx >= 0) {
              works.value[idx] = { ...works.value[idx], notes: (works.value[idx].notes || 0) + 1 };
            }
          }
          toast('已新增知识卡片');
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '新增卡片失败', hostPort));
        } finally {
          if (reqSeq === drawerReqSeq) {
            savingNewNote.value = false;
          }
        }
      }

      function startEditNote(note) {
        editingNoteId.value = note.id;
        editNoteForm.t_s = note.t_s || 0;
        editNoteForm.point = note.point || '';
        editNoteForm.detail = note.detail || '';
      }

      async function saveEditNote() {
        const targetWorkId = drawerWorkId.value;
        const targetNoteId = editingNoteId.value;
        const reqSeq = drawerReqSeq;
        if (savingEditNote.value || targetNoteId == null) return;
        const point = editNoteForm.point.trim();
        if (!point) return toast('卡片要点不能为空');
        savingEditNote.value = true;
        try {
          const resp = await fetch(`/api/notes/${targetNoteId}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              t_s: Number(editNoteForm.t_s) || 0,
              point,
              detail: editNoteForm.detail.trim(),
            }),
          });
          const r = await safeJson(resp);
          if (!resp.ok || !r.note) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            return toast(r.message || `保存卡片失败 (HTTP ${resp.status})`);
          }
          markBackendHealthyIfWorksOk();
          if (drawerDetail.value?.work?.id === targetWorkId && Array.isArray(drawerDetail.value.notes)) {
            const idx = drawerDetail.value.notes.findIndex((x) => x.id === targetNoteId);
            if (idx >= 0) drawerDetail.value.notes[idx] = r.note;
          }
          if (editingNoteId.value === targetNoteId) {
            editingNoteId.value = null;
          }
          toast('已保存知识卡片');
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '保存卡片失败', hostPort));
        } finally {
          if (reqSeq === drawerReqSeq) {
            savingEditNote.value = false;
          }
        }
      }

      async function deleteNote(noteId) {
        if (!confirm('确定删除这张知识卡片？')) return;
        const targetWorkId = drawerWorkId.value;
        try {
          const resp = await fetch(`/api/notes/${noteId}`, { method: 'DELETE' });
          const r = await safeJson(resp);
          if (!resp.ok || r.ok === false) {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            return toast(r.message || `删除卡片失败 (HTTP ${resp.status})`);
          }
          markBackendHealthyIfWorksOk();
          if (drawerDetail.value?.work?.id === targetWorkId && Array.isArray(drawerDetail.value.notes)) {
            drawerDetail.value.notes = drawerDetail.value.notes.filter((n) => n.id !== noteId);
            drawerDetail.value.work.notes = drawerDetail.value.notes.length;
            syncWorkSummaryInList(drawerDetail.value.work);
          } else if (targetWorkId != null) {
            const idx = works.value.findIndex((w) => w.id === targetWorkId);
            if (idx >= 0) {
              works.value[idx] = { ...works.value[idx], notes: Math.max(0, (works.value[idx].notes || 0) - 1) };
            }
          }
          if (editingNoteId.value === noteId) {
            editingNoteId.value = null;
          }
          toast('已删除卡片');
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '删除卡片失败', hostPort));
        }
      }

      // ---- 系统设置 ----
      const settingsOpen = ref(false);
      const savingSettings = ref(false);
      const settingsForm = reactive(Object.fromEntries(SETTING_KEYS.map((k) => [k, ''])));
      const whisperModelOptions = computed(() => {
        const cur = String(settingsForm.whisper_model || '').trim();
        return cur && !BASE_WHISPER_MODELS.includes(cur)
          ? [...BASE_WHISPER_MODELS, cur]
          : BASE_WHISPER_MODELS;
      });
      const testResults = reactive({
        text: { msg: '', ok: null },
        vision: { msg: '', ok: null },
        embed: { msg: '', ok: null },
      });
      const storageInfo = ref(null);
      const cleaningStorage = ref(false);

      async function loadStorageInfo() {
        try {
          const resp = await fetch('/api/storage');
          if (resp.ok) {
            const data = await safeJson(resp);
            if (data.ok) {
              markBackendHealthyIfWorksOk();
              storageInfo.value = data;
            } else {
              markBackendOffline();
            }
          } else if (resp.status >= 500) {
            markBackendOffline();
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
        }
      }

      async function runStorageCleanup(action) {
        const promptMsg = action === 'delete_sources'
          ? '确定释放所有带外链的已下载原片？关键帧、转写与知识卡片将完整保留，本地上传文件不会被删。'
          : '确定将受管目录中大于 480p（或非 H.264 MP4）的已完成视频转码压缩为 480p？';
        if (!confirm(promptMsg)) return;
        cleaningStorage.value = true;
        try {
          const resp = await fetch('/api/storage/cleanup', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action }),
          });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            toast(`已处理 ${r.processed} 个文件，释放 ${formatBytes(r.freed_bytes)}`);
            await loadStorageInfo();
            refreshWorks();
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `清理失败 (HTTP ${resp.status})`);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '清理失败', hostPort));
        } finally {
          cleaningStorage.value = false;
        }
      }

      async function loadSettingsState() {
        try {
          const resp = await fetch('/api/settings');
          const r = await safeJson(resp);
          if (!resp.ok || !r.ok) {
            if (resp.status >= 500 || resp.ok) markBackendOffline();
            return null;
          }
          markBackendHealthyIfWorksOk();
          if (r.settings && r.settings.export_dir) {
            defaultExportDir.value = r.settings.export_dir;
          }
          textConfigured.value = Boolean(r.text_configured);
          visionConfigured.value = Boolean(r.vision_configured);
          envOverridden.value = r.env_overridden || [];
          return r;
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          return null;
        }
      }

      async function openSettings() {
        ['text', 'vision', 'embed'].forEach((k) => {
          testResults[k].msg = '';
          testResults[k].ok = null;
        });
        const r = await loadSettingsState();
        if (!r || !r.settings) {
          toast(`无法加载系统设置：请确认本地服务（${hostPort}）正在运行`);
          return;
        }
        for (const k of SETTING_KEYS) {
          settingsForm[k] = r.settings[k] || '';
        }
        loadStorageInfo();
        settingsOpen.value = true;
      }

      function closeSettings() {
        settingsOpen.value = false;
      }

      function collectSettingsPatch() {
        const patch = {};
        for (const k of SETTING_KEYS) {
          patch[k] = String(settingsForm[k] ?? '').trim();
        }
        return patch;
      }

      async function saveSettingsForm() {
        if (savingSettings.value) return;
        savingSettings.value = true;
        try {
          const resp = await fetch('/api/settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(collectSettingsPatch()),
          });
          const r = await safeJson(resp);
          if (resp.ok && r.ok) {
            markBackendHealthyIfWorksOk();
            if (r.settings && r.settings.export_dir) {
              defaultExportDir.value = r.settings.export_dir;
              localStorage.setItem('vkExportDir', r.settings.export_dir);
            } else {
              localStorage.removeItem('vkExportDir');
            }
            const envKeys = r.env_overridden || [];
            envOverridden.value = envKeys;
            toast(envKeys.length ? `设置已保存（环境变量正覆盖: ${envKeys.join(', ')}）` : '设置已保存');
            closeSettings();
            loadSettingsState();
          } else {
            if (resp.status >= 500) markBackendOffline();
            else markBackendHealthyIfWorksOk();
            toast(r.message || `保存失败 (HTTP ${resp.status})`);
          }
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          toast(formatRequestError(e, '保存设置失败', hostPort));
        } finally {
          savingSettings.value = false;
        }
      }

      async function testConn(kind) {
        testResults[kind].ok = null;
        testResults[kind].msg = '探测中…';
        try {
          const resp = await fetch('/api/settings/test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ kind, overrides: collectSettingsPatch() }),
          });
          const r = await safeJson(resp);
          if (resp.status >= 500) markBackendOffline();
          else markBackendHealthyIfWorksOk();
          testResults[kind].ok = Boolean(resp.ok && r.ok);
          testResults[kind].msg = r.message || (testResults[kind].ok ? '连接成功' : `连接失败 (HTTP ${resp.status})`);
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          testResults[kind].ok = false;
          testResults[kind].msg = formatRequestError(e, '测试请求失败', hostPort);
        }
      }

      // ---- 实时 SSE 与低频兜底轮询 ----
      const logLines = ref([]);
      const logName = ref('');
      const logLabel = computed(() => (logName.value ? `实时服务日志 · ${logName.value}` : '实时服务日志'));
      const logRef = ref(null);
      const progressInfo = ref(null);
      const sseConnected = ref(false);

      const stageLabel = (stage) => STAGE_LABELS[stage] || stage || '';
      const activeProgressText = computed(() => {
        const p = progressInfo.value;
        if (!p || queue.value.current == null || p.work_id !== queue.value.current) return '';
        const lbl = stageLabel(p.stage);
        if (!lbl) return '';
        return p.percent != null ? `${lbl} ${p.percent}%` : lbl;
      });

      const logLineClass = (line) => {
        if (line.includes('ERROR') || line.includes('Traceback')) return 'log-err';
        if (line.includes('WARNING')) return 'log-warn';
        if (line.includes('完成') || line.includes('✅')) return 'log-ok';
        return '';
      };

      const SSE_RECONNECT_COOLDOWN_MS = 5000;
      let worksTimer = null;
      let logsTimer = null;
      let eventSource = null;
      let worksRefreshing = false;
      let lastSseReconnectAt = 0;
      let lastSseErrorRefreshAt = 0;

      async function refreshWorks() {
        worksRefreshing = true;
        try {
          const resp = await fetch('/api/works');
          if (!resp.ok) {
            markBackendOffline();
            return false;
          }
          const r = await safeJson(resp);
          if (!r || !Array.isArray(r.works)) {
            markBackendOffline();
            return false;
          }
          worksHealthy = true;
          needsWorksSync = false;
          serverOffline.value = false;
          if (
            typeof EventSource !== 'undefined'
            && eventSource
            && eventSource.readyState === EventSource.CLOSED
            && (Date.now() - lastSseReconnectAt >= SSE_RECONNECT_COOLDOWN_MS)
          ) {
            connectEvents();
          }
          works.value = r.works;
          queue.value = r.queue || queue.value;
          if (r.queue && 'progress' in r.queue) {
            progressInfo.value = r.queue.progress;
          }
          initialLoaded.value = true;
          const validIds = new Set(works.value.map((w) => w.id));
          if (selectedWorkIds.value.some((id) => !validIds.has(id))) {
            selectedWorkIds.value = selectedWorkIds.value.filter((id) => validIds.has(id));
          }
          if (drawerOpen.value && drawerDetail.value?.work && drawerWorkId.value != null) {
            const updated = works.value.find((w) => w.id === drawerWorkId.value);
            if (updated && drawerDetail.value.work.id === updated.id) {
              const prevStatus = drawerDetail.value.work.status;
              drawerDetail.value.work.status = updated.status;
              drawerDetail.value.work.error = updated.error;
              if (prevStatus !== 'done' && updated.status === 'done') {
                const res = await fetch(`/api/works/${updated.id}`);
                if (res.ok) {
                  const detailData = await safeJson(res);
                  if (
                    detailData
                    && detailData.work
                    && drawerOpen.value
                    && drawerWorkId.value === updated.id
                    && drawerDetail.value?.work?.id === updated.id
                  ) {
                    drawerDetail.value = detailData;
                  }
                }
              }
            }
          }
          return true;
        } catch {
          markBackendOffline();
          return false;
        } finally {
          worksRefreshing = false;
        }
      }

      async function pollLog() {
        try {
          const el = logRef.value;
          const atBottom = el ? (el.scrollTop + el.clientHeight >= el.scrollHeight - 24) : true;
          const resp = await fetch('/api/logs?n=60');
          if (!resp.ok) {
            if (resp.status >= 500) markBackendOffline();
            return false;
          }
          const r = await safeJson(resp);
          if (!r || !Array.isArray(r.lines)) {
            markBackendOffline();
            return false;
          }
          markBackendHealthyIfWorksOk();
          logLines.value = r.lines;
          if (r.log_name) logName.value = r.log_name;
          if (atBottom && el) {
            await nextTick();
            el.scrollTop = el.scrollHeight;
          }
          return true;
        } catch (e) {
          if (isNetworkRequestError(e)) markBackendOffline();
          return false;
        }
      }

      function onGlobalKeydown(e) {
        if (e.key === 'Escape') {
          if (exportOpen.value) {
            closeExportModal();
          } else if (settingsOpen.value) {
            closeSettings();
          } else if (drawerOpen.value && !editingTitle.value) {
            closeDrawer();
          }
        }
      }

      function applyHashNavigation() {
        const target = parseHashTarget(window.location.hash);
        if (target) {
          openWorkDrawer(target.workId, target.t_s);
        }
      }

      function onHashChange() {
        const target = parseHashTarget(window.location.hash);
        if (target) {
          openWorkDrawer(target.workId, target.t_s);
        } else if (drawerOpen.value) {
          closeDrawer();
        }
      }

      function connectEvents() {
        if (typeof EventSource === 'undefined') return;
        lastSseReconnectAt = Date.now();
        if (eventSource) {
          try { eventSource.close(); } catch {}
          eventSource = null;
        }
        try {
          const es = new EventSource('/api/events');
          eventSource = es;
          es.addEventListener('open', () => {
            if (eventSource !== es) return;
            sseConnected.value = true;
            markBackendHealthyIfWorksOk();
            if (needsWorksSync || !initialLoaded.value) {
              refreshWorks();
            }
          });
          es.addEventListener('status', (ev) => {
            if (eventSource !== es) return;
            sseConnected.value = true;
            lastSseErrorRefreshAt = 0;
            markBackendHealthyIfWorksOk();
            try {
              const data = JSON.parse(ev.data);
              const prevCur = queue.value.current;
              const prevDone = queue.value.done;
              queue.value = { ...queue.value, ...data };
              progressInfo.value = data.progress || null;
              if (needsWorksSync || !initialLoaded.value || prevCur !== data.current || prevDone !== data.done) {
                refreshWorks();
              }
            } catch {}
          });
          es.addEventListener('progress', (ev) => {
            if (eventSource !== es) return;
            sseConnected.value = true;
            lastSseErrorRefreshAt = 0;
            markBackendHealthyIfWorksOk();
            try {
              progressInfo.value = JSON.parse(ev.data);
            } catch {}
          });
          es.addEventListener('error', () => {
            if (eventSource !== es) return;
            sseConnected.value = false;
            needsWorksSync = true;
            const now = Date.now();
            if (
              typeof EventSource !== 'undefined'
              && es.readyState === EventSource.CLOSED
              && !worksRefreshing
              && (now - lastSseErrorRefreshAt >= SSE_RECONNECT_COOLDOWN_MS)
            ) {
              lastSseErrorRefreshAt = now;
              refreshWorks();
            }
          });
        } catch {}
      }

      async function reconnectServer() {
        if (reconnecting.value) return;
        reconnecting.value = true;
        try {
          lastSseErrorRefreshAt = 0;
          if (
            typeof EventSource !== 'undefined'
            && (!eventSource || eventSource.readyState === EventSource.CLOSED || !sseConnected.value)
          ) {
            connectEvents();
          }
          const [worksOk] = await Promise.all([
            refreshWorks(),
            loadSettingsState(),
            pollLog(),
          ]);
          if (!worksOk) {
            markBackendOffline();
            toast(`无法连接到本地服务（${hostPort}），请确认 VideoKB 后端正在运行`);
            return;
          }
          toast('已重新连接到本地服务');
          if (drawerOpen.value && drawerError.value && drawerWorkId.value != null) {
            retryOpenDrawer();
          }
        } finally {
          reconnecting.value = false;
        }
      }

      onMounted(() => {
        document.addEventListener('keydown', onGlobalKeydown);
        window.addEventListener('hashchange', onHashChange);
        loadSettingsState();
        refreshWorks();
        pollLog();
        connectEvents();
        applyHashNavigation();
        worksTimer = setInterval(() => {
          if (!sseConnected.value || queue.value.current != null || serverOffline.value || needsWorksSync) {
            refreshWorks();
          }
        }, 4000);
        logsTimer = setInterval(pollLog, 2500);
      });

      onUnmounted(() => {
        document.removeEventListener('keydown', onGlobalKeydown);
        window.removeEventListener('hashchange', onHashChange);
        clearInterval(worksTimer);
        clearInterval(logsTimer);
        clearTimeout(toastTimer);
        if (eventSource) {
          eventSource.close();
          eventSource = null;
        }
        if (drawerAbortController) {
          drawerAbortController.abort();
          drawerAbortController = null;
        }
        if (streamController) {
          streamController.abort();
        }
      });

      return {
        hostPort,
        initialLoaded,
        serverOffline,
        reconnecting,
        reconnectServer,
        works,
        queue,
        stats,
        isModelConfigured,
        envOverridden,
        toastMsg,
        padId,
        fmtT,
        badgeInfo,
        workSearch,
        workTagFilter,
        workStatusFilter,
        workSort,
        selectedWorkIds,
        allTags,
        filteredWorks,
        allVisibleSelected,
        toggleSelectAllVisible,
        toggleWorkSelected,
        linksText,
        submittingLinks,
        processingInbox,
        uploadInputRef,
        dragOver,
        uploadingFiles,
        uploadStatusText,
        formatBytes,
        triggerFileUpload,
        onFileInputChange,
        onFileDrop,
        submitLinks,
        processInbox,
        questionInput,
        scopeMode,
        scopeTags,
        chatMessages,
        isStreaming,
        chatScrollRef,
        historyOpen,
        queryHistory,
        historyLoading,
        activeScopePlaceholder,
        toggleScopeTag,
        evidenceLabel,
        evidenceClass,
        newConversation,
        toggleHistoryPanel,
        loadQueryHistory,
        loadHistoryItem,
        deleteHistoryItem,
        parseAnswerSegments: parseMsgAnswerSegments,
        jumpToCitation,
        sendQuestion,
        retryWork,
        deleteWork,
        exportOpen,
        exportingObsidian,
        exportResult,
        exportForm,
        openExportModal,
        closeExportModal,
        runExportObsidian,
        drawerOpen,
        drawerLoading,
        drawerError,
        drawerWorkId,
        drawerDetail,
        drawerTitle,
        drawerTab,
        videoRef,
        currentTime,
        videoLoadFailed,
        forceFallbackView,
        editingTitle,
        titleDraft,
        savingTitle,
        newTagInput,
        savingTags,
        showNewNoteForm,
        newNoteForm,
        savingNewNote,
        editingNoteId,
        editNoteForm,
        savingEditNote,
        transcriptFilter,
        nearestKeyframe,
        drawerExternalJumpUrl,
        filteredSegments,
        activeSegmentIdx,
        activeNoteId,
        highlightTokens,
        seekTo,
        retryLocalPlayback,
        onVideoLoadedMetadata,
        onVideoTimeUpdate,
        onVideoError,
        openWorkDrawer,
        retryOpenDrawer,
        closeDrawer,
        startEditTitle,
        saveTitle,
        addTag,
        removeTag,
        toggleNewNoteForm,
        createNote,
        startEditNote,
        saveEditNote,
        deleteNote,
        settingsOpen,
        savingSettings,
        settingsForm,
        whisperModelOptions,
        testResults,
        storageInfo,
        cleaningStorage,
        loadStorageInfo,
        runStorageCleanup,
        openSettings,
        closeSettings,
        saveSettingsForm,
        testConn,
        logLines,
        logLabel,
        logRef,
        logLineClass,
        progressInfo,
        activeProgressText,
      };
    },
  }).mount('#app');
}
