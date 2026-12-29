"""Pure-httpx OpenAI-compatible LLM client with local Ollama & Zero-Key support."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

import httpx

from . import config

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def is_local_url(url: str) -> bool:
    """Return True when endpoint points to a local loopback host (e.g. Ollama)."""
    if not url:
        return False
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def _url_origin(url: str) -> tuple[str, str, int | None] | None:
    if not url:
        return None
    try:
        p = urlparse(url.strip())
    except ValueError:
        return None
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower()
    if not scheme or not host:
        return None
    try:
        port = p.port
    except ValueError:
        return None
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    return (scheme, host, port)


def _endpoint_parts(kind: str, settings: dict[str, str]) -> tuple[str, str, str]:
    if kind == "text":
        return (
            settings.get("text_base_url", "").strip(),
            settings.get("text_api_key", "").strip(),
            settings.get("text_model", "").strip(),
        )
    if kind == "vision":
        v_url = settings.get("vision_base_url", "").strip()
        v_key = settings.get("vision_api_key", "").strip()
        v_model = settings.get("vision_model", "").strip()
        t_url = settings.get("text_base_url", "").strip()
        t_key = settings.get("text_api_key", "").strip()
        if v_model:
            if not v_url:
                v_url = t_url
                if not v_key and not is_local_url(v_url):
                    v_key = t_key
            elif not v_key and not is_local_url(v_url):
                vo = _url_origin(v_url)
                to = _url_origin(t_url)
                if vo is not None and vo == to:
                    v_key = t_key
        return v_url, v_key, v_model
    if kind == "embed":
        return (
            settings.get("embed_base_url", "").strip(),
            settings.get("embed_api_key", "").strip(),
            settings.get("embed_model", "").strip(),
        )
    raise ValueError(f"Unknown endpoint kind: {kind}")


def is_text_configured(settings: dict[str, str] | None = None) -> bool:
    cfg = settings if settings is not None else config.load_settings()
    base_url, api_key, model = _endpoint_parts("text", cfg)
    return bool(base_url) and bool(model) and (is_local_url(base_url) or bool(api_key))


def is_vision_configured(settings: dict[str, str] | None = None) -> bool:
    cfg = settings if settings is not None else config.load_settings()
    base_url, api_key, model = _endpoint_parts("vision", cfg)
    return bool(base_url) and bool(model) and (is_local_url(base_url) or bool(api_key))


def is_embed_api_configured(settings: dict[str, str] | None = None) -> bool:
    cfg = settings if settings is not None else config.load_settings()
    if cfg.get("embed_mode", "local") != "api":
        return False
    base_url, api_key, model = _endpoint_parts("embed", cfg)
    return bool(base_url) and bool(model) and (is_local_url(base_url) or bool(api_key))


class _AIMDRateLimiter:
    """Global AIMD adaptive rate limiter for cloud LLM endpoints (429 protection)."""

    def __init__(self, min_interval: float = 2.5, max_interval: float = 12.0) -> None:
        self._lock = threading.Lock()
        self._min_interval = min_interval
        self._max_interval = max_interval
        self._interval = min_interval
        self._next_start = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_start - now)
            self._next_start = max(now, self._next_start) + self._interval
        if wait > 0:
            time.sleep(wait)

    def on_success(self) -> None:
        with self._lock:
            self._interval = max(self._min_interval, self._interval * 0.7)

    def on_throttle(self) -> None:
        with self._lock:
            self._interval = min(self._max_interval, self._interval * 1.6)


_rate_limiter = _AIMDRateLimiter()


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(parts)
    return ""


def _extract_delta_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "".join(parts)
    return ""


def _headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _make_client(timeout: float, local: bool) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=not local)


def chat(
    kind: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 800,
    timeout: float = 90.0,
    max_retries: int = 4,
    settings: dict[str, str] | None = None,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint via httpx."""
    cfg = settings if settings is not None else config.load_settings()
    base_url, api_key, model = _endpoint_parts(kind, cfg)
    local = is_local_url(base_url)
    if not base_url or (not local and not api_key):
        raise RuntimeError(f"{kind} endpoint is not configured (Zero-Key local mode)")
    if not model:
        raise RuntimeError(f"{kind}_model is not configured")

    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_err: Exception | None = None
    attempts = max(1, max_retries)
    for attempt in range(attempts):
        if not local:
            _rate_limiter.acquire()
        is_rate_limit = False
        try:
            with _make_client(timeout, local) as client:
                resp = client.post(url, headers=_headers(api_key), json=body)
            if resp.status_code == 429 or resp.status_code >= 500:
                is_rate_limit = resp.status_code == 429
                if not local:
                    _rate_limiter.on_throttle()
                last_err = httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}: {resp.text[:200]}",
                    request=resp.request,
                    response=resp,
                )
            elif resp.status_code >= 400:
                raise RuntimeError(f"LLM API HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                if not local:
                    _rate_limiter.on_success()
                return _extract_content(resp.json())
        except httpx.ConnectError as exc:
            # Connection refused / unreachable endpoint: do not burn 70s backing off
            raise RuntimeError(f"无法连接 {url}: {exc}") from exc
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if not local:
                _rate_limiter.on_throttle()
            last_err = exc

        if attempt < attempts - 1:
            if local:
                time.sleep(0.5)
            elif is_rate_limit:
                time.sleep(5.0 * (attempt + 1) ** 2)
            else:
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"LLM request failed after {attempts} attempts: {last_err}")


def chat_text(messages: list[dict[str, Any]], **kwargs: Any) -> str:
    return chat("text", messages, **kwargs)


def chat_stream(
    kind: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 800,
    timeout: float = 120.0,
    settings: dict[str, str] | None = None,
) -> Iterator[str]:
    """Stream text deltas from an OpenAI-compatible /chat/completions SSE endpoint."""
    cfg = settings if settings is not None else config.load_settings()
    base_url, api_key, model = _endpoint_parts(kind, cfg)
    local = is_local_url(base_url)
    if not base_url or (not local and not api_key):
        raise RuntimeError(f"{kind} endpoint is not configured (Zero-Key local mode)")
    if not model:
        raise RuntimeError(f"{kind}_model is not configured")

    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if not local:
        _rate_limiter.acquire()

    try:
        saw_done = False
        saw_finish = False
        yielded_text = False
        with (
            _make_client(timeout, local) as client,
            client.stream("POST", url, headers=_headers(api_key), json=body) as resp,
        ):
            if resp.status_code >= 400:
                err_bytes = resp.read()
                err_text = err_bytes.decode("utf-8", errors="replace")[:200]
                if not local and (resp.status_code == 429 or resp.status_code >= 500):
                    _rate_limiter.on_throttle()
                raise RuntimeError(f"LLM stream HTTP {resp.status_code}: {err_text}")
            for line in resp.iter_lines():
                if not line:
                    continue
                raw = line.strip()
                if not raw.startswith("data:"):
                    continue
                payload_str = raw[5:].strip()
                if not payload_str:
                    continue
                if payload_str == "[DONE]":
                    saw_done = True
                    break
                try:
                    payload = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                err_obj = payload.get("error")
                if err_obj:
                    if isinstance(err_obj, dict):
                        err_msg = err_obj.get("message") or json.dumps(
                            err_obj, ensure_ascii=False
                        )
                    else:
                        err_msg = str(err_obj)
                    if not local:
                        _rate_limiter.on_throttle()
                    raise RuntimeError(f"LLM stream error: {err_msg}")
                choices = payload.get("choices") or []
                if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason") is not None:
                    saw_finish = True
                chunk = _extract_delta_content(payload)
                if chunk:
                    yielded_text = True
                    yield chunk
            if not saw_done and not saw_finish:
                if not local:
                    _rate_limiter.on_throttle()
                raise RuntimeError("LLM 流式响应意外中断")
            if not yielded_text:
                raise RuntimeError("LLM 未返回有效内容")
            if not local:
                _rate_limiter.on_success()
    except httpx.ConnectError as exc:
        raise RuntimeError(f"无法连接 {url}: {exc}") from exc
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        if not local:
            _rate_limiter.on_throttle()
        raise RuntimeError(f"LLM stream request failed: {exc}") from exc


def chat_vision(
    image_data_url: str,
    prompt: str,
    **kwargs: Any,
) -> str:
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": prompt},
        ],
    }]
    return chat("vision", messages, **kwargs)


def embed_api(
    texts: list[str],
    *,
    timeout: float = 60.0,
    settings: dict[str, str] | None = None,
) -> list[list[float]]:
    """Call OpenAI-compatible /embeddings endpoint via httpx."""
    cfg = settings if settings is not None else config.load_settings()
    base_url, api_key, model = _endpoint_parts("embed", cfg)
    local = is_local_url(base_url)
    if not base_url or (not local and not api_key):
        raise RuntimeError("embed API endpoint is not configured")
    if not model:
        raise RuntimeError("embed_model is not configured")

    url = base_url.rstrip("/") + "/embeddings"
    with _make_client(timeout, local) as client:
        resp = client.post(
            url,
            headers=_headers(api_key),
            json={"model": model, "input": texts},
        )
    if resp.status_code >= 400:
        raise RuntimeError(f"Embeddings API HTTP {resp.status_code}: {resp.text[:200]}")
    data = sorted(resp.json().get("data", []), key=lambda item: item.get("index", 0))
    return [item["embedding"] for item in data]


def test_connection(kind: str = "text", overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Probe text, vision, or embed endpoint connectivity."""
    eff = config.load_settings()
    if overrides:
        if not isinstance(overrides, dict):
            raise TypeError("overrides must be a JSON object")
        for k, v in overrides.items():
            if k in eff and v is not None:
                if isinstance(v, (bool, list, dict, tuple, set)):
                    raise ValueError(f"配置项 {k} 类型非法: 不支持 {type(v).__name__}")
                sval = str(v).strip()
                if k in config.API_KEY_FIELDS and config.is_masked_value(sval):
                    continue
                eff[k] = sval

    if kind == "embed":
        mode = eff.get("embed_mode", "local")
        if mode == "local":
            return {
                "ok": True,
                "configured": True,
                "kind": "embed",
                "mode": "local",
                "model": eff.get("embed_model", ""),
                "message": f"本地嵌入模式 ({eff.get('embed_model', '')})",
            }
        if not is_embed_api_configured(eff):
            return {
                "ok": False,
                "configured": False,
                "kind": "embed",
                "message": "嵌入 API 未配置（缺少 base_url、api_key 或 embed_model）",
            }
        t0 = time.perf_counter()
        try:
            vecs = embed_api(["ping"], timeout=15.0, settings=eff)
            ms = round((time.perf_counter() - t0) * 1000)
            dim = len(vecs[0]) if vecs else 0
            return {
                "ok": True,
                "configured": True,
                "kind": "embed",
                "model": eff.get("embed_model", ""),
                "latency_ms": ms,
                "message": f"连接成功 (dim={dim}, {ms}ms)",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "configured": True, "kind": "embed", "message": str(exc)}

    if kind not in ("text", "vision"):
        raise ValueError("kind must be 'text', 'vision', or 'embed'")

    configured = is_text_configured(eff) if kind == "text" else is_vision_configured(eff)
    if not configured:
        return {
            "ok": False,
            "configured": False,
            "kind": kind,
            "message": f"{kind} 端点未配置（Zero-Key 模式）",
        }

    t0 = time.perf_counter()
    try:
        chat(
            kind,
            [{"role": "user", "content": "ping"}],
            temperature=0.0,
            max_tokens=5,
            timeout=15.0,
            max_retries=1,
            settings=eff,
        )
        ms = round((time.perf_counter() - t0) * 1000)
        _, _, model = _endpoint_parts(kind, eff)
        return {
            "ok": True,
            "configured": True,
            "kind": kind,
            "model": model,
            "latency_ms": ms,
            "message": f"连接成功 ({model}, {ms}ms)",
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "configured": True, "kind": kind, "message": str(exc)}
