"""Single priority-queue task pipeline with progress tracking and SSE event broadcast."""
from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("videokb.pipeline")

HIGH = 0
LOW = 1
_SENTINEL_PRIORITY = 999
_SENTINEL_ID = -1


class TaskPipeline:
    """Single PriorityQueue worker with deduplication, priority promotion, and bounded SSE fanout."""

    def __init__(self, processor: Callable[..., Any]) -> None:
        self._processor = processor
        self._lock = threading.Lock()
        self._pq: queue.PriorityQueue[tuple[int, int, int]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._queued: dict[int, int] = {}
        self._current: int | None = None
        self._done_count = 0
        self._failed_count = 0
        self._progress: dict[str, Any] | None = None
        self._subscribers: list[tuple[queue.Queue[dict[str, Any]], Callable[[], None] | None]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def current(self) -> int | None:
        with self._lock:
            return self._current

    @property
    def done_count(self) -> int:
        with self._lock:
            return self._done_count

    @property
    def failed_count(self) -> int:
        with self._lock:
            return self._failed_count

    @property
    def queued_count(self) -> int:
        with self._lock:
            return len(self._queued)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="videokb-pipeline-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, wait: bool = True, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._pq.put((_SENTINEL_PRIORITY, next(self._seq), _SENTINEL_ID))
        self._wake_all()
        t = self._thread
        if wait and t is not None and t.is_alive():
            t.join(timeout=timeout)

    def subscribe(
        self,
        on_event: Callable[[], None] | None = None,
    ) -> queue.Queue[dict[str, Any]]:
        """Register a bounded (maxsize=32) event queue; drops oldest on slow clients."""
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append((q, on_event))
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [item for item in self._subscribers if item[0] is not q]

    def wake_subscribers(self) -> None:
        """Wake all active SSE subscribers immediately (e.g., on server shutdown)."""
        self._wake_all()

    def _wake_all(self) -> None:
        with self._lock:
            hooks = [hook for _q, hook in self._subscribers if hook is not None]
        for hook in hooks:
            try:
                hook()
            except Exception as exc:  # noqa: BLE001
                logger.debug("SSE wake hook error: %s", exc)

    def _broadcast_locked(self, event: str, data: dict[str, Any]) -> None:
        if not self._subscribers:
            return
        msg = {"event": event, "data": data}
        hooks: list[Callable[[], None]] = []
        for q, hook in self._subscribers:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass
            if hook is not None:
                hooks.append(hook)
        for hook in hooks:
            try:
                hook()
            except Exception as exc:  # noqa: BLE001
                logger.debug("SSE wake hook error: %s", exc)

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "current": self._current,
            "queued": len(self._queued),
            "done": self._done_count,
            "failed": self._failed_count,
            "progress": dict(self._progress) if self._progress else None,
        }

    def update_progress(
        self,
        work_id: int,
        stage: str,
        detail: str = "",
        percent: float | None = None,
    ) -> None:
        """Update current stage/percent for work_id and notify SSE subscribers."""
        pct = None if percent is None else max(0, min(100, round(float(percent))))
        prog = {
            "work_id": work_id,
            "stage": stage,
            "detail": detail,
            "percent": pct,
            "ts": round(time.time(), 3),
        }
        with self._lock:
            self._progress = prog
            self._broadcast_locked("progress", dict(prog))

    def enqueue(self, work_id: int, priority: int = HIGH) -> bool:
        """Queue work_id if not running and not already queued at <= priority."""
        with self._lock:
            if self._current == work_id:
                return False
            existing_prio = self._queued.get(work_id)
            if existing_prio is not None and existing_prio <= priority:
                return False
            self._queued[work_id] = priority
            seq = next(self._seq)
            self._pq.put((priority, seq, work_id))
            self._broadcast_locked("status", self._snapshot_locked())
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            prio, _seq, work_id = self._pq.get()
            if work_id == _SENTINEL_ID or self._stop_event.is_set():
                self._pq.task_done()
                break

            with self._lock:
                queued_prio = self._queued.get(work_id)
                if queued_prio is None or queued_prio < prio:
                    # Stale lower-priority duplicate superseded by a HIGH promotion
                    self._pq.task_done()
                    continue
                self._queued.pop(work_id, None)
                self._current = work_id
                self._progress = {
                    "work_id": work_id,
                    "stage": "starting",
                    "detail": "",
                    "percent": 0,
                    "ts": round(time.time(), 3),
                }
                self._broadcast_locked("status", self._snapshot_locked())

            try:
                self._processor(work_id)
                with self._lock:
                    self._done_count += 1
            except Exception as exc:
                logger.exception("work %s 处理失败 (%s)", work_id, type(exc).__name__)
                with self._lock:
                    self._failed_count += 1
            finally:
                with self._lock:
                    self._current = None
                    self._progress = None
                    self._broadcast_locked("status", self._snapshot_locked())
                self._pq.task_done()
