"""Single priority-queue task pipeline (replaces dual-queue deadlock in v0.1)."""
from __future__ import annotations

import itertools
import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("videokb.pipeline")

HIGH = 0
LOW = 1
_SENTINEL_PRIORITY = 999
_SENTINEL_ID = -1


class TaskPipeline:
    """Single PriorityQueue worker with deduplication and priority promotion."""

    def __init__(self, processor: Callable[[int], Any]) -> None:
        self._processor = processor
        self._lock = threading.Lock()
        self._pq: queue.PriorityQueue[tuple[int, int, int]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._queued: dict[int, int] = {}
        self._current: int | None = None
        self._done_count = 0
        self._failed_count = 0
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
        t = self._thread
        if wait and t is not None and t.is_alive():
            t.join(timeout=timeout)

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
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current": self._current,
                "queued": len(self._queued),
                "done": self._done_count,
                "failed": self._failed_count,
            }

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
                self._pq.task_done()
