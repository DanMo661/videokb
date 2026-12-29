"""Regression tests for TaskPipeline single PriorityQueue scheduling."""
from __future__ import annotations

import threading
import time

from videokb.pipeline import HIGH, LOW, TaskPipeline


def test_high_priority_runs_under_1s_when_low_queue_empty():
    done = threading.Event()
    seen: list[int] = []

    def proc(wid: int) -> None:
        seen.append(wid)
        done.set()

    pipe = TaskPipeline(processor=proc)
    pipe.start()
    try:
        # Let worker enter idle pq.get() wait (where old dual-queue deadlocked)
        time.sleep(0.1)
        t0 = time.perf_counter()
        assert pipe.enqueue(42, priority=HIGH) is True
        assert done.wait(timeout=1.0)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0
        assert seen == [42]
    finally:
        pipe.stop()


def test_high_priority_preempts_queued_low_tasks():
    gate = threading.Event()
    started_first = threading.Event()
    all_done = threading.Event()
    order: list[int] = []

    def proc(wid: int) -> None:
        if wid == 1:
            started_first.set()
            gate.wait(timeout=2.0)
        order.append(wid)
        if len(order) == 4:
            all_done.set()

    pipe = TaskPipeline(processor=proc)
    pipe.start()
    try:
        pipe.enqueue(1, priority=LOW)
        assert started_first.wait(timeout=1.0)

        pipe.enqueue(10, priority=LOW)
        pipe.enqueue(11, priority=LOW)
        pipe.enqueue(20, priority=HIGH)  # Should jump ahead of 10 & 11
        gate.set()

        assert all_done.wait(timeout=2.0)
        assert order == [1, 20, 10, 11]
    finally:
        gate.set()
        pipe.stop()


def test_dedup_and_priority_promotion():
    gate = threading.Event()
    started_first = threading.Event()
    all_done = threading.Event()
    order: list[int] = []

    def proc(wid: int) -> None:
        if wid == 1:
            started_first.set()
            gate.wait(timeout=2.0)
        order.append(wid)
        if len(order) == 3:
            all_done.set()

    pipe = TaskPipeline(processor=proc)
    pipe.start()
    try:
        assert pipe.enqueue(1, priority=HIGH) is True
        assert started_first.wait(timeout=1.0)
        # Currently running work_id cannot be queued again
        assert pipe.enqueue(1, priority=HIGH) is False

        assert pipe.enqueue(2, priority=LOW) is True
        assert pipe.enqueue(3, priority=LOW) is True
        # Duplicate LOW is rejected
        assert pipe.enqueue(3, priority=LOW) is False
        # Promoting 3 from LOW -> HIGH succeeds and runs ahead of 2, only once
        assert pipe.enqueue(3, priority=HIGH) is True
        assert pipe.enqueue(3, priority=HIGH) is False

        gate.set()
        assert all_done.wait(timeout=2.0)
        assert order == [1, 3, 2]
    finally:
        gate.set()
        pipe.stop()


def test_error_does_not_kill_worker():
    finished = threading.Event()
    seen: list[int] = []

    def proc(wid: int) -> None:
        if wid == 99:
            raise RuntimeError("boom")
        seen.append(wid)
        finished.set()

    pipe = TaskPipeline(processor=proc)
    pipe.start()
    try:
        pipe.enqueue(99, priority=HIGH)
        pipe.enqueue(100, priority=HIGH)
        assert finished.wait(timeout=1.5)
        # Small yield to let finally block update counters
        time.sleep(0.05)
        assert seen == [100]
        assert pipe.failed_count == 1
        assert pipe.done_count == 1
    finally:
        pipe.stop()
