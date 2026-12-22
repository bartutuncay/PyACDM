"""Watching a folder for new VIC exports and processing them in order.

Robustness compared with the MATLAB FileSystemWatcher version:

* polling (works on network shares, never misses events while busy),
* a file is only processed once its size and modification time have been
  stable for ``stable_time`` seconds, and it is retried if it still cannot be
  read,
* files that arrive while a frame is being processed are queued, not dropped;
  with ``process_all=False`` the backlog is skipped to the newest file (and the
  skipped files are logged in summary.csv so they can be processed later),
* results are written by a background thread,
* the folder is polled by its own thread while a frame is being processed, so the
  :class:`ProcessingQueue` (shown in the GUI) always lists the files that are being
  written, waiting, processed and recently finished,
* ``delay`` (settings, can be changed while running) holds each complete file back for a
  number of seconds before it is processed (e.g. to let VIC finish writing other outputs),
* no error in a single file (unreadable, not a VIC file, NaN/Inf artefacts, an exception
  anywhere in the processing, the load table or the display callback) stops the loop:
  the file is logged in summary.csv with its status and the loop continues.
"""

from __future__ import annotations

import fnmatch
import os
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

from .processing import FrameResult, Processor, ResultWriter
from .vic import (
    DICFileError,
    IncompleteFileError,
    LoadTable,
    file_signature,
    natural_key,
)

# =========================================================================== queue status
# States of a file in the processing queue
ARRIVING = "arriving"  # seen in the folder, size/mtime still changing (being written)
QUEUED = "queued"  # complete, waiting for the processor (``due``: not before)
PROCESSING = "processing"
OK = "ok"
RETRY = "retry"  # not readable yet: goes back to the waiting files
FINISHED = (OK, "skipped", "unreadable", "invalid", "error")


@dataclass
class QueueEntry:
    name: str
    path: Path
    state: str
    seen: float  # time.time() when first seen
    started: float | None = None
    ended: float | None = None
    info: str = ""  # result summary or reason
    due: float | None = None  # queued files: time.time() from which it may be processed

    @property
    def duration(self) -> float | None:
        if self.started is None:
            return None
        return (self.ended if self.ended is not None else time.time()) - self.started


@dataclass
class QueueSnapshot:
    processing: QueueEntry | None
    waiting: list[QueueEntry]  # queued first (in processing order), then arriving
    recent: list[QueueEntry]  # newest first
    counts: dict[str, int]  # finished files per state since start
    version: int


class ProcessingQueue:
    """Thread-safe record of what the processing loop is doing, for display.

    The worker thread(s) report; the GUI reads :meth:`snapshot` (copies) on a timer.
    """

    def __init__(self, keep: int = 100):
        self._lock = threading.Lock()
        self._waiting: dict[str, QueueEntry] = {}
        self._current: QueueEntry | None = None
        self._recent: deque[QueueEntry] = deque(maxlen=keep)
        self._counts: Counter = Counter()
        self._notes: dict[str, str] = {}  # e.g. "retry 2/5" for files back in the queue
        self._version = 0

    def set_waiting(
        self,
        queued: Iterable[Path],
        arriving: Iterable[Path] = (),
        due: dict[str, float] | None = None,
    ) -> None:
        """Replace the waiting list (keeps the time each file was first seen).
        ``due``: name -> time.time() before which a queued file is held back."""
        due = due or {}
        now = time.time()
        with self._lock:
            old = self._waiting
            new: dict[str, QueueEntry] = {}
            for state, paths in ((QUEUED, queued), (ARRIVING, arriving)):
                for p in paths:
                    p = Path(p)
                    if p.name in new or (self._current and self._current.name == p.name):
                        continue
                    prev = old.get(p.name)
                    new[p.name] = QueueEntry(
                        p.name,
                        p,
                        state,
                        prev.seen if prev else now,
                        info=self._notes.get(p.name, ""),
                        due=due.get(p.name) if state == QUEUED else None,
                    )
            if [(e.name, e.state, e.due) for e in new.values()] != [
                (e.name, e.state, e.due) for e in old.values()
            ]:
                self._version += 1
            self._waiting = new

    def start(self, path: Path) -> None:
        path = Path(path)
        with self._lock:
            prev = self._waiting.pop(path.name, None)
            self._current = QueueEntry(
                path.name, path, PROCESSING, prev.seen if prev else time.time(), started=time.time()
            )
            self._version += 1

    def finish(self, path: Path, state: str, info: str = "") -> None:
        """Move a file (being processed, or still waiting if it was skipped) to the recent list.
        ``state=RETRY``: the file will be offered again, it stays out of the recent list."""
        path = Path(path)
        now = time.time()
        with self._lock:
            if state == RETRY:
                self._notes[path.name] = info
                if self._current is not None and self._current.name == path.name:
                    self._current = None
                self._version += 1
                return
            self._notes.pop(path.name, None)
            if self._current is not None and self._current.name == path.name:
                e, self._current = self._current, None
            else:
                e = self._waiting.pop(path.name, None) or QueueEntry(path.name, path, state, now)
            e.state, e.ended, e.info = state, now, info
            self._recent.appendleft(e)
            self._counts[state] += 1
            self._version += 1

    def clear_waiting(self) -> int:
        """Forget the waiting files (after a stop). Returns how many there were."""
        with self._lock:
            n = len(self._waiting)
            self._waiting = {}
            self._current = None
            self._version += 1
            return n

    def snapshot(self) -> QueueSnapshot:
        with self._lock:
            return QueueSnapshot(
                replace(self._current) if self._current else None,
                [replace(e) for e in self._waiting.values()],
                [replace(e) for e in self._recent],
                dict(self._counts),
                self._version,
            )


class FolderWatcher:
    def __init__(
        self,
        folder: str | Path,
        pattern: str = "*.mat",
        stable_time: float = 1.0,
        ignore: set[Path] | None = None,
        include_existing: bool = False,
        completed: Iterable[str] = (),
    ):
        self.folder = Path(folder)
        self.pattern = pattern
        self.stable_time = stable_time
        self._ignore = {Path(p).resolve() for p in (ignore or set())}
        self._done: set[str] = set(completed)
        self._pending: dict[str, tuple[tuple[int, float], float]] = {}  # name -> (sig, since)
        if not include_existing:
            self._done.update(self._listing())

    def _listing(self) -> list[str]:
        try:
            names = [
                e.name
                for e in os.scandir(self.folder)
                if e.is_file() and fnmatch.fnmatch(e.name.lower(), self.pattern.lower())
            ]
        except OSError:
            return []
        return [n for n in names if (self.folder / n).resolve() not in self._ignore]

    def poll(self) -> list[Path]:
        """Return files that became ready since the last call (natural order)."""
        now = time.monotonic()
        ready = []
        for name in self._listing():
            if name in self._done:
                continue
            sig = file_signature(self.folder / name)
            if sig is None or sig[0] == 0:
                continue
            prev = self._pending.get(name)
            if prev is None or prev[0] != sig:
                self._pending[name] = (sig, now)
            elif now - prev[1] >= self.stable_time:
                ready.append(name)
        for name in ready:
            self._done.add(name)
            self._pending.pop(name, None)
        return [self.folder / n for n in sorted(ready, key=natural_key)]

    def retry(self, path: Path) -> None:
        """Put a file back so it is offered again once stable."""
        self._done.discard(path.name)

    def arriving(self) -> list[Path]:
        """Files seen but not yet stable (still being written), natural order."""
        return [self.folder / n for n in sorted(self._pending, key=natural_key)]


class RealTimeRunner:
    """Headless real-time loop (the GUI runs :meth:`run` in a worker thread).

    :meth:`run` polls the folder in a separate thread, so files that arrive while a frame is
    being processed are seen (and listed in :attr:`queue`) immediately. :meth:`step` polls
    and processes one file synchronously (used by the tests and for single stepping).
    """

    def __init__(
        self,
        processor: Processor,
        folder: str | Path,
        results_dir: str | Path | None = None,
        on_result: Callable[[FrameResult], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        load_table: LoadTable | None = None,
        include_existing: bool = False,
        max_retries: int = 5,
        queue: ProcessingQueue | None = None,
        completed: Iterable[str] = (),
        pattern: str | None = None,
    ):
        rt = processor.settings.realtime
        self.processor = processor
        self.folder = Path(folder)
        self.results_dir = Path(results_dir) if results_dir else self.folder / "real_time_results"
        self.on_result = on_result or (lambda r: None)
        self.log = on_log or print
        self.load_table = load_table
        self.max_retries = max_retries
        self.watcher = FolderWatcher(
            self.folder,
            pattern or rt.pattern,
            rt.stable_time,
            ignore={processor.ref.path},
            include_existing=include_existing,
            completed=completed,
        )
        self._drain = threading.Event()
        self.writer = ResultWriter(
            self.results_dir, processor.settings, rt.save_every, self.log, enabled=rt.save_results
        )
        self.queue = queue or ProcessingQueue()
        self._queue: list[Path] = []
        self._ready_at: dict[str, float] = {}  # name -> time.time() when the file was complete
        self._retries: dict[str, int] = {}
        self._lock = threading.Lock()  # guards watcher and _queue
        self._stop = threading.Event()
        self._wake = threading.Event()  # set when files are ready (or on stop)
        self._list_error = False

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def drain(self) -> None:
        """The producer has exited. Include its final atomic rename before closing the writer."""
        self._drain.set()
        self._wake.set()

    def _due_at(self, path: Path) -> float:
        return self._ready_at.get(path.name, 0.0) + max(0.0, self.processor.settings.realtime.delay)

    def _due(self) -> list[Path]:
        """Queued files whose delay has passed (call with self._lock held)."""
        now = time.time()
        return [p for p in self._queue if self._due_at(p) <= now]

    def _publish(self) -> None:
        """Update the queue display (call with self._lock held)."""
        due = (
            {p.name: self._due_at(p) for p in self._queue}
            if self.processor.settings.realtime.delay > 0
            else None
        )
        self.queue.set_waiting(list(self._queue), self.watcher.arriving(), due)

    def poll(self) -> int:
        """Look for new files once. Returns the number of files waiting to be processed.
        Never raises."""
        with self._lock:
            try:
                ready = self.watcher.poll()
            except Exception as exc:  # noqa: BLE001 - e.g. network share temporarily gone
                if not self._list_error:
                    self.log(f"Cannot list {self.folder}: {exc}")
                self._list_error = True
                return len(self._queue)
            if self._list_error:
                self.log(f"{self.folder} is reachable again")
                self._list_error = False
            now = time.time()
            for p in ready:
                self._ready_at[p.name] = now
            self._queue.extend(ready)
            self._publish()
            if self._due():
                self._wake.set()
            return len(self._queue)

    def _next(self) -> Path | None:
        with self._lock:
            due = self._due()
            if not due:
                if self._queue:
                    self._publish()  # delay countdown
                return None
            if not self.processor.settings.realtime.process_all and len(due) > 1:
                for p in due[:-1]:
                    self.log(f"Skipped {p.name} (newer file waiting)")
                    self.writer.skipped(p.name, "skipped")
                    self.queue.finish(p, "skipped", "newer file waiting")
                    self._queue.remove(p)
                    self._ready_at.pop(p.name, None)
                due = due[-1:]
            path = due[0]
            self._queue.remove(path)
            self._ready_at.pop(path.name, None)
            self.queue.start(path)
            self._publish()
            return path

    def step(self, poll: bool = True) -> FrameResult | None:
        """Poll once (unless ``poll=False``) and process at most one file. Returns the
        result, if any. Never raises: every problem is logged and the loop goes on."""
        if poll:
            self.poll()
        path = self._next()
        if path is None:
            return None
        try:
            res = self.processor.process(path)
        except IncompleteFileError as exc:
            n = self._retries.get(path.name, 0) + 1
            self._retries[path.name] = n
            if n <= self.max_retries:
                self.log(f"{path.name} not readable yet, retrying ({n}/{self.max_retries})")
                self.queue.finish(path, RETRY, f"retry {n}/{self.max_retries}: not readable yet")
                with self._lock:
                    self.watcher.retry(path)
            else:
                self.log(f"Giving up on {path.name}: {exc}")
                self.writer.skipped(path.name, "unreadable")
                self.queue.finish(path, "unreadable", str(exc))
            return None
        except DICFileError as exc:
            self.log(f"Skipped {path.name}: {exc}")
            self.writer.skipped(path.name, "invalid")
            self.queue.finish(path, "invalid", str(exc))
            return None
        except Exception as exc:  # noqa: BLE001 - keep the loop alive during a test
            self.log(f"Error while processing {path.name}: {exc!r}")
            self.writer.skipped(path.name, "error")
            self.queue.finish(path, "error", repr(exc))
            return None
        if self.load_table is not None:
            try:
                res.load = self.load_table.value(res.index)
            except Exception as exc:  # noqa: BLE001
                self.log(f"Load data not available for {path.name}: {exc}")
        self.writer.submit(res)
        self.queue.finish(path, OK, result_info(res))
        try:
            self.on_result(res)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Display error for {path.name}: {exc!r}")
        return res

    def pending(self) -> int:
        """Number of files that may be processed now (delay passed)."""
        with self._lock:
            return len(self._due())

    def _poll_loop(self) -> None:
        interval = self.processor.settings.realtime.poll_interval
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(interval)

    def run(self) -> None:
        interval = self.processor.settings.realtime.poll_interval
        self.log(f"Watching {self.folder} (results in {self.results_dir})")
        poller = threading.Thread(target=self._poll_loop, daemon=True, name="FolderPoll")
        poller.start()
        try:
            while not self._stop.is_set():
                try:
                    self.step(poll=False)
                    if self._drain.is_set():
                        self.poll()
                        with self._lock:
                            if not self._queue and not self.watcher.arriving():
                                break
                except Exception as exc:  # noqa: BLE001 - last line of defence
                    self.log(f"Unexpected error: {exc!r}")
                if not self.pending():
                    self._wake.wait(interval)
                    self._wake.clear()
        finally:
            self._stop.set()
            poller.join(5)
            self.writer.close()
            left = self.queue.clear_waiting()
            self.log(
                "Stopped"
                + (f" ({left} file(s) were still waiting and were not processed)" if left else "")
            )


def result_info(res: FrameResult) -> str:
    """One-line summary of a processed file (for the queue display)."""
    w = res.max_width
    wt = f"w max {w:.3f} mm" if w == w else "no crack width"
    return f"{wt}, {len(res.branches)} cracks, {1000 * res.timings.get('total', 0):.0f} ms"
