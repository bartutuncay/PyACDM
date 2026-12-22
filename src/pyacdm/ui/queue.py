"""Build the file queue and update its status groups."""

from __future__ import annotations

import time
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from ..realtime import QueueEntry
from .shared import (
    FAILED,
    QUEUE_STATES,
    RED,
)


class QueuePanel:
    """Build the file queue and update its status groups."""

    def _build_queue(self) -> QWidget:
        t = QTreeWidget()
        t.setColumnCount(4)
        t.setHeaderLabels(["File", "State", "Time", "Details"])
        t.setRootIsDecorated(True)
        t.setUniformRowHeights(True)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setToolTip(
            "Files being written, waiting, processed and recently finished.\n"
            "Double-click a finished file to show it on the map."
        )
        h = t.header()
        h.setStretchLastSection(True)
        h.setSectionResizeMode(0, QHeaderView.Interactive)
        t.setColumnWidth(0, 160)
        t.setColumnWidth(1, 78)
        t.setColumnWidth(2, 100)
        bold = QFont()
        bold.setBold(True)
        self._q_groups = {}
        for key, title in (
            ("processing", "Processing"),
            ("waiting", "Waiting"),
            ("recent", "Recently finished"),
        ):
            it = QTreeWidgetItem([title])
            it.setFont(0, bold)
            t.addTopLevelItem(it)
            it.setFirstColumnSpanned(True)
            it.setExpanded(True)
            self._q_groups[key] = (it, title)
        t.itemDoubleClicked.connect(self._queue_item_activated)
        self.queue_tree = t
        return t

    # ------------------------------------------------------------------ queue display
    def _refresh_queue(self):
        """Timer: show the processing queue (rebuilt only when it changed)."""
        q = self.pqueue
        if q is None:
            return
        try:
            snap = q.snapshot()
            running = self.thread is not None and self.thread.is_alive()
            now = time.time()
            self.queue_lbl.setText(self._queue_summary(snap, running, now))
            if snap.version != self._qver:
                self._qver = snap.version
                self._rebuild_queue(snap)
            for item, e in self._q_entries:  # running clocks
                item.setText(2, self._queue_time(e, now))
                if e.state == "queued":
                    delayed = e.due is not None and e.due > now
                    item.setText(1, "delayed" if delayed else "queued")
                    item.setForeground(
                        1, QBrush(QColor("#7b5800" if delayed else QUEUE_STATES["queued"][1]))
                    )
        except Exception:  # noqa: BLE001
            self.log("Queue display error:\n" + traceback.format_exc(limit=3))

    @staticmethod
    def _queue_summary(snap, running: bool, now: float) -> str:
        if snap.processing is not None:
            e = snap.processing
            head = (
                f"<b style='color:#1565c0'>Processing</b> {e.name} "
                f"({now - (e.started or now):.1f} s)"
            )
        else:
            head = "<b>Waiting for files</b>" if running else "<b>Stopped</b>"
        queued = sum(e.state == "queued" for e in snap.waiting)
        writing = len(snap.waiting) - queued
        held = sum(e.state == "queued" and e.due is not None and e.due > now for e in snap.waiting)
        c = snap.counts
        failed = sum(c.get(k, 0) for k in FAILED)
        parts = [
            head,
            f"{queued} queued"
            + (f" ({held} delayed)" if held else "")
            + (f" + {writing} being written" if writing else ""),
            f"<span style='color:#2e7d32'>{c.get('ok', 0)} done</span>",
        ]
        if c.get("skipped"):
            parts.append(f"<span style='color:#e65100'>{c['skipped']} skipped</span>")
        if failed:
            parts.append(f"<span style='color:{RED}'>{failed} failed</span>")
        return " &nbsp;·&nbsp; ".join(parts)

    @staticmethod
    def _queue_time(e: QueueEntry, now: float) -> str:
        if e.state == "processing":
            return f"{now - (e.started or now):.1f} s"
        if e.state == "queued" and e.due is not None and e.due > now:
            return f"starts in {e.due - now:.0f} s"
        if e.state in ("arriving", "queued"):
            return f"waiting {now - e.seen:.0f} s"
        t = time.strftime("%H:%M:%S", time.localtime(e.ended or now))
        d = e.duration
        return f"{t} · {d:.1f} s" if d is not None else t

    def _rebuild_queue(self, snap):
        self._q_entries = []
        groups = {
            "processing": [snap.processing] if snap.processing else [],
            "waiting": snap.waiting,
            "recent": snap.recent,
        }
        now = time.time()
        for key, entries in groups.items():
            parent, title = self._q_groups[key]
            parent.takeChildren()
            parent.setText(0, f"{title} ({len(entries)})")
            for k, e in enumerate(entries):
                if key == "waiting" and k == self.QUEUE_ROWS:
                    parent.addChild(QTreeWidgetItem([f"… {len(entries) - k} more"]))
                    break
                text, color = QUEUE_STATES.get(e.state, (e.state, "#000"))
                it = QTreeWidgetItem([e.name, text, self._queue_time(e, now), e.info])
                it.setData(0, Qt.UserRole, str(e.path))
                it.setToolTip(0, str(e.path))
                it.setToolTip(3, e.info)
                br = QBrush(QColor(color))
                it.setForeground(1, br)
                if e.state == "processing":
                    f = it.font(0)
                    f.setBold(True)
                    it.setFont(0, f)
                parent.addChild(it)
                if e.state in ("processing", "arriving", "queued"):
                    self._q_entries.append((it, e))

    def _queue_item_activated(self, item: QTreeWidgetItem, _col: int):
        path = item.data(0, Qt.UserRole)
        if not path:
            return
        for i in range(len(self.history) - 1, -1, -1):
            if str(self.history[i].path) == path:
                self.show_frame(i, user=True)
                return
