"""Shared controls, display constants and cached frame data."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import (
    QTransform,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QGraphicsGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QToolButton,
    QWidget,
)

from ..cracks import branch_lines, join_lines
from ..families import (
    BranchProps,
    branch_props,
)
from ..overlays import (
    Affine,
)
from ..processing import FrameResult

GREEN = "#2ca02c"
RED = "#d62728"
GREY = "#9e9e9e"

# queue display: state -> (text, colour)
QUEUE_STATES = {
    "arriving": ("being written", "#8a8a8a"),
    "queued": ("queued", "#b26a00"),
    "processing": ("processing", "#1565c0"),
    "ok": ("done", "#2e7d32"),
    "skipped": ("skipped", "#e65100"),
    "retry": ("retry", "#6a1b9a"),
    "unreadable": ("unreadable", RED),
    "invalid": ("invalid", RED),
    "error": ("error", RED),
}
FAILED = ("unreadable", "invalid", "error")
AOI_LUT = np.array([[230, 230, 230], [255, 255, 255]], np.uint8)
MASK_LUT = np.array([[230, 230, 230], [255, 255, 255], [220, 40, 40]], np.uint8)
# change of the detected crack pixels: outside, AOI, crack in both, new crack, crack gone
MASK_DIFF_LUT = np.array(
    [[230, 230, 230], [255, 255, 255], [240, 170, 170], [220, 0, 0], [40, 90, 220]], np.uint8
)


def _cmap(name: str, fallback: str = "CET-R4") -> pg.ColorMap:
    """Colour map by name ('turbo' only exists from pyqtgraph 0.13.4 on)."""
    try:
        return pg.colormap.get(name)
    except Exception:  # noqa: BLE001
        return pg.colormap.get(fallback)


def _qtransform(a: Affine) -> QTransform:
    return QTransform(a.m11, a.m12, a.m21, a.m22, a.dx, a.dy)


# =========================================================================== helpers
class Bridge(QObject):
    """Carries callbacks from worker threads to the GUI thread."""

    result = Signal(object)
    log = Signal(str)
    finished = Signal()


class Lamp(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(18, 18)
        self.set(None)

    def set(self, alarm: bool | None):
        color = GREY if alarm is None else (RED if alarm else GREEN)
        self.setStyleSheet(f"background:{color}; border-radius:9px; border:1px solid #555;")


def _path_row(edit: QLineEdit, on_browse) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    b = QToolButton()
    b.setText("…")
    b.clicked.connect(on_browse)
    h.addWidget(edit)
    h.addWidget(b)
    return w


def _finite(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


@dataclass
class FrameView:
    """What the display needs of one processed file (kept for the whole test, compact)."""

    name: str
    path: Path
    index: int | None
    load: float | None
    wmax: float
    area: float
    t_total: float
    t_core: float
    n_branches: int
    n_points: int
    X: np.ndarray  # crack points [mm] (float32), all branches one after the other
    Y: np.ndarray
    w: np.ndarray  # crack width at the processed stage [mm]
    lines: list  # polyline (x, y) of each branch [mm]
    node_lx: np.ndarray  # multi-pixel nodes (NaN separated)
    node_ly: np.ndarray
    max_xy: tuple[float, float] | None
    nx: np.ndarray  # unit normal of the crack at each point (kinematic bands)
    ny: np.ndarray
    off: np.ndarray  # branch k = points off[k]:off[k+1]
    props: BranchProps  # per branch: inclination, length, extent, widths (families)
    ori: np.ndarray = None  # per point: Orientation [deg], slip, reliability index [mm]
    slip: np.ndarray = None
    rel: np.ndarray = None
    kin_pts: np.ndarray = None  # per point: reference points a1, a2, b1, b2 (n, 4, 2) [mm]
    kin_disp: np.ndarray = None  # their displacement at the processed stage (n, 4, 2) [mm]
    b_aoi: np.ndarray = None  # VIC AOI of each branch
    wmean: float = np.nan  # mean crack width at the processed stage [mm]
    s_med: float = np.nan  # crack spacing: median, 5 % and 95 % percentile [mm]
    s_p05: float = np.nan
    s_p95: float = np.nan
    cache: dict = field(default_factory=dict)

    @property
    def lx(self) -> np.ndarray:
        return np.r_[join_lines(self.lines)[0], self.node_lx]

    @property
    def ly(self) -> np.ndarray:
        return np.r_[join_lines(self.lines)[1], self.node_ly]

    @classmethod
    def from_result(cls, r: FrameResult, step: float) -> "FrameView":
        t = r.timings
        if r.branches:
            X = np.concatenate([b.X for b in r.branches]).astype(np.float32)
            Y = np.concatenate([b.Y for b in r.branches]).astype(np.float32)
            w = r.latest("width").astype(np.float32)
            lines, (nlx, nly) = branch_lines(r.branches, r.nodes, step)
            # normal of the crack for the kinematic bands (ACDM: Orientation_plot)
            ori = np.concatenate(
                [
                    np.asarray(
                        b.Orientation_plot if b.Orientation_plot is not None else b.Orientation,
                        float,
                    )
                    for b in r.branches
                ]
            )
            nx = (-np.sin(np.radians(ori))).astype(np.float32)
            ny = np.cos(np.radians(ori)).astype(np.float32)
            off = np.cumsum([0] + [len(b.X) for b in r.branches])
            props = branch_props(r.branches)
        else:
            X = Y = w = nx = ny = np.empty(0, np.float32)
            lines, nlx, nly = [], np.empty(0), np.empty(0)
            off = np.zeros(1, int)
            props = branch_props([])
        lines = [(x.astype(np.float32), y.astype(np.float32)) for x, y in lines]
        n = len(X)

        def per_point(attr, shape=()):
            parts = []
            for b in r.branches:
                a = getattr(b, attr, None)
                parts.append(
                    np.full((len(b.X),) + shape, np.nan)
                    if a is None
                    else np.asarray(a, float).reshape((len(b.X),) + shape)
                )
            return (np.concatenate(parts) if parts else np.full((0,) + shape, np.nan)).astype(
                np.float32
            )

        ori_ = per_point("Orientation")
        slip = r.latest("slip").astype(np.float32) if n else np.empty(0, np.float32)
        rel = r.latest("reliability").astype(np.float32) if n else np.empty(0, np.float32)
        fv = cls(
            r.name,
            r.path,
            r.index,
            r.load,
            _finite(r.max_width),
            _finite(r.crack_area_pct),
            _finite(t.get("total")),
            _finite(t.get("detection", 0) + t.get("branches", 0) + t.get("kinematics", 0)),
            len(r.branches),
            r.n_points,
            X,
            Y,
            w,
            lines,
            nlx.astype(np.float32),
            nly.astype(np.float32),
            r.max_width_xy,
            nx,
            ny,
            off,
            props,
            ori_,
            slip,
            rel,
            per_point("kin_pts", (4, 2)),
            per_point("kin_disp", (4, 2)),
            np.array([b.aoi for b in r.branches], int),
            _mean_width(w),
        )
        fv.s_med = _finite(getattr(r, "spacing_median", np.nan))
        fv.s_p05 = _finite(getattr(r, "spacing_p05", np.nan))
        fv.s_p95 = _finite(getattr(r, "spacing_p95", np.nan))
        return fv


def _reset_legend(leg, entries) -> None:
    """Fill a legend from scratch: the grid layout of a pyqtgraph legend keeps the rows of
    removed entries, so removing and re-adding entries leaves growing gaps."""
    leg.clear()
    lay = QGraphicsGridLayout()
    lay.setVerticalSpacing(leg.layout.verticalSpacing())
    lay.setHorizontalSpacing(leg.layout.horizontalSpacing())
    leg.setLayout(lay)  # Qt deletes the old layout
    leg.layout = lay
    leg.rowCount = 1
    for item, name in entries:
        leg.addItem(item, name)


def _mean_width(w: np.ndarray) -> float:
    """Mean crack width [mm] over all crack points with a finite width (the points are
    evenly spaced along the cracks, so this is the length-weighted mean; closing, i.e.
    negative, widths count as they are, as in the crack area)."""
    w = np.asarray(w, float)
    ok = np.isfinite(w)
    return float(np.mean(w[ok])) if ok.any() else np.nan


# =========================================================================== parameters dialog
def _dspin(value, lo, hi, step=0.1, decimals=3, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(" " + suffix)
    return w


def _ispin(value, lo, hi, step=1, suffix=""):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(" " + suffix)
    return w
