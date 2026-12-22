"""Navigate processed frames and update measurement plots."""

from __future__ import annotations

import math
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..processing import FrameResult
from .shared import (
    FrameView,
    _finite,
    _reset_legend,
)


class HistoryPanel:
    """Navigate processed frames and update measurement plots."""

    def _build_history_bar(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(4, 2, 4, 2)
        self.prev_btn = QToolButton()
        self.prev_btn.setArrowType(Qt.LeftArrow)
        self.prev_btn.setToolTip("Previous file (Left arrow)")
        self.prev_btn.clicked.connect(lambda: self.step_view(-1))
        self.next_btn = QToolButton()
        self.next_btn.setArrowType(Qt.RightArrow)
        self.next_btn.setToolTip("Next file (Right arrow)")
        self.next_btn.clicked.connect(lambda: self.step_view(+1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setTracking(True)
        self.slider.setToolTip("Scroll through all processed files")
        self.slider.valueChanged.connect(self._slider_moved)
        self.pos_lbl = QLabel("no files yet")
        self.pos_lbl.setMinimumWidth(170)
        self.live_btn = QPushButton("● LIVE")
        self.live_btn.setCheckable(True)
        self.live_btn.setChecked(True)
        self.live_btn.setToolTip("Follow the newest file (End)")
        self.live_btn.clicked.connect(self.go_live)
        h.addWidget(self.prev_btn)
        h.addWidget(self.slider, 1)
        h.addWidget(self.next_btn)
        h.addWidget(self.pos_lbl)
        h.addWidget(self.live_btn)
        for key, fn in (
            (Qt.Key_Left, lambda: self.step_view(-1)),
            (Qt.Key_Right, lambda: self.step_view(+1)),
            (Qt.Key_End, self.go_live),
            (Qt.Key_Home, lambda: self.show_frame(0, user=True)),
        ):
            sc = QShortcut(QKeySequence(key), self.map_widget, activated=fn)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
        self._style_live()
        return bar

    def _build_series(self) -> QWidget:
        """The two time plots of ACDM-RT: processing time (kinematics, total) and maximum crack
        width (left axis) with crack area (right axis); plus one dashed line per crack family."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.xaxis = QComboBox()
        self.xaxis.addItems(["File number", "Load", "Sequence"])
        self.xaxis.currentIndexChanged.connect(self._redraw_series)
        self.window_cb = QCheckBox("Last 200 only")
        self.window_cb.setChecked(True)
        self.window_cb.toggled.connect(self._redraw_series)
        self.wplot = QComboBox()
        for text, key in (("Max.", "max"), ("Mean", "mean"), ("Max. + mean", "both")):
            self.wplot.addItem(text, key)
        k = self.wplot.findData(self.qs.value("width_plot", "max"))
        self.wplot.setCurrentIndex(max(k, 0))
        self.wplot.setToolTip(
            "Crack width plotted over time (also per crack family):\n"
            "max.: maximum over all crack points and evaluated stages,\n"
            "mean: mean over all crack points at the processed stage"
        )
        self.wplot.currentIndexChanged.connect(self._width_plot_changed)
        self.lplot = QComboBox()
        for text, key in (
            ("Processing time", "time"),
            ("Crack spacing", "spacing"),
        ):
            self.lplot.addItem(text, key)
        k = self.lplot.findData(self.qs.value("left_plot", "time"))
        self.lplot.setCurrentIndex(max(k, 0))
        self.lplot.setToolTip("Plot processing time or crack spacing for each stage.")
        self.lplot.currentIndexChanged.connect(self._left_plot_changed)
        row.addWidget(QLabel("x axis:"))
        row.addWidget(self.xaxis)
        row.addWidget(QLabel("  left plot:"))
        row.addWidget(self.lplot)
        row.addWidget(QLabel("  crack width:"))
        row.addWidget(self.wplot)
        row.addWidget(self.window_cb)
        row.addWidget(QLabel("  (click a point to show that file)"))
        row.addStretch(1)
        v.addLayout(row)

        self.ts = pg.GraphicsLayoutWidget()
        self.ts.setBackground("w")
        self.ts.setMinimumHeight(160)
        self.p_time = self.ts.addPlot(row=0, col=0, title="Processing time [s]")
        self.p_w = self.ts.addPlot(row=0, col=1, title="Max. crack width / crack area")
        for p in (self.p_time, self.p_w):
            p.getAxis("left").enableAutoSIPrefix(False)
            p.getAxis("left").setWidth(42)
            p.titleLabel.setMaximumHeight(18)
            p.showGrid(x=True, y=True, alpha=0.15)
        leg = dict(
            offset=(4, 2), labelTextSize="7pt", verSpacing=-6, brush=pg.mkBrush(255, 255, 255, 200)
        )
        self.t_legend = self.p_time.addLegend(**leg)
        self.c_kin = self.p_time.plot(
            pen=pg.mkPen("b", width=1.5),
            symbol="o",
            symbolSize=3,
            symbolPen=None,
            symbolBrush="b",
            name="detection + kinematics",
        )
        self.c_total = self.p_time.plot(
            pen=pg.mkPen("r", width=1.5),
            symbol="o",
            symbolSize=3,
            symbolPen=None,
            symbolBrush="r",
            name="total",
        )
        # crack spacing (instead of the processing time): median, 5-95 % range shaded
        sp_col = "#6a1b9a"
        self.c_s05 = self.p_time.plot(pen=pg.mkPen(sp_col, width=0.8, style=Qt.DotLine))
        self.c_s95 = self.p_time.plot(pen=pg.mkPen(sp_col, width=0.8, style=Qt.DotLine))
        self.c_sband = pg.FillBetweenItem(
            self.c_s05, self.c_s95, brush=pg.mkBrush(106, 27, 154, 40)
        )
        self.p_time.addItem(self.c_sband)
        self.c_smed = self.p_time.plot(
            pen=pg.mkPen(sp_col, width=1.5),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush=sp_col,
        )
        # max. width (left axis, blue) and crack area (right axis, red), as ACDM-RT
        self.w_legend = self.p_w.addLegend(**leg)
        self.c_w = self.p_w.plot(
            pen=pg.mkPen("b", width=1.5),
            symbol="o",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="b",
            name="max. width [mm]",
        )
        self.c_wm = self.p_w.plot(
            pen=pg.mkPen("#00897b", width=1.5),
            symbol="s",
            symbolSize=4,
            symbolPen=None,
            symbolBrush="#00897b",
            name="mean width [mm]",
        )
        self.vb_a = pg.ViewBox()
        self.p_w.showAxis("right")
        self.p_w.scene().addItem(self.vb_a)
        self.p_w.getAxis("right").linkToView(self.vb_a)
        self.vb_a.setXLink(self.p_w)
        ax_l, ax_r = self.p_w.getAxis("left"), self.p_w.getAxis("right")
        ax_l.setLabel("mm", color="b")
        ax_r.setLabel("%", color="r")
        ax_l.setPen("b")
        ax_l.setTextPen("b")
        ax_r.setPen("r")
        ax_r.setTextPen("r")
        ax_r.enableAutoSIPrefix(False)
        self.c_a = pg.PlotDataItem(
            pen=pg.mkPen("r", width=1.5), symbol="o", symbolSize=4, symbolPen=None, symbolBrush="r"
        )
        self.vb_a.addItem(self.c_a)
        self.w_legend.addItem(self.c_a, "crack area [%]")

        def _geom():
            self.vb_a.setGeometry(self.p_w.vb.sceneBoundingRect())
            self.vb_a.linkedViewChanged(self.p_w.vb, self.vb_a.XAxis)

        self.p_w.vb.sigResized.connect(_geom)
        self.l_w = pg.InfiniteLine(angle=0, pen=pg.mkPen("b", style=Qt.DashLine))
        self.l_a = pg.InfiniteLine(angle=0, pen=pg.mkPen("r", style=Qt.DashLine))
        self.p_w.addItem(self.l_w)
        self.vb_a.addItem(self.l_a)
        self.cursors = []
        for p in (self.p_time, self.p_w):
            c = pg.InfiniteLine(angle=90, pen=pg.mkPen("#1565c0", width=1.5))
            c.setVisible(False)
            p.addItem(c)
            self.cursors.append(c)
        self.p_w.setXLink(self.p_time)
        for curve in (
            self.c_total,
            self.c_kin,
            self.c_w,
            self.c_wm,
            self.c_a,
            self.c_smed,
        ):
            curve.sigPointsClicked.connect(self._point_clicked)
        self._series_x = np.empty(0)
        self._series_rows = np.empty(0, int)
        self._apply_width_plot()
        self._rebuild_w_legend()
        self._apply_left_plot()
        v.addWidget(self.ts, 1)
        return box

    # ------------------------------------------------------------------ history / live
    def clear_history(self):
        self.history.clear()
        self.val_w.setText("-")
        self.val_a.setText("-")
        self._thresholds_changed()
        self._fields.clear()
        self._images.clear()
        self._diffs.clear()
        self._spacings.clear()
        self.current = None
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.blockSignals(False)
        self.go_live()
        self._redraw_map()
        self._redraw_series()
        self._update_position()

    def on_result(self, r: FrameResult):
        """New file processed (GUI thread). Never raises: errors are logged."""
        try:
            fv = FrameView.from_result(r, self.processor.ref.step if self.processor else 1.0)
            self.history.append(fv)
            for k, ref in enumerate(self.processor.refs if self.processor else []):
                if k < len(r.e1s):
                    self._cache_field(
                        (str(r.path), self.settings.dic.strain_field + ref.suffix), r.e1s[k]
                    )
                if k < len(r.bws):
                    self._cache_field(
                        (str(r.path), "__bw__" + ref.suffix), np.asarray(r.bws[k], bool)
                    )
            if r.spacings and len(r.spacings) == len(self.processor.refs):
                aois = [ref.aoi for ref in self.processor.refs]
                counts = [sum(1 for b in r.branches if b.aoi == a) for a in aois]
                offs = [int(v) for v in np.cumsum([0] + counts[:-1])]
                self._spacings[(str(r.path), None)] = (list(r.spacings), offs)
                while len(self._spacings) > self.SPACING_CACHE:
                    self._spacings.popitem(last=False)
            self._update_latest(fv)
            n = len(self.history)
            self.slider.blockSignals(True)
            self.slider.setRange(0, n - 1)
            if self.live:
                self.slider.setValue(n - 1)
            self.slider.blockSignals(False)
            if self.live:
                self.show_frame(n - 1)
            else:
                self._update_position()
            self._redraw_series()
            self.status_lbl.setText(f"Last file: {r.name}")
        except Exception:  # noqa: BLE001
            self.log("Display error:\n" + traceback.format_exc(limit=3))

    def _update_latest(self, fv: FrameView):
        """Lamps and values always refer to the newest file, also while scrolling back."""
        self.val_w.setText("-" if math.isnan(fv.wmax) else f"{fv.wmax:.3f} mm")
        self.val_a.setText("-" if math.isnan(fv.area) else f"{fv.area:.3f} %")
        self._thresholds_changed()

    def show_frame(self, i: int, user: bool = False):
        if not self.history:
            return
        i = int(np.clip(i, 0, len(self.history) - 1))
        if user:
            self.live = i == len(self.history) - 1
            self._style_live()
        self.current = i
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        self._redraw_map()
        self._update_position()
        self._update_cursor()
        self._update_family_metrics()

    def _slider_moved(self, value: int):
        self.show_frame(value, user=True)

    def step_view(self, delta: int):
        if self.history:
            cur = self.current if self.current is not None else len(self.history) - 1
            self.show_frame(cur + delta, user=True)

    def go_live(self, *_):
        self.live = True
        self._style_live()
        if self.history:
            self.show_frame(len(self.history) - 1)

    def _style_live(self):
        if not hasattr(self, "live_btn"):
            return
        self.live_btn.setChecked(self.live)
        if self.live:
            self.live_btn.setStyleSheet(
                "QPushButton{background:#d32f2f;color:white;font-weight:bold;"
                "border-radius:4px;padding:3px 10px;}"
            )
        else:
            self.live_btn.setStyleSheet(
                "QPushButton{background:#e0e0e0;color:#555;font-weight:bold;"
                "border-radius:4px;padding:3px 10px;}"
            )

    def _update_position(self):
        n = len(self.history)
        if not n or self.current is None:
            self.pos_lbl.setText("no files yet")
            self.frame_lbl.setText("")
            return
        fv = self.history[self.current]
        behind = n - 1 - self.current
        tail = "  (live)" if self.live else (f"  ({behind} newer)" if behind else "")
        self.pos_lbl.setText(f"{self.current + 1} / {n}{tail}")
        wtxt = "-" if math.isnan(fv.wmax) else f"{fv.wmax:.3f} mm"
        self.frame_lbl.setText(
            f"<b>{fv.name}</b>   |   {fv.n_branches} cracks, {fv.n_points} points, "
            f"w max {wtxt}, {1000 * (fv.t_total if fv.t_total == fv.t_total else 0):.0f} ms"
        )
        self.prev_btn.setEnabled(self.current > 0)
        self.next_btn.setEnabled(self.current < n - 1)

    # ------------------------------------------------------------------ drawing
    def _thresholds_changed(self, *_):
        self.l_w.setValue(self.wmax_thr.value())
        self.l_a.setValue(self.area_thr.value())
        if hasattr(self, "band_spin") and self.band_spin.value() == 0 and self.history:
            self._draw_cracks()  # auto band scale depends on the threshold
        if not self.history:
            self.lamp_w.set(None)
            self.lamp_a.set(None)
            return
        fv = self.history[-1]
        self.lamp_w.set(None if math.isnan(fv.wmax) else bool(fv.wmax >= self.wmax_thr.value()))
        self.lamp_a.set(None if math.isnan(fv.area) else bool(fv.area >= self.area_thr.value()))

    def _series_xy(self):
        n = len(self.history)
        start = max(0, n - 200) if self.window_cb.isChecked() else 0
        rows = np.arange(start, n)
        h = self.history[start:]
        mode = self.xaxis.currentIndex()
        if mode == 0:
            x = np.array([fv.index if fv.index is not None else np.nan for fv in h], float)
            label = "file number"
        elif mode == 1:
            x = np.array([_finite(fv.load) for fv in h], float)
            label = "load"
        else:
            x = rows.astype(float)
            label = "sequence"
        return rows, x, label

    def _redraw_series(self, *_):
        try:
            rows, x, label = self._series_xy()
            self._series_rows, self._series_x = rows, x
            h = self.history[rows[0] :] if len(rows) else []
            for curve, key in (
                (self.c_total, "t_total"),
                (self.c_kin, "t_core"),
                (self.c_w, "wmax"),
                (self.c_wm, "wmean"),
                (self.c_a, "area"),
                (self.c_smed, "s_med"),
                (self.c_s05, "s_p05"),
                (self.c_s95, "s_p95"),
            ):
                y = np.array([getattr(fv, key) for fv in h], float)
                ok = np.isfinite(x) & np.isfinite(y)
                curve.setData(x[ok], y[ok], data=rows[ok])
            self._apply_width_plot()
            self._apply_left_plot()
            self.vb_a.enableAutoRange(axis=pg.ViewBox.YAxis)
            self._redraw_family_series(x, rows, h)
            self._rebuild_w_legend()
            for p in (self.p_time, self.p_w):
                p.setLabel("bottom", label)
            self._update_cursor()
        except Exception:  # noqa: BLE001
            self.log("Display error:\n" + traceback.format_exc(limit=3))

    def _redraw_family_series(self, x, rows, h):
        """Max. (dashed) and/or mean (dotted) crack width of each crack family, in the
        family colour, as chosen with 'crack width'."""
        fams = self.settings.families
        show_max, show_mean = self._width_plot_flags()
        for series, kind in ((self._fam_series, "max"), (self._fam_series_mean, "mean")):
            while len(series) > len(fams):
                self.p_w.removeItem(series.pop())
            while len(series) < len(fams):
                c = self.p_w.plot(connect="finite")
                c.sigPointsClicked.connect(self._point_clicked)
                series.append(c)
            shown = show_max if kind == "max" else show_mean
            for j, (f, c) in enumerate(zip(fams, series)):
                if kind == "max":
                    y = np.array([self._family_values(fv)[0][j] for fv in h], float)
                    style, sym = Qt.DashLine, "t"
                else:
                    y = np.array([self._family_wmean(fv)[j] for fv in h], float)
                    style, sym = Qt.DotLine, "s"
                ok = np.isfinite(x) & np.isfinite(y)
                c.setPen(pg.mkPen(f.color, width=1.5, style=style))
                c.setSymbol(sym)
                c.setSymbolSize(5)
                c.setSymbolBrush(f.color)
                c.setSymbolPen(None)
                c.setData(x[ok], y[ok], data=rows[ok])
                c.setVisible(f.enabled and shown)

    def _left_plot_changed(self, *_):
        self.qs.setValue("left_plot", self.lplot.currentData())
        self._apply_left_plot()
        self.p_time.enableAutoRange(axis=pg.ViewBox.YAxis)

    def _apply_left_plot(self):
        mode = self.lplot.currentData()
        spacing = mode == "spacing"
        for c in (self.c_kin, self.c_total):
            c.setVisible(mode == "time")
        for c in (self.c_smed, self.c_s05, self.c_s95, self.c_sband):
            c.setVisible(spacing)
        if spacing:
            n_ok = sum(1 for fv in self.history if np.isfinite(fv.s_med))
            off = "" if self.settings.spacing.enabled or n_ok else " - off (Parameters)"
            self.p_time.setTitle("Crack spacing [mm]" + off)
            # (a FillBetweenItem in a legend crashes pyqtgraph: the dotted limit line stands
            # for the band)
            entries = [(self.c_smed, "median"), (self.c_s95, "5-95 %")]
        else:
            self.p_time.setTitle("Processing time [s]")
            entries = [(self.c_kin, "detection + kinematics"), (self.c_total, "total")]
        self.p_time.titleLabel.setMaximumHeight(18)
        _reset_legend(self.t_legend, entries)

    def _width_plot_flags(self) -> tuple[bool, bool]:
        """(show max., show mean) crack width in the width plot."""
        mode = self.wplot.currentData()
        return mode in ("max", "both"), mode in ("mean", "both")

    def _apply_width_plot(self):
        """Show the max. and/or mean crack width curve (title, threshold line)."""
        show_max, show_mean = self._width_plot_flags()
        self.c_w.setVisible(show_max)
        self.c_wm.setVisible(show_mean)
        self.l_w.setVisible(show_max)  # the threshold refers to the max. width
        what = {
            (True, False): "Max. crack width",
            (False, True): "Mean crack width",
            (True, True): "Max. / mean crack width",
        }[(show_max, show_mean)]
        self.p_w.setTitle(what + " / crack area")
        self.p_w.titleLabel.setMaximumHeight(18)

    def _rebuild_w_legend(self):
        """Legend of the width plot, rebuilt from scratch: the grid layout of a pyqtgraph
        legend keeps the rows of removed entries, so removing and re-adding entries on every
        redraw leaves growing gaps."""
        entries = []
        if self.c_w.isVisible():
            entries.append((self.c_w, "max. width [mm]"))
        if self.c_wm.isVisible():
            entries.append((self.c_wm, "mean width [mm]"))
        entries.append((self.c_a, "crack area [%]"))
        for series, kind in ((self._fam_series, "max"), (self._fam_series_mean, "mean")):
            for f, c in zip(self.settings.families, series):
                if c.isVisible():
                    entries.append((c, f"w {kind} {f.name}"))
        _reset_legend(self.w_legend, entries)

    def _width_plot_changed(self, *_):
        self.qs.setValue("width_plot", self.wplot.currentData())
        self._redraw_series()

    def _update_cursor(self):
        x = math.nan
        if self.current is not None and len(self._series_rows):
            k = np.nonzero(self._series_rows == self.current)[0]
            if len(k):
                x = self._series_x[k[0]]
        for c in self.cursors:
            c.setVisible(math.isfinite(x))
            if math.isfinite(x):
                c.setValue(x)

    def _point_clicked(self, _curve, points, *_):
        if len(points):
            row = points[0].data()
            if row is not None:
                self.show_frame(int(row), user=True)
