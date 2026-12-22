"""Build the map toolbar, linked camera view and plot panels."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QTransform,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..overlays import (
    DIFF_MODES,
    OVERLAYS,
    Overlay,
    auto_levels,
    grid_affine,
)
from .shared import (
    RED,
    FrameView,
    _cmap,
    _dspin,
    _ispin,
    _qtransform,
)


class MapControls:
    """Build the map toolbar, linked camera view and plot panels."""

    def _build_map_toolbar(self) -> QVBoxLayout:
        """Row 1 as ACDM-RT (crack pattern / crack kinematics / max. w point); row 2 the
        display parameters (in ACDM hidden in the 'Visualisation' dialog); row 3 overlays."""
        box = QVBoxLayout()
        box.setSpacing(1)
        qs = self.qs

        def flag(key, default):
            v = qs.value(key, default)
            return v in (True, "true") if not isinstance(v, bool) else v

        def check(text, key, default, tip=""):
            cb = QCheckBox(text)
            cb.setChecked(flag(key, default))
            cb.setToolTip(tip)
            cb.toggled.connect(lambda on, k=key: (qs.setValue(k, on), self._redraw_map()))
            return cb

        # --- row 1: what is drawn (ACDM-RT check boxes + extras)
        r1 = QHBoxLayout()
        self.show_lines = check("Crack pattern", "show_lines", True, "Crack lines")
        self.show_kin = check(
            "Crack kinematics",
            "show_kin",
            True,
            "Crack kinematics: vectors (as ACDM) or bands (as ACDM-RT), "
            "see the bar below. Hover a crack point for its values and its "
            "reference points.",
        )
        self.show_max = check(
            "Max. w point", "show_max", True, "Circle at the point of the maximum crack width"
        )
        self.show_pts = check(
            "Crack widths (colour)",
            "show_pts",
            False,
            "Crack points coloured and sized by the crack width (colour bar 'crack width')",
        )
        self.fam_colors = check(
            "Family colours",
            "fam_colors",
            True,
            "Draw cracks and bands in the colour of their crack family "
            "(cracks in no family: black)",
        )
        self.frame_lbl = QLabel("")
        self.frame_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.frame_lbl.setMinimumWidth(80)
        for w in (self.show_lines, self.show_kin, self.show_max, self.show_pts, self.fam_colors):
            r1.addWidget(w)
        r1.addWidget(self.frame_lbl, 1)

        # --- row 2: display parameters, at hand
        r2 = QHBoxLayout()
        self.kin_style = QComboBox()
        self.kin_style.addItem("Vectors (ACDM)", "vectors")
        self.kin_style.addItem("Bands (ACDM-RT)", "bands")
        self.kin_style.setToolTip(
            "Vectors: as ACDM's 'kinematic vectors' - every crack point moved by its crack\n"
            "displacement x scale (red kinematic line), grey help lines from the crack points.\n"
            "Bands: as the ACDM-RT real-time plot - filled band of the crack opening."
        )
        k = self.kin_style.findData(qs.value("kin_style", "vectors"))
        self.kin_style.setCurrentIndex(max(k, 0))
        self.kin_comp = QComboBox()
        self.kin_comp.addItem("opening + sliding", "full")
        self.kin_comp.addItem("opening", "opening")
        self.kin_comp.addItem("sliding", "sliding")
        self.kin_comp.setToolTip(
            "Displacement drawn (ACDM: full crack displacement vector / "
            "crack opening only / crack slip only)"
        )
        k = self.kin_comp.findData(qs.value("kin_comp", "full"))
        self.kin_comp.setCurrentIndex(max(k, 0))
        self.vec_spin = _dspin(float(qs.value("vec_scale", 20.0) or 20.0), 0.1, 5000.0, 5.0, 1, "x")
        self.vec_spin.setToolTip("Scale of the kinematic vectors (ACDM: 20)")
        self.hl_spin = _ispin(int(qs.value("help_lines", 3) or 0), 0, 100)
        self.hl_spin.setSpecialValueText("none")
        self.hl_spin.setToolTip(
            "A grey help line from every n-th crack point to its moved "
            "position (ACDM: 3); none: no help lines"
        )
        self.band_spin = _dspin(float(qs.value("band_scale", 0.0) or 0.0), 0.0, 2000.0, 5.0, 0, "x")
        self.band_spin.setSpecialValueText("auto (60 / 30)")
        self.band_spin.setToolTip(
            "Scale of the crack kinematics bands (band width = scale x "
            "crack width).\nauto: 60, or 30 once the maximum crack width "
            "reaches its threshold (as ACDM-RT)."
        )
        try:
            minw = float(qs.value("min_width", -0.001))
        except (TypeError, ValueError):
            minw = -0.001
        self.minw_spin = _dspin(minw, -0.001, 10.0, 0.01, 3, "mm")
        self.minw_spin.setSpecialValueText("off")
        self.minw_spin.setToolTip(
            "Crack widths up to this value are not drawn (vectors, bands, "
            "coloured points); off: all, also negative (closing) widths, "
            "as ACDM's default"
        )
        self.linew_spin = _dspin(float(qs.value("line_width", 1.0) or 1.0), 0.5, 8.0, 0.5, 1)
        self.linew_spin.setToolTip("Line width of the crack pattern")
        for sp, key in (
            (self.band_spin, "band_scale"),
            (self.minw_spin, "min_width"),
            (self.linew_spin, "line_width"),
            (self.vec_spin, "vec_scale"),
            (self.hl_spin, "help_lines"),
        ):
            sp.setMaximumWidth(120)
            sp.valueChanged.connect(lambda v, k=key: (qs.setValue(k, v), self._draw_cracks()))
        for cb, key in ((self.kin_style, "kin_style"), (self.kin_comp, "kin_comp")):
            cb.currentIndexChanged.connect(
                lambda _i, c=cb, k=key: (qs.setValue(k, c.currentData()), self._kin_style_changed())
            )
        self.lock_cb = QCheckBox("Fix colour scales")
        self.lock_cb.setToolTip(
            "Keep the colour bar ranges when moving between files (otherwise "
            "they adapt to each file).\nDragging a colour bar fixes it too; "
            "right-click a colour bar to change its colour map."
        )
        self.lock_cb.toggled.connect(self._lock_toggled)
        self.cam_cb = QCheckBox("Camera image beside")
        self.cam_cb.setToolTip(
            "Show the camera image (brightness) of the same file in a second "
            "plot next to the map; zoom, pan and the cursor are linked."
        )
        self.cam_cb.setChecked(flag("cam_panel", False))
        self.cam_cb.toggled.connect(self._cam_toggled)
        self.scale_lbl = QLabel("Scale")
        self.hl_lbl = QLabel("Help lines every")
        r2.addWidget(QLabel("Kinematics"))
        r2.addWidget(self.kin_style)
        r2.addWidget(self.kin_comp)
        r2.addWidget(self.scale_lbl)
        r2.addWidget(self.vec_spin)
        r2.addWidget(self.band_spin)
        r2.addWidget(self.hl_lbl)
        r2.addWidget(self.hl_spin)
        for text, w in (("Min. width", self.minw_spin), ("Line width", self.linew_spin)):
            r2.addWidget(QLabel(text))
            r2.addWidget(w)
        r2.addStretch(1)

        # --- row 3: background overlay
        r3 = QHBoxLayout()
        self.bg_mode = QComboBox()
        for ov in OVERLAYS:
            self.bg_mode.addItem(ov.label, ov.key)
        k = self.bg_mode.findData(qs.value("overlay", "aoi"))
        self.bg_mode.setCurrentIndex(max(k, 0))
        self.bg_mode.currentIndexChanged.connect(self._overlay_changed)
        self.diff_mode = QComboBox()
        for key, text in DIFF_MODES:
            self.diff_mode.addItem(text, key)
        self.diff_mode.setToolTip(
            "Show the overlay itself, or its change since the previous "
            "processed file or since the reference stage.\nCamera images "
            "are aligned on the specimen before subtracting."
        )
        k = self.diff_mode.findData(qs.value("overlay_diff", "value"))
        self.diff_mode.setCurrentIndex(max(k, 0))
        self.diff_mode.currentIndexChanged.connect(self._overlay_changed)
        self.diff_mode.setEnabled(self.bg_mode.currentData() != "aoi")
        self.sp_cracks = QComboBox()
        self.sp_cracks.setToolTip(
            "Cracks used for the crack spacing: all cracks, or only the cracks of one crack "
            "family (the other cracks are then ignored, i.e. the paths may cross them)."
        )
        self.sp_cracks.addItem("all cracks", "")
        self.sp_cracks.currentIndexChanged.connect(self._overlay_changed)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setFixedWidth(90)
        self.opacity.setToolTip("Transparency of the overlay: left transparent, right opaque")
        try:
            self.opacity.setValue(int(qs.value("overlay_opacity", 100)))
        except (TypeError, ValueError):
            self.opacity.setValue(100)
        self.opacity.valueChanged.connect(self._opacity_changed)
        self.opacity_lbl = QLabel(f"{self.opacity.value()} %")
        self.opacity_lbl.setMinimumWidth(34)
        self.under_cb = QCheckBox("over image")
        self.under_cb.setToolTip(
            "Draw the camera image (brightness) of the same file under the "
            "overlay; lower the opacity to see it through the overlay."
        )
        self.under_cb.setChecked(flag("overlay_under_image", False))
        self.under_cb.toggled.connect(self._under_toggled)
        r3.addWidget(QLabel("Overlay"))
        r3.addWidget(self.bg_mode)
        r3.addWidget(self.diff_mode)
        r3.addWidget(self.sp_cracks)
        r3.addWidget(QLabel("Opacity"))
        r3.addWidget(self.opacity)
        r3.addWidget(self.opacity_lbl)
        r3.addWidget(self.under_cb)
        r3.addWidget(self.lock_cb)
        r3.addWidget(self.cam_cb)
        r3.addStretch(1)

        self.overlay_lbl = QLabel("")
        self.overlay_lbl.setStyleSheet("color:#666;")
        self.overlay_lbl.setTextFormat(Qt.RichText)
        for r in (r1, r2, r3):
            box.addLayout(r)
        box.addWidget(self.overlay_lbl)
        self._kin_style_changed(redraw=False)
        return box

    def _kin_style_changed(self, redraw: bool = True):
        vec = self.kin_style.currentData() == "vectors"
        for w in (self.vec_spin, self.hl_spin, self.hl_lbl, self.kin_comp):
            w.setVisible(vec)
        self.band_spin.setVisible(not vec)
        if redraw:
            self._draw_cracks()

    def _build_map(self) -> QWidget:
        self.map_widget = pg.GraphicsLayoutWidget()
        self.map_widget.setBackground("w")
        self.map = self.map_widget.addPlot(row=0, col=0)
        self.map.setAspectLocked(True)
        self.map.setLabel("bottom", "X [mm]")
        self.map.setLabel("left", "Y [mm]")
        self.under = pg.ImageItem()  # camera image under the overlay (optional)
        self.under.setZValue(-10)
        self.under.setVisible(False)
        self._grey_lut = _cmap("CET-L1").getLookupTable(nPts=256)
        self.map.addItem(self.under)
        self.bg = pg.ImageItem()  # overlay of AOI 1 (and the camera image)
        self.bg.setOpacity(self.opacity.value() / 100)
        self.map.addItem(self.bg)
        self.bgs: list[pg.ImageItem] = [self.bg]  # one overlay image per VIC AOI
        self.lines = pg.PlotDataItem(pen=pg.mkPen("k", width=1), connect="finite")
        self.lines.setZValue(5)
        self.map.addItem(self.lines)
        self.points = pg.ScatterPlotItem(size=6, pen=None)
        self.map.addItem(self.points)
        self.points.setZValue(6)
        # ACDM kinematic vectors: grey help lines, red kinematic line
        self.help_item = pg.PlotDataItem(pen=pg.mkPen("#bdbdbd", width=1), connect="finite")
        self.help_item.setZValue(4)
        self.map.addItem(self.help_item)
        self.kinl_item = pg.PlotDataItem(pen=pg.mkPen("r", width=1), connect="finite")
        self.kinl_item.setZValue(6)
        self.map.addItem(self.kinl_item)
        # hover: crack point, its reference points / lines and their motion, values
        self.hv_pt = pg.ScatterPlotItem(
            size=12, symbol="o", pen=pg.mkPen("k", width=2), brush=pg.mkBrush(255, 255, 255, 0)
        )
        self.hv_lines = pg.PlotDataItem(pen=pg.mkPen("#1565c0", width=2))  # lip A
        self.hv_lines_b = pg.PlotDataItem(pen=pg.mkPen("#2e7d32", width=2))  # lip B
        self.hv_pts = pg.ScatterPlotItem(size=8, pen=pg.mkPen("w", width=1))
        self.hv_mov = pg.PlotDataItem(pen=pg.mkPen("#ff6f00", width=2), connect="finite")
        self.hv_tip = pg.ScatterPlotItem(size=7, symbol="o", pen=None, brush="#ff6f00")
        self.hv_text = pg.TextItem(
            anchor=(0, 1), color="k", fill=pg.mkBrush(255, 255, 255, 235), border=pg.mkPen("#888")
        )
        for z, it in enumerate(
            (
                self.hv_lines,
                self.hv_lines_b,
                self.hv_mov,
                self.hv_pts,
                self.hv_tip,
                self.hv_pt,
                self.hv_text,
            )
        ):
            it.setZValue(20 + z)
            it.setVisible(False)
            self.map.addItem(it, ignoreBounds=True)
        self.maxpt = pg.ScatterPlotItem(size=16, symbol="o", pen=pg.mkPen("b", width=2), brush=None)
        self.maxpt.setZValue(7)
        self.map.addItem(self.maxpt)
        # crack-width colour bar: drives the colours of the crack points (also after the
        # colour map is changed with a right-click on the bar)
        self.cbar = pg.ColorBarItem(
            values=(0, 0.3),
            colorMap=_cmap("turbo"),
            interactive=True,
            rounding=0.005,
            label="crack width [mm]",
            width=15,
        )
        self.cbar.sigLevelsChanged.connect(self._width_bar_dragged)
        # overlay colour bar: linked to the background image
        self.bg_cbar = pg.ColorBarItem(
            values=(0, 1), colorMap=_cmap("viridis"), interactive=True, label="", width=15
        )
        self.bg_cbar.setImageItem(self.bgs)
        self.bg_cbar.sigLevelsChanged.connect(self._bg_bar_dragged)
        self._show_bar(self.cbar, 1, True)

        # camera image beside the map (same coordinates, linked view)
        self.cam_plot = pg.PlotItem()
        self.cam_plot.setAspectLocked(True)
        self.cam_plot.setLabel("bottom", "X [mm]")
        self.cam_plot.setLabel("left", "Y [mm]")
        # linked by view centre and scale (mm per screen pixel): linking the X and Y ranges
        # directly fights with the locked aspect ratio when the two plots differ in shape
        self._syncing = False
        self._cam_synced = False  # the panel follows the map until it has been synced
        self.cam_plot.vb.disableAutoRange()
        self.map.vb.sigRangeChanged.connect(lambda *_: self._sync_views(self.map, self.cam_plot))
        self.cam_plot.vb.sigRangeChanged.connect(
            lambda *_: self._sync_views(self.cam_plot, self.map)
        )
        self.cam_img = pg.ImageItem()
        self.cam_plot.addItem(self.cam_img)
        self.cam_cbar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=_cmap("CET-L1"),
            interactive=True,
            rounding=1.0,
            label="brightness [grey level]",
            width=15,
        )
        self.cam_cbar.setImageItem(self.cam_img)
        self.cam_cbar.sigLevelsChanged.connect(self._cam_bar_dragged)
        self._cam_levels: tuple[float, float] | None = None
        cross = dict(symbol="+", size=22, pen=pg.mkPen("#e91e63", width=2), brush=None)
        self.cross_map = pg.ScatterPlotItem(**cross)
        self.cross_cam = pg.ScatterPlotItem(**cross)
        self.map.addItem(self.cross_map)
        self.cam_plot.addItem(self.cross_cam)
        for c in (self.cross_map, self.cross_cam):
            c.setZValue(100)
        self.map_widget.scene().sigMouseMoved.connect(self._mirror_cursor)
        self.map_widget.scene().sigMouseMoved.connect(self._hover)
        return self.map_widget

    def _sync_views(self, src: pg.PlotItem, dst: pg.PlotItem):
        """Give ``dst`` the same view centre and the same mm per screen pixel as ``src``."""
        if self._syncing or 3 not in self._bars_shown:
            return
        if src is self.cam_plot and not self._cam_synced:
            return
        (x0, x1), (y0, y1) = src.vb.viewRange()
        sw, dw, dh = src.vb.width(), dst.vb.width(), dst.vb.height()
        if sw <= 1 or dw <= 1 or dh <= 1:
            return
        scale = (x1 - x0) / sw
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self._syncing = True
        try:
            dst.vb.setRange(
                xRange=(cx - dw * scale / 2, cx + dw * scale / 2),
                yRange=(cy - dh * scale / 2, cy + dh * scale / 2),
                padding=0,
            )
        finally:
            self._syncing = False
        if dst is self.cam_plot:
            self._cam_synced = True

    def _show_panel(self, show: bool):
        was = 3 in self._bars_shown
        self._show_bar(self.cam_plot, 3, show)
        self._show_bar(self.cam_cbar, 4, show)
        if show and not was:
            self._cam_synced = False
            QTimer.singleShot(0, lambda: self._sync_views(self.map, self.cam_plot))
        lay = self.map_widget.ci.layout
        lay.setColumnStretchFactor(0, 1)
        lay.setColumnStretchFactor(3, 1 if show else 0)
        if not show:
            self.cross_map.setData([])
            self.cross_cam.setData([])

    def _opacity_changed(self, v: int):
        self.qs.setValue("overlay_opacity", v)
        self.opacity_lbl.setText(f"{v} %")
        for b in self.bgs:
            b.setOpacity(v / 100)

    def _setup_aoi_items(self):
        """One overlay image per VIC AOI (each on its own grid), all on the overlay bar."""
        refs = self.processor.refs if self.processor else []
        while len(self.bgs) > max(1, len(refs)):
            self.map.removeItem(self.bgs.pop())
        while len(self.bgs) < len(refs):
            b = pg.ImageItem()
            b.setZValue(self.bg.zValue())
            self.map.addItem(b)
            self.bgs.append(b)
        for b in self.bgs:
            b.setOpacity(self.opacity.value() / 100)
        self.bg_cbar.setImageItem(self.bgs)
        self._grid_trs = []
        self._grid_affs = []
        for r in refs or [None]:
            aff = grid_affine(r) if r is not None else None
            self._grid_trs.append(_qtransform(aff) if aff else QTransform())
            self._grid_affs.append(aff)
        self._spacings.clear()

    def _under_toggled(self, on: bool):
        self.qs.setValue("overlay_under_image", on)
        self._redraw_map()

    def _draw_under(self, ov: Overlay, fv: FrameView | None) -> str:
        """Camera image under the overlay (grey). Returns a note for the label."""
        if not self.under_cb.isChecked() or ov.kind == "image" or self.processor is None:
            self.under.setVisible(False)
            return ""
        src = fv.path if fv is not None else self.processor.ref.path
        try:
            img, aff, img_path = self._image_of(src)
        except Exception as exc:  # noqa: BLE001
            self.under.setVisible(False)
            return f" <span style='color:{RED}'>(no image underneath: {exc})</span>"
        self.under.setImage(img, autoLevels=False, levels=auto_levels(img, "image"))
        self.under.setLookupTable(self._grey_lut)
        self.under.setTransform(_qtransform(aff))
        self.under.setVisible(True)
        return f", over {img_path.name}"

    def _cam_toggled(self, on: bool):
        self.qs.setValue("cam_panel", on)
        self._redraw_map()

    def _cam_bar_dragged(self, bar):
        self._cam_levels = tuple(bar.levels())
        self._fix_scales()

    def _mirror_cursor(self, pos):
        """Mouse over one plot: mark the same point (X, Y) in the other one."""
        if 3 not in self._bars_shown:
            return
        for here, there, own in (
            (self.map, self.cross_cam, self.cross_map),
            (self.cam_plot, self.cross_map, self.cross_cam),
        ):
            if here.vb.sceneBoundingRect().contains(pos):
                pt = here.vb.mapSceneToView(pos)
                there.setData([pt.x()], [pt.y()])
                own.setData([])
                return
        self.cross_map.setData([])
        self.cross_cam.setData([])

    def _draw_panel(self, fv: FrameView | None):
        """Camera image of the file shown on the map, in the plot beside it."""
        show = self.cam_cb.isChecked() and self.processor is not None
        self._show_panel(show)
        if not show:
            return
        src = fv.path if fv is not None else self.processor.ref.path
        try:
            img, aff, img_path = self._image_of(src)
        except Exception as exc:  # noqa: BLE001
            self.cam_img.clear()
            self.cam_plot.setTitle(f"<span style='color:{RED}'>{exc}</span>", size="9pt")
            return
        if self.lock_cb.isChecked() and self._cam_levels:
            lv = self._cam_levels
        else:
            lv = auto_levels(img, "image")
            if self.lock_cb.isChecked():
                self._cam_levels = lv
        self.cam_img.setImage(img, autoLevels=False, levels=lv)
        self.cam_img.setTransform(_qtransform(aff))
        self.cam_cbar.setLevels(lv)
        self.cam_plot.setTitle(
            f"Camera image {img_path.name}" + ("" if fv is not None else " (reference)"), size="9pt"
        )

    def _show_bar(self, bar, col: int, show: bool):
        """Add/remove a colour bar (or the camera plot) to the right of the map (hidden items
        take no space)."""
        if show and col not in self._bars_shown:
            self.map_widget.addItem(bar, row=0, col=col)
            self._bars_shown.add(col)
        elif not show and col in self._bars_shown:
            self.map_widget.removeItem(bar)
            self._bars_shown.discard(col)
