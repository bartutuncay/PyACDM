"""Edit crack family rules and display per-family measurements."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QColor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..families import (
    PALETTE,
    PRESETS,
    FamilyDef,
    family_metrics,
    membership,
)
from .shared import (
    FrameView,
    _dspin,
    _mean_width,
)


class FamilyControls:
    """Edit crack family rules and display per-family measurements."""

    # ------------------------------------------------------------------ crack families
    FAM_COLS = [
        "",
        "",
        "Family",
        "Inclination [°]",
        "Length [mm]",
        "Area",
        "w max [mm]",
        "Area [%]",
        "Cracks",
    ]

    def _build_families(self) -> QWidget:
        """Crack families as rules (inclination, length, area), applied to every file."""
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(2, 2, 2, 2)
        bar = QHBoxLayout()
        add = QToolButton()
        add.setText("+ Family")
        add.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(add)
        for name, (lo, hi) in PRESETS.items():
            menu.addAction(
                f"{name}  ({lo:g}° … {hi:g}°)", lambda n=name, a=lo, b=hi: self._add_family(n, a, b)
            )
        menu.addSeparator()
        menu.addAction("All cracks", lambda: self._add_family("All", -90.0, 90.0))
        add.setMenu(menu)
        rm = QPushButton("Remove")
        rm.clicked.connect(self._remove_family)
        area = QPushButton("Area = view")
        area.setToolTip(
            "Restrict the selected family to the part of the specimen shown on the "
            "map (zoom there first). A crack belongs to it if all its points lie "
            "inside."
        )
        area.clicked.connect(self._family_area_from_view)
        whole = QPushButton("Whole")
        whole.setToolTip("The selected family applies to the whole specimen again")
        whole.clicked.connect(lambda: self._set_family_area(None))
        for w in (add, rm, area, whole):
            bar.addWidget(w)
        bar.addStretch(1)
        v.addLayout(bar)
        t = QTableWidget(0, len(self.FAM_COLS))
        t.setHorizontalHeaderLabels(self.FAM_COLS)
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        h = t.horizontalHeader()
        for c, wd in enumerate((22, 26, 84, 112, 112, 60, 70, 60, 46)):
            t.setColumnWidth(c, wd)
        h.setStretchLastSection(True)
        t.itemChanged.connect(self._family_item_changed)
        self.fam_table = t
        v.addWidget(t, 1)
        hint = QLabel(
            "Every file is classified automatically: a crack belongs to a family if "
            "its inclination (main axis, 0° = along X, counter-clockwise; a range like "
            "60° … −60° wraps around ±90°), its length and its position match. A crack "
            "can belong to several families. Results per family: dashed lines in the "
            "width plot, summary.csv and FAMILY in the result files."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666; font-size:8pt;")
        v.addWidget(hint)
        self._fill_family_table()
        return box

    def _fill_family_table(self):
        t = self.fam_table
        t.blockSignals(True)
        t.setRowCount(0)
        for f in self.settings.families:
            self._family_row(f)
        t.blockSignals(False)
        self._update_family_metrics()

    def _family_row(self, f: FamilyDef):
        t = self.fam_table
        r = t.rowCount()
        t.insertRow(r)
        on = QTableWidgetItem()
        on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        on.setCheckState(Qt.Checked if f.enabled else Qt.Unchecked)
        on.setToolTip("Family on / off")
        t.setItem(r, 0, on)
        col = QPushButton()
        col.setFixedSize(22, 18)
        col.setStyleSheet(f"background:{f.color}; border:1px solid #555;")
        col.setToolTip("Colour")
        col.clicked.connect(lambda _=False, b=col: self._pick_family_color(b))
        t.setCellWidget(r, 1, col)
        t.setItem(r, 2, QTableWidgetItem(f.name))

        def pair(a, b, lo, hi, step, dec, sp_a="", sp_b=""):
            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(1, 0, 1, 0)
            hl.setSpacing(2)
            s1, s2 = _dspin(a, lo, hi, step, dec), _dspin(b, lo, hi, step, dec)
            if sp_a:
                s1.setSpecialValueText(sp_a)
            if sp_b:
                s2.setSpecialValueText(sp_b)
            for sp in (s1, s2):
                sp.setButtonSymbols(QDoubleSpinBox.NoButtons)
                sp.setKeyboardTracking(False)
                sp.valueChanged.connect(self._families_from_table)
            hl.addWidget(s1)
            hl.addWidget(QLabel("…"))
            hl.addWidget(s2)
            return w, s1, s2

        wi, *_ = pair(f.incl_min, f.incl_max, -90, 90, 5, 0)
        wi.setToolTip("Inclination range [deg]; from > to wraps around ±90° (steep cracks)")
        t.setCellWidget(r, 3, wi)
        wl, *_ = pair(f.len_min, f.len_max, 0, 1e5, 5, 0, "0", "∞")
        wl.setToolTip("Length range [mm] (∞: no upper limit)")
        t.setCellWidget(r, 4, wl)
        ar = QTableWidgetItem(self._area_text(f.area))
        ar.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        ar.setData(Qt.UserRole, f.area)
        t.setItem(r, 5, ar)
        for c in (6, 7, 8):
            it = QTableWidgetItem("-")
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            t.setItem(r, c, it)

    @staticmethod
    def _area_text(area) -> str:
        if not area:
            return "all"
        x0, x1, y0, y1 = area
        return f"X {x0:.0f}…{x1:.0f}, Y {y0:.0f}…{y1:.0f}"

    def _families_from_table(self, *_):
        """Read the table into the settings (also used by the running processor)."""
        t = self.fam_table
        fams = []
        for r in range(t.rowCount()):
            col = t.cellWidget(r, 1).styleSheet().split("background:")[1].split(";")[0]
            spins_i = t.cellWidget(r, 3).findChildren(QDoubleSpinBox)
            spins_l = t.cellWidget(r, 4).findChildren(QDoubleSpinBox)
            fams.append(
                FamilyDef(
                    name=(t.item(r, 2).text() or f"Family {r + 1}").strip(),
                    color=col,
                    enabled=t.item(r, 0).checkState() == Qt.Checked,
                    incl_min=spins_i[0].value(),
                    incl_max=spins_i[1].value(),
                    len_min=spins_l[0].value(),
                    len_max=spins_l[1].value(),
                    area=t.item(r, 5).data(Qt.UserRole) or None,
                )
            )
        self.settings.families = fams  # new list: the worker reads it atomically
        if self.processor is not None:
            self.processor.settings.families = fams
        self._fam_version += 1
        self._store()
        self._update_family_metrics()
        self._redraw_series()
        if self._overlay().kind == "spacing" and self.sp_cracks.currentData():
            self._redraw_map()  # the family rule of the spacing changed
        else:
            self._sync_spacing_families()
            self._draw_cracks()

    def _family_item_changed(self, _item):
        self._families_from_table()

    def _add_family(self, name: str, lo: float, hi: float):
        used = {f.color for f in self.settings.families}
        color = next((c for c in PALETTE if c not in used), PALETTE[len(used) % len(PALETTE)])
        names = {f.name for f in self.settings.families}
        base, k = name, 2
        while name in names:
            name = f"{base} {k}"
            k += 1
        self.fam_table.blockSignals(True)
        self._family_row(FamilyDef(name, color, True, lo, hi))
        self.fam_table.blockSignals(False)
        self.fam_table.selectRow(self.fam_table.rowCount() - 1)
        self._families_from_table()
        self.log(f"Crack family '{name}' added ({lo:g}° … {hi:g}°)")

    def _remove_family(self):
        r = self.fam_table.currentRow()
        if r < 0:
            return
        self.fam_table.removeRow(r)
        self._families_from_table()

    def _pick_family_color(self, btn: QPushButton):
        old = btn.styleSheet().split("background:")[1].split(";")[0]
        c = QColorDialog.getColor(QColor(old), self, "Family colour")
        if c.isValid():
            btn.setStyleSheet(f"background:{c.name()}; border:1px solid #555;")
            self._families_from_table()

    def _set_family_area(self, area):
        r = self.fam_table.currentRow()
        if r < 0:
            QMessageBox.information(self, "Crack families", "Select a family first.")
            return
        it = self.fam_table.item(r, 5)
        self.fam_table.blockSignals(True)
        it.setData(Qt.UserRole, area)
        it.setText(self._area_text(area))
        self.fam_table.blockSignals(False)
        self._families_from_table()

    def _family_area_from_view(self):
        (x0, x1), (y0, y1) = self.map.vb.viewRange()
        self._set_family_area([float(x0), float(x1), float(y0), float(y1)])

    def _members(self, fv: FrameView) -> np.ndarray:
        """Family membership of the branches of a file (cached per family set-up)."""
        key = ("members", self._fam_version)
        if key not in fv.cache:
            fv.cache.clear()
            fv.cache[key] = membership(fv.props, self.settings.families)
        return fv.cache[key]

    def _family_values(self, fv: FrameView):
        """(w max, crack area %, number of cracks) per family for a file."""
        key = ("metrics", self._fam_version)
        if key not in fv.cache:
            M = self._members(fv)
            area = self.processor.aoi_area if self.processor else 0.0
            fv.cache[key] = family_metrics(fv.props, M, area)
        return fv.cache[key]

    def _family_wmean(self, fv: FrameView) -> np.ndarray:
        """Mean crack width [mm] per family for a file (points of its member cracks)."""
        key = ("wmean", self._fam_version)
        if key not in fv.cache:
            M = self._members(fv)
            npts = np.diff(fv.off)
            out = np.full(M.shape[1], np.nan)
            if len(npts) == M.shape[0] and len(fv.w) == int(npts.sum()):
                for j in range(M.shape[1]):
                    out[j] = _mean_width(fv.w[np.repeat(M[:, j], npts)])
            fv.cache[key] = out
        return fv.cache[key]

    def _update_family_metrics(self):
        """Per-family results of the file shown on the map."""
        t = self.fam_table
        fv = self._current_view()
        vals = self._family_values(fv) if (fv is not None and self.settings.families) else None
        t.blockSignals(True)
        for r in range(t.rowCount()):
            if vals is None or r >= len(vals[0]):
                texts = ("-", "-", "-")
            else:
                w, a, n = vals[0][r], vals[1][r], vals[2][r]
                texts = (
                    "-" if not np.isfinite(w) else f"{w:.3f}",
                    "-" if not np.isfinite(a) else f"{a:.3f}",
                    f"{int(n)}",
                )
            for c, txt in zip((6, 7, 8), texts):
                t.item(r, c).setText(txt)
        t.blockSignals(False)
