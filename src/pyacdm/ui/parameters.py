"""Edit detection, kinematics, spacing and monitoring settings."""

from __future__ import annotations

import copy
import math

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..settings import Settings
from .shared import (
    _dspin,
    _ispin,
)


class ParamsDialog(QDialog):
    """Replaces DICParameters / CrackDetectionProperties / CrackKMProperties."""

    def __init__(self, settings: Settings, strain_fields: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Parameters")
        self.s = copy.deepcopy(settings)
        tabs = QTabWidget()
        tabs.addTab(self._dic_tab(strain_fields or [self.s.dic.strain_field]), "DIC")
        tabs.addTab(self._det_tab(), "Crack detection")
        tabs.addTab(self._kin_tab(), "Kinematics")
        tabs.addTab(self._rt_tab(), "Real time")
        tabs.addTab(self._sp_tab(), "Crack spacing")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        reset = QPushButton("Restore defaults")
        bb.addButton(reset, QDialogButtonBox.ResetRole)
        reset.clicked.connect(self._defaults)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

    def _dic_tab(self, fields):
        w = QWidget()
        f = QFormLayout(w)
        self.subset = _ispin(self.s.dic.subset, 3, 999, suffix="px")
        self.strain = QComboBox()
        self.strain.addItems(fields)
        if self.s.dic.strain_field in fields:
            self.strain.setCurrentText(self.s.dic.strain_field)
        step = (
            f"{self.s.dic.step} px (read from reference file)"
            if self.s.dic.step
            else "read from reference file"
        )
        f.addRow("Subset size", self.subset)
        f.addRow("Step size", QLabel(step))
        f.addRow("Strain field (filter)", self.strain)
        self.subset.valueChanged.connect(self._update_auto_d)
        return w

    def _det_tab(self):
        d = self.s.detection
        w = QWidget()
        f = QFormLayout(w)
        self.method = QComboBox()
        self.method.addItems(["Edge detection", "Thresholding"])
        self.method.setCurrentIndex(1 if d.method == "threshold" else 0)
        self.thr = _dspin(d.threshold_strain, 0.0, 100, 0.1, 3, "mm/m")
        self.high = _dspin(d.high_threshold, 0.0, 100, 0.1, 3, "mm/m")
        self.low = _dspin(d.low_threshold, 0.0, 100, 0.1, 3, "mm/m")
        self.err_on = QCheckBox("Treat correlation errors as high strains")
        self.err_on.setChecked(d.errors_as_high_strains)
        self.err_strain = _dspin(d.error_strain, 0, 1000, 1, 1, "mm/m")
        self.err_dil = _ispin(d.error_dilation, 1, 99, 2, "points")
        f.addRow("Method", self.method)
        f.addRow("Strain threshold (thresholding)", self.thr)
        f.addRow("High threshold (edge detection)", self.high)
        f.addRow("Low threshold (edge detection)", self.low)

        def _method(i):
            self.thr.setEnabled(i == 1)
            self.high.setEnabled(i == 0)
            self.low.setEnabled(i == 0)

        self.method.currentIndexChanged.connect(_method)
        _method(self.method.currentIndex())
        f.addRow(self.err_on)
        f.addRow("Error strain", self.err_strain)
        f.addRow("Error area dilation (odd)", self.err_dil)
        self.err_on.toggled.connect(self.err_strain.setEnabled)
        self.err_on.toggled.connect(self.err_dil.setEnabled)
        self.err_strain.setEnabled(d.errors_as_high_strains)
        self.err_dil.setEnabled(d.errors_as_high_strains)
        return w

    def _kin_tab(self):
        k = self.s.kinematics
        w = QWidget()
        f = QFormLayout(w)
        self.d_auto = QCheckBox("d1 = sqrt(2) x subset, d2 = d1 / 2")
        self.d_auto.setChecked(k.d1 is None)
        d1, d2 = k.resolved(self.s.dic.subset)
        self.d1 = _dspin(d1, 1, 1000, 1, 2, "px")
        self.d2 = _dspin(d2, 1, 1000, 1, 2, "px")
        self.iw = _ispin(k.iw, 3, 99, 2, "points")
        self.rel = _dspin(k.reliability_threshold, 0, 10, 0.001, 4, "mm")
        self.two = QRadioButton("2 reference points")
        self.mpts = QRadioButton("m reference points (approximation of gridpath)")
        grp = QButtonGroup(w)
        grp.addButton(self.two)
        grp.addButton(self.mpts)
        (self.mpts if k.m_reference_points else self.two).setChecked(True)
        self.ref_stage = QCheckBox("Evaluate the reference stage too (as ACDM-RT)")
        self.ref_stage.setChecked(k.include_reference_stage)
        f.addRow(self.d_auto)
        f.addRow("d1 (distance across crack)", self.d1)
        f.addRow("d2 (reference line length)", self.d2)
        f.addRow("Inclination window", self.iw)
        f.addRow("Reliability threshold", self.rel)
        f.addRow("Method", self.two)
        f.addRow("", self.mpts)
        f.addRow(self.ref_stage)
        self.d_auto.toggled.connect(self._update_auto_d)
        self._update_auto_d()
        return w

    def _rt_tab(self):
        r = self.s.realtime
        w = QWidget()
        f = QFormLayout(w)
        self.poll = _dspin(r.poll_interval, 0.05, 60, 0.1, 2, "s")
        self.stable = _dspin(r.stable_time, 0.0, 60, 0.1, 2, "s")
        self.pattern = QComboBox()
        self.pattern.setEditable(True)
        self.pattern.addItems(["*.mat", "*_0.mat"])
        self.pattern.setCurrentText(r.pattern)
        self.save_every = _ispin(r.save_every, 1, 1000, suffix="frames")
        f.addRow("Folder polling interval", self.poll)
        f.addRow("File must be unchanged for", self.stable)
        f.addRow("File pattern", self.pattern)
        f.addRow("Save full crack data every", self.save_every)
        return w

    def _sp_tab(self):
        sp = self.s.spacing
        w = QWidget()
        f = QFormLayout(w)
        self.sp_on = QCheckBox("Compute the crack spacing of every file")
        self.sp_on.setToolTip(
            "For the time plot 'Crack spacing', summary.csv and SPACING in the "
            "result files.\nAdds about 0.1-0.3 s per file for a 500 x 100 grid, "
            "about 1 s for 800 x 800.\nThe crack spacing overlay works without."
        )
        self.sp_on.setChecked(sp.enabled)
        self.sp_nb = QComboBox()
        for nb, txt in (
            (8, "8 (fastest, straight paths up to 8 % too long)"),
            (16, "16 (paths up to 2.7 % too long)"),
            (32, "32 (paths up to 1.1 % too long, slowest)"),
        ):
            self.sp_nb.addItem(txt, nb)
        self.sp_nb.setCurrentIndex(max(0, self.sp_nb.findData(sp.neighbours)))
        self.sp_ang = _dspin(sp.min_angle, 90, 180, 5, 0, "°")
        self.sp_ang.setToolTip(
            "Minimum angle between the two paths at a point (180: straight "
            "through it).\n120°: the path may bend by up to 60°, so the two "
            "cracks lie on opposite sides of the point."
        )
        f.addRow(self.sp_on)
        f.addRow("Path directions", self.sp_nb)
        f.addRow("Min. angle between the two paths", self.sp_ang)
        return w

    def _update_auto_d(self, *_):
        auto = self.d_auto.isChecked()
        self.d1.setEnabled(not auto)
        self.d2.setEnabled(not auto)
        if auto:
            d1 = math.sqrt(2) * self.subset.value()
            self.d1.setValue(d1)
            self.d2.setValue(d1 / 2)

    def _defaults(self):
        new = Settings()
        new.families = self.s.families  # families are set up in their own tab
        new.dic.step = self.s.dic.step
        new.dic.subset = self.subset.value()
        self.s = new
        d, k, r = new.detection, new.kinematics, new.realtime
        self.method.setCurrentIndex(0)
        self.thr.setValue(d.threshold_strain)
        self.high.setValue(d.high_threshold)
        self.low.setValue(d.low_threshold)
        self.err_on.setChecked(d.errors_as_high_strains)
        self.err_strain.setValue(d.error_strain)
        self.err_dil.setValue(d.error_dilation)
        self.d_auto.setChecked(True)
        self.iw.setValue(k.iw)
        self.rel.setValue(k.reliability_threshold)
        self.two.setChecked(True)
        self.ref_stage.setChecked(k.include_reference_stage)
        self.poll.setValue(r.poll_interval)
        self.stable.setValue(r.stable_time)
        self.pattern.setCurrentText(r.pattern)
        self.save_every.setValue(r.save_every)
        self.sp_on.setChecked(new.spacing.enabled)
        self.sp_nb.setCurrentIndex(self.sp_nb.findData(new.spacing.neighbours))
        self.sp_ang.setValue(new.spacing.min_angle)

    def accept(self):
        if self.err_on.isChecked() and self.err_dil.value() % 2 != 1:
            self.err_dil.setValue(self.err_dil.value() + 1)
        s = self.s
        s.dic.subset = self.subset.value()
        s.dic.strain_field = self.strain.currentText()
        s.detection.method = "threshold" if self.method.currentIndex() == 1 else "edge"
        s.detection.threshold_strain = self.thr.value()
        s.detection.high_threshold = self.high.value()
        s.detection.low_threshold = self.low.value()
        s.detection.errors_as_high_strains = self.err_on.isChecked()
        s.detection.error_strain = self.err_strain.value()
        s.detection.error_dilation = self.err_dil.value()
        s.kinematics.d1 = None if self.d_auto.isChecked() else self.d1.value()
        s.kinematics.d2 = None if self.d_auto.isChecked() else self.d2.value()
        s.kinematics.iw = self.iw.value() | 1
        s.kinematics.reliability_threshold = self.rel.value()
        s.kinematics.m_reference_points = self.mpts.isChecked()
        s.kinematics.include_reference_stage = self.ref_stage.isChecked()
        s.realtime.poll_interval = self.poll.value()
        s.realtime.stable_time = self.stable.value()
        s.realtime.pattern = self.pattern.currentText() or "*.mat"
        s.realtime.save_every = self.save_every.value()
        s.spacing.enabled = self.sp_on.isChecked()
        s.spacing.neighbours = int(self.sp_nb.currentData())
        s.spacing.min_angle = self.sp_ang.value()
        super().accept()

    def result_settings(self) -> Settings:
        return self.s


# =========================================================================== main window
