"""Persist preferences and load input files and settings."""

from __future__ import annotations

import json
import time
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import (
    QDesktopServices,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QLineEdit,
    QMessageBox,
)

from .. import __version__
from ..overlays import (
    ImageLocator,
)
from ..processing import Processor
from ..settings import Settings
from ..vic import (
    LoadTable,
    available_strain_fields,
)
from .parameters import ParamsDialog
from .shared import (
    RED,
)


class FileControls:
    """Persist preferences and load input files and settings."""

    # ------------------------------------------------------------------ persistence
    def _stored_settings(self) -> Settings:
        raw = self.qs.value("settings_json")
        if raw:
            try:
                return Settings.from_dict(json.loads(raw))
            except Exception:  # noqa: BLE001
                pass
        return Settings()

    def _store(self):
        self.settings.thresholds.max_crack_width = self.wmax_thr.value()
        self.settings.thresholds.max_crack_area = self.area_thr.value()
        self.qs.setValue("settings_json", json.dumps(self.settings.to_dict()))
        for k, e in (
            ("ref", self.ref_edit),
            ("watch", self.watch_edit),
            ("out", self.out_edit),
            ("loads", self.load_edit),
            ("images", self.images_edit),
        ):
            self.qs.setValue(k, e.text())
        self.qs.setValue("overlay", self.bg_mode.currentData())
        self.qs.setValue("width_plot", self.wplot.currentData())

    def _restore_paths(self):
        self.watch_edit.setText(self.qs.value("watch", "") or "")
        self.out_edit.setText(self.qs.value("out", "") or "")
        self.images_edit.setText(self.qs.value("images", "") or "")
        self._images_changed()
        ref = self.qs.value("ref", "") or ""
        if ref and Path(ref).is_file():
            self.ref_edit.setText(ref)
            QTimer.singleShot(0, lambda: self.load_reference(ref, quiet=True))
        loads = self.qs.value("loads", "") or ""
        if loads and Path(loads).is_file():
            self.load_edit.setText(loads)
            QTimer.singleShot(0, lambda: self.load_loads(loads, quiet=True))

    # ------------------------------------------------------------------ files and settings
    def log(self, msg: str):
        self.log_box.appendPlainText(time.strftime("%H:%M:%S  ") + msg)
        if hasattr(self, "side_tabs") and self.side_tabs.currentWidget() is not self.log_box:
            self._unread += 1
            self.side_tabs.setTabText(self.side_tabs.indexOf(self.log_box), f"Log ({self._unread})")

    def _side_tab_changed(self, _i: int):
        if self.side_tabs.currentWidget() is self.log_box:
            self._unread = 0
            self.side_tabs.setTabText(self.side_tabs.indexOf(self.log_box), "Log")

    def _dialog_dir(self, edit: QLineEdit) -> str:
        t = edit.text()
        return str(Path(t).parent if t and Path(t).is_file() else (t or self.ref_edit.text() or ""))

    def browse_reference(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Reference VIC file (undeformed stage)",
            self._dialog_dir(self.ref_edit),
            "MATLAB files (*.mat)",
        )
        if f:
            self.ref_edit.setText(f)
            self.load_reference(f)

    def browse_watch(self):
        d = QFileDialog.getExistingDirectory(
            self,
            "Folder where VIC writes the .mat files",
            self.watch_edit.text() or self._dialog_dir(self.ref_edit),
        )
        if d:
            self.watch_edit.setText(d)

    def browse_images(self):
        d = QFileDialog.getExistingDirectory(
            self,
            "Folder with the camera images",
            self.images_edit.text() or self.watch_edit.text() or self._dialog_dir(self.ref_edit),
        )
        if d:
            self.images_edit.setText(d)
            self._images_changed()

    def _images_changed(self):
        folders = [self.images_edit.text()] if self.images_edit.text() else []
        self._locator = ImageLocator(folders)
        self._images.clear()
        self._diffs.clear()
        if self.bg_mode.currentData() == "image":
            self._redraw_map()

    def browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def browse_loads(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "VIC-Snap analog data",
            self._dialog_dir(self.load_edit),
            "CSV files (*.csv *.txt);;All files (*)",
        )
        if f:
            self.load_edit.setText(f)
            self.load_loads(f)

    def load_reference(self, path: str, quiet: bool = False):
        if not path:
            return
        if self.processor is not None and str(self.processor.ref.path) == str(Path(path)):
            return
        try:
            self.settings.dic.step = None
            self.processor = Processor(path, self.settings)
        except Exception as exc:  # noqa: BLE001
            self.processor = None
            self.ref_info.setText(f"<span style='color:{RED}'>{exc}</span>")
            if not quiet:
                QMessageBox.warning(self, "Reference file", str(exc))
            return
        ref = self.processor.ref
        self._setup_aoi_items()
        self._images.clear()
        self._diffs.clear()
        self._bg_levels.clear()
        self._w_levels = None
        self._cam_levels = None
        refs = self.processor.refs
        valid = sum(int((r.sigma != -1).sum()) for r in refs)
        grids = ", ".join(f"{r.shape[0]} x {r.shape[1]}" for r in refs)
        aois = f"{len(refs)} AOIs, grids {grids}" if len(refs) > 1 else f"grid {grids}"
        self.ref_info.setText(
            f"{ref.datatype}, {aois}, "
            f"step {ref.step} px, {valid} valid points<br>"
            f"subset {self.settings.dic.subset} px, strain field "
            f"'{self.settings.dic.strain_field}'"
        )
        if len(refs) > 1:
            self.log(f"{len(refs)} VIC areas of interest: all are processed")
        if not self.watch_edit.text():
            self.watch_edit.setText(str(ref.path.parent))
        self.clear_history()
        self.status_lbl.setText("Check the parameters (subset size!), then start.")
        self.log(f"Reference: {ref.path.name}")

    def load_loads(self, path: str, quiet: bool = False):
        self.load_table = None
        self.channel.blockSignals(True)
        self.channel.clear()
        self.channel.setEnabled(False)
        self.channel.blockSignals(False)
        if not path:
            return
        try:
            t = LoadTable(path)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Load data not usable: {exc}")
            if not quiet:
                QMessageBox.warning(self, "Load data", str(exc))
            return
        self.load_table = t
        self.channel.blockSignals(True)
        self.channel.addItems(t.numeric_columns)
        self.channel.setCurrentText(t.channel)
        self.channel.blockSignals(False)
        self.channel.setEnabled(True)
        self.log(
            f"Load data: {len(t)} images, channel '{t.channel}' (image column '{t.image_column}')"
        )

    def _channel_changed(self, name: str):
        if self.load_table and name:
            try:
                self.load_table.channel = name
                self.load_table.reload()
                for fv in self.history:
                    fv.load = self.load_table.value(fv.index)
            except Exception as exc:  # noqa: BLE001
                self.log(f"Load data: {exc}")
            self._redraw_series()

    def edit_parameters(self):
        fields = None
        if self.processor:
            try:
                fields = available_strain_fields(self.processor.ref.path)
            except Exception:  # noqa: BLE001
                pass
        dlg = ParamsDialog(self.settings, fields, self)
        if dlg.exec():
            new = dlg.result_settings()
            new.thresholds.max_crack_width = self.wmax_thr.value()
            new.thresholds.max_crack_area = self.area_thr.value()
            new.realtime.process_all = self.all_cb.isChecked()
            new.realtime.delay = self.delay_spin.value()
            new.realtime.save_results = self.save_cb.isChecked()
            self.settings = new
            if self.processor:
                self.processor.settings = new
                self.processor.reset()
                self.ref_info.setText(
                    self.ref_info.text().split("<br>")[0]
                    + f"<br>subset {new.dic.subset} px, strain field "
                    f"'{new.dic.strain_field}'"
                )
            self._store()
            self._spacings.clear()
            self.log("Parameters updated")

    def load_settings(self):
        f, _ = QFileDialog.getOpenFileName(self, "Load parameters", "", "JSON (*.json)")
        if not f:
            return
        try:
            self.settings = Settings.load(f)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Parameters", str(exc))
            return
        if self.processor:
            self.settings.dic.step = self.processor.ref.step
            self.processor.settings = self.settings
            self.processor.reset()
        self.wmax_thr.setValue(self.settings.thresholds.max_crack_width)
        self.area_thr.setValue(self.settings.thresholds.max_crack_area)
        self.all_cb.setChecked(self.settings.realtime.process_all)
        self.delay_spin.setValue(self.settings.realtime.delay)
        self.save_cb.setChecked(self.settings.realtime.save_results)
        self._fam_version += 1
        self._fill_family_table()
        self._redraw_map()
        self._redraw_series()
        self.log(f"Parameters loaded from {f}")

    def save_settings(self):
        f, _ = QFileDialog.getSaveFileName(
            self, "Save parameters", "settings.json", "JSON (*.json)"
        )
        if f:
            self._store()
            self.settings.save(f)

    def _results_dir(self) -> Path:
        if self.out_edit.text():
            return Path(self.out_edit.text())
        return Path(self.watch_edit.text() or self.processor.ref.path.parent) / "real_time_results"

    def open_results(self):
        if self.processor:
            d = self._results_dir()
            if d.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def about(self):
        QMessageBox.about(
            self,
            "PyACDM",
            f"<b>PyACDM {__version__}</b><br>Python implementation of ACDM-RT "
            "(automated crack detection and measurement in real time) for "
            "VIC-2D/VIC-3D data.<br><br>Please cite the original ACDM works:<br>"
            "Gehri, Mata-Falcón, Kaufmann, Constr. Build. Mater. 256 (2020) 119383<br>"
            "Gehri, Mata-Falcón, Kaufmann, Eng. Struct. 251 (2022) 113486",
        )
