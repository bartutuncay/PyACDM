"""Application startup, window layout and shutdown."""

from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF as QPointF, QSettings, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QFont,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGraphicsPathItem,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .overlays import (
    Affine,
    ImageLocator,
)
from .processing import Processor, ResultWriter
from .realtime import ProcessingQueue, QueueEntry, RealTimeRunner
from .settings import Settings
from .spacing import CrackSpacing
from .ui.drawing import MapDrawing
from .ui.families import FamilyControls
from .ui.files import FileControls
from .ui.history import HistoryPanel
from .ui.layers import OverlayControls
from .ui.map_controls import MapControls
from .ui.monitor import MonitorControls
from .ui.queue import QueuePanel
from .ui.shared import (
    Bridge,
    FrameView,
    Lamp,
    _dspin,
    _path_row,
)
from .vic import (
    LoadTable,
)

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)


class MainWindow(
    FamilyControls,
    QueuePanel,
    MapControls,
    HistoryPanel,
    FileControls,
    MonitorControls,
    OverlayControls,
    MapDrawing,
    QMainWindow,
):
    """Manage the PyACDM monitor and analysis settings."""

    FIELD_CACHE = 40  # grid fields (strain, displacement, ...) kept for the overlays
    IMAGE_CACHE = 4  # camera images kept for the brightness overlay
    SPACING_CACHE = 6  # crack spacing fields kept (file, crack selection)
    QUEUE_ROWS = 200  # waiting files listed individually

    def __init__(self, settings: Settings | None = None):
        super().__init__()
        self.setWindowTitle(f"PyACDM {__version__}")
        self.qs = QSettings(QSettings.IniFormat, QSettings.UserScope, "PyACDM", "PyACDM")
        self.settings = settings or self._stored_settings()
        self.processor: Processor | None = None
        self.runner: RealTimeRunner | None = None
        self.thread: threading.Thread | None = None
        self._batch_stop: threading.Event | None = None
        self._batch_writer: ResultWriter | None = None
        self.bridge = Bridge()
        self.bridge.result.connect(self.on_result)
        self.bridge.log.connect(self.log)
        self.bridge.finished.connect(self.on_finished)
        self.history: list[FrameView] = []
        self.current: int | None = None  # index into history shown on the map
        self.live = True
        self.load_table: LoadTable | None = None
        self._fields: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._images: OrderedDict[str, tuple[np.ndarray, Affine, Path]] = OrderedDict()
        self._diffs: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        # crack spacing per (file, crack selection): (spacing per AOI, branch offset per AOI)
        self._spacings: OrderedDict[tuple, tuple[list[CrackSpacing], list[int]]] = OrderedDict()
        self._sp_cell: tuple | None = None  # grid point of the spacing data tip
        self._locator = ImageLocator()
        self._grid_trs: list[QTransform] = [QTransform()]  # per AOI: grid cell -> (X, Y)
        self._grid_affs: list[Affine | None] = [None]
        self._bg_key: str | None = None  # overlay currently on the colour bar
        self._bg_cmaps: dict[str, pg.ColorMap] = {}  # colour map chosen per overlay
        self._bg_levels: dict[str, tuple[float, float]] = {}  # fixed levels per overlay
        self._w_levels: tuple[float, float] | None = None  # fixed crack-width levels
        self._bars_shown: set[int] = set()
        self.pqueue: ProcessingQueue | None = None
        self._qver = -1
        self._q_entries: list[tuple[QTreeWidgetItem, QueueEntry]] = []
        self._unread = 0
        self._fam_version = 0
        self._fam_series: list = []
        self._fam_series_mean: list = []
        self._line_items: dict[str, pg.PlotDataItem] = {}
        self._band_items: dict[str, QGraphicsPathItem] = {}
        self._hover_k: int | None = None  # crack point under the mouse

        self._build_ui()
        self._build_menu()
        self._restore_paths()
        self._set_running(False)
        self._qtimer = QTimer(self)
        self._qtimer.setInterval(300)
        self._qtimer.timeout.connect(self._refresh_queue)
        self._qtimer.start()

    # ------------------------------------------------------------------ layout
    def _build_ui(self):
        """Layout as ACDM-RT's 'Real Time' tab: settings, file list and the two time plots
        with the threshold lamps on the left, the crack map on the right."""
        left = self._build_controls()
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addLayout(self._build_map_toolbar())
        rv.addWidget(self._build_map(), 1)
        rv.addWidget(self._build_history_bar())
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        monitor = QScrollArea()
        monitor.setFrameShape(QScrollArea.NoFrame)
        monitor.setWidgetResizable(True)
        monitor.setWidget(split)
        self.setCentralWidget(monitor)
        screen = self.screen().availableGeometry()
        self.resize(min(1600, max(1000, screen.width())), min(950, max(680, screen.height() - 60)))
        split.setSizes([800, 800])  # halves, as ACDM-RT
        self._thresholds_changed()

    def _build_controls(self) -> QWidget:
        left = QWidget()
        lv = QVBoxLayout()  # groups 1 and 2 (stacked, left column)

        g1 = self.reference_group = QGroupBox("1  Reference (undeformed stage)")
        f1 = QFormLayout(g1)
        self.ref_edit = QLineEdit()
        self.ref_edit.returnPressed.connect(lambda: self.load_reference(self.ref_edit.text()))
        f1.addRow("Reference MAT", _path_row(self.ref_edit, self.browse_reference))
        self.ref_info = QLabel("-")
        self.ref_info.setWordWrap(True)
        f1.addRow(self.ref_info)
        self.params_btn = QPushButton("Parameters…")
        self.params_btn.clicked.connect(self.edit_parameters)
        f1.addRow(self.params_btn)
        lv.addWidget(g1)

        g2 = QGroupBox("2  Real-time monitoring")
        f2 = QFormLayout(g2)
        self.watch_edit = QLineEdit()
        f2.addRow("DIC folder", _path_row(self.watch_edit, self.browse_watch))
        self.images_edit = QLineEdit()
        self.images_edit.setPlaceholderText("<DIC folder> (for the brightness overlay)")
        self.images_edit.setToolTip(
            "Folder with the camera images (.tif). Only needed for the "
            "'Camera image' overlay if the images are not next to the "
            ".mat files or one folder up."
        )
        self.images_edit.editingFinished.connect(self._images_changed)
        f2.addRow("Camera images", _path_row(self.images_edit, self.browse_images))
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("<DIC folder>/real_time_results")
        f2.addRow("Results folder", _path_row(self.out_edit, self.browse_output))
        self.save_cb = QCheckBox("Save results (summary.csv, *_acdm.mat)")
        self.save_cb.setChecked(self.settings.realtime.save_results)
        self.save_cb.setToolTip(
            "Write the results to the results folder. Can be switched while "
            "running; files processed while it is off are not saved."
        )
        self.save_cb.toggled.connect(self._save_toggled)
        f2.addRow(self.save_cb)
        self.delay_spin = _dspin(self.settings.realtime.delay, 0.0, 3600.0, 1.0, 1, "s")
        self.delay_spin.setToolTip(
            "Wait this long after a file is complete before processing "
            "it (0 = at once). Can be changed while running."
        )
        self.delay_spin.valueChanged.connect(self._delay_changed)
        f2.addRow("Processing delay", self.delay_spin)
        self.load_edit = QLineEdit()
        self.load_edit.setPlaceholderText("optional VIC-Snap CSV")
        self.load_edit.returnPressed.connect(lambda: self.load_loads(self.load_edit.text()))
        f2.addRow("Load data", _path_row(self.load_edit, self.browse_loads))
        self.channel = QComboBox()
        self.channel.setEnabled(False)
        self.channel.currentTextChanged.connect(self._channel_changed)
        f2.addRow("Load channel", self.channel)
        self.existing_cb = QCheckBox("Also process files already in the folder")
        self.all_cb = QCheckBox("Process every file (never skip to the newest)")
        self.all_cb.setChecked(self.settings.realtime.process_all)
        f2.addRow(self.existing_cb)
        f2.addRow(self.all_cb)
        hb = QHBoxLayout()
        self.start_btn = QPushButton("Start real time")
        self.start_btn.setStyleSheet("font-weight:bold;")
        self.start_btn.clicked.connect(lambda: self.start())
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        hb.addWidget(self.start_btn)
        hb.addWidget(self.stop_btn)
        f2.addRow(hb)
        self.batch_btn = QPushButton("Process selected files…")
        self.batch_btn.clicked.connect(self.process_files)
        f2.addRow(self.batch_btn)
        lv.addWidget(g2)

        g3 = QGroupBox("Latest measurements and thresholds")
        grid = QGridLayout(g3)
        grid.setContentsMargins(6, 2, 6, 2)
        self.wmax_thr = _dspin(self.settings.thresholds.max_crack_width, 0, 100, 0.05, 3, "mm")
        self.area_thr = _dspin(self.settings.thresholds.max_crack_area, 0, 100, 0.05, 3, "%")
        self.lamp_w, self.lamp_a = Lamp(), Lamp()
        self.val_w, self.val_a = QLabel("-"), QLabel("-")
        big = QFont()
        big.setPointSize(12)
        big.setBold(True)
        self.val_w.setFont(big)
        self.val_a.setFont(big)
        grid.addWidget(QLabel("Max. crack width"), 0, 0)
        grid.addWidget(self.wmax_thr, 0, 1)
        grid.addWidget(self.lamp_w, 0, 2)
        grid.addWidget(self.val_w, 0, 3)
        grid.addWidget(QLabel("   Crack area"), 0, 4)
        grid.addWidget(self.area_thr, 0, 5)
        grid.addWidget(self.lamp_a, 0, 6)
        grid.addWidget(self.val_a, 0, 7)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(7, 1)
        self.wmax_thr.valueChanged.connect(self._thresholds_changed)
        self.area_thr.valueChanged.connect(self._thresholds_changed)

        lv.addStretch(1)

        # right column: status, queue (ACDM-RT: 'Active DIC files'), crack families, log
        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        self.status_lbl = QLabel("Select the reference file to begin.")
        self.status_lbl.setWordWrap(True)
        sv.addWidget(self.status_lbl)
        self.queue_lbl = QLabel("Queue: idle")
        self.queue_lbl.setWordWrap(True)
        self.queue_lbl.setTextFormat(Qt.RichText)
        sv.addWidget(self.queue_lbl)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(2000)
        self.side_tabs = QTabWidget()
        self.side_tabs.addTab(self._build_queue(), "Queue")
        self.side_tabs.addTab(self._build_families(), "Crack families")
        self.side_tabs.addTab(self.log_box, "Log")
        self.side_tabs.currentChanged.connect(self._side_tab_changed)
        sv.addWidget(self.side_tabs, 1)

        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        colw = QWidget()
        colw.setLayout(lv)
        lv.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(colw, 1)
        tl.addWidget(side, 1)

        # bottom: the two time plots of ACDM-RT side by side, the threshold lamps below
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(top)
        vsplit.addWidget(self._build_series())
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 2)
        vsplit.setSizes([560, 330])
        outer = QVBoxLayout(left)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.addWidget(vsplit, 1)
        outer.addWidget(g3)
        left.setMinimumWidth(560)
        return left

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot in (
            ("Open reference file…", self.browse_reference),
            ("Load parameters…", self.load_settings),
            ("Save parameters…", self.save_settings),
            ("Open results folder", self.open_results),
        ):
            a = QAction(text, self)
            a.triggered.connect(slot)
            m.addAction(a)
        m.addSeparator()
        a = QAction("Quit", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        s = self.menuBar().addMenu("&Settings")
        a = QAction("Parameters…", self)
        a.triggered.connect(self.edit_parameters)
        s.addAction(a)
        h = self.menuBar().addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self.about)
        h.addAction(a)

    # ------------------------------------------------------------------ close
    def closeEvent(self, ev):
        if self.thread and self.thread.is_alive():
            if (
                QMessageBox.question(self, "PyACDM", "Processing is running. Stop and quit?")
                != QMessageBox.Yes
            ):
                ev.ignore()
                return
            self.stop()
            self.thread.join(5)
        self._store()
        ev.accept()


def run(settings_path: str | None = None) -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("PyACDM")
    settings = Settings.load(settings_path) if settings_path else None
    w = MainWindow(settings)
    w.show()
    sys.exit(app.exec())
