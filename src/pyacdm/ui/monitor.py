"""Start and stop processing workers and manage control availability."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
)

from ..processing import ResultWriter
from ..realtime import OK, ProcessingQueue, RealTimeRunner, result_info
from ..vic import (
    natural_key,
)


class MonitorControls:
    """Start and stop processing workers and manage control availability."""

    # ------------------------------------------------------------------ running
    def _check_ready(self) -> bool:
        if self.processor is None:
            QMessageBox.information(self, "PyACDM", "Select a valid reference file first.")
            return False
        return True

    def _save_toggled(self, on: bool):
        self.settings.realtime.save_results = on
        if self.processor is not None:
            self.processor.settings.realtime.save_results = on
        writer = self.runner.writer if self.runner is not None else self._batch_writer
        if writer is not None and self.thread is not None and self.thread.is_alive():
            writer.enabled = on
            self.log(
                "Saving results " + ("on" if on else "off (files processed now are not saved)")
            )

    def _delay_changed(self, v: float):
        self.settings.realtime.delay = v
        if self.processor is not None:
            self.processor.settings.realtime.delay = v

    def _set_running(self, running: bool):
        self.reference_group.setEnabled(not running)
        self.menuBar().setEnabled(not running)
        self.start_btn.setEnabled(not running)
        self.batch_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.params_btn.setEnabled(not running)
        for w in (
            self.ref_edit,
            self.watch_edit,
            self.out_edit,
            self.images_edit,
            self.existing_cb,
            self.all_cb,
        ):
            w.setEnabled(not running)
        for edit in (self.watch_edit, self.out_edit, self.images_edit):
            edit.parentWidget().setEnabled(not running)

    def start(self):
        if not self._check_ready():
            return
        folder = Path(self.watch_edit.text() or self.processor.ref.path.parent)
        if not folder.is_dir():
            QMessageBox.warning(self, "PyACDM", f"Folder does not exist:\n{folder}")
            return
        self.settings.realtime.process_all = self.all_cb.isChecked()
        self.settings.realtime.delay = self.delay_spin.value()
        self.settings.realtime.save_results = self.save_cb.isChecked()
        self.processor.settings = self.settings
        self._store()
        self.pqueue = ProcessingQueue()
        self._qver = -1
        try:
            self.runner = RealTimeRunner(
                self.processor,
                folder,
                self._results_dir(),
                on_result=self.bridge.result.emit,
                on_log=self.bridge.log.emit,
                load_table=self.load_table,
                include_existing=self.existing_cb.isChecked(),
                queue=self.pqueue,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "PyACDM", f"Cannot start: {exc}")
            return
        self.go_live()
        self.thread = threading.Thread(target=self._run_runner, daemon=True, name="RealTime")
        self.thread.start()
        self._set_running(True)
        self.status_lbl.setText(f"Watching {folder} …")

    def _run_runner(self):
        try:
            self.runner.run()
        except Exception:  # noqa: BLE001
            self.bridge.log.emit(traceback.format_exc())
        finally:
            self.bridge.finished.emit()

    def process_files(self):
        if not self._check_ready():
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "VIC files to process",
            str(self.processor.ref.path.parent),
            "MATLAB files (*.mat)",
        )
        files = [Path(f) for f in files if Path(f) != self.processor.ref.path]
        if not files:
            return
        files.sort(key=lambda p: natural_key(p.name))
        self._store()
        out = (
            Path(self.out_edit.text()) if self.out_edit.text() else files[0].parent / "acdm_results"
        )
        stop = threading.Event()
        self._batch_stop = stop
        proc, table = self.processor, self.load_table
        emit_result, emit_log = self.bridge.result.emit, self.bridge.log.emit
        pq = self.pqueue = ProcessingQueue()
        self._qver = -1
        pq.set_waiting(files)

        try:
            writer = ResultWriter(
                out,
                proc.settings,
                proc.settings.realtime.save_every,
                emit_log,
                enabled=self.save_cb.isChecked(),
            )
        except Exception as exc:  # noqa: BLE001 - e.g. results folder not writable
            QMessageBox.warning(self, "PyACDM", f"Cannot write results to {out}:\n{exc}")
            return
        self._batch_writer = writer

        def work():
            try:
                for f in files:
                    if stop.is_set():
                        break
                    pq.start(f)
                    try:
                        r = proc.process(f)
                    except Exception as exc:  # noqa: BLE001
                        emit_log(f"{f.name}: {exc}")
                        writer.skipped(f.name, "error")
                        pq.finish(f, "error", str(exc))
                        continue
                    if table:
                        try:
                            r.load = table.value(r.index)
                        except Exception:  # noqa: BLE001
                            pass
                    writer.submit(r)
                    pq.finish(f, OK, result_info(r))
                    emit_result(r)
            finally:
                writer.close()
                left = pq.clear_waiting()
                emit_log(
                    (
                        f"Batch finished, results in {out}"
                        if writer.enabled
                        else "Batch finished (results not saved)"
                    )
                    + (f" ({left} file(s) not processed)" if left else "")
                )
                self.bridge.finished.emit()

        self.runner = None
        self.go_live()
        self.thread = threading.Thread(target=work, daemon=True, name="Batch")
        self.thread.start()
        self._set_running(True)
        self.status_lbl.setText(f"Processing {len(files)} files …")

    def stop(self):
        if self.runner:
            self.runner.stop()
        if self._batch_stop:
            self._batch_stop.set()
        self.status_lbl.setText("Stopping …")

    def on_finished(self):
        self._set_running(False)
        saved = self.save_cb.isChecked()
        self.status_lbl.setText(
            "Stopped. Results are in the results folder (summary.csv)."
            if saved
            else "Stopped. Results were not saved."
        )
        self.runner = None
        self._batch_writer = None
        self._refresh_queue()
