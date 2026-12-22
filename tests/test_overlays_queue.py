"""Tests for the map overlays (placement, camera images, colour bars) and the processing
queue. Run with:  python -m pytest"""

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyacdm.overlays import (
    ImageLocator,
    auto_levels,
    fit_affine,
    grid_affine,  # noqa: E402
    image_affine,
    image_difference,
    read_image,
    warp_image,
)
from pyacdm.processing import Processor  # noqa: E402
from pyacdm.realtime import ProcessingQueue, RealTimeRunner  # noqa: E402
from pyacdm.settings import Settings  # noqa: E402
from pyacdm.vic import load_reference  # noqa: E402
from test_core import synthetic_crack  # noqa: E402


# --------------------------------------------------------------------------- placement
def test_grid_affine_centres_cells_on_dic_points(tmp_path):
    ref = load_reference(synthetic_crack(tmp_path)[0])
    a = grid_affine(ref)
    rows, cols = ref.shape
    for i, j in ((0, 0), (rows - 1, cols - 1), (7, 40)):
        X, Y = a.apply(j + 0.5, i + 0.5)  # centre of cell (row i, column j)
        assert X == pytest.approx(ref.X[i, j], abs=1e-9)
        assert Y == pytest.approx(ref.Y[i, j], abs=1e-9)
    assert a.rms < 1e-9


def test_fit_affine_rotated_axes():
    r, c = np.mgrid[0:20, 0:30].astype(float)
    th = np.radians(90)  # X pointing down the image, Y to the right
    X = 0.5 * (np.cos(th) * c + np.sin(th) * r) + 3
    Y = 0.5 * (-np.sin(th) * c + np.cos(th) * r) - 2
    a = fit_affine(c, r, X, Y)
    assert a.apply(5.5, 9.5) == pytest.approx((X[9, 5], Y[9, 5]))


def test_image_affine_follows_the_stage_displacement(tmp_path):
    ref = load_reference(synthetic_crack(tmp_path)[0])
    u = np.full(ref.shape, 12.0)  # specimen moved 12 px right, 5 px up
    v = np.full(ref.shape, -5.0)
    a = image_affine(ref, u, v)
    i, j = 30, 20
    X, Y = a.apply(ref.x[i, j] + 12 + 0.5, ref.y[i, j] - 5 + 0.5)
    assert (X, Y) == pytest.approx((ref.X[i, j], ref.Y[i, j]), abs=1e-6)


def test_warp_image_compensates_rigid_motion():
    """Previous image shifted by (7, -3) px, other exposure (gain and offset): after warping with the two
    placements and removing the illumination offset the difference is ~0, except where
    something changed."""
    rng = np.random.default_rng(3)
    big = rng.random((140, 160)).astype(np.float32) * 1000
    from scipy.ndimage import gaussian_filter

    big = gaussian_filter(big, 1.5)
    prev = big[10:110, 20:140]  # material at rows 10.., cols 20..
    cur = big[13:113, 13:133].copy()  # same material, moved by (+7, -3) px
    cur[50, 30:60] -= 300  # a new dark line (crack)
    s = 0.1  # mm per px
    # local (j + 0.5, i + 0.5) of image k -> material X = s * (j + offset)
    aff_prev = fit_affine(
        *np.meshgrid(np.arange(5.0), np.arange(5.0)),
        *[s * (g + o) for g, o in zip(np.meshgrid(np.arange(5.0), np.arange(5.0)), (20, 10))],
    )
    aff_cur = fit_affine(
        *np.meshgrid(np.arange(5.0), np.arange(5.0)),
        *[s * (g + o) for g, o in zip(np.meshgrid(np.arange(5.0), np.arange(5.0)), (13, 13))],
    )
    d = image_difference(cur, warp_image(0.9 * prev - 50, aff_prev, aff_cur, cur.shape))
    inner = np.zeros(d.shape, bool)
    inner[5:-5, 10:-10] = True
    inner[48:53, :] = False
    assert np.nanmax(np.abs(d[inner])) < 1e-2
    assert np.nanmin(d[50, 31:59]) < -250
    assert np.isnan(d[:, :6]).all()  # outside the previous image


def test_auto_levels():
    a = np.r_[np.linspace(0, 10, 1000), np.nan, 1e6]  # outlier and NaN ignored
    lo, hi = auto_levels(a, "e1")
    assert lo == 0 and 9 < hi < 10.1
    assert auto_levels(np.full(10, 3.0), "U")[1] > 3.0  # constant field: non-empty range
    assert auto_levels(np.array([np.nan]), "U") == (0.0, 1.0)
    lo, hi = auto_levels(np.r_[-1.0, 0.5, 2.0], "diff")
    assert lo == -hi and hi > 1.9  # differences: symmetric about zero


# --------------------------------------------------------------------------- camera images
def test_image_locator(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    mats = tmp_path / "export"
    imgs = tmp_path / "images"
    mats.mkdir()
    imgs.mkdir()
    for name in ("spec-0450_0.tif", "spec-0450_1.tif", "spec-0451_0.tif"):
        tifffile.imwrite(imgs / name, np.zeros((4, 4), np.uint16))
    tifffile.imwrite(mats / "same-0007_0.tif", np.zeros((4, 4), np.uint16))
    loc = ImageLocator([imgs])
    assert loc.find(mats / "same-0007_0.mat") == mats / "same-0007_0.tif"  # same name
    assert (
        loc.find(mats / "spec-sys1-00000450_0.mat") == imgs / "spec-0450_0.tif"
    )  # number + camera
    assert loc.find(mats / "spec-sys1-00000450_1.mat") == imgs / "spec-0450_1.tif"
    assert loc.find(mats / "spec-sys1-00000999_0.mat") is None


def test_read_image_grey_and_colour(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    a = (np.arange(12).reshape(3, 4) * 1000).astype(np.uint16)
    tifffile.imwrite(tmp_path / "g.tif", a)
    assert np.array_equal(read_image(tmp_path / "g.tif"), a.astype(np.float32))
    rgb = np.zeros((3, 4, 3), np.uint8)
    rgb[..., 0] = 30
    tifffile.imwrite(tmp_path / "c.tif", rgb, photometric="rgb")
    assert read_image(tmp_path / "c.tif") == pytest.approx(np.full((3, 4), 10.0))


# --------------------------------------------------------------------------- queue
def test_queue_states_through_runner(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    proc = Processor(ref, st)
    q = ProcessingQueue()
    runner = RealTimeRunner(
        proc, watch, tmp_path / "out", on_log=lambda m: None, queue=q, max_retries=1
    )
    for k in (1, 2, 3):
        (watch / f"img-{k:04d}_0.mat").write_bytes(f1.read_bytes())
    runner.poll()  # first sighting: being written
    snap = q.snapshot()
    assert [e.state for e in snap.waiting] == ["arriving"] * 3
    time.sleep(0.02)
    runner.poll()  # stable: queued
    assert [(e.name, e.state) for e in q.snapshot().waiting] == [
        (f"img-{k:04d}_0.mat", "queued") for k in (1, 2, 3)
    ]
    res = runner.step(poll=False)  # skip 1 and 2, process 3
    assert res is not None and res.index == 3
    snap = q.snapshot()
    assert snap.processing is None and snap.waiting == []
    assert [(e.name, e.state) for e in snap.recent] == [
        ("img-0003_0.mat", "ok"),
        ("img-0002_0.mat", "skipped"),
        ("img-0001_0.mat", "skipped"),
    ]
    assert snap.counts == {"ok": 1, "skipped": 2}
    assert "w max" in snap.recent[0].info and snap.recent[0].duration >= 0

    (watch / "img-0004_0.mat").write_bytes(b"MATLAB 5.0 MAT-file, truncated")
    runner.poll()
    time.sleep(0.02)
    runner.step()  # unreadable -> retry, not "finished"
    assert "retry" not in [e.state for e in q.snapshot().recent]
    runner.poll()
    time.sleep(0.02)
    runner.step()
    runner.step()  # second failure: gives up
    snap = q.snapshot()
    assert snap.recent[0].name == "img-0004_0.mat" and snap.recent[0].state == "unreadable"
    runner.writer.close()


def test_runner_thread_lists_files_while_busy(tmp_path):
    """While a file is processed, newly written files appear in the queue."""
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.05
    st.realtime.poll_interval = 0.05
    st.realtime.process_all = True
    proc = Processor(ref, st)
    orig = proc.process

    def slow(p):
        time.sleep(0.6)
        return orig(p)

    proc.process = slow
    q = ProcessingQueue()
    runner = RealTimeRunner(proc, watch, tmp_path / "out", on_log=lambda m: None, queue=q)
    import threading

    t = threading.Thread(target=runner.run, daemon=True)
    t.start()
    (watch / "img-0001_0.mat").write_bytes(f1.read_bytes())
    deadline = time.time() + 3
    while q.snapshot().processing is None and time.time() < deadline:
        time.sleep(0.02)
    assert q.snapshot().processing is not None
    (watch / "img-0002_0.mat").write_bytes(f1.read_bytes())
    time.sleep(0.3)  # still busy with file 1
    snap = q.snapshot()
    assert snap.processing.name == "img-0001_0.mat"
    assert [e.name for e in snap.waiting] == ["img-0002_0.mat"]
    deadline = time.time() + 5
    while q.snapshot().counts.get("ok", 0) < 2 and time.time() < deadline:
        time.sleep(0.05)
    runner.stop()
    t.join(5)
    assert q.snapshot().counts == {"ok": 2}


# --------------------------------------------------------------------------- GUI colour bars
@pytest.fixture
def window(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "qs"))
    from pyacdm import gui

    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    w.show_pts.setChecked(True)  # coloured crack points (off by default, as ACDM-RT)
    yield w, app, gui
    w._qtimer.stop()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_gui_colour_bars_follow_overlay_and_points(tmp_path, window):
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 20.0)
    f2 = tmp_path / "img-0002_0.mat"
    d = scipy.io.loadmat(f1)
    d = {k: v for k, v in d.items() if not k.startswith("__")}
    d["U"] = d["U"] * 2  # wider crack in the second file
    d["V"] = d["V"] * 2
    scipy.io.savemat(f2, d)
    w.load_reference(str(ref))
    for f in (f1, f2):
        w.on_result(w.processor.process(f))
    app.processEvents()

    def select(key):
        w.bg_mode.setCurrentIndex(w.bg_mode.findData(key))
        app.processEvents()

    select("aoi")
    assert w._bars_shown == {1}  # crack width only
    select("e1")
    assert w._bars_shown == {1, 2}
    assert w.bg_cbar.getAxis("left").labelText.startswith("e1")
    lo, hi = w.bg_cbar.levels()
    assert w.bg.levels is not None and tuple(w.bg.levels) == pytest.approx((lo, hi))
    select("U")
    assert w.bg_cbar.getAxis("left").labelText.startswith("U")
    select("W")
    assert w._bars_shown == {1, 2}  # VIC-3D: W available
    select("bw")
    assert w._bars_shown == {1}

    # points use the crack-width bar's colour map and range, also after a change on the bar
    w.cbar.setColorMap(gui.pg.colormap.get("viridis"))
    w._redraw_map()
    fv = w.history[w.current]
    lo, hi = w.cbar.levels()
    assert hi >= fv.wmax - 1e-6
    brushes = w.points.data["brush"]
    wv = fv.w[np.isfinite(fv.w) & np.isfinite(fv.X) & np.isfinite(fv.Y)]
    k = int(np.argmax(wv))
    want = w.cbar.colorMap().map(
        np.array([np.clip((wv[k] - lo) / (hi - lo), 0, 1)]), mode="qcolor"
    )[0]
    assert brushes[k].color().name() == want.name()

    # fixed scales: moving to an older file keeps both ranges
    select("e1")
    w.lock_cb.setChecked(True)
    w_lv, bg_lv = tuple(w.cbar.levels()), tuple(w.bg_cbar.levels())
    w.show_frame(0, user=True)
    assert tuple(w.cbar.levels()) == w_lv and tuple(w.bg_cbar.levels()) == bg_lv
    w.lock_cb.setChecked(False)
    assert tuple(w.cbar.levels()) != w_lv  # adapts to the older (narrower) crack

    w.show_pts.setChecked(False)
    assert 1 not in w._bars_shown  # no stale crack-width bar


def test_gui_brightness_overlay(tmp_path, window):
    tifffile = pytest.importorskip("tifffile")
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    img = (np.random.default_rng(0).random((1100, 600)) * 4000).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img-0000_0.tif", img)
    w.load_reference(str(ref))
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("image"))
    app.processEvents()
    assert w.bg.image.shape == img.shape  # reference image before any file
    assert w._bars_shown == {1, 2}
    assert "img-0000_0.tif" in w.overlay_lbl.text()
    w.on_result(w.processor.process(f1))  # no image for img-0001: fall back
    app.processEvents()
    assert "no camera image" in w.overlay_lbl.text()
    assert w._bars_shown == {1}
    shutil.copy(tmp_path / "img-0000_0.tif", tmp_path / "img-0001_0.tif")
    w._images.clear()
    w._redraw_map()
    assert "img-0001_0.tif" in w.overlay_lbl.text() and w._bars_shown == {1, 2}


def test_gui_differences(tmp_path, window):
    tifffile = pytest.importorskip("tifffile")
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    f2 = tmp_path / "img-0002_0.mat"
    shutil.copy(f1, f2)
    rng = np.random.default_rng(0)
    img = (rng.random((1100, 600)) * 3000 + 500).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img-0000_0.tif", img)
    tifffile.imwrite(tmp_path / "img-0001_0.tif", img)
    img2 = img.copy()
    img2[580, 150:450] = 0  # crack appears in image 2
    tifffile.imwrite(tmp_path / "img-0002_0.tif", img2)
    w.load_reference(str(ref))
    for f in (f1, f2):
        w.on_result(w.processor.process(f))

    def select(key, mode):
        w.bg_mode.setCurrentIndex(w.bg_mode.findData(key))
        w.diff_mode.setCurrentIndex(w.diff_mode.findData(mode))
        app.processEvents()

    select("image", "previous")
    d = w.bg.image
    assert "img-0002_0.tif − img-0001_0.tif" in w.overlay_lbl.text()
    assert w.bg_cbar.getAxis("left").labelText.startswith("Δ")
    lo, hi = w.bg_cbar.levels()
    assert lo == pytest.approx(-hi)
    assert np.nanmin(d[580, 200:400]) < -1000  # the new dark line
    select("e1", "previous")
    assert np.nanmax(np.abs(w.bg.image)) < 1e-6  # files 1 and 2 have the same strain
    select("e1", "reference")
    assert np.nanmax(w.bg.image) > 5  # crack strain vs reference
    select("bw", "previous")
    assert "new (0)" in w.overlay_lbl.text()
    w.show_frame(0, user=True)
    app.processEvents()
    assert "first file" in w.overlay_lbl.text() and "new (0)" not in w.overlay_lbl.text()
    select("aoi", "previous")
    assert not w.diff_mode.isEnabled()


# --------------------------------------------------------------------------- delay / saving
def test_processing_delay(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    st.realtime.delay = 0.4
    proc = Processor(ref, st)
    q = ProcessingQueue()
    runner = RealTimeRunner(proc, watch, tmp_path / "out", on_log=lambda m: None, queue=q)
    (watch / "img-0001_0.mat").write_bytes(f1.read_bytes())
    runner.poll()
    time.sleep(0.02)
    runner.poll()  # complete now, but held back
    assert runner.step(poll=False) is None and runner.pending() == 0
    e = q.snapshot().waiting[0]
    assert e.state == "queued" and e.due > time.time() + 0.2
    time.sleep(0.45)
    assert runner.pending() == 1
    assert runner.step(poll=False).index == 1
    st.realtime.delay = 0.0  # can be changed while running
    (watch / "img-0002_0.mat").write_bytes(f1.read_bytes())
    runner.poll()
    time.sleep(0.02)
    assert runner.step().index == 2
    runner.writer.close()


def test_save_toggle(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    st.realtime.process_all = True
    st.realtime.save_results = False
    proc = Processor(ref, st)
    out = tmp_path / "out"
    runner = RealTimeRunner(proc, watch, out, on_log=lambda m: None)
    for k in (1, 2):
        (watch / f"img-{k:04d}_0.mat").write_bytes(f1.read_bytes())
    runner.poll()
    time.sleep(0.02)
    assert runner.step().index == 1
    time.sleep(0.1)
    assert not out.exists()  # nothing written while off
    runner.writer.enabled = True  # switched on during the test
    assert runner.step().index == 2
    runner.writer.close()
    rows = (out / "summary.csv").read_text().splitlines()
    assert len(rows) == 2 and rows[1].startswith("img-0002_0.mat")
    assert [p.name for p in out.glob("*_acdm.mat")] == ["img-0002_0_acdm.mat"]


def test_gui_camera_panel(tmp_path, window):
    tifffile = pytest.importorskip("tifffile")
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    img = (np.random.default_rng(0).random((1100, 600)) * 4000).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img-0000_0.tif", img)
    tifffile.imwrite(tmp_path / "img-0001_0.tif", img)
    w.load_reference(str(ref))
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("e1"))
    w.cam_cb.setChecked(True)
    app.processEvents()
    assert {3, 4} <= w._bars_shown and "img-0000_0.tif" in w.cam_plot.titleLabel.text
    w.on_result(w.processor.process(f1))
    app.processEvents()
    assert "img-0001_0.tif" in w.cam_plot.titleLabel.text
    assert w.cam_img.image.shape == img.shape
    # same coordinates: the image placement is the one of the overlay, and the views share
    # centre and scale (mm per screen pixel)
    w.resize(1600, 900)
    w.show()
    app.processEvents()
    w.map.vb.setRange(xRange=(-10, 30), yRange=(5, 25), padding=0)
    app.processEvents()

    def centre_scale(plot):
        (x0, x1), (y0, y1) = plot.vb.viewRange()
        return (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / plot.vb.width()

    assert centre_scale(w.cam_plot) == pytest.approx(centre_scale(w.map), rel=1e-3)
    w.cam_plot.vb.setRange(xRange=(0, 4), yRange=(0, 4), padding=0)  # and back
    app.processEvents()
    assert centre_scale(w.map) == pytest.approx(centre_scale(w.cam_plot), rel=1e-3)
    w.cam_cb.setChecked(False)
    assert not ({3, 4} & w._bars_shown)
    # save toggle and delay reach the settings used by the processor
    w.save_cb.setChecked(False)
    w.delay_spin.setValue(2.5)
    assert w.processor.settings.realtime.save_results is False
    assert w.processor.settings.realtime.delay == 2.5


def test_gui_overlay_opacity(tmp_path, window):
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    w.load_reference(str(ref))
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("e1"))
    w.opacity.setValue(40)
    app.processEvents()
    assert w.bg.opacity() == pytest.approx(0.4) and w.opacity_lbl.text() == "40 %"
    w.on_result(w.processor.process(f1))  # stays when the map is redrawn
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("aoi"))
    app.processEvents()
    assert w.bg.opacity() == pytest.approx(0.4)
    assert w.points.opacity() == pytest.approx(1.0)  # crack points stay opaque


def test_gui_overlay_over_camera_image(tmp_path, window):
    tifffile = pytest.importorskip("tifffile")
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    img = (np.random.default_rng(0).random((1100, 600)) * 4000).astype(np.uint16)
    tifffile.imwrite(tmp_path / "img-0000_0.tif", img)
    w.load_reference(str(ref))
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("e1"))
    w.under_cb.setChecked(True)
    app.processEvents()
    assert w.under.isVisible() and w.under.image.shape == img.shape
    assert w.under.zValue() < w.bg.zValue()
    assert "over img-0000_0.tif" in w.overlay_lbl.text()
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("image"))  # image overlay: nothing under it
    app.processEvents()
    assert not w.under.isVisible()
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("e1"))
    w.on_result(w.processor.process(f1))  # no image for file 1: noted
    app.processEvents()
    assert not w.under.isVisible() and "no image underneath" in w.overlay_lbl.text()


# --------------------------------------------------------------------------- several VIC AOIs
from pyacdm.processing import load_references, save_frame_mat  # noqa: E402
from pyacdm.vic import available_aois, available_strain_fields, load_frame  # noqa: E402


def two_aoi_files(tmp):
    """Two exports with two VIC AOIs each (AOI 2: suffix '_0') and two strain filters
    ('e1' / 'e1_1'; AOI 2: 'e1_0' / 'e1_1_0'), plus the single-AOI files they are made of."""
    a = tmp / "a"
    b = tmp / "b"
    a.mkdir()
    b.mkdir()
    ra, fa = synthetic_crack(a, 0.0)
    rb, fb = synthetic_crack(b, 30.0, w=0.12, rows=80, cols=50)
    out = []
    for name, f1, f2 in (("img-0000_0.mat", ra, rb), ("img-0001_0.mat", fa, fb)):
        d1 = {k: v for k, v in scipy.io.loadmat(f1).items() if not k.startswith("__")}
        d2 = {k: v for k, v in scipy.io.loadmat(f2).items() if not k.startswith("__")}
        d2["X"] = d2["X"] + 300.0  # AOI 2 lies to the right of AOI 1
        d2["x"] = d2["x"] + 1200.0
        d = dict(d1)
        d["e1_1"] = d1["e1"] * 0.5  # second filter
        d["gamma_1"] = d1["gamma"]
        for k, v in d2.items():
            d[k + "_0"] = v
        d["e1_1_0"] = d2["e1"] * 0.5
        d["gamma_1_0"] = d2["gamma"]
        scipy.io.savemat(tmp / name, d)
        out.append(tmp / name)
    return out, (ra, fa), (rb, fb)


def test_aoi_and_filter_names(tmp_path):
    (ref, f1), _, _ = two_aoi_files(tmp_path)
    assert available_aois(ref) == [1, 2]
    assert available_strain_fields(ref) == ["e1", "e1_1"]  # e1_0 is AOI 2, not a filter
    refs = load_references(ref)
    assert [r.aoi for r in refs] == [1, 2] and refs[1].suffix == "_0"
    assert refs[1].shape == (80, 50) and np.nanmin(refs[1].X) > 200
    fr = load_frame(f1, refs[1], "e1_1")  # filter 2 of AOI 2: e1_1_0
    assert np.allclose(fr.e1, scipy.io.loadmat(f1)["e1_1_0"])


def test_all_aois_processed(tmp_path):
    (ref, f1), (ra, fa), (rb, fb) = two_aoi_files(tmp_path)
    both = Processor(ref, Settings()).process(f1)
    one_a = Processor(ra, Settings()).process(fa)
    one_b = Processor(rb, Settings()).process(fb)
    assert len(both.branches) == len(one_a.branches) + len(one_b.branches) > 1
    assert [b.aoi for b in both.branches] == [1] * len(one_a.branches) + [2] * len(one_b.branches)
    assert [b.no for b in both.branches] == list(range(len(both.branches)))
    for b, s in zip(both.branches, one_a.branches + one_b.branches):
        assert np.allclose(b.width, s.width, equal_nan=True)
    for n in both.nodes:  # cross references renumbered
        assert all(both.branches[k].aoi == n.aoi for k in n.branches)
        for k in n.branches:
            assert n.no in both.branches[k].nodes
    assert both.max_width == pytest.approx(max(one_a.max_width, one_b.max_width))
    pa, pb = Processor(ra, Settings()), Processor(rb, Settings())
    assert Processor(ref, Settings()).aoi_area == pytest.approx(pa.aoi_area + pb.aoi_area)
    assert len(both.bws) == 2 and both.bws[1].shape == (80, 50)
    save_frame_mat(both, tmp_path / "res.mat")
    m = scipy.io.loadmat(tmp_path / "res.mat")
    assert m["BW"].shape == (1, 2) and m["AOI"].tolist() == [[1.0, 2.0]]
    assert [int(np.squeeze(a)) for a in m["BRANCH"]["aoi"][0]] == [b.aoi for b in both.branches]


def test_gui_shows_all_aois(tmp_path, window):
    w, app, gui = window
    (ref, f1), (ra, fa), _ = two_aoi_files(tmp_path)
    w.load_reference(str(ref))
    assert len(w.bgs) == 2 and "2 AOIs" in w.ref_info.text()
    w.on_result(w.processor.process(f1))
    app.processEvents()

    def select(key, mode="value"):
        w.bg_mode.setCurrentIndex(w.bg_mode.findData(key))
        w.diff_mode.setCurrentIndex(w.diff_mode.findData(mode))
        app.processEvents()

    for key in ("aoi", "e1", "U", "sigma", "bw"):
        select(key)
        assert all(b.isVisible() for b in w.bgs), key
        assert w.bgs[1].image.shape == (80, 50), key
    select("e1")
    # AOI 2 is drawn where its DIC points are: centre of its first cell -> its X, Y
    r2 = w.processor.refs[1]
    from PySide6.QtCore import QPointF

    p = w.bgs[1].mapToParent(QPointF(0.5, 0.5))
    assert (p.x(), p.y()) == pytest.approx((r2.X[0, 0], r2.Y[0, 0]), abs=1e-6)
    lo, hi = w.bg_cbar.levels()  # one colour range for both AOIs
    assert tuple(w.bgs[1].levels) == pytest.approx((lo, hi))
    select("bw", "previous")
    assert "new (" in w.overlay_lbl.text()
    xs = w.lines.getData()[0]
    assert np.nanmax(xs) > 200 and np.nanmin(xs) < 100  # cracks of both AOIs on the map
    w.opacity.setValue(30)
    assert all(b.opacity() == pytest.approx(0.3) for b in w.bgs)
    w.load_reference(str(ra))  # single AOI again
    assert len(w.bgs) == 1


# --------------------------------------------------------------------------- crack families
from pyacdm.families import FamilyDef, branch_props, membership  # noqa: E402


class _B:  # minimal branch for the rules
    def __init__(self, X, Y, L, w=0.1):
        self.X, self.Y, self.Length = np.asarray(X, float), np.asarray(Y, float), L
        self.width = np.full((len(self.X), 2), w)


def test_family_rules():
    t = np.linspace(0, 10, 11)
    bs = [
        _B(t, 0.1 * t, 10),  # ~6 deg, long, left
        _B(5 + 0 * t, t, 10),  # vertical (90 deg)
        _B(50 + t, 50 - t, 3),
    ]  # -45 deg, short, right
    P = branch_props(bs)
    assert P.angle == pytest.approx([np.degrees(np.arctan(0.1)), 90, -45])
    fams = [
        FamilyDef("H", incl_min=-30, incl_max=30),
        FamilyDef("V", incl_min=60, incl_max=-60),  # wraps around +-90
        FamilyDef("long", len_min=5),
        FamilyDef("short", len_max=5),
        FamilyDef("right", area=[40, 70, 30, 60]),
        FamilyDef("off", enabled=False),
    ]
    M = membership(P, fams)
    assert M.tolist() == [
        [True, False, True, False, False, False],
        [False, True, True, False, False, False],
        [False, False, False, True, True, False],
    ]


def test_families_in_results(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 20.0)
    st = Settings()
    st.families = [
        FamilyDef("Horizontal", "#ff0000", True, -30, 30),
        FamilyDef("Vertical", "#0000ff", True, 60, -60),
    ]
    proc = Processor(ref, st)
    r = proc.process(f1)
    assert r.branches and all(b.family == [0] for b in r.branches)
    assert r.family_wmax[0] == pytest.approx(r.max_width)
    assert r.family_area[0] == pytest.approx(r.crack_area_pct)
    assert np.isnan(r.family_wmax[1]) and r.family_count.tolist() == [len(r.branches), 0]
    out = tmp_path / "out"
    w = ResultWriter(out, st)
    w.submit(r)
    w.close()
    import csv

    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert float(rows[0]["max_width_mm[Horizontal]"]) == pytest.approx(r.max_width)
    assert rows[0]["max_width_mm[Vertical]"] in ("nan", "")
    m = scipy.io.loadmat(out / "img-0001_0_acdm.mat", squeeze_me=True, struct_as_record=False)
    F = np.atleast_1d(m["FAMILY"])
    assert [f.Name for f in F] == ["Horizontal", "Vertical"]
    assert np.allclose(F[0].Color, [1, 0, 0])
    assert int(np.atleast_1d(np.atleast_1d(m["BRANCH"])[0].family)[0]) == 1  # 1-based
    st2 = Settings.from_dict(st.to_dict())  # saved with parameters
    assert st2.families == st.families


def test_orientation_plot_is_continuous(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 85.0, rows=160, cols=80)  # steep crack
    r = Processor(ref, Settings()).process(f1)
    for b in r.branches:
        op = b.Orientation_plot[np.isfinite(b.Orientation_plot)]
        assert np.all(np.abs(np.diff(op)) <= 90)


from pyacdm.processing import ResultWriter  # noqa: E402,F811


def test_gui_acdm_layout_bands_and_families(tmp_path, window):
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 20.0)
    w.load_reference(str(ref))
    w.on_result(w.processor.process(f1))
    app.processEvents()
    fv = w.history[-1]
    assert w.kin_style.currentData() == "vectors" and not w._band_items  # ACDM default
    w.kin_style.setCurrentIndex(w.kin_style.findData("bands"))
    # kinematic bands as ACDM-RT: auto scale 60 (w max below threshold) / 30 (above)
    assert w.show_kin.isChecked() and list(w._band_items) == ["#000000"]
    band = w._band_items["#000000"].path().boundingRect()
    assert band.width() > 0 and band.height() > 0
    w.wmax_thr.setValue(fv.wmax / 2)  # now above the threshold
    app.processEvents()
    assert w._band_scale(fv) == 30
    w.wmax_thr.setValue(fv.wmax * 2)
    assert w._band_scale(fv) == 60
    w.band_spin.setValue(200)  # fixed scale: wider band
    app.processEvents()
    wide = w._band_items["#000000"].path().boundingRect()
    assert wide.height() > band.height()
    w.minw_spin.setValue(10.0)  # nothing above 10 mm: no band
    assert not w._band_items
    w.minw_spin.setValue(w.minw_spin.minimum())  # 'off'
    w.show_kin.setChecked(False)
    assert not w._band_items
    w.show_kin.setChecked(True)
    # two plots as ACDM-RT: times; max. width (left axis) + crack area (right axis)
    assert w.c_a.getViewBox() is w.vb_a and len(w.c_w.getData()[0]) == 1
    # crack families: a preset is applied to all files at once and followed
    w._add_family("Horizontal", -30, 30)
    w._add_family("Vertical", 60, -60)
    app.processEvents()
    assert [f.name for f in w.settings.families] == ["Horizontal", "Vertical"]
    assert w.processor.settings.families is w.settings.families
    col = w.settings.families[0].color
    assert col in w._line_items and col in w._band_items  # drawn in the family colour
    assert w.fam_table.item(0, 6).text() == f"{fv.wmax:.3f}"
    assert w.fam_table.item(1, 8).text() == "0"
    assert len(w._fam_series) == 2 and len(w._fam_series[0].getData()[0]) == 1
    w.fam_colors.setChecked(False)  # back to black
    assert col not in w._band_items
    w.fam_colors.setChecked(True)
    w.fam_table.selectRow(0)
    w.map.vb.setRange(xRange=(500, 600), yRange=(500, 600), padding=0)  # empty part
    w._family_area_from_view()
    assert w.fam_table.item(0, 8).text() == "0" and "Y 500…600" in w.fam_table.item(0, 5).text()
    w._set_family_area(None)
    assert w.fam_table.item(0, 5).text() == "all"
    r2 = w.processor.process(f1)  # new files use the families
    assert all(b.family == [0] for b in r2.branches)
    w.fam_table.item(0, 0).setCheckState(gui.Qt.Unchecked)  # family off
    assert not w.settings.families[0].enabled and w.fam_table.item(0, 8).text() == "0"
    w.fam_table.selectRow(1)
    w._remove_family()
    assert [f.name for f in w.settings.families] == ["Horizontal"]


def test_gui_kinematic_vectors_and_hover(tmp_path, window):
    w, app, gui = window
    ref, f1 = synthetic_crack(tmp_path, 0.0, w=0.20, s=0.05)
    w.load_reference(str(ref))
    w.on_result(w.processor.process(f1))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    fv = w.history[-1]
    assert w.kin_style.currentData() == "vectors" and w.vec_spin.value() == 20
    # ACDM: moved point = crack point + 20 x (opening across + sliding along the crack)
    kx, ky = w.kinl_item.getData()
    k = np.nonzero(np.isfinite(fv.w))[0][3]
    i = list(kx).index(
        next(
            v
            for v in kx
            if np.isclose(v, fv.X[k] + 20 * (fv.nx[k] * fv.w[k] + fv.ny[k] * fv.slip[k]), atol=1e-4)
        )
    )
    assert ky[i] == pytest.approx(
        fv.Y[k] + 20 * (fv.ny[k] * fv.w[k] - fv.nx[k] * fv.slip[k]), abs=1e-4
    )
    # horizontal crack: opening is vertical, 20 x 0.2 mm = 4 mm
    w.kin_comp.setCurrentIndex(w.kin_comp.findData("opening"))
    kx, ky = w.kinl_item.getData()
    ok = np.isfinite(ky)
    assert np.nanmedian(np.abs(ky[ok] - np.interp(kx[ok], fv.X, fv.Y))) == pytest.approx(
        4.0, abs=0.3
    )
    hx, hy = w.help_item.getData()
    n_help = np.isfinite(hx).sum() // 2
    assert 0 < n_help <= int(np.ceil(fv.n_points / 3))  # every 3rd point
    w.hl_spin.setValue(0)
    hx = w.help_item.getData()[0]
    assert hx is None or len(hx) == 0
    # hover on a crack point: ACDM data tip + reference points and their motion
    sp = w.map.vb.mapViewToScene(gui.QPointF(float(fv.X[k]), float(fv.Y[k])))
    w._hover(sp)
    assert w._hover_k == k and w.hv_text.isVisible()
    html = w.hv_text.textItem.toHtml()
    for txt in (
        "Branch No.",
        "Index",
        "DIC measuring stage",
        "Crack inclination",
        f"Crack width [mm]: {fv.w[k]:.3f}",
        "Crack slip",
        "Reliability index",
    ):
        assert txt in html
    P = fv.kin_pts[k]
    assert np.all(np.isfinite(P)) and w.hv_pts.isVisible()
    # a1 and b1 lie across the crack, d1 = sqrt(2) x 29 px -> 3 grid cells (2 mm) each side
    assert abs(P[0, 1] - P[2, 1]) == pytest.approx(12.0) and P[0, 0] == pytest.approx(P[2, 0])
    # the two lips move apart by the crack opening (upper lip by w = 0.2 mm, s = 0.05 mm)
    D = fv.kin_disp[k]
    up, lo = (0, 2) if P[0, 1] > P[2, 1] else (2, 0)
    assert D[up] - D[lo] == pytest.approx([0.05, 0.2], abs=1e-6)
    w._hover(w.map.vb.mapViewToScene(gui.QPointF(500.0, 500.0)))  # far away: hidden
    assert not w.hv_text.isVisible() and w._hover_k is None
