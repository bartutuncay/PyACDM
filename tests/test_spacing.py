"""Tests of the crack spacing field (pyacdm.spacing) and its map overlay. Run with:
python -m pytest tests/test_spacing.py"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pyacdm.cracks import extract_branches  # noqa: E402
from pyacdm.spacing import (
    branch_labels,
    build_graph,
    crack_labels,
    crack_spacing,  # noqa: E402
    crossed_cells,
    spacing_of,
)
from pyacdm.vic import load_reference  # noqa: E402
from test_core import write_vic  # noqa: E402


def grid(rows, cols, pitch=1.0, angle=0.0):
    """Reference coordinates of a grid with the given pitch, rotated by ``angle`` [deg]."""
    r, c = np.mgrid[0:rows, 0:cols].astype(float)
    a = np.radians(angle)
    X = pitch * (c * np.cos(a) - r * np.sin(a))
    Y = pitch * (c * np.sin(a) + r * np.cos(a))
    return X, Y


def test_crossed_cells():
    assert crossed_cells(0, 1) == []
    assert crossed_cells(1, 1) == [(0, 1), (1, 0)]  # both cells at the corner
    assert crossed_cells(1, 2) == [(0, 1), (1, 1)]


def test_parallel_cracks_exact():
    X, Y = grid(60, 101)
    bw = np.zeros(X.shape, bool)
    for c in (20, 30, 45, 70):
        bw[:, c] = True
    r = crack_spacing(X, Y, bw)
    s = r.spacing
    assert r.n_cracks == 4
    np.testing.assert_allclose(s[:, 21:30], 10.0)
    np.testing.assert_allclose(s[:, 31:45], 15.0)
    np.testing.assert_allclose(s[:, 46:70], 25.0)
    assert np.isnan(s[:, :20]).all() and np.isnan(s[:, 71:]).all()  # not between cracks
    assert np.isnan(s[bw]).all()  # on the cracks
    np.testing.assert_allclose(r.dist_a + r.dist_b, np.nan_to_num(s, nan=np.nan))
    assert np.all(r.dist_a[np.isfinite(s)] <= r.dist_b[np.isfinite(s)])
    assert [p["median"] for p in r.pairs()] == [10.0, 15.0, 25.0]
    # the two paths of a point: from the point to each crack, as long as the distances
    pa, pb = r.paths(10, 35)
    assert tuple(pa[0, :2]) == (35.0, 10.0) and pa[-1, 0] == 30.0
    assert pb[-1, 0] == 45.0
    for p, d in ((pa, r.dist_a[10, 35]), (pb, r.dist_b[10, 35])):
        assert np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) == pytest.approx(d)


@pytest.mark.parametrize("angle", [0.0, 30.0, -70.0])
def test_rotated_grid_and_pitch(angle):
    """Distances are measured in the physical coordinates, whatever the grid orientation."""
    X, Y = grid(50, 80, pitch=2.5, angle=angle)
    bw = np.zeros(X.shape, bool)
    bw[:, 10] = bw[:, 34] = True
    r = crack_spacing(X, Y, bw)
    np.testing.assert_allclose(r.spacing[:, 11:34], 24 * 2.5, rtol=1e-6)


def _rasterised_lines(X, Y, normal_deg, offsets):
    """1-pixel crack lines t = const (t: coordinate along the normal), 8-connected."""
    from skimage.draw import line
    from skimage.morphology import skeletonize

    rows, cols = X.shape
    pitch = X[0, 1] - X[0, 0]
    n = np.array([np.cos(np.radians(normal_deg)), np.sin(np.radians(normal_deg))])
    bw = np.zeros(X.shape, bool)
    for t0 in offsets:
        pts = []
        for u in np.linspace(-3 * rows * pitch, 3 * rows * pitch, 8000):
            x, y = t0 * n[0] - u * n[1], t0 * n[1] + u * n[0]
            j, i = int(round(x / pitch)), int(round(y / pitch))
            if 0 <= i < rows and 0 <= j < cols:
                pts.append((i, j))
        for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
            rr, cc = line(a, b, c, d)
            bw[rr, cc] = True
    return skeletonize(bw)


@pytest.mark.parametrize("neighbours,tol", [(8, 0.09), (16, 0.035), (32, 0.02)])
def test_inclined_cracks_accuracy(neighbours, tol):
    """Cracks at 30 deg to the grid, 12 mm apart: the spacing in the middle of the strips
    is within the metrication error of the neighbourhood (plus the rasterisation)."""
    X, Y = grid(200, 200, pitch=0.5)
    bw = _rasterised_lines(X, Y, 30.0, [12.0 * k for k in range(1, 12)])
    r = crack_spacing(X, Y, bw, neighbours=neighbours)
    # points away from the specimen edges (where paths must bend along the edge)
    inner = np.zeros(X.shape, bool)
    inner[30:-30, 30:-30] = True
    s = r.spacing[inner & np.isfinite(r.spacing)]
    assert s.size > 0.8 * inner.sum() * 0.9
    assert abs(np.median(s) - 12.0) / 12.0 < tol


def test_cracks_are_walls():
    """No path crosses a 1-pixel diagonal crack line (8-connected staircase)."""
    X, Y = grid(40, 40)
    lab = np.zeros(X.shape, np.int32)
    i = np.arange(40)
    lab[i, i] = 1  # diagonal wall
    lab[i[:-1], i[:-1] + 1] = 0
    valid = np.isfinite(X)
    P = np.stack([X, Y, np.zeros_like(X)], -1)
    for nb in (8, 16, 32):
        G = build_graph(P, valid, lab, nb)
        start = 5 * 40 + 30  # row 5, column 30: above the wall
        d = dijkstra(G, indices=start).reshape(40, 40)
        r, c = np.mgrid[0:40, 0:40]
        assert np.isinf(d[r > c]).all() and np.isfinite(d[r < c]).all()


def test_paths_bend_around_a_crack_tip():
    """A point beside a short crack: the path to the far crack goes around the tip."""
    X, Y = grid(60, 80)
    lab = np.zeros(X.shape, np.int32)
    lab[:, 10] = 1
    lab[:, 70] = 2
    lab[20:60, 40] = 3  # short crack from the top edge
    r = crack_spacing(X, Y, lab, labelled=True)
    assert r.spacing[30, 25] == pytest.approx(30.0)  # between cracks 1 and 3
    # below the tip of crack 3: between cracks 1 and 2
    assert r.spacing[5, 40] == pytest.approx(60.0)
    assert {int(r.crack_a[5, 40]), int(r.crack_b[5, 40])} == {1, 2}


def test_converging_cracks():
    X, Y = grid(100, 100)
    lab = np.zeros(X.shape, np.int32)
    lab[:, 10] = 1
    rr = np.arange(100)
    cc = np.round(90 - 0.3 * rr).astype(int)  # 90 at the bottom, 60 at the top
    lab[rr, cc] = 2
    r = crack_spacing(X, Y, lab, labelled=True)
    s_bottom, s_top = np.nanmedian(r.spacing[5]), np.nanmedian(r.spacing[95])
    assert s_bottom > s_top
    assert s_top == pytest.approx(48, abs=3) and s_bottom == pytest.approx(78, abs=3)


def test_crack_labels_merge_gaps_and_small_pieces():
    bw = np.zeros((30, 30), bool)
    bw[2:12, 5] = True
    bw[13:28, 5] = True  # 1-pixel gap: same crack
    bw[5, 20] = True  # single pixel: dropped
    lab = crack_labels(bw)
    assert lab.max() == 1 and lab[5, 20] == 0
    assert crack_labels(bw, merge_gap=0).max() == 2


def _write_grid(tmp, rows, cols, pitch=2.0):
    r, c = np.mgrid[0:rows, 0:cols].astype(float)
    X, Y = c * pitch, -r * pitch  # Y up (positive orientation)
    z = np.zeros_like(X)
    path = tmp / "grid-0000_0.mat"
    write_vic(path, X, Y, z, z, z + 1e-5, z, z + 0.01)
    return load_reference(path)


def test_branch_labels_h_shape(tmp_path):
    """Two parallel cracks joined by a short connecting crack: still two cracks (the
    branches that continue each other at a branch point are one crack), so the spacing
    between them is their distance."""
    ref = _write_grid(tmp_path, 60, 80)
    bw = np.zeros(ref.shape, bool)
    bw[20, :] = True
    bw[44, :] = True
    bw[20:45, 30] = True  # connector
    br, nd = extract_branches(bw, ref)
    assert len(nd) >= 2 and len(br) >= 5
    lab, members = branch_labels(br, nd, ref.shape)
    assert lab[20, 5] == lab[20, 70] != lab[44, 5] == lab[44, 70]
    assert lab[30, 30] not in (lab[20, 5], lab[44, 5])
    sp = spacing_of(ref, branches=br, nodes=nd)
    assert sp.spacing[32, 60] == pytest.approx(24 * 2.0)
    assert sp.spacing[32, 5] == pytest.approx(24 * 2.0)
    assert sum(len(v) for v in members.values()) == len(br)
    # only the two parallel cracks (e.g. one crack family): the same in the strip
    sel = [k for k, b in enumerate(br) if np.ptp(b.v) == 0 and len(b.v) > 3]
    sp2 = spacing_of(ref, branches=br, nodes=nd, select=sel)
    assert sp2.n_cracks == 2
    assert sp2.spacing[32, 31] == pytest.approx(48.0)  # the connector is ignored
    # skeleton only (connected pixels = one crack): no pair in the strip
    sp3 = spacing_of(ref, bw=bw)
    assert sp3.n_cracks == 1 and np.isnan(sp3.spacing[32, 60])


def test_stride_for_large_grids():
    X, Y = grid(300, 300, pitch=0.5)
    bw = np.zeros(X.shape, bool)
    bw[:, 40] = bw[:, 140] = bw[:, 260] = True
    full = crack_spacing(X, Y, bw, stride=1)
    coarse = crack_spacing(X, Y, bw, max_nodes=30_000)
    assert coarse.stride == 2 and coarse.spacing.shape == X.shape
    both = np.isfinite(full.spacing) & np.isfinite(coarse.spacing)
    assert both.sum() > 0.95 * np.isfinite(full.spacing).sum()
    assert np.nanmax(np.abs(full.spacing - coarse.spacing)[both]) <= 2 * 0.5 + 1e-9
    pa, pb = coarse.paths(150, 100)
    assert len(pa) and len(pb)


def test_no_cracks_and_one_crack():
    X, Y = grid(20, 20)
    r = crack_spacing(X, Y, np.zeros(X.shape, bool))
    assert np.isnan(r.spacing).all() and r.stats()["n_points"] == 0
    bw = np.zeros(X.shape, bool)
    bw[:, 10] = True
    r = crack_spacing(X, Y, bw)
    assert np.isnan(r.spacing).all()
    assert r.nearest[5, 2] == pytest.approx(8.0)


# --------------------------------------------------------------------------- GUI overlay
def parallel_cracks(tmp, ys=(-40.0, 0.0, 50.0), rows=120, cols=60, pitch=2.0, w=0.2):
    """VIC files (reference + one stage) with horizontal cracks at the given Y [mm]."""
    r, c = np.mgrid[0:rows, 0:cols].astype(float)
    X = (c - cols / 2) * pitch
    Y = -(r - rows / 2) * pitch
    V = np.zeros_like(X)
    e1 = 0.0003 + 1e-5 * np.random.default_rng(1).random(X.shape)
    for y0 in ys:
        V += np.where(Y > y0 + 1e-9, w, 0.0)
        e1 = e1 + 0.010 * np.exp(-(((Y - y0 - 1.0) / 2.5) ** 2))
    gamma = np.full_like(X, np.pi / 2)
    gamma = (gamma + np.pi / 2) % np.pi - np.pi / 2
    sigma = np.full_like(X, 0.01)
    zero = np.zeros_like(X)
    ref = tmp / "img-0000_0.mat"
    write_vic(ref, X, Y, zero, zero, zero + 1e-5, zero, sigma)
    f = tmp / "img-0001_0.mat"
    write_vic(f, X, Y, zero, V, e1, gamma, sigma)
    return ref, f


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
    yield w, app, gui
    w._qtimer.stop()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_gui_spacing_overlay_and_hover(tmp_path, window):
    w, app, gui = window
    ref, f = parallel_cracks(tmp_path)
    w.load_reference(str(ref))
    res = w.processor.process(f)
    assert len(res.branches) >= 3
    w.on_result(res)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    assert not w.sp_cracks.isVisible()
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("spacing"))
    app.processEvents()
    assert w.sp_cracks.isVisible() and 2 in w._bars_shown
    assert w.bg_cbar.getAxis("left").labelText.startswith("crack spacing")
    note = w.overlay_lbl.text()
    assert "3 cracks" in note and "median" in note
    img = w.bg.image
    assert img.shape == w.processor.ref.shape
    sps, _ = w._spacing_of(f)
    sp = sps[0]
    ref_ = w.processor.ref
    strip = (ref_.Y > 5) & (ref_.Y < 45)
    assert np.nanmedian(sp.spacing[strip]) == pytest.approx(50.0, abs=2.5)
    strip = (ref_.Y > -35) & (ref_.Y < -5)
    assert np.nanmedian(sp.spacing[strip]) == pytest.approx(40.0, abs=2.5)
    # hover between two cracks: both shortest paths and their lengths
    sc = w.map.vb.mapViewToScene(gui.QPointF(10.0, 20.0))
    w._hover(sc)
    assert w.hv_text.isVisible() and w.hv_lines.isVisible() and w.hv_lines_b.isVisible()
    html = w.hv_text.textItem.toHtml()
    assert "Crack spacing [mm]" in html and "branch" in html
    xa, ya = w.hv_lines.getData()
    xb, yb = w.hv_lines_b.getData()
    assert {round(float(ya[-1]) / 10), round(float(yb[-1]) / 10)} == {0, 5}
    # the distance overlay
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("crackdist"))
    app.processEvents()
    assert w.bg_cbar.getAxis("left").labelText.startswith("distance")
    # a crack family as the crack selection
    w._add_family("Horizontal", -30.0, 30.0)
    app.processEvents()
    w.bg_mode.setCurrentIndex(w.bg_mode.findData("spacing"))
    k = w.sp_cracks.findData("Horizontal")
    assert k > 0
    w.sp_cracks.setCurrentIndex(k)
    app.processEvents()
    assert "family 'Horizontal'" in w.overlay_lbl.text()
    # difference to the reference: no cracks there, so no spacing
    w.diff_mode.setCurrentIndex(w.diff_mode.findData("reference"))
    app.processEvents()
    assert "not defined" in w.overlay_lbl.text()


# --------------------------------------------------------------------------- per-file metric
def test_processor_spacing_metrics_and_results(tmp_path):
    from pyacdm.processing import Processor, ResultWriter, summary_row
    from pyacdm.settings import Settings

    ref, f = parallel_cracks(tmp_path)
    st = Settings()
    st.dic.subset = 29
    res = Processor(ref, st).process(f)
    assert len(res.spacings) == 1 and res.spacings[0].n_cracks == 3
    # strips of 40 and 50 mm: every point between two cracks counts the same
    assert 36 < res.spacing_p05 <= res.spacing_median <= res.spacing_p95 < 52
    assert res.spacing_p05 == pytest.approx(40, abs=2) and res.spacing_p95 == pytest.approx(
        50, abs=2
    )
    assert res.timings["spacing"] > 0
    row = summary_row(res)
    assert row["spacing_median_mm"] == res.spacing_median and row["t_spacing"] > 0
    w = ResultWriter(tmp_path / "out", st)
    w.submit(res)
    w.close()
    d = scipy.io.loadmat(
        tmp_path / "out" / f"{f.stem}_acdm.mat", squeeze_me=True, struct_as_record=False
    )
    assert d["SPACING"].median == pytest.approx(res.spacing_median)
    assert d["SPACING"].field.shape == res.bw.shape
    head = (tmp_path / "out" / "summary.csv").read_text().splitlines()[0]
    assert "spacing_median_mm" in head
    # switched off: no spacing, no cost
    st.spacing.enabled = False
    res = Processor(ref, st).process(f)
    assert not res.spacings and np.isnan(res.spacing_median)
    assert Settings.from_dict(st.to_dict()).spacing.enabled is False


def test_gui_spacing_time_plot(tmp_path, window):
    w, app, gui = window
    ref, f = parallel_cracks(tmp_path)
    f2 = tmp_path / "img-0002_0.mat"
    d = {k: v for k, v in scipy.io.loadmat(f).items() if not k.startswith("__")}
    scipy.io.savemat(f2, d)
    w.load_reference(str(ref))
    for p in (f, f2):
        w.on_result(w.processor.process(p))
    app.processEvents()
    fv = w.history[-1]
    assert 39 < fv.s_med < 52
    w.lplot.setCurrentIndex(w.lplot.findData("spacing"))
    app.processEvents()
    assert w.c_smed.isVisible() and not w.c_total.isVisible()
    assert w.p_time.titleLabel.text.startswith("Crack spacing")
    w.show()
    app.processEvents()
    assert not w.grab().isNull()  # paints (legend items)
    x, y = w.c_smed.getData()
    assert len(x) == 2 and np.allclose(y, fv.s_med)
    w.lplot.setCurrentIndex(w.lplot.findData("time"))
    app.processEvents()
    assert w.c_total.isVisible() and not w.c_smed.isVisible()
    # the overlay reuses the spacing computed during processing
    assert (str(f2), None) in w._spacings
