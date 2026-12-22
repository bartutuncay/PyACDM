"""Unit tests for PyACDM. Run with:  python -m pytest"""

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyacdm import detection as det  # noqa: E402
from pyacdm.cracks import _fit  # noqa: E402
from pyacdm.processing import Processor  # noqa: E402
from pyacdm.realtime import FolderWatcher, RealTimeRunner  # noqa: E402
from pyacdm.settings import Settings  # noqa: E402
from pyacdm.vic import DICFileError, LoadTable, frame_number  # noqa: E402


# --------------------------------------------------------------------------- synthetic VIC data
def write_vic(path, X, Y, U, V, e1, gamma, sigma):
    rows, cols = X.shape
    x = np.tile(np.arange(cols) * 8.0 + 100, (rows, 1))
    y = np.tile((np.arange(rows) * 8.0 + 100)[:, None], (1, cols))
    z = np.zeros_like(X)
    scipy.io.savemat(
        path,
        dict(
            x=x,
            y=y,
            u=U * 4,
            v=-V * 4,
            X=X,
            Y=Y,
            Z=z,
            U=U,
            V=V,
            W=z,
            e1=e1,
            gamma=gamma,
            sigma=sigma,
            exx=z,
            eyy=z,
            exy=z,
            e2=z,
        ),
    )


def synthetic_crack(tmp, angle_deg=0.0, w=0.20, s=0.05, rows=120, cols=60, pitch=2.0):
    """Straight crack through the centre, inclined by ``angle_deg`` (from +X, CCW).
    The upper lip moves by w (normal) and s (along the crack)."""
    r, c = np.mgrid[0:rows, 0:cols].astype(float)
    X = (c - cols / 2) * pitch
    Y = -(r - rows / 2) * pitch
    a = np.radians(angle_deg)
    t = np.array([np.cos(a), np.sin(a)])
    n = np.array([-np.sin(a), np.cos(a)])
    dist = X * n[0] + Y * n[1]  # signed distance to the crack line
    upper = dist > 0
    U = np.where(upper, w * n[0] + s * t[0], 0.0)
    V = np.where(upper, w * n[1] + s * t[1], 0.0)
    rng = np.random.default_rng(1)
    e1 = 0.0003 + 1e-5 * rng.random(X.shape) + 0.010 * np.exp(-((dist / 2.5) ** 2))  # ridge
    gamma = np.full_like(X, np.arctan2(n[1], n[0]))
    gamma = (gamma + np.pi / 2) % np.pi - np.pi / 2
    sigma = np.full_like(X, 0.01)
    zero = np.zeros_like(X)
    ref = tmp / "img-0000_0.mat"
    write_vic(ref, X, Y, zero, zero, zero + 1e-5, zero, sigma)
    f = tmp / "img-0001_0.mat"
    write_vic(f, X, Y, U, V, e1, gamma, sigma)
    return ref, f


@pytest.mark.parametrize("angle", [0.0, 30.0, -45.0, 80.0])
def test_synthetic_crack_opening_and_slip(tmp_path, angle):
    w, s = 0.20, 0.05
    ref, f = synthetic_crack(tmp_path, angle, w, s)
    st = Settings()
    st.dic.subset = 29
    res = Processor(ref, st).process(f)
    assert res.branches, "crack not detected"
    width = res.latest("width")
    slip = res.latest("slip")
    ok = np.isfinite(width)
    assert ok.sum() > 10
    np.testing.assert_allclose(np.median(width[ok]), w, atol=0.01)
    np.testing.assert_allclose(np.median(np.abs(slip[ok])), s, atol=0.01)
    assert abs(res.max_width - w) < 0.02


def test_closed_form_rotation_matches_svd():
    rng = np.random.default_rng(0)
    N, L = 50, 6
    P = rng.normal(size=(N, L, 2)) * 10
    th = rng.uniform(-0.3, 0.3, N)
    tt = rng.normal(size=(N, 2))
    R = np.stack(
        [np.stack([np.cos(th), -np.sin(th)], -1), np.stack([np.sin(th), np.cos(th)], -1)], 1
    )
    Q = np.einsum("nij,nlj->nli", R, P) + tt[:, None, :] + rng.normal(size=(N, L, 2)) * 0.01
    w = rng.uniform(0.2, 1, (N, L))
    theta, t, rmse, ok = _fit(P, Q, w, np.ones((N, L), bool))
    for k in range(N):  # reference: weighted Kabsch with SVD (rotSVD)
        p, q, ww = P[k].T, Q[k].T, w[k]
        pb = (ww * p).sum(1) / ww.sum()
        qb = (ww * q).sum(1) / ww.sum()
        S = ((p - pb[:, None]) * ww) @ (q - qb[:, None]).T
        U_, _, Vt = np.linalg.svd(S)
        V_ = Vt.T
        h = np.eye(2)
        h[1, 1] = np.linalg.det(V_ @ U_.T)
        Rk = V_ @ h @ U_.T
        assert np.isclose(theta[k], np.arctan2(Rk[1, 0], Rk[0, 0]), atol=1e-10)
        assert np.allclose(t[k], qb - Rk @ pb, atol=1e-8)


# --------------------------------------------------------------------------- morphology
def test_branch_and_end_points():
    bw = np.zeros((9, 9), bool)
    bw[4, 1:8] = True  # horizontal line
    bw[1:4, 4] = True  # vertical arm -> T junction at (4, 4)
    bp = det.branchpoints(bw)
    ep = det.endpoints(bw)
    assert bp.sum() == 1 and bp[4, 4]
    assert set(zip(*np.nonzero(ep))) == {(4, 1), (4, 7), (1, 4)}


L = lambda rows: np.array(rows, bool)  # noqa: E731


def test_bwmorph_tables_match_matlab_reference_cases():
    """Reference outputs of MATLAB's bwmorph (from the Octave image package test suite)."""
    assert np.array_equal(
        det.bridge(L([[1, 0, 0], [1, 0, 1], [0, 0, 1]])), L([[1, 1, 0], [1, 1, 1], [0, 1, 1]])
    )
    assert np.array_equal(
        det.clean(L([[0, 0, 0], [1, 0, 1], [0, 0, 1]])), L([[0, 0, 0], [0, 0, 1], [0, 0, 1]])
    )
    assert not det.clean(L([[0, 0, 0], [0, 1, 0], [0, 0, 0]])).any()
    assert det.endpoints(L([[0, 0, 0], [0, 1, 0], [0, 0, 0]]))[1, 1]  # isolated pixel
    assert np.array_equal(
        det.endpoints(L([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])),
        L([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]),
    )
    A = L([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    B = L([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    assert np.array_equal(det.endpoints(A), B)
    A = L(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 1, 1],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 0, 0, 1],
        ]
    )
    B = L(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 1],
        ]
    )
    assert np.array_equal(det.endpoints(A), B)


def test_thin_cracks_returns_one_pixel_lines():
    bw = np.zeros((20, 20), bool)
    bw[8:12, 2:18] = True
    th = det.thin_cracks(bw)
    assert th.sum() > 10
    assert det.neighbour_count(th)[th].max() <= 2


def test_frame_number():
    assert frame_number("231027-sk-TC5-test-sys1-00000450_0.mat") == 450
    assert frame_number("img-0012_0.mat") == 12


# --------------------------------------------------------------------------- real time
def test_watcher_waits_until_file_is_complete(tmp_path):
    w = FolderWatcher(tmp_path, stable_time=0.3)
    f = tmp_path / "a_0001.mat"
    with open(f, "wb") as fh:
        fh.write(b"x" * 100)
        fh.flush()
        assert w.poll() == []
        time.sleep(0.2)
        fh.write(b"x" * 100)
        fh.flush()
        assert w.poll() == []
    time.sleep(0.05)
    assert w.poll() == []  # first time the new size is seen
    time.sleep(0.35)
    assert w.poll() == [f]
    assert w.poll() == []  # offered only once


def test_runner_skips_to_newest_and_handles_bad_files(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    proc = Processor(ref, st)
    got, logs = [], []
    runner = RealTimeRunner(proc, watch, tmp_path / "out", on_result=got.append, on_log=logs.append)
    for k in (2, 3, 4):
        (watch / f"img-000{k}_0.mat").write_bytes(f1.read_bytes())
    scipy.io.savemat(watch / "img-0005_0.mat", {"a": 1})  # not a VIC file
    runner.watcher.poll()  # first sighting
    time.sleep(0.05)
    runner.step()  # backlog -> newest only
    runner.step()
    runner.writer.close()
    names = [r.name for r in got]
    assert names == [] or "img-0005_0.mat" not in names
    summary = (tmp_path / "out" / "summary.csv").read_text()
    assert "skipped" in summary and "invalid" in summary
    assert any("Skipped" in m for m in logs)


def test_runner_processes_all_in_order(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    st.realtime.process_all = True
    proc = Processor(ref, st)
    got = []
    runner = RealTimeRunner(
        proc, watch, tmp_path / "out", on_result=got.append, on_log=lambda m: None
    )
    for k in (12, 3, 7):
        (watch / f"img-{k:04d}_0.mat").write_bytes(f1.read_bytes())
    runner.watcher.poll()
    time.sleep(0.05)
    for _ in range(4):
        runner.step()
    runner.writer.close()
    assert [r.index for r in got] == [3, 7, 12]
    assert len(list((tmp_path / "out").glob("*_acdm.mat"))) == 3


def test_vicsnap_csv(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text(
        "File,Time_0,Time_1,Load (raw),Load [kN]\n"
        "img-0000_0.tif,0.0,0.0,0.00,0.0\n"
        "img-0001_0.tif,1.0,1.0,0.25,12.5\n"
        "img-0002_0.tif,2.0,2.0,0.50,25.0\n"
    )
    t = LoadTable(csv)
    assert t.image_column == "File"
    assert t.channel == "Load [kN]"
    assert t.value(2) == 25.0
    t.channel = "Load (raw)"
    t.reload()
    assert t.value(1) == 0.25
    with open(csv, "a") as fh:  # VIC-Snap appends rows during the test
        fh.write("img-0003_0.tif,3.0,3.0,0.75,37.5\n")
    os.utime(csv, (time.time() + 5, time.time() + 5))
    assert t.value(3) == 0.75


def test_non_vic_reference_is_rejected(tmp_path):
    p = tmp_path / "x.mat"
    scipy.io.savemat(p, {"a": np.ones((3, 3))})
    with pytest.raises(DICFileError):
        Processor(p)


# --------------------------------------------------------------------------- robustness
def test_nan_and_inf_artefacts_do_not_break_processing(tmp_path):
    ref, f = synthetic_crack(tmp_path, 20.0)
    d = scipy.io.loadmat(f)
    rng = np.random.default_rng(3)
    for k in ("e1", "gamma", "U", "V", "sigma"):
        a = d[k].astype(float)
        a[rng.random(a.shape) < 0.05] = np.nan
        a[rng.random(a.shape) < 0.01] = np.inf
        a[rng.random(a.shape) < 0.01] = -np.inf
        d[k] = a
    bad = tmp_path / "img-0002_0.mat"
    scipy.io.savemat(bad, {k: v for k, v in d.items() if not k.startswith("__")})
    st = Settings()
    st.dic.subset = 29
    res = Processor(ref, st).process(bad)
    assert res.branches  # still finds the crack
    assert np.isnan(res.max_width) or np.isfinite(res.max_width)
    assert np.isfinite(res.crack_area_pct)
    for b in res.branches:  # no Inf anywhere in the results
        assert not np.isinf(b.width).any() and not np.isinf(b.slip).any()


def test_all_nan_frame_is_reported_not_raised(tmp_path):
    ref, f = synthetic_crack(tmp_path, 0.0)
    d = scipy.io.loadmat(f)
    d["e1"] = np.full_like(d["e1"], np.nan)
    p = tmp_path / "img-0003_0.mat"
    scipy.io.savemat(p, {k: v for k, v in d.items() if not k.startswith("__")})
    with pytest.raises(DICFileError):
        Processor(ref).process(p)


def test_runner_survives_exceptions_everywhere(tmp_path):
    ref, f1 = synthetic_crack(tmp_path, 0.0)
    watch = tmp_path / "watch"
    watch.mkdir()
    st = Settings()
    st.realtime.stable_time = 0.0
    st.realtime.process_all = True
    proc = Processor(ref, st)
    calls = {"n": 0}
    real = proc.process

    def flaky(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FloatingPointError("artefact")  # unexpected error in the processing
        return real(path)

    proc.process = flaky

    class BrokenTable:
        def value(self, index):
            raise IndexError("broken CSV")

    def bad_display(res):
        raise RuntimeError("display failed")

    logs = []
    runner = RealTimeRunner(
        proc,
        watch,
        tmp_path / "out",
        on_result=bad_display,
        on_log=logs.append,
        load_table=BrokenTable(),
    )
    for k in (1, 2):
        (watch / f"img-000{k}_0.mat").write_bytes(f1.read_bytes())
    t = threading.Thread(target=runner.run, daemon=True)
    t.start()
    time.sleep(1.5)
    runner.stop()
    t.join(5)
    assert not t.is_alive()
    summary = (tmp_path / "out" / "summary.csv").read_text()
    assert "error" in summary and ",ok," in summary
    assert any("artefact" in m for m in logs)
    assert any("display failed" in m for m in logs)
