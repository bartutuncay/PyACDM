"""Crack geometry and kinematics: skeleton -> branches -> inclination -> opening/sliding.

Ports of the ACDM-RT functions

* ``Tab1_getBranchesAndNodes``  -> :func:`extract_branches`
* ``Tab1_setInclination`` / ``Tab1_pcaAngle`` -> :func:`set_inclination`
* ``Tab1_setBRANCHLenth``  -> :func:`set_length`
* ``Tab3_calculateKinematics`` with ``rotSVD``, ``errorSVD``, ``weights``, ``indextomm``,
  ``gridpath`` -> :func:`compute_kinematics`
* ``Tab1_getCrackLinePlotData`` (display only) -> :func:`plot_lines`

Indices (``v``, ``h``) are 0-based here; files written by PyACDM store them 1-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi

from .detection import branchpoints, endpoints, label
from .settings import KinematicParams
from .vic import Frame, ReferenceData

_SQUARE = np.ones((3, 3), bool)


@dataclass
class Branch:
    no: int
    v: np.ndarray  # row index on the DIC grid (0-based)
    h: np.ndarray  # column index (0-based)
    x: np.ndarray = None  # image coordinates [px]
    y: np.ndarray = None
    X: np.ndarray = None  # physical coordinates [mm]
    Y: np.ndarray = None
    Z: np.ndarray = None
    nodes: list[int] = field(default_factory=list)
    orientation: np.ndarray = None  # image plane [deg] (regionprops convention)
    Orientation: np.ndarray = None  # physical plane [deg]
    Orientation_plot: np.ndarray = None  # Orientation unwrapped along the branch (plots)
    length: float = 0.0  # [px]
    Length: float = 0.0  # [mm]
    # kinematics, n_points x n_stages
    width: np.ndarray = None
    slip: np.ndarray = None
    theta_a: np.ndarray = None
    theta_b: np.ndarray = None
    residual_a: np.ndarray = None
    residual_b: np.ndarray = None
    reliability: np.ndarray = None
    flipped_a: np.ndarray = None
    flipped_b: np.ndarray = None
    aoi: int = 1  # VIC AOI the branch lies in
    family: list[int] = field(default_factory=list)  # crack families (0-based indices)
    # kinematic reference points of each crack point at the processed (last) stage, for
    # display: [a1, a2, b1, b2] (a2/b2: end of the reference line used, possibly flipped)
    kin_pts: np.ndarray = None  # (n, 4, 2) undeformed X, Y [mm]
    kin_disp: np.ndarray = None  # (n, 4, 2) displacement U, V [mm] at the last stage

    def __len__(self) -> int:
        return len(self.v)


@dataclass
class Node:
    no: int
    v: np.ndarray
    h: np.ndarray
    X: np.ndarray = None
    Y: np.ndarray = None
    branches: list[int] = field(default_factory=list)
    aoi: int = 1


# =========================================================================== branches and nodes
def _colmajor(mask: np.ndarray) -> list[tuple[int, int]]:
    """Pixels of a mask in MATLAB ``find`` order (column-major)."""
    c, r = np.nonzero(mask.T)
    return list(zip(r.tolist(), c.tolist()))


# clockwise neighbour directions (image coordinates): N, NE, E, SE, S, SW, W, NW
_DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
_NEXT_SEARCH = [7, 7, 1, 1, 3, 3, 5, 5]  # search start after a step in direction d


def _boundary(pixels: list[tuple[int, int]], start: tuple[int, int], first: int = 4):
    """``bwtraceboundary(BW, start, 'S')``: Moore-neighbour tracing (8-connected,
    clockwise) until the trace returns to ``start`` and would repeat its first step.
    The returned list ends with ``start`` again (closed contour)."""
    pset = set(pixels)
    out = [start]
    cur, d = start, first
    limit = 8 * len(pset) + 16
    for _ in range(limit):
        for _k in range(8):
            q = (cur[0] + _DIRS[d][0], cur[1] + _DIRS[d][1])
            if q in pset:
                break
            d = (d + 1) % 8
        else:
            return out  # isolated pixel
        if cur == start and len(out) > 1 and q == out[1]:
            return out
        out.append(q)
        cur, d = q, _NEXT_SEARCH[d]
    return out


def _half_trace(pixels, start):
    """First half of the boundary trace (``trace_line(1:ceil(end/2))``): for a thin
    line, the pixels from ``start`` to the other end."""
    t = _boundary(pixels, start)
    return t[: (len(t) + 1) // 2]


def _window(a: np.ndarray, p: tuple[int, int]) -> tuple[slice, slice]:
    return (slice(max(p[0] - 1, 0), p[0] + 2), slice(max(p[1] - 1, 0), p[1] + 2))


def _grow(sl: tuple[slice, slice], shape, k: int = 2) -> tuple[slice, slice]:
    return (
        slice(max(sl[0].start - k, 0), min(sl[0].stop + k, shape[0])),
        slice(max(sl[1].start - k, 0), min(sl[1].stop + k, shape[1])),
    )


def extract_branches(bw: np.ndarray, ref: ReferenceData) -> tuple[list[Branch], list[Node]]:
    """``Tab1_getBranchesAndNodes``: split the skeleton at its branch points.

    Branches are the skeleton without the branch points and their 3x3 neighbourhood;
    each branch gets the neighbourhood pixels next to its (first two) end points back;
    single pixels between two branch points and the remaining pixels around each
    branch point become short branches. A branch starts at its first end point in
    column-major order. Label arithmetic (``BR_lab = BR_lab + BRANCH_i*i``) is kept.
    """
    if not bw.any():
        return [], []
    m, n = bw.shape
    BP = branchpoints(bw)
    BP_lab, nbp = label(BP)
    BP_dil = ndi.binary_dilation(BP, _SQUARE) & bw
    ring = BP_dil & ~BP
    red_lab, nred = label(bw & ~BP_dil)
    BR_lab = np.zeros((m, n), np.int64)

    # regular branches (+ neighbourhood pixels of the branch points at their ends)
    for i, sl in enumerate(ndi.find_objects(red_lab), start=1):
        if sl is None:
            continue
        sl = _grow(sl, (m, n))
        Bi = (red_lab[sl] == i).astype(np.int64)
        eps = _colmajor(endpoints(Bi.astype(bool)))
        if eps:
            for e in eps[:2]:
                win = _window(Bi, e)
                add = np.zeros_like(Bi)
                add[win] = ring[sl][win]
                Bi = Bi + add  # BRANCH_i = BRANCH_i + ADD1
        BR_lab[sl] += Bi * i

    remaining = bw & ~(BR_lab > 0) & ~BP
    max_br = nred
    # single pixels between two different branch points
    for p in _colmajor(remaining):
        win = _window(BP_lab, p)
        if len(np.unique(BP_lab[win][BP_lab[win] > 0])) > 1:
            max_br += 1
            BR_lab[p] += max_br
            remaining[p] = False
    # remaining pixels next to each branch point (leaves, short connections)
    if remaining.any():
        for j, sl in enumerate(ndi.find_objects(BP_lab), start=1):
            if sl is None:
                continue
            sl = _grow(sl, (m, n), 3)
            BPj = BP_lab[sl] == j
            rem = remaining[sl]
            neigh = ndi.binary_dilation(BPj, _SQUARE) & rem
            for k in _colmajor(neigh):
                kmask = np.zeros_like(rem)
                kmask[k] = True
                field_ = (rem & ~neigh) | (kmask & rem)
                conn = ndi.binary_dilation(kmask, _SQUARE) & field_
                rem &= ~conn
                max_br += 1
                BR_lab[sl][conn] += max_br
            remaining[sl] = rem

    # nodes
    nodes: list[Node] = []
    for i, sl in enumerate(ndi.find_objects(BP_lab), start=1):
        mask = BP_lab[sl] == i
        pix = _colmajor(mask)
        eps = _colmajor(endpoints(mask))
        order = _half_trace(pix, eps[0] if eps else pix[0])
        v = np.array([p[0] for p in order]) + sl[0].start
        h = np.array([p[1] for p in order]) + sl[1].start
        nodes.append(Node(i - 1, v, h, ref.X[v, h], ref.Y[v, h]))

    # branches
    branches: list[Branch] = []
    objs = ndi.find_objects(BR_lab) if max_br else []
    for i in range(1, max_br + 1):
        sl = objs[i - 1] if i - 1 < len(objs) else None
        if sl is None:
            # empty label (MATLAB would fail here and drop all cracks of the frame)
            continue
        mask = BR_lab[sl] == i
        pix = _colmajor(mask)
        eps = _colmajor(endpoints(mask))
        if eps:
            order = _half_trace(pix, eps[0])
            ends = eps[:2]
        else:  # closed loop: the full boundary trace
            order = _boundary(pix, pix[0])
            ends = pix[:2]
        v = np.array([p[0] for p in order]) + sl[0].start
        h = np.array([p[1] for p in order]) + sl[1].start
        b = Branch(len(branches), v, h)
        b.x, b.y = ref.x[v, h], ref.y[v, h]
        b.X, b.Y, b.Z = ref.X[v, h], ref.Y[v, h], ref.Z[v, h]
        for e in ends:  # nodes next to the first two end points
            e = (e[0] + sl[0].start, e[1] + sl[1].start)
            win = _window(BP_lab, e)
            sub = BP_lab[win]
            for nid in sub.T[sub.T > 0]:  # column-major order
                if nid - 1 not in b.nodes:
                    b.nodes.append(int(nid - 1))
                    nodes[nid - 1].branches.append(b.no)
        branches.append(b)
    set_length(branches)
    return branches, nodes


def set_length(branches: list[Branch]) -> None:
    """``Tab1_setBRANCHLenth``: polyline length in px and mm (NaN if a point has no
    physical coordinates, as MATLAB ``sum``)."""
    for b in branches:
        if len(b) < 2:
            b.length = b.Length = 0.0
            continue
        b.length = float(np.sum(np.hypot(np.diff(b.x), np.diff(b.y))))
        b.Length = float(np.sum(np.hypot(np.diff(b.X), np.diff(b.Y))))


def branch_lines(branches: list[Branch], nodes: list[Node], step: float):
    """Polyline [mm] of each branch (joined to an adjacent node point when closer than
    sqrt(2) grid steps), and the NaN-separated multi-pixel nodes, for display."""
    lines = []
    for b in branches:
        px, py = list(b.X), list(b.Y)
        if b.nodes:
            nx = np.concatenate([nodes[k].X for k in b.nodes])
            ny = np.concatenate([nodes[k].Y for k in b.nodes])
            scale = b.Length / b.length if (b.length > 0 and b.Length > 0) else 1.0
            lim = np.sqrt(2) * step * scale
            for end, front in ((0, True), (-1, False)):
                d = np.hypot(nx - b.X[end], ny - b.Y[end])
                if not np.any(np.isfinite(d)):
                    continue
                k = int(np.nanargmin(d))
                if d[k] <= lim:
                    if front:
                        px.insert(0, nx[k])
                        py.insert(0, ny[k])
                    else:
                        px.append(nx[k])
                        py.append(ny[k])
        lines.append((np.asarray(px, float), np.asarray(py, float)))
    xs, ys = [], []
    for nd in nodes:
        if len(nd.v) > 1:
            xs += list(nd.X) + [np.nan]
            ys += list(nd.Y) + [np.nan]
    return lines, (np.asarray(xs, float), np.asarray(ys, float))


def join_lines(lines) -> tuple[np.ndarray, np.ndarray]:
    """NaN-separated concatenation of polylines."""
    if not lines:
        return np.empty(0), np.empty(0)
    xs = np.concatenate([np.r_[x, np.nan] for x, _ in lines])
    ys = np.concatenate([np.r_[y, np.nan] for _, y in lines])
    return xs, ys


def plot_lines(branches: list[Branch], nodes: list[Node], step: float):
    """NaN-separated polyline [mm] of all branches (joined to an adjacent node point
    when closer than sqrt(2) grid steps) plus multi-pixel nodes, for display."""
    lines, (nx, ny) = branch_lines(branches, nodes, step)
    xs, ys = join_lines(lines)
    return np.r_[xs, nx], np.r_[ys, ny]


# =========================================================================== inclination
def _mirror_extend(a: np.ndarray, d: int) -> tuple[np.ndarray, int]:
    """Point-mirror the polyline at both ends until ``d`` extra points exist."""
    n = len(a)
    ext = np.concatenate([2 * a[0] - a[1:][::-1], a, 2 * a[-1] - a[:-1][::-1]])
    l = n - 1
    while l < d:
        ext = np.concatenate([2 * ext[0] - ext[1:][::-1], ext, 2 * ext[-1] - ext[:-1][::-1]])
        l = (len(ext) - n) // 2
    return ext, l


def _regionprops_orientation(xw: np.ndarray, yw: np.ndarray) -> np.ndarray:
    """``regionprops(..,'Orientation')`` of pixel sets (one set per row) [deg]."""
    xbar = xw.mean(axis=1, keepdims=True)
    ybar = yw.mean(axis=1, keepdims=True)
    x = xw - xbar
    y = -(yw - ybar)
    uxx = (x * x).mean(axis=1) + 1 / 12
    uyy = (y * y).mean(axis=1) + 1 / 12
    uxy = (x * y).mean(axis=1)
    common = np.sqrt((uxx - uyy) ** 2 + 4 * uxy**2)
    num = np.where(uyy > uxx, uyy - uxx + common, 2 * uxy)
    den = np.where(uyy > uxx, 2 * uxy, uxx - uyy + common)
    with np.errstate(divide="ignore", invalid="ignore"):
        ori = np.degrees(np.arctan(num / den))
    ori[(num == 0) & (den == 0)] = 0.0
    return ori


def _pca_angle(Xw: np.ndarray, Yw: np.ndarray) -> np.ndarray:
    """``Tab1_pcaAngle`` for one window per row: angle of the main PCA axis [deg]
    in (-90, 90]; NaN if fewer than 2 points have coordinates."""
    ok = np.isfinite(Xw) & np.isfinite(Yw)
    cnt = ok.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.where(ok, Xw, 0.0).sum(1) / cnt
        my = np.where(ok, Yw, 0.0).sum(1) / cnt
        dx = np.where(ok, Xw - mx[:, None], 0.0)
        dy = np.where(ok, Yw - my[:, None], 0.0)
        cxx = (dx * dx).sum(1)
        cyy = (dy * dy).sum(1)
        cxy = (dx * dy).sum(1)
    ang = np.degrees(0.5 * np.arctan2(2 * cxy, cxx - cyy))
    # equal eigenvalues: eig() returns the identity, the 2nd axis (90 deg) is taken
    ang = np.where((cxy == 0) & (cxx == cyy), 90.0, ang)
    ang = np.where(ang > 90, ang - 180, ang)
    ang = np.where(ang <= -90, ang + 180, ang)
    ang[cnt < 2] = np.nan
    return ang


def set_inclination(branches: list[Branch], iw: int) -> None:
    """``Tab1_setInclination``: orientation of a window of ``iw`` crack points around
    every point, in the image plane (regionprops) and the physical plane (PCA)."""
    d = (iw - 1) // 2
    for b in branches:
        n = len(b)
        if n == 1:
            b.orientation = np.array([np.nan])
            b.Orientation = np.array([np.nan])
            b.Orientation_plot = np.array([np.nan])
            continue
        xe, l = _mirror_extend(b.x.astype(float), d)
        ye, _ = _mirror_extend(b.y.astype(float), d)
        Xe, _ = _mirror_extend(b.X.astype(float), d)
        Ye, _ = _mirror_extend(b.Y.astype(float), d)
        s = slice(l - d, l - d + n + 2 * d)
        xw = sliding_window_view(xe[s], 2 * d + 1)
        yw = sliding_window_view(ye[s], 2 * d + 1)
        ori = _regionprops_orientation(xw, yw)
        # regionprops works on the set of distinct pixels: redo windows with duplicates
        ks = np.sort(xw * 1e6 + yw, axis=1)
        dup = np.any(ks[:, 1:] == ks[:, :-1], axis=1)
        for j in np.nonzero(dup)[0]:
            pts = np.unique(np.stack([xw[j], yw[j]], 1), axis=0)
            ori[j] = _regionprops_orientation(pts[None, :, 0], pts[None, :, 1])[0]
        b.orientation = ori
        b.Orientation = _pca_angle(
            sliding_window_view(Xe[s], 2 * d + 1), sliding_window_view(Ye[s], 2 * d + 1)
        )
        b.Orientation_plot = _unwrap_plot(b.Orientation, b.X, b.Y)


def _unwrap_plot(ori: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """``Orientation_plot`` of ``Tab1_setInclination``: starting from the main axis of the
    whole branch, each point orientation is shifted by 180 deg where it would jump by more
    than 90 deg, so plotted crack kinematics do not flip along a crack."""
    out = np.array(ori, float)
    if len(out) < 2:
        return out
    old = _pca_angle(np.asarray(X, float)[None, :], np.asarray(Y, float)[None, :])[0]
    for j in range(len(out)):
        o = out[j]
        if abs(old - o) > 90:  # NaN never compares true, as in MATLAB
            o = o + 180 if o < 0 else o - 180
        out[j] = o
        old = o
    return out


# =========================================================================== kinematics
def _mround(a):
    """MATLAB ``round`` (half away from zero)."""
    return np.sign(a) * np.floor(np.abs(a) + 0.5)


def _paths(p1: np.ndarray, p2: np.ndarray, multi: bool) -> tuple[np.ndarray, np.ndarray]:
    """Reference points from p1 to p2 (N x 2 each): ``[a1; a2]`` for the 2-point method,
    a straight digital line for the m-point method (``gridpath`` approximation).
    Returns idx (N x L x 2) and mask (N x L)."""
    if not multi:
        idx = np.stack([p1, p2], axis=1)
        return idx.astype(np.int64), np.ones(idx.shape[:2], bool)
    d = p2 - p1
    nstep = np.max(np.abs(d), axis=1)
    L = int(nstep.max()) + 1 if len(nstep) else 1
    t = np.arange(L)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(nstep[:, None] > 0, t / nstep[:, None], 0.0)
    idx = p1[:, None, :] + _mround(frac[..., None] * d[:, None, :])
    mask = t <= nstep[:, None]
    idx = np.where(mask[..., None], idx, p1[:, None, :])
    return idx.astype(np.int64), mask


def _fit(P, Q, w, mask):
    """Weighted least-squares rigid motion Q ~ R(theta) P + t for many point sets
    (``rotSVD`` + ``rotm2eul`` + ``errorSVD``). For 2-D the SVD solution is
    theta = atan2(S12 - S21, S11 + S22) with S the weighted cross-covariance.

    P, Q: (N, L, 2); w, mask: (N, L). Returns theta, t (N, 2), rmse, ok.
    """
    valid = mask & np.all(np.isfinite(P), -1) & np.all(np.isfinite(Q), -1)
    ww = np.where(valid, w, 0.0)
    sw = ww.sum(1)
    ok = valid.sum(1) >= 2  # rotSVD: at least 2 points without NaN
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        Pz = np.where(valid[..., None], P, 0.0)
        Qz = np.where(valid[..., None], Q, 0.0)
        pbar = (ww[..., None] * Pz).sum(1) / sw[:, None]
        qbar = (ww[..., None] * Qz).sum(1) / sw[:, None]
        Xc = np.where(valid[..., None], Pz - pbar[:, None, :], 0.0)
        Yc = np.where(valid[..., None], Qz - qbar[:, None, :], 0.0)
        S11 = (ww * Xc[..., 0] * Yc[..., 0]).sum(1)
        S12 = (ww * Xc[..., 0] * Yc[..., 1]).sum(1)
        S21 = (ww * Xc[..., 1] * Yc[..., 0]).sum(1)
        S22 = (ww * Xc[..., 1] * Yc[..., 1]).sum(1)
        theta = np.arctan2(S12 - S21, S11 + S22)
        c, s = np.cos(theta), np.sin(theta)
        t = np.stack(
            [
                qbar[:, 0] - (c * pbar[:, 0] - s * pbar[:, 1]),
                qbar[:, 1] - (s * pbar[:, 0] + c * pbar[:, 1]),
            ],
            1,
        )
        RP0 = c[:, None] * P[..., 0] - s[:, None] * P[..., 1] + t[:, 0:1]
        RP1 = s[:, None] * P[..., 0] + c[:, None] * P[..., 1] + t[:, 1:2]
        res = (RP0 - Q[..., 0]) ** 2 + (RP1 - Q[..., 1]) ** 2
        rmse = np.sqrt(np.where(valid, ww * res, 0.0).sum(1) / sw)
    theta[~ok] = np.nan
    rmse[~ok] = np.nan
    t[~ok] = np.nan
    return theta, t, rmse, ok


def compute_kinematics(
    branches: list[Branch], ref: ReferenceData, frames: list[Frame], p: KinematicParams, subset: int
) -> None:
    """``Tab3_calculateKinematics``: fill width/slip/... (n_points x len(frames)) in place.

    Per crack point: reference points a1/b1 at distance d1 across the crack, reference
    lines a1-a2 / b1-b2 of length d2 along the crack (or flipped), rigid-body fit of each
    crack lip, the line with the smaller residual is used, opening/sliding of the crack
    point from the two rigid motions, values kept if the RMS residual <= threshold.
    """
    nst = len(frames)
    if not branches:
        return
    sizes = [len(b) for b in branches]
    v = np.concatenate([b.v for b in branches]).astype(np.int64)
    h = np.concatenate([b.h for b in branches]).astype(np.int64)
    ori = np.radians(np.concatenate([b.orientation for b in branches]))
    Ori = np.radians(np.concatenate([b.Orientation for b in branches]))
    N = len(v)
    dimv, dimh = ref.shape
    d1, d2 = p.resolved(subset)
    st = ref.step
    invalid = ref.invalid  # BOUNDARYHOLES = 1 - (sigma_ref > 0)

    out = {
        k: np.full((N, nst), np.nan)
        for k in (
            "width",
            "slip",
            "theta_a",
            "theta_b",
            "residual_a",
            "residual_b",
            "reliability",
            "flipped_a",
            "flipped_b",
        )
    }
    out["kin_pts"] = np.full((N, 4, 2), np.nan)
    out["kin_disp"] = np.full((N, 4, 2), np.nan)

    c = np.stack([v, h], 1).astype(float)
    r1 = d1 / st / 2 + 0.5
    r2 = d2 / st + 0.5
    with np.errstate(invalid="ignore"):
        da = _mround(r1 * np.stack([-np.cos(ori), -np.sin(ori)], 1))
        db = _mround(r1 * np.stack([np.cos(ori), np.sin(ori)], 1))
        along = _mround(r2 * np.stack([-np.sin(ori), np.cos(ori)], 1))
    a1, b1 = c + da, c + db

    def inside(q):
        with np.errstate(invalid="ignore"):
            return (
                np.all(np.isfinite(q), 1)
                & (q[:, 0] >= 0)
                & (q[:, 0] < dimv)
                & (q[:, 1] >= 0)
                & (q[:, 1] < dimh)
            )

    def at(q, ok):
        qi = np.where(ok[:, None], q, 0).astype(np.int64)
        return qi[:, 0], qi[:, 1]

    sel = inside(a1) & inside(b1)
    sel &= ~invalid[at(a1, sel)] & ~invalid[at(b1, sel)]

    ends = {"a": a1 + along, "af": a1 - along, "b": b1 + along, "bf": b1 - along}
    starts = {"a": a1, "af": a1, "b": b1, "bf": b1}
    valid = {}
    for k, e in ends.items():
        good = inside(e) & sel
        valid[k] = good & ~invalid[at(e, good)]
    sel &= (valid["a"] | valid["af"]) & (valid["b"] | valid["bf"])
    if not sel.any():
        _assign(branches, sizes, out)
        return

    ids = np.nonzero(sel)[0]
    cs = c[ids]
    X, Y = ref.X, ref.Y
    paths, P_und, W = {}, {}, {}
    for k in ends:
        e = np.where(valid[k][ids, None], ends[k][ids], starts[k][ids])
        idx, mask = _paths(
            starts[k][ids].astype(np.int64), e.astype(np.int64), p.m_reference_points
        )
        mask &= valid[k][ids, None]
        paths[k] = (idx, mask)
        P_und[k] = np.stack([X[idx[..., 0], idx[..., 1]], Y[idx[..., 0], idx[..., 1]]], -1)
        with np.errstate(divide="ignore"):  # weights: 1 / distance to the crack point
            W[k] = 1.0 / np.hypot(idx[..., 0] - cs[:, None, 0], idx[..., 1] - cs[:, None, 1])

    vi, hi = v[ids], h[ids]
    C = np.stack([X[vi, hi], Y[vi, hi]], 1)  # crack location [mm]
    ia, ib = at(a1[ids], np.ones(len(ids), bool)), at(b1[ids], np.ones(len(ids), bool))
    A = np.stack([X[ia], Y[ia]], 1)
    B = np.stack([X[ib], Y[ib]], 1)
    Oa = A - (A + B) / 2
    Ang = Ori[ids]
    with np.errstate(invalid="ignore"):
        # AB_dir: sign of angdiff(Orientation, direction O->A)
        dang = np.angle(np.exp(1j * (np.arctan2(Oa[:, 1], Oa[:, 0]) - Ang)))
        ab_dir = np.where(dang < 0, -1.0, 1.0)

    for kst, fr in enumerate(frames):
        fits = {}
        for k in ends:
            idx, mask = paths[k]
            Q = P_und[k] + np.stack(
                [fr.U[idx[..., 0], idx[..., 1]], fr.V[idx[..., 0], idx[..., 1]]], -1
            )
            fits[k] = _fit(P_und[k], Q, W[k], mask)

        side = {}
        good = np.ones(len(ids), bool)
        for s, sf in (("a", "af"), ("b", "bf")):
            th, t, e, _ = fits[s]
            thf, tf, ef, _ = fits[sf]
            e = np.where(valid[s][ids], e, np.nan)
            ef = np.where(valid[sf][ids], ef, np.nan)
            # flipped line if the normal one is missing or has the larger residual
            flipped = np.where(np.isnan(e), 1, np.where(np.isnan(ef), 0, (e > ef).astype(int)))
            good &= ~(np.isnan(e) & np.isnan(ef))
            side[s] = (
                np.where(flipped == 1, thf, th),
                np.where((flipped == 1)[:, None], tf, t),
                np.where(flipped == 1, ef, e),
                flipped,
            )
        tha, ta, ea, fa = side["a"]
        thb, tb, eb, fb = side["b"]

        def lip(th, t):  # R*C + t - C
            cth, sth = np.cos(th), np.sin(th)
            return np.stack(
                [
                    cth * C[:, 0] - sth * C[:, 1] + t[:, 0] - C[:, 0],
                    sth * C[:, 0] + cth * C[:, 1] + t[:, 1] - C[:, 1],
                ],
                1,
            )

        with np.errstate(invalid="ignore", over="ignore"):
            delta = (lip(tha, ta) - lip(thb, tb)) * ab_dir[:, None]
            dphi = (tha + thb) / 2
            op = np.stack([-np.sin(Ang + dphi), np.cos(Ang + dphi)], 1)
            dr = np.stack([np.cos(Ang + dphi), np.sin(Ang + dphi)], 1)
            opening = (delta * op).sum(1)
            sliding = (delta * dr).sum(1)
            etot = np.sqrt((ea**2 + eb**2) / 2)
            reliable = good & (etot <= p.reliability_threshold)

        rows = ids[good]
        out["flipped_a"][rows, kst] = fa[good]
        out["flipped_b"][rows, kst] = fb[good]
        out["residual_a"][rows, kst] = ea[good]
        out["residual_b"][rows, kst] = eb[good]
        out["reliability"][rows, kst] = etot[good]
        if kst == nst - 1:  # reference points used, for display
            pts = []
            for s, sf, p1 in (("a", "af", a1), ("b", "bf", b1)):
                f = side[s][3]
                e = np.where((f == 1)[:, None], ends[sf][ids], ends[s][ids])
                pts += [p1[ids], e]
            P4 = np.stack(pts, 1)  # (n, 4, 2) grid index
            okp = np.all(np.isfinite(P4), axis=(1, 2)) & good
            qi = np.where(okp[:, None, None], P4, 0).astype(np.int64)
            XY = np.stack([X[qi[..., 0], qi[..., 1]], Y[qi[..., 0], qi[..., 1]]], -1)
            UV = np.stack([fr.U[qi[..., 0], qi[..., 1]], fr.V[qi[..., 0], qi[..., 1]]], -1)
            out["kin_pts"][ids[okp]] = XY[okp]
            out["kin_disp"][ids[okp]] = UV[okp]
        rows = ids[reliable]
        out["width"][rows, kst] = opening[reliable]
        out["slip"][rows, kst] = sliding[reliable]
        out["theta_a"][rows, kst] = np.degrees(tha[reliable])
        out["theta_b"][rows, kst] = np.degrees(thb[reliable])

    _assign(branches, sizes, out)


def _assign(branches, sizes, out):
    splits = np.cumsum(sizes)[:-1]
    for k, arr in out.items():
        for b, part in zip(branches, np.split(arr, splits)):
            setattr(b, k, part)
