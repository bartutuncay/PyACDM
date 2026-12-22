"""Crack detection: DIC strain field -> thin crack skeleton (boolean image on the DIC grid).

Ports of the ACDM-RT functions

* ``bwmorph`` operations used by ACDM (clean, bridge, close, thin, branchpoints, endpoints),
* ``Tab1_getCracksBW_EdgeDetection`` (correlation errors treated as high strains),
* ``fun_e1edgedetection`` (non-maximum suppression + hysteresis thresholding),
* ``Tab1_thinBWCracks``,
* ``fun_branchconnection``,
* ``Tab1_setHSAs`` + ``Tab1_getCracksBW_Thresholding`` (thresholding method).

The ``bwmorph`` look-up tables are those of MATLAB (taken from the MATLAB-compatible
tables of the Octave image package). With them the crack skeletons are pixel-identical
to the ones saved by the MATLAB ACDM-RT (see tests/test_matlab_regression.py).
The pixel loops of the MATLAB code are replaced by array operations; the
branch-connection walk only touches 3x3 windows.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .settings import DetectionParams

# =========================================================================== bwmorph
# 3x3 neighbourhood -> 9-bit table index, same weights as MATLAB/Octave ``applylut``.
_W = np.array([[256, 32, 4], [128, 16, 2], [64, 8, 1]], np.uint16)
_NB = np.array([[(code & int(w)) != 0 for w in _W.ravel()] for code in range(512)]).reshape(
    512, 3, 3
)
_CENTRE = _NB[:, 1, 1]
_RING = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]  # cyclic order


def _table(hex_rows: list[str]) -> np.ndarray:
    n = int("".join(hex_rows), 16)
    return np.array([(n >> i) & 1 for i in range(512)], bool)


# MATLAB bwmorph tables (output value of the centre pixel for each neighbourhood)
_LUT_THIN1 = _table(
    [
        "ecee0000f4fe0000ecee0000f4ff0000ffff0000ffff0000ffef0000ffff0000",
        "ecee0000f4ff0000ecee0000f4ff0000ffff0000f5ff0000ffff0000f7ff0000",
    ]
)
_LUT_THIN2 = _table(
    [
        "ffff0000ffff0000ff220000ffff0000ffff0000ffff000033230000ffff0000",
        "ffff0000ffff0000ffff0000ffff000033ff000031ff000033330000337f0000",
    ]
)
_LUT_BRIDGE = _table(
    [
        "ffff0022ffff30feffff0022ffff30feffff33fffffffffeffff3322ffffffee",
        "ffff0022ffff30feffff0022ffff30feffff33ffffff30fcffff3322ffff3000",
    ]
)
_LUT_END = _table(
    [
        "7bd100008b01000080d1000000010000800000000000000080d1000000010000",
        "800000008b0100000000000000010000800000008b01000080d100008bdf0000",
    ]
)
_N_NB = _NB.reshape(512, 9).sum(1) - _CENTRE
# isolated pixels are removed by 'clean'
_LUT_CLEAN = _CENTRE & (_N_NB > 0)
# branch point: three or more 0->1 transitions around the centre
_CROSS = np.array(
    [sum(1 for k in range(8) if not nb[_RING[k]] and nb[_RING[(k + 1) % 8]]) for nb in _NB]
)
_LUT_BRANCH = _CENTRE & (_CROSS >= 3)

_SQUARE = np.ones((3, 3), bool)


def _code(bw: np.ndarray) -> np.ndarray:
    return ndi.correlate(bw.astype(np.uint16), _W, mode="constant", cval=0)


def _repeat(bw: np.ndarray, lut_fn, n: float) -> np.ndarray:
    """Apply a table operation n times (n = inf: until nothing changes), like bwmorph."""
    bw = bw.astype(bool)
    i = 0
    while i < n:
        new = lut_fn(bw)
        if np.array_equal(new, bw):
            break
        bw = new
        i += 1
    return bw


def clean(bw: np.ndarray) -> np.ndarray:
    """``bwmorph(bw,'clean')``: remove isolated pixels."""
    return _LUT_CLEAN[_code(bw)]


def bridge(bw: np.ndarray, n: float = 1) -> np.ndarray:
    """``bwmorph(bw,'bridge',n)``."""
    return _repeat(bw, lambda b: _LUT_BRIDGE[_code(b)], n)


def close(bw: np.ndarray) -> np.ndarray:
    """``bwmorph(bw,'close',inf)``: closing with a 3x3 square (idempotent)."""
    dil = ndi.binary_dilation(bw, _SQUARE, border_value=0)
    return ndi.binary_erosion(dil, _SQUARE, border_value=1)


def thin(bw: np.ndarray, n: float = np.inf) -> np.ndarray:
    """``bwmorph(bw,'thin',n)``: two table passes per iteration."""
    return _repeat(bw, lambda b: _LUT_THIN2[_code(_LUT_THIN1[_code(b)])], n)


def branchpoints(bw: np.ndarray) -> np.ndarray:
    """``bwmorph(bw,'branchpoints')`` for one-pixel-wide skeletons."""
    return _LUT_BRANCH[_code(bw)]


def endpoints(bw: np.ndarray) -> np.ndarray:
    """``bwmorph(bw,'endpoints')`` (an isolated pixel is an end point)."""
    return _LUT_END[_code(bw)]


def neighbour_count(bw: np.ndarray) -> np.ndarray:
    return _N_NB[_code(bw)]


def label(bw: np.ndarray) -> tuple[np.ndarray, int]:
    """``bwlabel`` (8-connected), labels numbered in MATLAB's column-major scan order."""
    lab, n = ndi.label(bw.T, structure=_SQUARE)
    return np.ascontiguousarray(lab.T), n


def thin_cracks(thick: np.ndarray, max_iter: int = 1000) -> np.ndarray:
    """``Tab1_thinBWCracks``: clean, bridge, close, thin, then repeat
    close/bridge/thin until the skeleton does not change any more."""
    bw = clean(thick)
    bw = bridge(bw, 1)
    bw = close(bw)
    bw = thin(bw)
    old = np.zeros_like(bw)
    it = 0
    while not np.array_equal(bw, old) and it < max_iter:  # MATLAB: no iteration limit
        old = bw
        bw = close(bw)
        bw = bridge(bw, np.inf)
        bw = thin(bw)
        it += 1
    return bw


# =========================================================================== edge detection
def fill_error_areas(
    e1: np.ndarray, gamma: np.ndarray, sigma: np.ndarray, holes: np.ndarray, p: DetectionParams
):
    """Treat correlation errors (sigma == -1 inside the AOI) as high strains.

    Returns ``(e1_filled, gamma_filled, error_areas)``.
    """
    errors = (sigma == -1) & ~holes
    k = int(p.error_dilation)
    areas = ndi.binary_dilation(errors, np.ones((k, k), bool)) if k > 0 else errors
    # imgaussfilt(.., 1): 5x5 kernel, replicate padding
    filt = ndi.gaussian_filter(areas.astype(float), 1.0, mode="nearest", truncate=2.0)
    filt *= p.error_strain / 1000.0
    # imgradient(.., 'prewitt'): direction in degrees, counter-clockwise from +x (y up)
    gx = ndi.correlate(filt, np.array([[-1, 0, 1]] * 3, float), mode="nearest")
    gy = ndi.correlate(filt, np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], float), mode="nearest")
    grad = np.degrees(np.arctan2(-gy, gx))
    grad = np.where(grad > 90, grad - 180, grad)
    grad = np.where(grad < -90, grad + 180, grad)
    grad = np.radians(grad)
    e1_f = e1 + filt
    gamma_f = gamma.copy()
    gamma_f[areas] = grad[areas]
    return e1_f, gamma_f, areas


def edge_detection(
    e1: np.ndarray, gamma: np.ndarray, holes: np.ndarray, t_high: float, t_low: float
) -> np.ndarray:
    """``fun_e1edgedetection``: non-maximum suppression across the principal
    direction + hysteresis thresholding. Thresholds in strain units (not mm/m)."""
    m, n = e1.shape
    g = np.degrees(gamma)
    # quantise to 0 / 45 / 90 / -45 deg (NaN -> 0 deg as in MATLAB)
    q = np.zeros((m, n), np.int8)
    with np.errstate(invalid="ignore"):
        q[(g >= 22.5) & (g < 67.5)] = 1  # 45
        q[(g >= 67.5) | (g < -67.5)] = 2  # 90
        q[(g >= -67.5) & (g < -22.5)] = 3  # -45

    pad = np.pad(e1, 1, constant_values=np.nan)
    c = pad[1:-1, 1:-1]

    def nb(dr, dc):
        return pad[1 + dr : 1 + dr + m, 1 + dc : 1 + dc + n]

    pairs = {
        0: (nb(0, 1), nb(0, -1)),
        1: (nb(1, -1), nb(-1, 1)),
        2: (nb(1, 0), nb(-1, 0)),
        3: (nb(1, 1), nb(-1, -1)),
    }
    nms = np.zeros((m, n), bool)
    with np.errstate(invalid="ignore"):
        for k, (a, b) in pairs.items():
            mx = np.fmax(np.fmax(c, a), b)  # MATLAB max() ignores NaN
            nms |= (q == k) & (c == mx)
    nms[[0, -1], :] = False
    nms[:, [0, -1]] = False
    nms &= ~ndi.binary_dilation(holes, _SQUARE)  # no edges next to holes/boundary

    val = np.where(nms, e1, 0.0)  # NMS .* e1
    with np.errstate(invalid="ignore"):
        strong = val >= t_high
        weak = (val >= t_low) | strong
    # hysteresis: 8-connected weak pixels that are connected to a strong pixel
    lab, nlab = ndi.label(weak, structure=_SQUARE)
    if nlab == 0:
        return np.zeros((m, n), bool)
    keep = np.zeros(nlab + 1, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]


def branch_connection(
    thin_bw: np.ndarray,
    e1: np.ndarray,
    holes: np.ndarray,
    t_high: float,
    t_low: float,
    max_steps: int = 100,
) -> np.ndarray:
    """``fun_branchconnection``: extend every crack end along the e1 ridge.

    Order of branches/end points, the neighbour scan and all break conditions
    (including the MATLAB ``break`` that leaves the end-point loop) follow the
    MATLAB code.
    """
    m, n = thin_bw.shape
    P = 1  # padding: 3x3 windows never leave the array
    E = np.pad(e1, P, constant_values=np.nan)
    H = np.pad(holes, P, constant_values=False)
    conn = np.pad(thin_bw.astype(bool), P)

    bp = ndi.binary_dilation(branchpoints(thin_bw), _SQUARE)
    iso_lab, _ = label(thin_bw & ~bp)
    br_lab, nbr = label(thin_bw)
    ISO = np.pad(iso_lab, P, constant_values=-1)
    BR = np.pad(br_lab, P, constant_values=-1)
    objects = ndi.find_objects(br_lab)

    for b in range(1, nbr + 1):
        sl = objects[b - 1]
        if sl is None:
            continue
        ep_local = endpoints(np.pad(br_lab[sl] == b, 1))[1:-1, 1:-1]
        ep_lab, nep = label(ep_local)
        if nep == 0:
            continue
        r0, c0 = sl[0].start, sl[1].start
        added: set[tuple[int, int]] = set()  # pixels added to this branch

        def in_branch(r, c):
            return BR[r, c] == b or (r, c) in added

        for ep in range(1, nep + 1):
            rr, cc = np.nonzero(ep_lab == ep)
            if len(rr) > 1:  # crack of length 2
                break
            y, x = rr[0] + r0 + P, cc[0] + c0 + P
            if H[y - 1 : y + 2, x - 1 : x + 2].any():
                break
            y0, x0 = y, x
            iso_id = ISO[y0, x0]
            iso_added: set[tuple[int, int]] = set()

            def in_iso(r, c):
                return ISO[r, c] == iso_id or (r, c) in iso_added

            for _ in range(max_steps):
                best, by, bx = 0.0, y, x
                yb, xb = y - P + 1, x - P + 1  # 1-based position for the MATLAB bounds checks
                for i in (-1, 0, 1):
                    for j in (-1, 0, 1):
                        if yb + j - 1 < 1 or yb + j + 1 > m:
                            break
                        if xb + i - 1 < 1 or xb + i + 1 > n:
                            break
                        v = E[y + j, x + i]
                        if v > best and not in_branch(y + j, x + i):
                            best, by, bx = v, y + j, x + i
                if (by, bx) == (y, x):
                    break  # MATLAB keeps looping without any change
                win = [(by + dj, bx + di) for dj in (-1, 0, 1) for di in (-1, 0, 1)]
                # pre-break conditions
                if sum(in_iso(r, c) for r, c in win) > 2:
                    break
                ev = E[by, bx]
                if ev < E[y0, x0] and ev < t_high:
                    break
                if ev < t_low:
                    break
                if H[by - 1 : by + 2, bx - 1 : bx + 2].any():
                    break
                connectivity = sum(conn[r, c] and not in_branch(r, c) for r, c in win)
                # add the pixel
                iso_added.add((by, bx))
                added.add((by, bx))
                conn[by, bx] = True
                y, x = by, bx
                # post-break conditions
                if connectivity > 1:
                    break
                xb, yb = x - P + 1, y - P + 1
                if xb < 3 or yb < 3 or xb > n - 3 or yb > m - 3:
                    break
    return conn[P:-P, P:-P]


# =========================================================================== full detection
def threshold_cracks(
    e1: np.ndarray, sigma: np.ndarray, holes: np.ndarray, p: DetectionParams
) -> np.ndarray:
    """Thresholding method: high-strain areas (optionally with correlation errors),
    thinned to lines."""
    with np.errstate(invalid="ignore"):
        hsa = e1 > p.threshold_strain / 1000.0
    if p.errors_as_high_strains:
        hsa |= sigma == -1
        hsa &= ~holes
    return thin_cracks(hsa)


def detect_cracks(
    e1: np.ndarray, gamma: np.ndarray, sigma: np.ndarray, holes: np.ndarray, p: DetectionParams
) -> np.ndarray:
    """Thin, connected crack skeleton of one measuring stage."""
    if p.method == "threshold":
        return threshold_cracks(e1, sigma, holes, p)
    t_high = p.high_threshold / 1000.0
    t_low = p.low_threshold / 1000.0
    if p.errors_as_high_strains:
        if p.error_dilation % 2 != 1:
            raise ValueError("The error dilation must be an odd number")
        e1_f, gamma_f, areas = fill_error_areas(e1, gamma, sigma, holes, p)
    else:
        e1_f, gamma_f, areas = e1, gamma, np.zeros_like(holes)
    edges = edge_detection(e1_f, gamma_f, holes, t_high, t_low) | areas
    thin_bw = thin_cracks(edges)
    connected = branch_connection(thin_bw, e1_f, holes, t_high, t_low)
    return thin_cracks(connected)
