"""Crack spacing field: at every point between two cracks, the length of the shortest path
from one crack to the other through that point.

Definition
----------
Let d_c(p) be the geodesic distance from crack c to the material point p: the length of the
shortest path from c to p that stays on the specimen (valid DIC points) and does not cross
another crack. The crack spacing at p is

    s(p) = min  d_a(p) + d_b(p)      over pairs of cracks a != b whose shortest paths leave
                                     p in opposite directions (angle >= ``min_angle``,
                                     default 120 deg),

i.e. the length of the shortest crack-to-crack path through p, between the two cracks that
enclose p. Midway between two parallel cracks it is their distance, and it stays the same
over the whole strip between them; between converging cracks it decreases towards the
narrow end; around a crack tip the paths bend around it. Where p is not enclosed by two
cracks (beyond the outermost crack, in the wedge of a branched crack) there is no such pair
and s(p) is undefined (NaN). On the crack points themselves s is undefined too.

Algorithm
---------
The DIC grid is a graph: every valid point is a node, joined to its 8 / 16 / 32 nearest grid
neighbours by edges whose length is the distance between the two points in the reference
configuration (X, Y, Z [mm]), so the spacing is measured on the (possibly curved) specimen
surface whatever the orientation and spacing of the grid. Edges never end on a crack point
of another crack nor pass between two crack points (a 1-pixel crack line is a wall). The
distances are computed with Dijkstra's algorithm (scipy, C), first from all cracks at once
(nearest crack, its region and the distance range of each region), then from every crack
separately, limited to the distance at which it can still be the partner crack of a point.
Each point keeps the nearest crack in each of 8 direction sectors (so a cluster of small
cracks on one side cannot hide the crack on the other side); of these, the pair with the
shortest total length is taken whose two paths include at least ``min_angle``, both where
they leave p (a few nodes along the path) and towards where they end. Finally, a point
whose pair differs from that of most of its neighbours only because this angle criterion
flips (near crack ends and the AOI edge) takes the neighbours' pair if possible.

With 16 neighbours (default) a path can run in 16 directions; the length of a straight
path at another angle is overestimated by at most 2.7 % (8 neighbours: 8.2 %,
32 neighbours: 1.1 %). Paths along the grid axes and diagonals are exact.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# half of the grid offsets (row, column); the other half is the negative
_OFFSETS = {
    8: [(0, 1), (1, 0), (1, 1), (1, -1)],
    16: [(1, 2), (2, 1), (1, -2), (2, -1)],
    32: [(1, 3), (3, 1), (1, -3), (3, -1), (2, 3), (3, 2), (2, -3), (3, -2)],
}
SECTORS = 8  # per point: nearest crack in each of 8 direction sectors
DIR_STEPS = 3  # nodes followed along a path for its direction at p
RELAX_ANGLE = 30.0  # step 4: angle criterion relaxed by this much to follow the neighbours
LIMIT_FACTOR = 2.5  # a crack's distances are computed up to LIMIT_FACTOR x the largest
# distance to the nearest crack in its own and the adjacent regions


def offsets(neighbours: int) -> list[tuple[int, int]]:
    """Grid offsets of an 8-, 16- or 32-neighbourhood (both signs)."""
    if neighbours not in (8, 16, 32):
        raise ValueError("neighbours must be 8, 16 or 32")
    half = (
        _OFFSETS[8]
        + (_OFFSETS[16] if neighbours >= 16 else [])
        + (_OFFSETS[32] if neighbours >= 32 else [])
    )
    return half + [(-a, -b) for a, b in half]


def crossed_cells(di: int, dj: int) -> list[tuple[int, int]]:
    """Grid cells (other than the two end points) touched by the straight segment from the
    centre of cell (0, 0) to the centre of cell (di, dj). Where the segment passes exactly
    through a corner, all cells at that corner count, so a diagonal step between two crack
    points of a 1-pixel crack line is blocked."""
    cells = set()
    eps = 1e-7
    for t in np.linspace(0.0, 1.0, 64 * (abs(di) + abs(dj)) + 1):
        for e1 in (-eps, eps):
            for e2 in (-eps, eps):
                cells.add((int(np.floor(t * di + 0.5 + e1)), int(np.floor(t * dj + 0.5 + e2))))
    cells.discard((0, 0))
    cells.discard((di, dj))
    return sorted(cells)


# =========================================================================== cracks
def crack_labels(bw: np.ndarray, merge_gap: int = 1, min_points: int = 3) -> np.ndarray:
    """Number the cracks of a crack skeleton: connected crack points (8-connected) are one
    crack; pieces less than ``merge_gap`` grid points apart are joined (gaps left by the
    thinning / branch splitting), and cracks of fewer than ``min_points`` points are
    dropped (label 0)."""
    bw = np.asarray(bw, bool)
    if not bw.any():
        return np.zeros(bw.shape, np.int32)
    s8 = np.ones((3, 3), bool)
    grown = ndimage.binary_dilation(bw, s8, iterations=merge_gap) if merge_gap > 0 else bw
    lab, n = ndimage.label(grown, s8)
    lab = np.where(bw, lab, 0)
    if min_points > 1 and n:
        size = np.bincount(lab.ravel(), minlength=n + 1)
        lab[size[lab] < min_points] = 0
    # consecutive numbers 1..n
    used = np.unique(lab[lab > 0])
    remap = np.zeros(int(lab.max()) + 1, np.int32)
    remap[used] = np.arange(1, len(used) + 1, dtype=np.int32)
    return remap[lab]


def _end_direction(b, front: bool, n: int = 5) -> np.ndarray | None:
    """Unit vector from one end of a branch into the branch (physical X, Y)."""
    X, Y = np.asarray(b.X, float), np.asarray(b.Y, float)
    if len(X) < 2:
        return None
    k = min(len(X) - 1, n)
    v = (
        np.array([X[k] - X[0], Y[k] - Y[0]])
        if front
        else np.array([X[-1 - k] - X[-1], Y[-1 - k] - Y[-1]])
    )
    nv = np.hypot(*v)
    return v / nv if np.isfinite(nv) and nv > 0 else None


def branch_labels(
    branches,
    nodes,
    shape: tuple[int, int],
    select=None,
    join_angle: float = 150.0,
    min_points: int = 3,
) -> tuple[np.ndarray, dict]:
    """Number the cracks from ACDM branches (:func:`cracks.extract_branches`).

    A crack is a chain of branches: at a branch point, the two branches that continue each
    other best (their directions differ by at least ``join_angle`` from a U-turn, i.e. the
    angle between them is >= ``join_angle``) are joined; a side branch, or the arms of a
    Y-junction, stay separate cracks. So two parallel cracks joined by a short connecting
    crack are still two cracks, and the spacing between the arms of a branched crack is
    defined. The branch points get the number of a crack running through them.

    ``select``: indices of the branches to use (e.g. one crack family), default all.
    Cracks of fewer than ``min_points`` grid points are dropped.
    Returns (labels on the grid, {crack number: [branch indices]}).
    """
    sel = list(range(len(branches))) if select is None else sorted(set(int(k) for k in select))
    parent = {k: k for k in sel}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    cos_join = math.cos(math.radians(join_angle))
    through: dict[int, int] = {}  # node -> a branch joined at it
    for ni, nd in enumerate(nodes):
        inc = [k for k in getattr(nd, "branches", []) if k in parent]
        nv, nh = np.asarray(nd.v, int), np.asarray(nd.h, int)
        dirs = {}
        for k in inc:
            b = branches[k]
            if not len(b.v):
                continue
            d0 = np.min(np.maximum(np.abs(nv - b.v[0]), np.abs(nh - b.h[0])))
            d1 = np.min(np.maximum(np.abs(nv - b.v[-1]), np.abs(nh - b.h[-1])))
            dirs[k] = _end_direction(b, d0 <= d1)
        cand = []
        for i1, a in enumerate(inc):
            for b in inc[i1 + 1 :]:
                if dirs.get(a) is not None and dirs.get(b) is not None:
                    cand.append((float(dirs[a] @ dirs[b]), a, b))
        used: set[int] = set()
        for c, a, b in sorted(cand):  # most opposite first
            if c > cos_join:
                break
            if a in used or b in used:
                continue
            parent[find(a)] = find(b)
            used |= {a, b}
            through.setdefault(ni, a)
        if inc and ni not in through:
            through[ni] = inc[0]
    roots = sorted({find(k) for k in sel})
    num = {r: i + 1 for i, r in enumerate(roots)}
    lab = np.zeros(shape, np.int32)
    members: dict[int, list[int]] = {}
    for k in sel:
        c = num[find(k)]
        members.setdefault(c, []).append(k)
        b = branches[k]
        lab[np.asarray(b.v, int), np.asarray(b.h, int)] = c
    for ni, k in through.items():
        nd = nodes[ni]
        v, h = np.asarray(nd.v, int), np.asarray(nd.h, int)
        free = lab[v, h] == 0
        lab[v[free], h[free]] = num[find(k)]
    if min_points > 1:
        size = np.bincount(lab.ravel(), minlength=len(roots) + 1)
        small = [c for c in members if size[c] < min_points]
        if small:
            lab[np.isin(lab, small)] = 0
            for c in small:
                del members[c]
    # consecutive numbers
    keep = sorted(members)
    remap = np.zeros(len(roots) + 1, np.int32)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    return remap[lab], {int(remap[c]): members[c] for c in keep}


def branch_mask(branches, shape: tuple[int, int], select=None) -> np.ndarray:
    """Crack points of the branches (``select``: indices of the branches to use, e.g. the
    members of a crack family; default all) as a mask on the DIC grid."""
    m = np.zeros(shape, bool)
    idx = range(len(branches)) if select is None else select
    for k in idx:
        b = branches[k]
        m[np.asarray(b.v, int), np.asarray(b.h, int)] = True
    return m


# =========================================================================== graph
def build_graph(
    P: np.ndarray, valid: np.ndarray, labels: np.ndarray, neighbours: int = 16
) -> csr_matrix:
    """Directed graph of the grid. ``P``: (rows, cols, 3) coordinates, ``valid``: usable
    points, ``labels``: crack number per point (0: no crack).

    Edge u -> v exists if u and v are valid, v is not a crack point, and the segment
    between them does not touch a crack point (except points of u's own crack when u is a
    crack point, so a crack can start its paths on both sides). Hence no path enters or
    crosses a crack; paths only start on one."""
    rows, cols = valid.shape
    n = rows * cols
    idx = np.arange(n, dtype=np.int64).reshape(rows, cols)
    crack = labels > 0
    open_ = valid & ~crack  # cells a path may end in
    srcs, dsts, ws = [], [], []
    for a, b in offsets(neighbours):
        r0, r1 = max(0, -a), rows - max(0, a)  # u rows such that u + (a, b) is inside
        c0, c1 = max(0, -b), cols - max(0, b)
        if r1 <= r0 or c1 <= c0:
            continue
        us = (slice(r0, r1), slice(c0, c1))
        vs = (slice(r0 + a, r1 + a), slice(c0 + b, c1 + b))
        ok = valid[us] & open_[vs]
        lu = labels[us]
        for ci, cj in crossed_cells(a, b):
            # cracks are walls (a crack point may only be passed by its own crack's paths);
            # invalid points are not (a step may cut the corner of the AOI or of a hole)
            cs = (slice(r0 + ci, r1 + ci), slice(c0 + cj, c1 + cj))
            ok &= ~crack[cs] | ((labels[cs] == lu) & (lu > 0))
        if not ok.any():
            continue
        u = idx[us][ok]
        v = idx[vs][ok]
        w = np.linalg.norm(P.reshape(-1, 3)[v] - P.reshape(-1, 3)[u], axis=1)
        srcs.append(u)
        dsts.append(v)
        ws.append(np.maximum(w, 1e-12))  # explicit zeros would be dropped
    if not srcs:
        return csr_matrix((n, n))
    return csr_matrix(
        (np.concatenate(ws), (np.concatenate(srcs), np.concatenate(dsts))), shape=(n, n)
    )


# =========================================================================== result
@dataclass
class CrackSpacing:
    """Crack spacing on a DIC grid (all arrays: grid shape, float32 [mm] / int32).

    ``spacing``  s = dist_a + dist_b, NaN where undefined
    ``dist_a``   distance to the nearer crack of the pair (crack_a)
    ``dist_b``   distance to the other crack of the pair (crack_b)
    ``crack_a``, ``crack_b``   crack numbers (1-based, as in ``labels``; 0: none)
    ``nearest``  distance to the nearest crack (defined wherever a crack can be reached)
    ``labels``   crack number of every crack point (0: no crack)
    """

    spacing: np.ndarray
    dist_a: np.ndarray
    dist_b: np.ndarray
    crack_a: np.ndarray
    crack_b: np.ndarray
    nearest: np.ndarray
    labels: np.ndarray
    stride: int = 1
    neighbours: int = 16
    min_angle: float = 120.0
    timings: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)  # crack -> indices of its ACDM branches
    # for the shortest paths (coarse grid when stride > 1)
    _graph: csr_matrix | None = field(default=None, repr=False)
    _P: np.ndarray | None = field(default=None, repr=False)  # (n, 3) coordinates
    _cshape: tuple[int, int] = (0, 0)
    _sources: dict = field(default_factory=dict, repr=False)  # crack -> nodes
    _ca: np.ndarray | None = field(default=None, repr=False)  # pair, coarse grid
    _cb: np.ndarray | None = field(default=None, repr=False)
    _da: np.ndarray | None = field(default=None, repr=False)
    _db: np.ndarray | None = field(default=None, repr=False)
    _pred_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)

    @property
    def n_cracks(self) -> int:
        return int(self.labels.max()) if self.labels.size else 0

    def stats(self) -> dict:
        """Summary of the field: median, mean and percentiles of s over the points where
        it is defined (each DIC point stands for the same area), and the share of those
        points."""
        s = self.spacing[np.isfinite(self.spacing)]
        out = {"n_cracks": self.n_cracks, "n_points": int(s.size)}
        if s.size:
            p = np.percentile(s, [5, 25, 50, 75, 95])
            out.update(
                mean=float(s.mean()),
                median=float(p[2]),
                p05=float(p[0]),
                p25=float(p[1]),
                p75=float(p[3]),
                p95=float(p[4]),
                min=float(s.min()),
                max=float(s.max()),
            )
        return out

    def pairs(self) -> list[dict]:
        """Per pair of adjacent cracks (enclosing at least one point): number of points,
        min / median / max spacing [mm], sorted by the median."""
        ok = np.isfinite(self.spacing)
        a, b, s = self.crack_a[ok], self.crack_b[ok], self.spacing[ok]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        out = []
        if not s.size:
            return out
        key = lo.astype(np.int64) * (self.n_cracks + 1) + hi
        order = np.argsort(key, kind="stable")
        key, s, lo, hi = key[order], s[order], lo[order], hi[order]
        starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
        for i0, i1 in zip(starts[:-1], starts[1:]):
            v = s[i0:i1]
            out.append(
                dict(
                    cracks=(int(lo[i0]), int(hi[i0])),
                    n_points=int(i1 - i0),
                    min=float(v.min()),
                    median=float(np.median(v)),
                    max=float(v.max()),
                )
            )
        return sorted(out, key=lambda d: d["median"])

    # ------------------------------------------------------------------ paths
    def _coarse(self, i: int, j: int) -> int | None:
        rows, cols = self._cshape
        ci = int(round(i / self.stride))
        cj = int(round(j / self.stride))
        if not (0 <= ci < rows and 0 <= cj < cols):
            return None
        return ci * cols + cj

    def _pred(self, crack: int, limit: float) -> tuple[np.ndarray, np.ndarray]:
        hit = self._pred_cache.get(crack)
        if hit is not None and hit[2] >= limit:
            self._pred_cache.move_to_end(crack)
            return hit[0], hit[1]
        d, pr, _ = dijkstra(
            self._graph,
            directed=True,
            indices=self._sources[crack],
            min_only=True,
            return_predecessors=True,
            limit=limit,
        )
        self._pred_cache[crack] = (d, pr, limit)
        while len(self._pred_cache) > 6:
            self._pred_cache.popitem(last=False)
        return d, pr

    def path_to(self, i: int, j: int, crack: int) -> np.ndarray:
        """Shortest path from grid point (row i, column j) to ``crack`` as an (m, 3) array
        of reference coordinates (X, Y, Z) [mm], starting at the point and ending on the
        crack. Empty if the crack cannot be reached."""
        node = self._coarse(i, j)
        if self._graph is None or node is None or crack not in self._sources:
            return np.empty((0, 3))
        if self._ca.ravel()[node] == crack:
            lim = float(self._da.ravel()[node])
        elif self._cb.ravel()[node] == crack:
            lim = float(self._db.ravel()[node])
        else:
            lim = np.inf
        lim = lim * 1.001 + 1e-9 if np.isfinite(lim) else np.inf
        dist, pr = self._pred(crack, lim)
        if not np.isfinite(dist[node]):
            return np.empty((0, 3))
        out = [node]
        while pr[out[-1]] >= 0 and len(out) < 100000:
            out.append(int(pr[out[-1]]))
        return self._P[np.asarray(out)]

    def paths(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        """The two shortest paths of grid point (i, j): to crack_a and to crack_b (see
        :meth:`path_to`); empty arrays where the spacing is undefined."""
        a, b = int(self.crack_a[i, j]), int(self.crack_b[i, j])
        if not (a and b):
            return np.empty((0, 3)), np.empty((0, 3))
        return self.path_to(i, j, a), self.path_to(i, j, b)


def _regularise(best, ia, ib, kd, kl, kv, ke, free, shape, ncr, cos_relaxed) -> None:
    """One pass of a majority filter on the crack pairs (in place, see step 4)."""
    n = best.size
    rows_ = np.arange(n)
    has = np.isfinite(best)
    lo = np.minimum(kl[rows_, ia], kl[rows_, ib]).astype(np.int64)
    hi = np.maximum(kl[rows_, ia], kl[rows_, ib]).astype(np.int64)
    pid = np.where(has, lo * (ncr + 1) + hi, -1).reshape(shape)
    pad = np.pad(pid, 1, constant_values=-1)
    S = np.stack(
        [
            pad[1 + di : 1 + di + shape[0], 1 + dj : 1 + dj + shape[1]].ravel()
            for di in (-1, 0, 1)
            for dj in (-1, 0, 1)
        ],
        1,
    )  # (n, 9)
    cnt = np.zeros(S.shape, np.int8)
    for k in range(9):
        cnt += S == S[:, k : k + 1]
    cnt[S < 0] = 0
    m = np.argmax(cnt, axis=1)
    mode = S[rows_, m]
    c = cnt[rows_, m]
    ndef = (S >= 0).sum(1)  # neighbours (and the point) with a pair
    r = np.nonzero((mode >= 0) & (mode != pid.ravel()) & (c >= 3) & (2 * c > ndef) & free)[0]
    if not r.size:
        return
    a = mode[r] // (ncr + 1)
    b = mode[r] % (ncr + 1)
    ja = np.argmax(kl[r] == a[:, None], axis=1)
    jb = np.argmax(kl[r] == b[:, None], axis=1)
    ok = (kl[r, ja] == a) & (kl[r, jb] == b)
    cos1 = np.einsum("ij,ij->i", kv[r, ja], kv[r, jb])
    cos2 = np.einsum("ij,ij->i", ke[r, ja], ke[r, jb])
    ok &= np.maximum(cos1, cos2) <= cos_relaxed + 1e-6
    s = kd[r, ja] + kd[r, jb]
    ok &= np.isfinite(s)
    r, ja, jb, s = r[ok], ja[ok], jb[ok], s[ok]
    best[r] = s
    ia[r] = ja
    ib[r] = jb


def _unit(v: np.ndarray) -> np.ndarray:
    nv = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, nv, out=np.zeros_like(v), where=nv > 0).astype(np.float32)


# =========================================================================== main function
def crack_spacing(
    X: np.ndarray,
    Y: np.ndarray,
    cracks: np.ndarray,
    Z: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    *,
    neighbours: int = 16,
    min_angle: float = 120.0,
    merge_gap: int = 1,
    min_points: int = 3,
    stride: int | None = None,
    max_nodes: int = 250_000,
    labelled: bool = False,
    regularise: bool = True,
) -> CrackSpacing:
    """Crack spacing field on a DIC grid (see the module description).

    X, Y, Z     reference coordinates of the grid points [mm] (Z optional, e.g. VIC-2D)
    cracks      crack skeleton (bool) or, with ``labelled=True``, crack numbers (int, 0: none)
    valid       usable grid points (default: finite X, Y)
    neighbours  8, 16 or 32: directions a path can take (accuracy vs. time)
    min_angle   minimum angle [deg] between the two paths at the point, both where they
                leave it and towards where they end (180: straight through the point;
                default 120: the crack-to-crack path may bend by at most 60 deg at the
                point, so the two cracks lie on opposite sides; e.g. between two cracks
                converging at up to 60 deg)
    merge_gap, min_points   see :func:`crack_labels` (not used with ``labelled``)
    stride      compute on every stride-th grid point (cracks are kept as walls); default:
                1, or as coarse as needed for at most ``max_nodes`` points. The result is
                given on the full grid.
    regularise  a point whose crack pair differs from the pair of most of its neighbours
                only because the angle criterion flips (near a crack end or the AOI edge)
                takes the neighbours' pair if it passes min_angle - 30 deg (two passes)
    """
    t0 = time.perf_counter()
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Z = np.zeros_like(X) if Z is None else np.asarray(Z, float)
    Z = np.where(np.isfinite(Z), Z, 0.0)
    if valid is None:
        valid = np.isfinite(X) & np.isfinite(Y)
    valid = np.asarray(valid, bool) & np.isfinite(X) & np.isfinite(Y)
    labels = (
        np.asarray(cracks, np.int32) if labelled else crack_labels(cracks, merge_gap, min_points)
    )
    shape = X.shape
    if stride is None:
        stride = max(1, math.ceil(math.sqrt(valid.sum() / max_nodes)))
    stride = max(1, int(stride))

    # ---- coarse grid (nodes at every stride-th point; cracks mapped onto their nearest node)
    if stride > 1:
        ri = np.arange(0, shape[0], stride)
        cj = np.arange(0, shape[1], stride)
        sub = np.ix_(ri, cj)
        cX, cY, cZ, cvalid = X[sub], Y[sub], Z[sub], valid[sub]
        clab = np.zeros(cX.shape, np.int32)
        ii, jj = np.nonzero(labels)
        ci = np.clip(np.rint(ii / stride).astype(int), 0, len(ri) - 1)
        cc = np.clip(np.rint(jj / stride).astype(int), 0, len(cj) - 1)
        clab[ci, cc] = labels[ii, jj]
        # a crack point whose node is invalid: use the point's own coordinates
        bad = ~cvalid[ci, cc] & valid[ii, jj]
        cX[ci[bad], cc[bad]] = X[ii[bad], jj[bad]]
        cY[ci[bad], cc[bad]] = Y[ii[bad], jj[bad]]
        cZ[ci[bad], cc[bad]] = Z[ii[bad], jj[bad]]
        cvalid[ci[bad], cc[bad]] = True
    else:
        cX, cY, cZ, cvalid, clab = X, Y, Z, valid, labels
    cshape = cX.shape
    n = cX.size
    P = np.stack(
        [np.where(cvalid, cX, 0.0), np.where(cvalid, cY, 0.0), np.where(cvalid, cZ, 0.0)], -1
    )
    Pf = P.reshape(-1, 3)
    lab = clab.ravel()
    crack_nodes = np.nonzero((lab > 0) & cvalid.ravel())[0]

    # no crack: nothing to measure (the graph is not needed)
    G = build_graph(P, cvalid, clab, neighbours) if crack_nodes.size else csr_matrix((n, n))
    t1 = time.perf_counter()

    res_c = dict(
        spacing=np.full(n, np.nan),
        dist_a=np.full(n, np.nan),
        dist_b=np.full(n, np.nan),
        crack_a=np.zeros(n, np.int32),
        crack_b=np.zeros(n, np.int32),
        nearest=np.full(n, np.nan),
    )
    sources: dict[int, np.ndarray] = {}
    timings = {"graph": t1 - t0}
    if crack_nodes.size:
        # ---- 1. all cracks at once: nearest crack and its region
        d1, _, src = dijkstra(
            G, directed=True, indices=crack_nodes, min_only=True, return_predecessors=True
        )
        reach = np.isfinite(d1)
        res_c["nearest"][reach] = d1[reach]
        L1 = np.zeros(n, np.int32)
        L1[reach] = lab[src[reach]]
        ncr = int(lab.max())
        for c in range(1, ncr + 1):
            nodes = crack_nodes[lab[crack_nodes] == c]
            if nodes.size:
                sources[c] = nodes
        # largest distance in each region, and adjacent regions
        dmax = np.zeros(ncr + 1)
        np.maximum.at(dmax, L1[reach], d1[reach])
        L1g = L1.reshape(cshape)
        adj = [set() for _ in range(ncr + 1)]
        for A, B in (
            (L1g[:, :-1], L1g[:, 1:]),
            (L1g[:-1, :], L1g[1:, :]),
            (L1g[:-1, :-1], L1g[1:, 1:]),
            (L1g[:-1, 1:], L1g[1:, :-1]),
        ):
            m = (A != B) & (A > 0) & (B > 0)
            for a_, b_ in set(zip(A[m].tolist(), B[m].tolist())):
                adj[a_].add(b_)
                adj[b_].add(a_)
        h = float(np.median(G.data)) if G.nnz else 0.0  # typical edge length
        t2 = time.perf_counter()

        # ---- 2. every crack on its own; per node, the nearest crack in each direction
        #         sector (by the direction to where the path ends), so a cluster of
        #         small cracks on one side cannot hide the crack on the other side
        K = SECTORS
        kd = np.full((n, K), np.inf)
        kl = np.zeros((n, K), np.int32)
        kv = np.zeros((n, K, 3), np.float32)  # direction the path leaves the node
        ke = np.zeros((n, K, 3), np.float32)  # direction to the end of the path
        for c, nodes in sources.items():
            near = max([dmax[c]] + [dmax[o] for o in adj[c]])
            limit = LIMIT_FACTOR * near + 3 * h
            d, pr, end = dijkstra(
                G,
                directed=True,
                indices=nodes,
                min_only=True,
                return_predecessors=True,
                limit=limit,
            )
            r = np.nonzero(np.isfinite(d))[0]
            if not r.size:
                continue
            evec = _unit(Pf[end[r]] - Pf[r])  # straight to where the path ends
            sec = (
                np.floor(np.arctan2(evec[:, 1], evec[:, 0]) / (2 * np.pi) * K).astype(np.int64) % K
            )
            better = d[r] < kd[r, sec]
            r, sec, evec = r[better], sec[better], evec[better]
            if not r.size:
                continue
            # direction in which the path leaves the node (a few nodes along it)
            cur = r.copy()
            for _ in range(DIR_STEPS):
                nxt = pr[cur]
                cur = np.where(nxt >= 0, nxt, cur)
            kd[r, sec] = d[r]
            kl[r, sec] = c
            kv[r, sec] = _unit(Pf[cur] - Pf[r])
            ke[r, sec] = evec
        t3 = time.perf_counter()

        # ---- 3. the pair with the shortest path through each node
        cos_max = math.cos(math.radians(min_angle))
        best = np.full(n, np.inf)
        ia = np.zeros(n, np.int64)
        ib = np.zeros(n, np.int64)
        not_crack = lab == 0
        for a in range(K):
            for b in range(a + 1, K):
                s = kd[:, a] + kd[:, b]
                # opposite sides: both where the paths leave the node and where they end
                cos1 = np.einsum("ij,ij->i", kv[:, a], kv[:, b])
                cos2 = np.einsum("ij,ij->i", ke[:, a], ke[:, b])
                ok = (
                    np.isfinite(s)
                    & (np.maximum(cos1, cos2) <= cos_max + 1e-6)
                    & not_crack
                    & (s < best)
                    & (kl[:, a] != kl[:, b])
                )
                best[ok] = s[ok]
                ia[ok] = a
                ib[ok] = b
        # ---- 4. consistency with the neighbours: where the pair of a point differs from
        #         the pair of most of its neighbours only because the angle criterion
        #         flips (point near a crack end or the AOI edge), take the neighbours' pair
        #         if it passes a criterion relaxed by RELAX_ANGLE
        for _ in range(2 if regularise else 0):
            _regularise(
                best,
                ia,
                ib,
                kd,
                kl,
                kv,
                ke,
                not_crack,
                cshape,
                int(lab.max()),
                math.cos(math.radians(max(0.0, min_angle - RELAX_ANGLE))),
            )
        ok = np.nonzero(np.isfinite(best))[0]
        da, db = kd[ok, ia[ok]], kd[ok, ib[ok]]
        swap = db < da  # crack_a: the nearer one
        ia[ok[swap]], ib[ok[swap]] = ib[ok[swap]], ia[ok[swap]]
        res_c["spacing"][ok] = best[ok]
        res_c["dist_a"][ok] = kd[ok, ia[ok]]
        res_c["dist_b"][ok] = kd[ok, ib[ok]]
        res_c["crack_a"][ok] = kl[ok, ia[ok]]
        res_c["crack_b"][ok] = kl[ok, ib[ok]]
        timings.update(nearest=t2 - t1, per_crack=t3 - t2, pairs=time.perf_counter() - t3)
    for k in res_c:
        res_c[k] = res_c[k].reshape(cshape)

    # ---- back to the full grid (nearest coarse node)
    if stride > 1:
        ii = np.clip(np.rint(np.arange(shape[0]) / stride).astype(int), 0, cshape[0] - 1)
        jj = np.clip(np.rint(np.arange(shape[1]) / stride).astype(int), 0, cshape[1] - 1)
        full = {k: v[np.ix_(ii, jj)] for k, v in res_c.items()}
        inval = ~valid | (labels > 0)
        for k in ("spacing", "dist_a", "dist_b", "nearest"):
            full[k] = np.where(inval, np.nan, full[k])
        for k in ("crack_a", "crack_b"):
            full[k] = np.where(inval, 0, full[k])
    else:
        full = res_c
    f32 = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in full.items()}
    timings["total"] = time.perf_counter() - t0
    return CrackSpacing(
        **f32,
        labels=labels,
        stride=stride,
        neighbours=neighbours,
        min_angle=min_angle,
        timings=timings,
        _graph=G,
        _P=Pf,
        _cshape=cshape,
        _sources=sources,
        _ca=res_c["crack_a"],
        _cb=res_c["crack_b"],
        _da=res_c["dist_a"],
        _db=res_c["dist_b"],
    )


def spacing_of(
    ref,
    bw: np.ndarray | None = None,
    branches=None,
    nodes=None,
    select=None,
    join_angle: float = 150.0,
    min_points: int = 3,
    **kw,
) -> CrackSpacing:
    """Crack spacing on the grid of one VIC AOI (:class:`vic.ReferenceData` ``ref``).

    The cracks are given either as ACDM branches and nodes (``branches``, ``nodes``, from
    :func:`cracks.extract_branches`; ``select``: indices of the branches to use, e.g. one
    crack family; see :func:`branch_labels`) - the default of the GUI - or as a crack
    skeleton ``bw`` (connected crack points are one crack, :func:`crack_labels`).
    Further keyword arguments: see :func:`crack_spacing`.
    """
    valid = np.isfinite(ref.X) & np.isfinite(ref.Y)
    if branches is not None:
        labels, members = branch_labels(
            branches, nodes or [], ref.shape, select, join_angle, min_points
        )
    else:
        if bw is None:
            raise ValueError("give the crack skeleton bw or the branches")
        labels = crack_labels(bw, kw.pop("merge_gap", 1), min_points)
        members = {}
    kw.pop("merge_gap", None)
    out = crack_spacing(ref.X, ref.Y, labels, Z=ref.Z, valid=valid, labelled=True, **kw)
    out.members = members
    return out
