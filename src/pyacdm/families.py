"""Crack families defined by rules, so they work in real time.

In ACDM the branches of one evaluated stage are put into families by hand (clicking
branches, or selecting by mean inclination, by length or inside a polygon). In real time
every file is detected anew, so here a family is a *rule* that is applied to every file:

* inclination range of the crack [deg] (0 = along X, counter-clockwise positive, range
  -90..90; ``incl_min > incl_max`` wraps around +-90, e.g. 60..-60 for steep cracks),
* length range [mm] (``len_max = 0``: no upper limit),
* optionally an area on the specimen ``[X0, X1, Y0, Y1]`` [mm]; as in ACDM's polygon
  selection, a crack belongs to it only if all its points lie inside.

A crack can belong to several families (as in ACDM). The inclination of a crack is the
main axis of all its points in physical coordinates (as ``Tab1_pcaAngle`` of the whole
branch, which ACDM uses for the plot orientation) - robust for steep cracks, where the
mean of the point orientations of ACDM's selection would mix +89 and -89 deg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# default colours for new families (distinct, readable on white and grey; no red, which
# is the colour of ACDM's kinematic line)
PALETTE = ("#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#bcbd22")

# quick set-up: name -> (incl_min, incl_max)
PRESETS = {
    "Horizontal": (-30.0, 30.0),
    "Vertical": (60.0, -60.0),  # wraps around +-90
    "Inclined /": (30.0, 60.0),
    "Inclined \\": (-60.0, -30.0),
}


@dataclass
class FamilyDef:
    name: str
    color: str = "#1f77b4"
    enabled: bool = True
    incl_min: float = -90.0
    incl_max: float = 90.0
    len_min: float = 0.0
    len_max: float = 0.0  # 0: no upper limit
    area: list[float] | None = None  # [X0, X1, Y0, Y1] mm, None: everywhere

    def describe(self) -> str:
        parts = [f"{self.incl_min:g}..{self.incl_max:g} deg"]
        if self.len_min > 0 or self.len_max > 0:
            parts.append(
                f"L {self.len_min:g}..{self.len_max:g} mm"
                if self.len_max > 0
                else f"L >= {self.len_min:g} mm"
            )
        if self.area:
            parts.append("in area")
        return ", ".join(parts)


@dataclass
class BranchProps:
    """What the family rules and the per-family results need of each branch (arrays)."""

    angle: np.ndarray  # main axis [deg], physical
    length: np.ndarray  # [mm]
    xmin: np.ndarray
    xmax: np.ndarray
    ymin: np.ndarray
    ymax: np.ndarray
    wmax: np.ndarray  # max. width over all evaluated stages [mm] (NaN if none)
    warea: np.ndarray  # mean width at the last stage * length [mm2] (0 if NaN)

    def __len__(self) -> int:
        return len(self.angle)


def branch_angle(X: np.ndarray, Y: np.ndarray) -> float:
    """Main axis of a point set [deg] in (-90, 90] (NaN for fewer than 2 points)."""
    from .cracks import _pca_angle

    return float(_pca_angle(np.asarray(X, float)[None, :], np.asarray(Y, float)[None, :])[0])


def branch_props(branches) -> BranchProps:
    n = len(branches)
    out = {
        k: np.full(n, np.nan)
        for k in ("angle", "length", "xmin", "xmax", "ymin", "ymax", "wmax", "warea")
    }
    for i, b in enumerate(branches):
        X, Y = np.asarray(b.X, float), np.asarray(b.Y, float)
        out["angle"][i] = branch_angle(X, Y) if len(X) > 1 else np.nan
        out["length"][i] = b.Length if b.Length is not None else np.nan
        if np.isfinite(X).any():
            out["xmin"][i], out["xmax"][i] = np.nanmin(X), np.nanmax(X)
            out["ymin"][i], out["ymax"][i] = np.nanmin(Y), np.nanmax(Y)
        W = np.asarray(b.width, float) if b.width is not None else np.empty((0, 0))
        if W.size and np.isfinite(W).any():
            out["wmax"][i] = np.nanmax(W)
        last = W[:, -1] if W.ndim == 2 and W.shape[1] else np.empty(0)
        m = float(np.mean(last[np.isfinite(last)])) if np.isfinite(last).any() else 0.0
        L = b.Length if (b.Length is not None and np.isfinite(b.Length)) else 0.0
        out["warea"][i] = m * L
    return BranchProps(**out)


def membership(props: BranchProps, families: list[FamilyDef]) -> np.ndarray:
    """Boolean matrix (n_branches x n_families): branch i belongs to family j."""
    n = len(props)
    M = np.zeros((n, len(families)), bool)
    for j, f in enumerate(families):
        if not f.enabled:
            continue
        a = props.angle
        with np.errstate(invalid="ignore"):
            if f.incl_min <= f.incl_max:
                ok = (a >= f.incl_min) & (a <= f.incl_max)
            else:  # wraps around +-90 deg
                ok = (a >= f.incl_min) | (a <= f.incl_max)
            L = props.length
            ok &= ~(L < f.len_min) if f.len_min > 0 else True
            if f.len_max > 0:
                ok &= L <= f.len_max
            if f.area:
                x0, x1, y0, y1 = f.area
                ok &= (
                    (props.xmin >= min(x0, x1))
                    & (props.xmax <= max(x0, x1))
                    & (props.ymin >= min(y0, y1))
                    & (props.ymax <= max(y0, y1))
                )
        M[:, j] = ok & np.isfinite(a)
    return M


def family_metrics(
    props: BranchProps, M: np.ndarray, aoi_area: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per family: max. crack width [mm], crack area [%] (as the overall crack area:
    sum of mean width x length / AOI area) and number of cracks."""
    k = M.shape[1]
    wmax = np.full(k, np.nan)
    area = np.full(k, np.nan)
    count = M.sum(axis=0)
    for j in range(k):
        sel = M[:, j]
        if not sel.any():
            area[j] = 0.0 if aoi_area > 0 else np.nan
            continue
        w = props.wmax[sel]
        if np.isfinite(w).any():
            wmax[j] = float(np.nanmax(w))
        if aoi_area > 0:
            area[j] = float(np.sum(props.warea[sel]) / aoi_area * 100)
    return wmax, area, count


def families_from_dicts(items) -> list[FamilyDef]:
    out = []
    for d in items or []:
        d = dict(d)
        if d.get("area") is not None:
            d["area"] = [float(v) for v in d["area"]]
        out.append(FamilyDef(**d))
    return out
