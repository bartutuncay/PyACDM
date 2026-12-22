"""Background overlays for the crack map (no Qt here, so it can be tested headless).

Every overlay is drawn in the physical coordinates of the reference stage [mm], the same
coordinates as the crack points:

* grid fields (strain, displacement, correlation confidence, detection mask) are placed
  with an affine map grid index (column, row) -> (X, Y), fitted on the valid points, so
  each cell is centred on its DIC point whatever the orientation of the axes;
* the camera image (pure brightness) is placed with an affine map image pixel -> (X, Y),
  fitted on the DIC points of the *same* stage (pixel position x + u, y + v), so the
  image follows rigid-body motion of the specimen and stays under the cracks. For VIC-3D
  this is an affine approximation of the camera projection; the RMS residual of the fit
  [mm] is reported so a poor fit (strongly oblique camera, curved surface) is visible.

Differences ("change since the previous file / the reference") are taken point by point on
the material: grid fields directly (the DIC grid moves with the specimen), camera images
after resampling the earlier image onto the current one with the two placements
(:func:`warp_image`), so rigid-body motion does not show up as speckle noise.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vic import ReferenceData, frame_number


# =========================================================================== definitions
@dataclass(frozen=True)
class Overlay:
    key: str
    label: str  # text in the overlay menu
    kind: str  # "aoi", "image", "field", "mask" or "spacing"
    unit: str = ""  # colour bar label
    cmap: str = "viridis"  # default colour map (pyqtgraph name)
    scale: float = 1.0  # factor applied to the stored values
    rounding: float = 0.001  # step of the colour bar handles


OVERLAYS: tuple[Overlay, ...] = (
    Overlay("aoi", "AOI only", "aoi"),
    Overlay(
        "image",
        "Camera image (brightness)",
        "image",
        "brightness [grey level]",
        "CET-L1",
        rounding=1.0,
    ),
    Overlay("e1", "Principal strain e1", "field", "e1 [mm/m]", "viridis", 1000.0, 0.01),
    Overlay("U", "Displacement U", "field", "U [mm]", "plasma"),
    Overlay("V", "Displacement V", "field", "V [mm]", "plasma"),
    Overlay("W", "Displacement W (out of plane)", "field", "W [mm]", "plasma"),
    Overlay("sigma", "Correlation confidence σ", "field", "σ [px]", "inferno", 1.0, 0.0001),
    Overlay("bw", "Detected crack pixels", "mask"),
    Overlay(
        "spacing",
        "Crack spacing (shortest paths)",
        "spacing",
        "crack spacing [mm]",
        "viridis",
        1.0,
        0.1,
    ),
    Overlay(
        "crackdist",
        "Distance to the nearest crack",
        "spacing",
        "distance to crack [mm]",
        "magma",
        1.0,
        0.1,
    ),
)

# difference modes: (key, menu text)
DIFF_MODES = (("value", "value"), ("previous", "Δ previous file"), ("reference", "Δ reference"))
OVERLAY_BY_KEY = {o.key: o for o in OVERLAYS}


def field_name(key: str, datatype: str, strain_field: str = "e1") -> str | None:
    """Variable in the VIC .mat file for a field overlay (None if not available)."""
    vic3d = datatype == "VIC3D"
    return {
        "e1": strain_field,
        "U": "U" if vic3d else "u_c",
        "V": "V" if vic3d else "v_c",
        "W": "W" if vic3d else None,
        "sigma": "sigma",
    }.get(key)


# =========================================================================== placement
@dataclass(frozen=True)
class Affine:
    """(X, Y) = (m11 a + m21 b + dx,  m12 a + m22 b + dy) for ImageItem local coordinates
    (a, b) - the argument order of ``QTransform(m11, m12, m21, m22, dx, dy)``."""

    m11: float
    m12: float
    m21: float
    m22: float
    dx: float
    dy: float
    rms: float = 0.0  # RMS residual of the fit [mm]

    def apply(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return self.m11 * a + self.m21 * b + self.dx, self.m12 * a + self.m22 * b + self.dy


def fit_affine(
    a: np.ndarray, b: np.ndarray, X: np.ndarray, Y: np.ndarray, max_points: int = 50000
) -> Affine | None:
    """Least-squares affine map from point coordinates (a, b) to (X, Y).

    (a, b) are pixel/cell *centres* (index coordinates). The returned map acts on ImageItem
    local coordinates, where the centre of pixel (column j, row i) is (j + 0.5, i + 0.5).
    """
    a, b, X, Y = (np.asarray(v, float).ravel() for v in (a, b, X, Y))
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(X) & np.isfinite(Y)
    if ok.sum() < 3:
        return None
    idx = np.nonzero(ok)[0]
    if len(idx) > max_points:
        idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(int)]
    A = np.stack([a[idx], b[idx], np.ones(len(idx))], 1)
    B = np.stack([X[idx], Y[idx]], 1)
    M, *_ = np.linalg.lstsq(A, B, rcond=None)
    if np.linalg.matrix_rank(A) < 3:
        return None
    res = A @ M - B
    rms = float(np.sqrt(np.mean(np.sum(res**2, 1))))
    m11, m12 = M[0]
    m21, m22 = M[1]
    dx = M[2, 0] - 0.5 * (m11 + m21)  # local (j + 0.5) -> index j
    dy = M[2, 1] - 0.5 * (m12 + m22)
    return Affine(float(m11), float(m12), float(m21), float(m22), float(dx), float(dy), rms)


def grid_affine(ref: ReferenceData) -> Affine | None:
    """Grid cell (column, row) -> reference (X, Y) [mm]."""
    rows, cols = ref.shape
    j, i = np.meshgrid(np.arange(cols, dtype=float), np.arange(rows, dtype=float))
    return fit_affine(j, i, ref.X, ref.Y)


def image_affine(
    ref: ReferenceData,
    u: np.ndarray | None = None,
    v: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> Affine | None:
    """Camera image pixel -> reference (X, Y) [mm] for a stage with pixel displacements u, v
    (None for the reference stage)."""
    return image_affine_aois([(ref, u, v, sigma)])


def image_affine_aois(items) -> Affine | None:
    """As :func:`image_affine`, fitted on the points of all AOIs of the same camera image:
    ``items`` = [(ref, u, v, sigma), ...]."""
    xs, ys, Xs, Ys = [], [], [], []
    for ref, u, v, sigma in items:
        x = ref.x + (u if u is not None else 0.0)
        y = ref.y + (v if v is not None else 0.0)
        X = ref.X
        if sigma is not None and sigma.shape == ref.shape:
            X = np.where(~(sigma > -1), np.nan, X)
        xs.append(np.ravel(x))
        ys.append(np.ravel(y))
        Xs.append(np.ravel(X))
        Ys.append(np.ravel(ref.Y))
    if not xs:
        return None
    return fit_affine(
        np.concatenate(xs), np.concatenate(ys), np.concatenate(Xs), np.concatenate(Ys)
    )


# =========================================================================== colour levels
def auto_levels(values: np.ndarray, key: str, rounding: float = 0.0) -> tuple[float, float]:
    """Robust colour range of an overlay (percentiles, not min/max, so a few outliers at
    the AOI border or saturated pixels do not wash out the map)."""
    a = np.asarray(values)
    if a.size > 400_000:  # big camera images: subsample
        a = a.ravel()[:: max(1, a.size // 400_000)]
    a = a[np.isfinite(a)]
    if not a.size:
        return 0.0, 1.0
    if key == "diff":  # differences: symmetric about 0
        m = float(np.percentile(np.abs(a), 99.5))
        lo, hi = -m, m
    elif key == "image":
        lo, hi = np.percentile(a, [0.5, 99.5])
    elif key == "e1":
        lo, hi = np.percentile(a, [1, 99])
        lo = min(0.0, lo)
    elif key == "sigma":
        lo, hi = 0.0, np.percentile(a, 99)
    elif key in ("spacing", "crackdist"):
        lo, hi = 0.0, np.percentile(a, 99)
    else:
        lo, hi = np.percentile(a, [1, 99])
    lo, hi = float(lo), float(hi)
    if not hi > lo:
        pad = max(abs(lo) * 0.01, rounding, 1e-9)
        lo, hi = lo - pad, hi + pad
    return lo, hi


# =========================================================================== camera images
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg")
_cam_re = re.compile(r"_(\d+)$")


def _camera(stem: str) -> str:
    m = _cam_re.search(stem)
    return m.group(1) if m else "0"


class ImageLocator:
    """Finds the camera image belonging to a VIC .mat export.

    Looks in the given folders, then next to the .mat file and one level up: first for the
    same file name with an image extension ('spec-0450_0.mat' -> 'spec-0450_0.tif'), then
    for an image with the same image number and camera suffix (VIC may add '-sys1' or
    change the zero padding).
    """

    def __init__(self, folders: list[str | Path] | None = None, rescan_after: float = 2.0):
        self.folders = [Path(f) for f in (folders or []) if str(f)]
        self.rescan_after = rescan_after
        self._index: dict[Path, tuple[float, dict[tuple[int, str], list[Path]]]] = {}
        self._found: dict[Path, Path] = {}

    def _dirs(self, mat: Path) -> list[Path]:
        out = []
        for d in (*self.folders, mat.parent, mat.parent.parent):
            if d not in out and d.is_dir():
                out.append(d)
        return out

    def _index_of(self, d: Path) -> dict[tuple[int, str], list[Path]]:
        t, idx = self._index.get(d, (-1e9, {}))
        if time.monotonic() - t < self.rescan_after:
            return idx
        idx = {}
        try:
            for e in os.scandir(d):
                if e.is_file() and e.name.lower().endswith(IMAGE_EXTENSIONS):
                    stem = Path(e.name).stem
                    n = frame_number(stem)
                    if n is not None:
                        idx.setdefault((n, _camera(stem)), []).append(Path(e.path))
        except OSError:
            pass
        self._index[d] = (time.monotonic(), idx)
        return idx

    def find(self, mat: str | Path) -> Path | None:
        mat = Path(mat)
        if mat in self._found and self._found[mat].exists():
            return self._found[mat]
        dirs = self._dirs(mat)
        hit = None
        for d in dirs:
            for ext in IMAGE_EXTENSIONS:
                c = d / (mat.stem + ext)
                if c.is_file():
                    hit = c
                    break
            if hit:
                break
        if hit is None:
            n, cam = frame_number(mat.stem), _camera(mat.stem)
            if n is not None:
                for d in dirs:
                    cands = self._index_of(d).get((n, cam))
                    if cands:
                        hit = max(
                            cands,
                            key=lambda p: len(
                                os.path.commonprefix([p.stem.lower(), mat.stem.lower()])
                            ),
                        )
                        break
        if hit is not None:
            self._found[mat] = hit
        return hit


def read_image(path: str | Path) -> np.ndarray:
    """Grey-level image as float32 (colour images are averaged, multi-page TIFFs: first page)."""
    path = Path(path)
    a = None
    errors = []
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            import tifffile

            a = tifffile.imread(str(path), key=0)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    if a is None:
        try:
            import imageio.v3 as iio

            a = iio.imread(str(path))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    if a is None:
        try:
            from PIL import Image

            with Image.open(path) as im:
                a = np.asarray(im)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    if a is None:
        raise OSError(f"cannot read {path.name}: {errors[-1] if errors else 'no image reader'}")
    a = np.asarray(a)
    if a.ndim == 3:
        if a.shape[-1] in (3, 4):
            a = a[..., :3].mean(-1)
        elif a.shape[0] in (3, 4):
            a = a[:3].mean(0)
        else:
            a = a[0]
    if a.ndim != 2:
        raise OSError(f"{path.name}: unexpected image shape {a.shape}")
    return a.astype(np.float32)


# =========================================================================== differences
def _inverse(a: Affine) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) -> ImageItem local (a, b): returns matrix Minv and offset t with
    [a, b] = Minv @ ([X, Y] - t)."""
    M = np.array([[a.m11, a.m21], [a.m12, a.m22]])
    return np.linalg.inv(M), np.array([a.dx, a.dy])


def warp_image(
    src: np.ndarray, aff_src: Affine, aff_dst: Affine, shape: tuple[int, int]
) -> np.ndarray:
    """Resample ``src`` (placed with ``aff_src``) onto an image of ``shape`` placed with
    ``aff_dst``: pixel (i, j) of the result shows the same material point (reference X, Y)
    as pixel (i, j) of the destination image. Outside ``src``: NaN. Bilinear."""
    from scipy.ndimage import map_coordinates

    rows, cols = shape
    Minv, t = _inverse(aff_src)
    # destination pixel centres -> (X, Y) -> source local coordinates, all affine:
    # src_local = Minv @ (D @ dst_local + d - t)
    D = np.array([[aff_dst.m11, aff_dst.m21], [aff_dst.m12, aff_dst.m22]])
    A = Minv @ D
    b = Minv @ (np.array([aff_dst.dx, aff_dst.dy]) - t)
    jj = np.arange(cols, dtype=np.float32) + 0.5
    out = np.empty(shape, np.float32)
    for r0 in range(0, rows, 512):  # in blocks: bounded memory
        ii = np.arange(r0, min(rows, r0 + 512), dtype=np.float32) + 0.5
        J, I = np.meshgrid(jj, ii)
        sa = A[0, 0] * J + A[0, 1] * I + b[0] - 0.5  # source column index
        sb = A[1, 0] * J + A[1, 1] * I + b[1] - 0.5  # source row index
        out[r0 : r0 + len(ii)] = map_coordinates(
            src, [sb, sa], order=1, mode="constant", cval=np.nan, prefilter=False
        )
    return out


def image_difference(cur: np.ndarray, prev_on_cur: np.ndarray) -> np.ndarray:
    """Brightness change cur - (g * prev + o), prev already warped onto cur. Gain g and
    offset o are fitted over the whole overlap, so a change of exposure or a drift of the
    lighting between the two images is removed and local changes (a crack opening, spalling,
    a marker) remain."""
    cur = cur.astype(np.float32)
    fin = np.isfinite(prev_on_cur) & np.isfinite(cur)
    g, o = 1.0, 0.0
    if fin.sum() > 10:
        step = max(1, int(fin.sum()) // 200_000)
        x = prev_on_cur[fin][::step].astype(np.float64)
        y = cur[fin][::step].astype(np.float64)
        if x.std() > 0:
            g, o = np.polyfit(x, y, 1)
            # robust: refit without the 5 % largest residuals (the changes themselves)
            r = np.abs(y - (g * x + o))
            keep = r <= np.percentile(r, 95)
            if keep.sum() > 10 and x[keep].std() > 0:
                g, o = np.polyfit(x[keep], y[keep], 1)
    return cur - (np.float32(g) * prev_on_cur + np.float32(o))
