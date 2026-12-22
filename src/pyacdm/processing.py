"""Processing one measuring stage and writing the results.

``Processor.process(file)`` corresponds to one pass of ACDM-RT's ``runCallbackPipeline``:
load -> crack detection -> branches/inclination/length -> kinematics -> max. crack width
and crack area. :class:`ResultWriter` writes ``summary.csv`` and per-frame ``*_acdm.mat``
files in a background thread so the processing loop never waits for the disk.
"""

from __future__ import annotations

import csv
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io
from scipy.spatial import ConvexHull

from .cracks import Branch, Node, compute_kinematics, extract_branches, set_inclination
from .detection import detect_cracks
from .families import branch_props, family_metrics, membership
from .settings import Settings
from .spacing import CrackSpacing, spacing_of
from .vic import (
    DICFileError,
    Frame,
    ReferenceData,
    available_aois,
    frame_number,
    load_frame,
    load_reference,
)


@dataclass
class FrameResult:
    path: Path
    index: int | None  # image number parsed from the file name
    branches: list[Branch]
    nodes: list[Node]
    bw: np.ndarray
    max_width: float = np.nan  # [mm]
    max_width_xy: tuple[float, float] | None = None
    crack_area_pct: float = np.nan  # [%]
    n_points: int = 0
    timings: dict[str, float] = field(default_factory=dict)  # wall-clock seconds
    load: float | None = None  # optional external load (VIC-Snap analog data)
    e1: np.ndarray | None = None  # principal strain field (float32, for display)
    aois: list[int] = field(default_factory=lambda: [1])  # VIC AOIs processed
    bws: list[np.ndarray] = field(default_factory=list)  # crack skeleton per AOI
    e1s: list[np.ndarray] = field(default_factory=list)  # strain field per AOI
    families: list = field(default_factory=list)  # FamilyDef applied to this file
    family_wmax: np.ndarray | None = None  # per family [mm]
    family_area: np.ndarray | None = None  # per family [%]
    family_count: np.ndarray | None = None  # cracks per family
    spacings: list[CrackSpacing] = field(default_factory=list)  # crack spacing per AOI
    spacing_median: float = np.nan  # crack spacing over all points between two
    spacing_mean: float = np.nan  # cracks [mm] (each DIC point counts the same)
    spacing_p05: float = np.nan
    spacing_p95: float = np.nan

    @property
    def name(self) -> str:
        return self.path.name

    def latest(self, attr: str) -> np.ndarray:
        """Values of ``attr`` at the processed (last) stage, concatenated over branches."""
        if not self.branches:
            return np.empty(0)
        return np.concatenate([getattr(b, attr)[:, -1] for b in self.branches])


class Processor:
    """Holds the reference data (read once) and processes new files.

    All VIC AOIs of the export are processed, one after the other on their own grids, as in
    ACDM-RT; their branches and nodes are combined into one list (numbered consecutively;
    ``Branch.aoi`` / ``Node.aoi`` tell the AOI). ``ref`` is AOI 1, ``refs`` all AOIs.
    """

    def __init__(
        self,
        reference: str | Path | ReferenceData | list[ReferenceData],
        settings: Settings | None = None,
    ):
        self.settings = settings or Settings()
        if isinstance(reference, ReferenceData):
            self.refs = [reference]
        elif isinstance(reference, (list, tuple)):
            self.refs = list(reference)
        else:
            self.refs = load_references(reference)
        self.ref = self.refs[0]
        if self.settings.dic.step is None:
            self.settings.dic.step = self.ref.step
        self._ref_frames: dict[int, Frame] = {}
        self.aoi_area = sum(_aoi_area(r) for r in self.refs)

    @property
    def aois(self) -> list[int]:
        return [r.aoi for r in self.refs]

    def ref_frame_of(self, ref: ReferenceData) -> Frame:
        if ref.aoi not in self._ref_frames:
            self._ref_frames[ref.aoi] = load_frame(
                ref.path, ref, self.settings.dic.strain_field, check_strain=False
            )
        return self._ref_frames[ref.aoi]

    @property
    def ref_frame(self) -> Frame:
        return self.ref_frame_of(self.ref)

    def reset(self) -> None:
        """Forget cached reference data (after a parameter change)."""
        self._ref_frames = {}

    def process(self, path: str | Path) -> FrameResult:
        s = self.settings
        path = Path(path)
        t = {"load": 0.0, "detection": 0.0, "branches": 0.0, "kinematics": 0.0, "spacing": 0.0}
        t0 = time.perf_counter()
        branches: list[Branch] = []
        nodes: list[Node] = []
        bws, e1s, spacings = [], [], []
        for ref in self.refs:
            t1 = time.perf_counter()
            frame = load_frame(path, ref, s.dic.strain_field)
            t["load"] += time.perf_counter() - t1

            t1 = time.perf_counter()
            bw = detect_cracks(frame.e1, frame.gamma, frame.sigma, ref.holes, s.detection)
            t["detection"] += time.perf_counter() - t1

            t1 = time.perf_counter()
            br, nd = extract_branches(bw, ref)
            set_inclination(br, s.kinematics.iw)
            t["branches"] += time.perf_counter() - t1

            t1 = time.perf_counter()
            stages = (
                [self.ref_frame_of(ref), frame] if s.kinematics.include_reference_stage else [frame]
            )
            compute_kinematics(br, ref, stages, s.kinematics, s.dic.subset)
            t["kinematics"] += time.perf_counter() - t1

            if s.spacing.enabled:  # before _append renumbers the branches
                t1 = time.perf_counter()
                spacings.append(
                    spacing_of(
                        ref,
                        branches=br,
                        nodes=nd,
                        neighbours=s.spacing.neighbours,
                        min_angle=s.spacing.min_angle,
                    )
                )
                t["spacing"] += time.perf_counter() - t1

            _append(branches, nodes, br, nd, ref.aoi)
            bws.append(bw)
            e1s.append(frame.e1.astype(np.float32))

        res = FrameResult(
            path,
            frame_number(path.name),
            branches,
            nodes,
            bws[0],
            e1=e1s[0],
            aois=self.aois,
            bws=bws,
            e1s=e1s,
        )
        _metrics(res, self.aoi_area)
        _spacing_metrics(res, spacings)
        assign_families(res, list(s.families), self.aoi_area)
        t["total"] = time.perf_counter() - t0
        res.timings = t
        return res


def assign_families(res: FrameResult, families: list, aoi_area: float) -> None:
    """Put the branches into the crack families (rules) and compute per-family results."""
    res.families = families
    for b in res.branches:
        b.family = []
    if not families:
        res.family_wmax = res.family_area = res.family_count = None
        return
    props = branch_props(res.branches)
    M = membership(props, families)
    for i, b in enumerate(res.branches):
        b.family = [int(j) for j in np.nonzero(M[i])[0]]
    res.family_wmax, res.family_area, res.family_count = family_metrics(props, M, aoi_area)


def load_references(path: str | Path, aois: list[int] | None = None) -> list[ReferenceData]:
    """Reference data of the VIC AOIs in ``path`` (all, or the numbers in ``aois``)."""
    present = available_aois(path)
    if not present:
        raise DICFileError(f"{Path(path).name}: no 'sigma' variable (not a VIC export)")
    wanted = [a for a in (aois or present) if a in present]
    if not wanted:
        raise DICFileError(
            f"{Path(path).name}: AOI {aois} not found "
            f"(the file has AOI {', '.join(map(str, present))})"
        )
    return [load_reference(path, aoi=a) for a in wanted]


def _append(
    branches: list[Branch], nodes: list[Node], br: list[Branch], nd: list[Node], aoi: int
) -> None:
    """Add the branches/nodes of one AOI, renumbering them and their cross references."""
    b0, n0 = len(branches), len(nodes)
    for b in br:
        b.no += b0
        b.nodes = [k + n0 for k in b.nodes]
        b.aoi = aoi
    for n in nd:
        n.no += n0
        n.branches = [k + b0 for k in n.branches]
        n.aoi = aoi
    branches += br
    nodes += nd


def _metrics(res: FrameResult, aoi_area: float) -> None:
    """Max. crack width and crack area as in ``runCallbackPipeline``:

    * w_max = max over all branches and all evaluated stages (NaN ignored),
    * area = sum(mean width of branch at the new stage * branch length) / AOI area * 100,
      with NaN means/lengths counted as 0; AOI area = convex hull of the valid points.
    """
    bs = res.branches
    res.n_points = sum(len(b) for b in bs)
    if not bs:
        return
    W = np.concatenate([b.width for b in bs])  # n_points x n_stages
    if np.isfinite(W).any():
        k, j = np.unravel_index(np.nanargmax(W), W.shape)
        res.max_width = float(W[k, j])
        X = np.concatenate([b.X for b in bs])
        Y = np.concatenate([b.Y for b in bs])
        res.max_width_xy = (float(X[k]), float(Y[k]))
    means = np.array(
        [
            np.mean(b.width[np.isfinite(b.width[:, -1]), -1])
            if np.isfinite(b.width[:, -1]).any()
            else 0.0
            for b in bs
        ]
    )
    lengths = np.nan_to_num(np.array([b.Length for b in bs], float), nan=0.0)
    if aoi_area > 0:
        res.crack_area_pct = float(means @ lengths / aoi_area * 100)


def _spacing_metrics(res: FrameResult, spacings: list[CrackSpacing]) -> None:
    """Crack spacing statistics over all AOIs: median, mean, 5 % and 95 % percentiles of
    the spacing field (points between two cracks; every DIC point counts the same)."""
    res.spacings = spacings
    if not spacings:
        return
    v = np.concatenate([sp.spacing[np.isfinite(sp.spacing)] for sp in spacings])
    if v.size:
        res.spacing_p05, res.spacing_median, res.spacing_p95 = (
            float(x) for x in np.percentile(v, [5, 50, 95])
        )
        res.spacing_mean = float(v.mean())


def _aoi_area(ref: ReferenceData) -> float:
    ok = np.isfinite(ref.X) & np.isfinite(ref.Y)
    pts = np.stack([ref.X[ok], ref.Y[ok]], 1)
    if len(pts) < 3:
        return 0.0
    try:
        return float(ConvexHull(pts).volume)
    except Exception:  # noqa: BLE001 - collinear points etc.
        return 0.0


# =========================================================================== results on disk
SUMMARY_FIELDS = [
    "file",
    "index",
    "load",
    "status",
    "n_branches",
    "n_points",
    "max_width_mm",
    "max_width_X",
    "max_width_Y",
    "crack_area_pct",
    "spacing_median_mm",
    "spacing_mean_mm",
    "spacing_p05_mm",
    "spacing_p95_mm",
    "t_load",
    "t_detection",
    "t_branches",
    "t_kinematics",
    "t_spacing",
    "t_total",
]


def branch_struct(res: FrameResult) -> np.ndarray:
    """MATLAB struct array ``BRANCH`` (ACDM field names, 1-based indices)."""
    dtype = [
        (k, object)
        for k in (
            "no",
            "x",
            "y",
            "X",
            "Y",
            "Z",
            "v_index",
            "h_index",
            "length",
            "Length",
            "orientation",
            "Orientation",
            "nodes",
            "width",
            "slip",
            "theta_a",
            "theta_b",
            "residual_a",
            "residual_b",
            "reliability_index",
            "flipped_a",
            "flipped_b",
            "aoi",
            "family",
        )
    ]
    arr = np.empty((1, len(res.branches)), dtype=dtype)
    col = lambda a: np.asarray(a, float).reshape(-1, 1)  # noqa: E731
    for i, b in enumerate(res.branches):
        arr[0, i] = (
            b.no + 1,
            col(b.x),
            col(b.y),
            col(b.X),
            col(b.Y),
            col(b.Z),
            col(b.v + 1),
            col(b.h + 1),
            b.length,
            b.Length,
            col(b.orientation),
            col(b.Orientation),
            np.asarray(b.nodes, float) + 1,
            b.width,
            b.slip,
            b.theta_a,
            b.theta_b,
            b.residual_a,
            b.residual_b,
            b.reliability,
            b.flipped_a,
            b.flipped_b,
            b.aoi,
            np.asarray(b.family, float).reshape(1, -1) + 1,
        )
    return arr


def _rgb(color: str) -> np.ndarray:
    c = color.lstrip("#")
    try:
        return np.array([int(c[k : k + 2], 16) / 255 for k in (0, 2, 4)], float)
    except ValueError:
        return np.zeros(3)


def family_struct(res: FrameResult) -> np.ndarray:
    """MATLAB struct array ``FAMILY`` (Name, Color as in ACDM, plus the rule and results)."""
    dtype = [
        (k, object) for k in ("Name", "Color", "Rule", "max_width", "crack_area_pct", "n_branches")
    ]
    arr = np.empty((1, len(res.families)), dtype=dtype)
    for j, f in enumerate(res.families):
        arr[0, j] = (
            f.name,
            _rgb(f.color),
            f.describe(),
            float(res.family_wmax[j]) if res.family_wmax is not None else np.nan,
            float(res.family_area[j]) if res.family_area is not None else np.nan,
            float(res.family_count[j]) if res.family_count is not None else 0.0,
        )
    return arr


def spacing_struct(res: FrameResult) -> dict:
    """MATLAB struct ``SPACING``: statistics [mm] and the spacing field on the DIC grid
    (NaN where not between two cracks; a cell array with one field per AOI if several)."""
    out = {
        "median": res.spacing_median,
        "mean": res.spacing_mean,
        "p05": res.spacing_p05,
        "p95": res.spacing_p95,
    }
    if res.spacings:
        if len(res.spacings) > 1:
            f = np.empty((1, len(res.spacings)), dtype=object)
            for k, sp in enumerate(res.spacings):
                f[0, k] = sp.spacing
        else:
            f = res.spacings[0].spacing
        out["field"] = f
    return out


def save_frame_mat(res: FrameResult, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        bws = res.bws or [res.bw]
        if len(bws) > 1:  # one skeleton per AOI: cell array as in ACDM-RT
            bw = np.empty((1, len(bws)), dtype=object)
            for k, b in enumerate(bws):
                bw[0, k] = np.asarray(b, np.uint8)
        else:
            bw = np.asarray(bws[0], np.uint8)
        scipy.io.savemat(
            f,
            {
                "BRANCH": branch_struct(res),
                "BW": bw,
                "AOI": np.asarray(res.aois, float).reshape(1, -1),
                "FAMILY": family_struct(res),
                "source_file": res.name,
                "max_width": res.max_width,
                "crack_area_pct": res.crack_area_pct,
                "SPACING": spacing_struct(res),
                "timings": dict(res.timings),
            },
            do_compression=False,
        )
    tmp.replace(path)


def family_fields(families) -> list[str]:
    """Extra summary.csv columns for the crack families."""
    out = []
    for f in families:
        out += [f"max_width_mm[{f.name}]", f"crack_area_pct[{f.name}]"]
    return out


def summary_row(res: FrameResult | None = None, *, file: str = "", status: str = "ok") -> dict:
    if res is None:
        return {"file": file, "status": status}
    xy = res.max_width_xy or (np.nan, np.nan)
    t = res.timings
    fam = {}
    for j, f in enumerate(res.families):
        if res.family_wmax is not None:
            fam[f"max_width_mm[{f.name}]"] = res.family_wmax[j]
            fam[f"crack_area_pct[{f.name}]"] = res.family_area[j]
    return fam | {
        "file": res.name,
        "index": res.index,
        "load": res.load,
        "status": status,
        "n_branches": len(res.branches),
        "n_points": res.n_points,
        "max_width_mm": res.max_width,
        "max_width_X": xy[0],
        "max_width_Y": xy[1],
        "crack_area_pct": res.crack_area_pct,
        "spacing_median_mm": res.spacing_median,
        "spacing_mean_mm": res.spacing_mean,
        "spacing_p05_mm": res.spacing_p05,
        "spacing_p95_mm": res.spacing_p95,
        "t_load": t.get("load"),
        "t_detection": t.get("detection"),
        "t_branches": t.get("branches"),
        "t_kinematics": t.get("kinematics"),
        "t_spacing": t.get("spacing"),
        "t_total": t.get("total"),
    }


def _resume_columns(path: Path) -> list[str]:
    """Keep the existing column order when appending results."""
    with path.open(newline="") as src:
        head = next(csv.reader(src, strict=True))
    if "file" not in head or "status" not in head:
        raise ValueError(f"Unrecognized PyACDM summary in {path}")
    return head


class ResultWriter:
    """Background writer. ``submit``/``skipped`` never block; write errors are reported
    through ``on_error`` and never stop the thread.

    ``enabled`` can be switched at any time (e.g. from the GUI while a test runs): files
    submitted while it is False are not written. With ``enabled=False`` from the start, no
    folder or file is created until saving is switched on.
    """

    def __init__(
        self,
        folder: str | Path,
        settings: Settings,
        save_every: int = 1,
        on_error=None,
        enabled: bool = True,
    ):
        self.folder = Path(folder)
        self.settings = settings
        self.save_every = max(1, int(save_every))
        self.on_error = on_error or (lambda msg: None)
        self.enabled = enabled
        self._summary = self.folder / "summary.csv"
        self._fh = None
        self._csv = None
        if enabled:
            self._open()  # errors (e.g. folder not writable) surface at start
        self._q: queue.Queue = queue.Queue()
        self._count = 0
        self._thread = threading.Thread(target=self._run, name="ResultWriter", daemon=True)
        self._thread.start()

    def _open(self) -> None:
        if self._fh is not None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self.settings.save(self.folder / "settings.json")
        except OSError as exc:
            self.on_error(f"Could not write settings.json: {exc}")
        new = not self._summary.exists() or self._summary.stat().st_size == 0
        fields = (
            SUMMARY_FIELDS + family_fields(self.settings.families)
            if new
            else _resume_columns(self._summary)
        )
        self._fh = open(self._summary, "a", newline="")
        self._csv = csv.DictWriter(self._fh, fieldnames=fields, extrasaction="ignore")
        if new:
            self._csv.writeheader()
            self._fh.flush()

    def submit(self, res: FrameResult) -> None:
        if self.enabled:
            self._q.put(("frame", res))

    def skipped(self, file: str, reason: str) -> None:
        if self.enabled:
            self._q.put(("skip", (file, reason)))

    def close(self, timeout: float = 10.0) -> None:
        self._q.put(("stop", None))
        self._thread.join(timeout)
        try:
            if self._fh is not None:
                self._fh.close()
        except OSError:
            pass

    def _run(self) -> None:
        while True:
            kind, item = self._q.get()
            try:
                if kind == "stop":
                    return
                self._open()
                if kind == "skip":
                    self._csv.writerow(summary_row(file=item[0], status=item[1]))
                else:
                    res: FrameResult = item
                    self._csv.writerow(summary_row(res))
                    self._count += 1
                    if self._count % self.save_every == 0:
                        save_frame_mat(res, self.folder / f"{res.path.stem}_acdm.mat")
                self._fh.flush()
            except Exception as exc:  # noqa: BLE001 - never kill the writer thread
                self.on_error(f"Could not write results: {exc}")
