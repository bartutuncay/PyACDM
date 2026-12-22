"""Input data: VIC-2D / VIC-3D MATLAB exports and VIC-Snap analog data (load).

Only the variables that are needed are read, the reference file is read once, and
partially written files raise :class:`IncompleteFileError` so callers can retry.
Checks follow ``Tab1_checkDICfiles`` / ``Tab1_loadDICfiles`` / ``Tab1_isvalidCoordinates``.

Several VIC areas of interest (AOIs) in one export are named as in ACDM-RT
(``DICParameters`` / ``Tab1_loadDICfiles``): AOI 1 uses the plain names (``x``, ``sigma``,
``U``, ``e1`` ...), AOI k >= 2 the suffix ``_{k-2}`` (``x_0``, ``sigma_0`` ...). A strain
filter f >= 2 inserts ``_{f-1}`` before the AOI suffix: ``e1_1`` is filter 2 of AOI 1,
``e1_1_0`` filter 2 of AOI 2 (and ``gamma_1_0`` its principal direction).
"""

from __future__ import annotations

import csv
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io

REQUIRED_3D = ("x", "y", "u", "v", "X", "Y", "Z", "U", "V", "W", "e1", "gamma", "sigma")
REQUIRED_2D = ("x", "y", "u", "v", "x_c", "y_c", "u_c", "v_c", "e1", "gamma", "sigma")


class IncompleteFileError(OSError):
    """The file exists but cannot be read (yet) - typically still being written."""


class DICFileError(ValueError):
    """The file is readable but does not contain usable DIC data."""


# --------------------------------------------------------------------------- low level
def _is_hdf5(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(128)
    return b"MATLAB 7.3" in head or head[:8] == b"\x89HDF\r\n\x1a\n"


def list_variables(path: str | Path) -> list[str]:
    path = Path(path)
    try:
        if _is_hdf5(path):
            import h5py

            with h5py.File(path, "r") as f:
                return [k for k in f.keys() if not k.startswith("#")]
        return [name for name, _, _ in scipy.io.whosmat(str(path))]
    except Exception as exc:  # noqa: BLE001 - any read error means "not ready"
        raise IncompleteFileError(f"{path.name}: {exc}") from exc


def read_variables(path: str | Path, names: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Read only ``names`` from a .mat file (v5/v7 via scipy, v7.3 via h5py)."""
    path = Path(path)
    try:
        if _is_hdf5(path):
            import h5py

            out = {}
            with h5py.File(path, "r") as f:
                for n in names:
                    if n in f:
                        out[n] = np.asarray(f[n]).T  # MATLAB is column-major
            return out
        return {
            k: v
            for k, v in scipy.io.loadmat(str(path), variable_names=list(names)).items()
            if not k.startswith("__")
        }
    except Exception as exc:  # noqa: BLE001
        raise IncompleteFileError(f"{path.name}: {exc}") from exc


def file_signature(path: str | Path) -> tuple[int, float] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime


def wait_until_stable(
    path: str | Path, stable_time: float = 1.0, timeout: float = 60.0, poll: float = 0.2
) -> bool:
    """Block until size and mtime have not changed for ``stable_time`` seconds."""
    t0 = time.monotonic()
    last = file_signature(path)
    last_change = time.monotonic()
    while time.monotonic() - t0 < timeout:
        time.sleep(poll)
        sig = file_signature(path)
        if sig is None:
            return False
        if sig != last:
            last, last_change = sig, time.monotonic()
        elif time.monotonic() - last_change >= stable_time and sig[0] > 0:
            return True
    return False


_num_re = re.compile(r"(\d+)")


def frame_number(name: str) -> int | None:
    """Image number of a VIC file, e.g. '...-sys1-00000450_0.mat' -> 450.

    Uses the longest digit group (VIC pads the image counter), falling back to
    the last digit group.
    """
    stem = Path(name).stem
    groups = _num_re.findall(stem)
    if not groups:
        return None
    longest = max(groups, key=len)
    return int(longest)


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in _num_re.split(Path(name).name)]


# --------------------------------------------------------------------------- data classes
@dataclass
class ReferenceData:
    """Everything that is constant during a test: grid, coordinates, reference sigma."""

    path: Path
    datatype: str  # "VIC3D" or "VIC2D"
    x: np.ndarray  # image coordinates [px]
    y: np.ndarray
    X: np.ndarray  # physical coordinates [mm], NaN where sigma == -1
    Y: np.ndarray
    Z: np.ndarray
    sigma: np.ndarray
    U: np.ndarray  # reference-stage displacements (normally ~0)
    V: np.ndarray
    step: int
    aoi: int = 1  # VIC AOI number (1-based)

    @property
    def suffix(self) -> str:
        """Variable-name suffix of this AOI ('' for AOI 1)."""
        return aoi_suffix(self.aoi)

    @property
    def shape(self) -> tuple[int, int]:
        return self.sigma.shape

    @property
    def holes(self) -> np.ndarray:
        """Boundary/holes used for crack detection (sigma == -1 in the reference)."""
        return self.sigma == -1

    @property
    def invalid(self) -> np.ndarray:
        """Invalid points used by the kinematics (1 - (sigma > 0))."""
        return ~(self.sigma > 0)


@dataclass
class Frame:
    """One measuring stage: the fields needed for detection and kinematics."""

    path: Path
    e1: np.ndarray
    gamma: np.ndarray
    sigma: np.ndarray
    U: np.ndarray
    V: np.ndarray

    @property
    def name(self) -> str:
        return self.path.name


def _f64(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


# --------------------------------------------------------------------------- AOIs and filters
_sigma_re = re.compile(r"sigma(?:_(\d+))?")


def aoi_suffix(aoi: int) -> str:
    """Variable-name suffix of VIC AOI number ``aoi`` (1-based): '', '_0', '_1', ..."""
    if aoi < 1:
        raise ValueError("AOI numbers start at 1")
    return "" if aoi == 1 else f"_{aoi - 2}"


def list_aois(variables: list[str]) -> list[int]:
    """AOI numbers (1-based) in a VIC export: one per ``sigma`` / ``sigma_k`` variable."""
    out = []
    for v in variables:
        m = _sigma_re.fullmatch(v)
        if m:
            out.append(1 if m.group(1) is None else int(m.group(1)) + 2)
    return sorted(out)


def strain_filters(variables: list[str]) -> list[str]:
    """Strain fields that select a filter, as names of AOI 1 ('e1', 'e1_1', ...). As in
    ACDM-RT, the number of filters is the number of e1 fields / the number of AOIs, so
    'e1_0' (AOI 2) is not taken for a filter."""
    n_e1 = sum(1 for v in variables if v.startswith("e1"))
    n_f = max(1, n_e1 // max(1, len(list_aois(variables))))
    return [n for n in ["e1"] + [f"e1_{f}" for f in range(1, n_f)] if n in variables]


def detect_datatype(variables: list[str]) -> str:
    if all(v in variables for v in REQUIRED_3D):
        return "VIC3D"
    if all(v in variables for v in REQUIRED_2D):
        return "VIC2D"
    raise DICFileError(
        "File does not contain the VIC-3D fields "
        f"{', '.join(REQUIRED_3D)} or the VIC-2D fields {', '.join(REQUIRED_2D)}"
    )


def load_reference(path: str | Path, datatype: str | None = None, aoi: int = 1) -> ReferenceData:
    """Grid and coordinates of VIC AOI number ``aoi`` (1-based) of the reference stage."""
    path = Path(path)
    variables = list_variables(path)
    datatype = datatype or detect_datatype(variables)
    s = aoi_suffix(aoi)
    if "sigma" + s not in variables:
        raise DICFileError(f"{path.name}: AOI {aoi} not found (no variable 'sigma{s}')")
    if datatype == "VIC3D":
        names = ["x", "y", "X", "Y", "Z", "U", "V", "sigma"]
    else:
        names = ["x", "y", "x_c", "y_c", "u_c", "v_c", "sigma"]
    d = read_variables(path, [n + s for n in names])
    missing = [n + s for n in names if n + s not in d]
    if missing:
        raise DICFileError(f"{path.name}: AOI {aoi}: missing variables {missing}")
    if datatype == "VIC3D":
        X, Y, Z, U, V = (_f64(d[k + s]) for k in ("X", "Y", "Z", "U", "V"))
    else:
        X, Y, U, V = (_f64(d[k + s]) for k in ("x_c", "y_c", "u_c", "v_c"))
        Z = np.zeros_like(X)
    sigma = _f64(d["sigma" + s])
    sigma[~np.isfinite(sigma)] = -1
    bad = sigma == -1
    for a in (X, Y, Z, U, V):
        a[bad | ~np.isfinite(a)] = np.nan
    x, y = _f64(d["x" + s]), _f64(d["y" + s])
    if x.shape[1] < 2:
        raise DICFileError("DIC grid must have at least 2 columns")
    step = int(round(x[0, 1] - x[0, 0]))
    ref = ReferenceData(path, datatype, x, y, X, Y, Z, sigma, U, V, step, aoi)
    _check_orientation(ref)
    return ref


def _check_orientation(ref: ReferenceData) -> None:
    """Port of Tab1_isvalidCoordinates: the physical Y axis must lie 0..180 deg
    counter-clockwise from the physical X axis (right-handed system)."""
    if (ref.sigma != -1).sum() < 4:
        raise DICFileError("Reference file contains no valid DIC points")

    def direction(A):
        down = np.nansum(np.diff(A, axis=0))
        right = np.nansum(np.diff(A, axis=1))
        return np.degrees(np.arctan2(-down, right)) % 360

    xdir, ydir = direction(ref.X), direction(ref.Y)
    diff = (ydir - xdir + 180) % 360 - 180
    if not (0 < diff < 180):
        raise DICFileError(
            "DIC coordinates must have positive orientation (e.g. X pointing right, Y pointing up)"
        )


def load_frame(
    path: str | Path, ref: ReferenceData, strain_field: str = "e1", check_strain: bool = True
) -> Frame:
    """Fields of one measuring stage. ``check_strain=False`` for the reference stage, whose
    strain field is normally all zero (it is only used for its displacements)."""
    path = Path(path)
    s = ref.suffix
    strain_field = strain_field + s
    gamma_field = "gamma" + strain_field[2:]
    if ref.datatype == "VIC3D":
        names = [strain_field, gamma_field, "sigma" + s, "U" + s, "V" + s]
    else:
        names = [strain_field, gamma_field, "sigma" + s, "u_c" + s, "v_c" + s]
    d = read_variables(path, names)
    missing = [n for n in names if n not in d]
    if missing:
        # complete file without the fields -> not a VIC export; otherwise still being written
        present = list_variables(path)
        if not all(n in present for n in missing):
            raise DICFileError(f"{path.name}: missing variables {missing}")
        raise IncompleteFileError(f"{path.name}: variables {missing} not readable yet")
    U = _f64(d["U" + s] if "U" + s in d else d["u_c" + s])
    V = _f64(d["V" + s] if "V" + s in d else d["v_c" + s])
    sigma = _f64(d["sigma" + s])
    e1 = _f64(d[strain_field])
    gamma = _f64(d[gamma_field])
    for name, a in (("sigma", sigma), ("U", U), ("V", V), (strain_field, e1), (gamma_field, gamma)):
        if a.shape != ref.shape:
            raise DICFileError(
                f"{path.name}: '{name}' has shape {a.shape}, the reference grid is {ref.shape}"
            )
    # artefacts: +-Inf (never written by VIC) are treated like missing values
    for a in (U, V, e1, gamma):
        a[np.isinf(a)] = np.nan
    sigma[~np.isfinite(sigma)] = -1
    bad = sigma == -1
    U[bad] = np.nan
    V[bad] = np.nan
    # Tab1_checkDICfiles: e1 and gamma of a new file must contain non-zero values
    for name, a in ((strain_field, e1), (gamma_field, gamma)) if check_strain else ():
        if not np.any(np.isfinite(a) & (a != 0)):
            raise DICFileError(f"{path.name}: field '{name}' is empty (all zero/NaN)")
    return Frame(path, e1, gamma, sigma, U, V)


def available_strain_fields(path: str | Path) -> list[str]:
    """Strain filters of a VIC export (names of AOI 1: 'e1', 'e1_1', ...)."""
    return strain_filters(list_variables(path))


def available_aois(path: str | Path) -> list[int]:
    return list_aois(list_variables(path))


# =========================================================================== VIC-Snap analog data
# VIC-Snap writes a CSV with one row per captured image: the image file name(s), time
# stamps and the analog channels. Column names depend on the VIC-Snap version, so the
# reader is generic: the image column is the first column containing image file names,
# rows are keyed by the image number (same number as in the exported .mat names), and
# any numeric column can be used as load. The file is re-read when VIC-Snap appends rows.
_IMG_RE = re.compile(r"\.(tif|tiff|png|bmp|jpg|jpeg|raw)\b", re.IGNORECASE)


def _sniff(path: Path):
    text = path.read_text(errors="replace")
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(text.splitlines(), dialect))
    return [r for r in rows if any(c.strip() for c in r)]


def _to_float(s: str):
    try:
        return float(s.strip().replace(",", "."))
    except (ValueError, AttributeError):
        return None


class LoadTable:
    def __init__(
        self, path: str | Path, channel: str | None = None, image_column: str | None = None
    ):
        self.path = Path(path)
        self.channel = channel
        self.image_column = image_column
        self._mtime = None
        self.columns: list[str] = []
        self.numeric_columns: list[str] = []
        self._values: dict[int, float] = {}
        self.reload()

    def reload(self) -> None:
        rows = _sniff(self.path)
        if len(rows) < 2:
            raise ValueError(f"{self.path.name}: no data rows")
        header, data = [h.strip() for h in rows[0]], rows[1:]
        self.columns = header
        # image column
        img_col = None
        if self.image_column is not None:
            img_col = header.index(self.image_column)
        else:
            for j in range(len(header)):
                if any(j < len(r) and _IMG_RE.search(r[j]) for r in data[:20]):
                    img_col = j
                    break
        if img_col is None:
            raise ValueError(
                f"{self.path.name}: no column with image file names found; columns are {header}"
            )
        self.image_column = header[img_col]
        self.numeric_columns = [
            h
            for j, h in enumerate(header)
            if j != img_col and all(_to_float(r[j]) is not None for r in data[:20] if j < len(r))
        ]
        if not self.numeric_columns:
            raise ValueError(f"{self.path.name}: no numeric (analog) columns found")
        if self.channel is None or self.channel not in header:
            self.channel = self.numeric_columns[-1]
        ch = header.index(self.channel)
        values = {}
        for r in data:
            if max(img_col, ch) >= len(r):
                continue
            k = frame_number(r[img_col].strip())
            v = _to_float(r[ch])
            if k is not None and v is not None:
                values[k] = v
        self._values = values
        self._mtime = os.stat(self.path).st_mtime

    def refresh(self) -> None:
        try:
            if os.stat(self.path).st_mtime != self._mtime:
                self.reload()
        except (OSError, ValueError):
            pass

    def value(self, index: int | None) -> float | None:
        if index is None:
            return None
        self.refresh()
        return self._values.get(index)

    def __len__(self) -> int:
        return len(self._values)
