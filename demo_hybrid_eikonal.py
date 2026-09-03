"""Small automatic crack-detection and Eikonal-spacing demo for DIC data.

Pipeline
--------
1. Read X, Y, U, V, e1 and sigma from one DIC MAT stage.
2. Smooth and threshold tensile strain to detect connected crack regions.
3. Keep the original array index as each point's persistent material ID.
4. Compute current coordinates as (X + U, Y + V).
5. Start one labelled Fast Marching solve from all detected crack pixels.
6. Read crack-to-crack spacing where differently labelled fronts meet.

FMM does not classify cracks by itself: an Eikonal equation needs a source.
Here the sources are obtained automatically from the high-strain regions, so
no hand-selected endpoints or explicit grid graph are required.

The bundled ETH ``Medium-*.mat`` files use MATLAB v4 and can be read with only
NumPy. Matplotlib is needed only for plotting.
"""

from __future__ import annotations

import argparse
import heapq
import struct
from collections import deque
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


NEIGHBOURS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
NEIGHBOURS_8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),             (0, 1),
    (1, -1),  (1, 0),    (1, 1),
)
FAR, TRIAL, ACCEPTED = 0, 1, 2


def load_mat_fields(path: Path, wanted: set[str]) -> dict[str, np.ndarray]:
    """Read selected numeric matrices from a MATLAB-v4 file.

    A SciPy fallback handles newer MAT versions when SciPy is installed.
    """

    precision = {0: "f8", 1: "f4", 2: "i4", 3: "i2", 4: "u2", 5: "u1"}
    result: dict[str, np.ndarray] = {}

    try:
        with path.open("rb") as stream:
            while header := stream.read(20):
                if len(header) != 20:
                    raise ValueError("truncated MAT-v4 header")
                mopt, rows, columns, imaginary, name_length = struct.unpack(
                    "<5i", header
                )
                code = (mopt // 10) % 10
                if (
                    mopt // 1000 not in (0, 1)
                    or (mopt // 100) % 10 != 0
                    or mopt % 10 != 0
                    or code not in precision
                    or rows <= 0
                    or columns <= 0
                    or imaginary not in (0, 1)
                    or not 0 < name_length < 4096
                ):
                    raise ValueError("not a supported little-endian MAT-v4 file")

                name = stream.read(name_length).rstrip(b"\0").decode("latin-1")
                dtype = np.dtype("<" + precision[code])
                count = rows * columns
                blocks = 2 if imaginary else 1
                if name not in wanted:
                    stream.seek(count * dtype.itemsize * blocks, 1)
                    continue

                values = np.fromfile(stream, dtype=dtype, count=count)
                if values.size != count:
                    raise ValueError(f"truncated MAT-v4 field {name}")
                values = values.reshape((rows, columns), order="F")
                if imaginary:
                    imag = np.fromfile(stream, dtype=dtype, count=count)
                    values = values + 1j * imag.reshape((rows, columns), order="F")
                result[name] = values
        return result
    except ValueError as mat4_error:
        try:
            from scipy.io import loadmat
        except ImportError as import_error:
            raise ValueError(
                f"{path} is not MATLAB v4; install SciPy for newer MAT files"
            ) from import_error
        data = loadmat(path, variable_names=sorted(wanted))
        selected = {name: np.asarray(data[name]) for name in wanted if name in data}
        if not selected:
            raise mat4_error
        return selected


def load_dic(
    current_path: Path,
    reference_path: Path,
    field: str,
    stride: int,
) -> dict[str, np.ndarray]:
    """Load one DIC timestep and retain full-resolution material IDs."""

    reference = load_mat_fields(reference_path, {"X", "Y", "sigma"})
    current = load_mat_fields(current_path, {"U", "V", field, "sigma"})
    required_reference = {"X", "Y"}
    required_current = {"U", "V", field}
    if missing := required_reference - reference.keys():
        raise KeyError(f"missing reference fields: {sorted(missing)}")
    if missing := required_current - current.keys():
        raise KeyError(f"missing current fields: {sorted(missing)}")

    shape = reference["X"].shape
    arrays = [reference["Y"], current["U"], current["V"], current[field]]
    if any(array.shape != shape for array in arrays):
        raise ValueError("X, Y, U, V and the strain field must have equal shapes")

    valid = np.ones(shape, dtype=bool)
    for array in [reference["X"], *arrays]:
        valid &= np.isfinite(array)
    if "sigma" in reference:
        valid &= reference["sigma"] != -1
    if "sigma" in current:
        valid &= current["sigma"] != -1

    rows = np.arange(0, shape[0], stride)
    columns = np.arange(0, shape[1], stride)
    sample = np.ix_(rows, columns)
    material_id = rows[:, None] * shape[1] + columns[None, :]

    return {
        "X": np.asarray(reference["X"], float)[sample],
        "Y": np.asarray(reference["Y"], float)[sample],
        "U": np.asarray(current["U"], float)[sample],
        "V": np.asarray(current["V"], float)[sample],
        "strain": np.asarray(current[field], float)[sample],
        "valid": valid[sample],
        "material_id": material_id,
        "full_shape": np.asarray(shape),
    }


def smooth_masked(values: np.ndarray, valid: np.ndarray, passes: int = 2) -> np.ndarray:
    """Dependency-free 3x3 smoothing that ignores invalid DIC cells."""

    result = np.where(valid, values, 0.0)
    ny, nx = values.shape
    for _ in range(passes):
        total = np.zeros_like(result)
        count = np.zeros_like(result)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                target_r = slice(max(0, dr), min(ny, ny + dr))
                target_c = slice(max(0, dc), min(nx, nx + dc))
                source_r = slice(max(0, -dr), min(ny, ny - dr))
                source_c = slice(max(0, -dc), min(nx, nx - dc))
                source_valid = valid[source_r, source_c]
                total[target_r, target_c] += result[source_r, source_c] * source_valid
                count[target_r, target_c] += source_valid
        result = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return result


def grid_spacing(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> float:
    """Median physical distance between valid axial neighbours."""

    horizontal = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))
    vertical = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0))
    horizontal = horizontal[valid[:, 1:] & valid[:, :-1]]
    vertical = vertical[valid[1:, :] & valid[:-1, :]]
    distances = np.concatenate((horizontal, vertical))
    distances = distances[np.isfinite(distances) & (distances > 0)]
    if not distances.size:
        raise ValueError("no valid neighbour spacing could be measured")
    return float(np.median(distances))


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return 8-connected pixel components without constructing a graph."""

    visited = np.zeros_like(mask, dtype=bool)
    components: list[np.ndarray] = []
    for seed_row, seed_column in np.argwhere(mask):
        seed = int(seed_row), int(seed_column)
        if visited[seed]:
            continue
        visited[seed] = True
        queue = deque([seed])
        component: list[tuple[int, int]] = []
        while queue:
            row, column = queue.popleft()
            component.append((row, column))
            for dr, dc in NEIGHBOURS_8:
                neighbour = row + dr, column + dc
                if not (0 <= neighbour[0] < mask.shape[0]):
                    continue
                if not (0 <= neighbour[1] < mask.shape[1]):
                    continue
                if mask[neighbour] and not visited[neighbour]:
                    visited[neighbour] = True
                    queue.append(neighbour)
        components.append(np.asarray(component, dtype=int))
    return components


def detect_cracks(
    strain: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    percentile: float = 92.0,
    max_cracks: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Automatically detect elongated connected tensile-strain regions."""

    tensile = np.maximum(strain, 0.0)
    low, high = np.percentile(tensile[valid], (50.0, 99.7))
    likelihood = np.clip((tensile - low) / max(high - low, 1e-12), 0.0, 1.0)
    likelihood = smooth_masked(likelihood, valid)
    threshold = np.percentile(likelihood[valid], percentile)
    candidates = connected_components(valid & (likelihood >= threshold))

    minimum_span = 8.0 * grid_spacing(x, y, valid)
    ranked: list[tuple[float, np.ndarray]] = []
    for component in candidates:
        if len(component) < 8:
            continue
        points = np.column_stack(
            (x[component[:, 0], component[:, 1]], y[component[:, 0], component[:, 1]])
        )
        centred = points - points.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred)
        direction = eigenvectors[:, np.argmax(eigenvalues)]
        span = float(np.ptp(centred @ direction))
        if span < minimum_span:
            continue
        strength = float(np.mean(likelihood[component[:, 0], component[:, 1]]))
        ranked.append((span * np.sqrt(len(component)) * strength, component))

    ranked.sort(key=lambda item: item[0], reverse=True)
    labels = np.zeros(strain.shape, dtype=np.int32)
    for label, (_, component) in enumerate(ranked[:max_cracks], start=1):
        labels[component[:, 0], component[:, 1]] = label
    if labels.max() == 0:
        raise RuntimeError("no elongated crack regions detected; lower --percentile")
    return likelihood, labels


def fmm_distance(
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    source_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve |grad(T)|=1 from all labelled crack pixels by Fast Marching."""

    arrival = np.full(valid.shape, np.inf)
    labels = np.zeros(valid.shape, dtype=np.int32)
    state = np.full(valid.shape, FAR, dtype=np.uint8)
    heap: list[tuple[float, int, int]] = []

    sources = np.argwhere(source_labels > 0)
    arrival[source_labels > 0] = 0.0
    labels[source_labels > 0] = source_labels[source_labels > 0]
    state[source_labels > 0] = ACCEPTED

    def relax(row: int, column: int) -> None:
        for dr, dc in NEIGHBOURS_4:
            rr, cc = row + dr, column + dc
            if not (0 <= rr < valid.shape[0] and 0 <= cc < valid.shape[1]):
                continue
            if not valid[rr, cc] or state[rr, cc] == ACCEPTED:
                continue
            candidate, label = eikonal_update(rr, cc, arrival, labels, state, x, y)
            if candidate < arrival[rr, cc]:
                arrival[rr, cc] = candidate
                labels[rr, cc] = label
                state[rr, cc] = TRIAL
                heapq.heappush(heap, (candidate, rr, cc))

    for row, column in sources:
        relax(int(row), int(column))
    while heap:
        time, row, column = heapq.heappop(heap)
        if state[row, column] == ACCEPTED or time > arrival[row, column] + 1e-12:
            continue
        state[row, column] = ACCEPTED
        relax(row, column)
    return arrival, labels


def eikonal_update(
    row: int,
    column: int,
    arrival: np.ndarray,
    labels: np.ndarray,
    state: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, int]:
    """First-order causal Eikonal update using local physical step lengths."""

    accepted_labels = {
        int(labels[row + dr, column + dc])
        for dr, dc in NEIGHBOURS_4
        if 0 <= row + dr < arrival.shape[0]
        and 0 <= column + dc < arrival.shape[1]
        and state[row + dr, column + dc] == ACCEPTED
    }
    accepted_labels.discard(0)
    best_time, best_label = np.inf, 0

    for label in accepted_labels:
        axes: list[tuple[float, float]] = []
        for neighbours in (
            ((row, column - 1), (row, column + 1)),
            ((row - 1, column), (row + 1, column)),
        ):
            options = []
            for rr, cc in neighbours:
                if not (0 <= rr < arrival.shape[0] and 0 <= cc < arrival.shape[1]):
                    continue
                if state[rr, cc] != ACCEPTED or labels[rr, cc] != label:
                    continue
                step = np.hypot(x[row, column] - x[rr, cc], y[row, column] - y[rr, cc])
                if step > 0:
                    options.append((arrival[rr, cc], step))
            if options:
                axes.append(min(options, key=lambda item: item[0]))

        if len(axes) == 1:
            candidate = axes[0][0] + axes[0][1]
        elif len(axes) == 2:
            (tx, hx), (ty, hy) = axes
            a = 1 / hx**2 + 1 / hy**2
            b = -2 * (tx / hx**2 + ty / hy**2)
            c = tx**2 / hx**2 + ty**2 / hy**2 - 1
            candidate = (-b + np.sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
            if candidate < max(tx, ty):
                candidate = min(tx + hx, ty + hy)
        else:
            continue
        if candidate < best_time:
            best_time, best_label = float(candidate), label
    return best_time, best_label


def crack_spacings(
    arrival: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> list[tuple[float, int, int]]:
    """Measure geodesic edge-to-edge spacing where labelled fronts meet."""

    best: dict[tuple[int, int], float] = {}
    for row, column in np.argwhere(valid & (labels > 0)):
        for dr, dc in ((0, 1), (1, 0)):
            rr, cc = row + dr, column + dc
            if rr >= valid.shape[0] or cc >= valid.shape[1] or not valid[rr, cc]:
                continue
            first, second = int(labels[row, column]), int(labels[rr, cc])
            if second == 0 or first == second:
                continue
            pair = tuple(sorted((first, second)))
            bridge = np.hypot(x[row, column] - x[rr, cc], y[row, column] - y[rr, cc])
            distance = float(arrival[row, column] + bridge + arrival[rr, cc])
            best[pair] = min(best.get(pair, np.inf), distance)
    return sorted((distance, *pair) for pair, distance in best.items())


def analyze(
    current_path: Path,
    reference_path: Path,
    field: str = "e1",
    stride: int = 3,
    percentile: float = 92.0,
) -> dict[str, object]:
    """Run the complete automatic pipeline and return its arrays."""

    dic = load_dic(current_path, reference_path, field, stride)
    likelihood, cracks = detect_cracks(
        dic["strain"], dic["valid"], dic["X"], dic["Y"], percentile
    )
    current_x = dic["X"] + dic["U"]
    current_y = dic["Y"] + dic["V"]
    arrival, nearest_crack = fmm_distance(
        dic["valid"], current_x, current_y, cracks
    )
    spacings = crack_spacings(
        arrival, nearest_crack, dic["valid"], current_x, current_y
    )

    print(
        f"{current_path.name}: detected {int(cracks.max())} crack regions "
        f"on a {cracks.shape[0]} x {cracks.shape[1]} sampled grid"
    )
    for label in range(1, int(cracks.max()) + 1):
        mask = cracks == label
        ids = dic["material_id"][mask]
        mean_motion = np.mean(np.hypot(dic["U"][mask], dic["V"][mask]))
        print(
            f"  crack {label}: {len(ids)} persistent material points, "
            f"mean motion {mean_motion:.3f}"
        )
    if spacings:
        distance, first, second = spacings[0]
        print(f"  closest spacing: {distance:.3f} between cracks {first} and {second}")

    return {
        **dic,
        "likelihood": likelihood,
        "cracks": cracks,
        "current_X": current_x,
        "current_Y": current_y,
        "arrival": arrival,
        "nearest_crack": nearest_crack,
        "spacings": spacings,
    }


def plot_results(results: dict[str, object], field: str):
    """Show detection, current coordinates, and the Eikonal distance field."""

    if plt is None:
        raise RuntimeError("Matplotlib is required for plotting")
    valid = results["valid"]
    cracks = results["cracks"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    strain = np.ma.masked_where(~valid, 1e3 * results["strain"])
    image = axes[0].imshow(strain, origin="upper", cmap="viridis")
    rows, columns = np.nonzero(cracks)
    axes[0].scatter(columns, rows, c=cracks[rows, columns], s=2, cmap="tab10")
    axes[0].set_title(f"Automatic cracks from {field}")
    figure.colorbar(image, ax=axes[0], label=f"1000 × {field}")

    crack_mask = cracks > 0
    axes[1].scatter(
        results["current_X"][crack_mask],
        results["current_Y"][crack_mask],
        c=cracks[crack_mask],
        s=3,
        cmap="tab10",
    )
    axes[1].set_aspect("equal")
    axes[1].set_title("Same material IDs at X+U, Y+V")
    axes[1].set_xlabel("Current X")
    axes[1].set_ylabel("Current Y")

    distance = np.ma.masked_where(~valid, results["arrival"])
    image = axes[2].imshow(distance, origin="upper", cmap="magma")
    axes[2].scatter(columns, rows, c="cyan", s=1)
    axes[2].set_title("One multi-source Eikonal solve")
    figure.colorbar(image, ax=axes[2], label="Distance to nearest crack")
    return figure


def bundled_stage(name: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    return root / "test" / "TESTDATA (ETH Zurich)" / "Test 1 (concrete - medium scale)" / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dic", type=Path, help="current MAT stage; defaults to Medium-08")
    parser.add_argument("--reference", type=Path, help="reference MAT stage; defaults to Medium-02")
    parser.add_argument("--field", default="e1", help="tensile strain field (default: e1)")
    parser.add_argument("--stride", type=int, default=3, help="grid subsampling (default: 3)")
    parser.add_argument(
        "--percentile", type=float, default=92.0,
        help="strain likelihood threshold percentile (default: 92)",
    )
    parser.add_argument("--save", type=Path, help="optional output image")
    parser.add_argument("--no-show", action="store_true", help="do not open a plot window")
    args = parser.parse_args()

    current_path = args.dic or bundled_stage("Medium-08.mat")
    reference_path = args.reference or bundled_stage("Medium-02.mat")
    if args.stride < 1:
        parser.error("--stride must be at least one")
    if not 0 < args.percentile < 100:
        parser.error("--percentile must lie between 0 and 100")

    results = analyze(
        current_path, reference_path, args.field, args.stride, args.percentile
    )
    render = args.save is not None or not args.no_show
    if render:
        if plt is None:
            parser.error("Matplotlib is not installed; use --no-show or install it")
        figure = plot_results(results, args.field)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(args.save, dpi=180)
            print(f"saved {args.save.resolve()}")
        if not args.no_show:
            plt.show()
        else:
            plt.close(figure)


if __name__ == "__main__":
    main()
