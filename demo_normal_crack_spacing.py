"""Sampled single-source Eikonal crack-spacing demo for bundled DIC data.

Pipeline
--------
1. Read X and Y from a reference stage and U, V and a tensile-strain field
   from a current stage.
2. Detect connected crack regions from the tensile-strain field.
3. For every sampled DIC point, store its persistent material ID, original
   position, displacement, displacement magnitude, unit displacement normal,
   and modified position ``(X + U, Y + V)``.
4. Place Latin-hypercube samples on valid material. From every sample, solve a
   single-source Eikonal equation until two distinct cracks are reached on
   opposite sides of the sample's displacement normal.
5. At each successful sample, sum the two shortest arrival distances. Populate
   the intact spacing field with crack-pair-aware inverse-distance weighting;
   crack and invalid/opening cells remain undefined.
6. Calculate tensile stress in intact, valid material. Stress is zero on the
   detected crack/opening cells and invalid DIC cells. Without a supplied
   Young's modulus this is a normalized ``max(strain, 0)`` stress proxy;
   otherwise it is the linear-elastic value ``E * max(strain, 0)``. A transfer
   factor derived from the two crack distances makes the stress vanish at the
   interval endpoints and peak midway between cracks.

The bundled ETH ``Medium-*.mat`` files use MATLAB v4 and can be read with only
NumPy. Matplotlib is optional and is needed only for plotting.
"""

from __future__ import annotations

import argparse
import heapq
import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    plt = None


NEIGHBOURS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
NEIGHBOURS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
FAR, TRIAL, ACCEPTED = 0, 1, 2


@dataclass(frozen=True)
class EikonalCrackPair:
    """Two crack arrivals from one sampled material point."""

    source_index: tuple[int, int]
    crack_a: int
    crack_b: int
    distance_a: float
    distance_b: float
    hit_a: tuple[int, int]
    hit_b: tuple[int, int]

    @property
    def spacing(self) -> float:
        return self.distance_a + self.distance_b


def load_mat_fields(path: Path, wanted: set[str]) -> dict[str, np.ndarray]:
    """Read selected numeric matrices from a little-endian MATLAB-v4 file.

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
                    if imag.size != count:
                        raise ValueError(f"truncated MAT-v4 field {name}")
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
    field: str = "e1",
    stride: int = 3,
) -> dict[str, np.ndarray]:
    """Load a sampled DIC timestep while retaining full-grid material IDs."""

    if stride < 1:
        raise ValueError("stride must be at least one")
    reference = load_mat_fields(reference_path, {"X", "Y", "sigma"})
    current = load_mat_fields(current_path, {"U", "V", field, "sigma"})
    if missing := {"X", "Y"} - reference.keys():
        raise KeyError(f"missing reference fields: {sorted(missing)}")
    if missing := {"U", "V", field} - current.keys():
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
        "X": np.asarray(reference["X"], dtype=float)[sample],
        "Y": np.asarray(reference["Y"], dtype=float)[sample],
        "U": np.asarray(current["U"], dtype=float)[sample],
        "V": np.asarray(current["V"], dtype=float)[sample],
        "strain": np.asarray(current[field], dtype=float)[sample],
        "valid": valid[sample],
        "material_id": material_id.astype(np.int64),
        "source_row": np.broadcast_to(rows[:, None], material_id.shape).copy(),
        "source_column": np.broadcast_to(columns[None, :], material_id.shape).copy(),
        "full_shape": np.asarray(shape, dtype=np.int64),
    }


def displacement_geometry(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate displacement vectors, magnitudes, normals and new positions."""

    if not (x.shape == y.shape == u.shape == v.shape):
        raise ValueError("X, Y, U and V must have equal shapes")
    displacement = np.stack((u, v), axis=-1).astype(float, copy=False)
    magnitude = np.linalg.norm(displacement, axis=-1)
    normal = np.divide(
        displacement,
        magnitude[..., None],
        out=np.zeros_like(displacement),
        where=magnitude[..., None] > np.finfo(float).eps,
    )
    original = np.stack((x, y), axis=-1).astype(float, copy=False)
    modified = original + displacement
    return {
        "original_position": original,
        "displacement": displacement,
        "displacement_magnitude": magnitude,
        "normal": normal,
        "modified_position": modified,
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
    """Return the median physical distance between valid axial neighbours."""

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
    """Return the 8-connected components of a Boolean grid."""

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
                rr, cc = row + dr, column + dc
                if not (0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1]):
                    continue
                if mask[rr, cc] and not visited[rr, cc]:
                    visited[rr, cc] = True
                    queue.append((rr, cc))
        components.append(np.asarray(component, dtype=np.int64))
    return components


def detect_cracks(
    strain: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    percentile: float = 92.0,
    max_cracks: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect the strongest elongated connected tensile-strain regions."""

    if not 0 < percentile < 100:
        raise ValueError("percentile must lie between 0 and 100")
    if max_cracks < 1:
        raise ValueError("max_cracks must be at least one")
    if not np.any(valid):
        raise ValueError("DIC data has no valid points")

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
        direction = eigenvectors[:, int(np.argmax(eigenvalues))]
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


def latin_hypercube_nodes(
    material_mask: np.ndarray,
    positions: np.ndarray,
    sample_count: int,
    random_seed: int = 7,
) -> np.ndarray:
    """Generate space-filling LHS targets and snap them to unique material nodes."""

    if material_mask.ndim != 2 or positions.shape != (*material_mask.shape, 2):
        raise ValueError("positions must describe the same 2D grid as material_mask")
    if sample_count < 1:
        raise ValueError("sample_count must be at least one")
    candidates = np.argwhere(
        material_mask & np.all(np.isfinite(positions), axis=-1)
    ).astype(np.int64)
    if not len(candidates):
        raise ValueError("there are no valid intact nodes to sample")
    sample_count = min(sample_count, len(candidates))

    candidate_positions = positions[candidates[:, 0], candidates[:, 1]]
    lower = np.min(candidate_positions, axis=0)
    extent = np.ptp(candidate_positions, axis=0)
    extent[extent <= np.finfo(float).eps] = 1.0
    normalized_candidates = (candidate_positions - lower) / extent

    generator = np.random.default_rng(random_seed)
    strata = (np.arange(sample_count, dtype=float) + generator.random(sample_count))
    lhs = np.empty((sample_count, 2), dtype=float)
    lhs[:, 0] = strata / sample_count
    lhs[:, 1] = strata[generator.permutation(sample_count)] / sample_count

    selected = np.zeros(len(candidates), dtype=bool)
    samples = np.empty((sample_count, 2), dtype=np.int64)
    for index, target in enumerate(lhs):
        squared_distance = np.sum((normalized_candidates - target) ** 2, axis=1)
        squared_distance[selected] = np.inf
        candidate_index = int(np.argmin(squared_distance))
        selected[candidate_index] = True
        samples[index] = candidates[candidate_index]
    return samples


def _single_source_eikonal_update(
    row: int,
    column: int,
    arrival: np.ndarray,
    state: np.ndarray,
    crack_labels: np.ndarray,
    positions: np.ndarray,
) -> float:
    """First-order causal Eikonal update with local physical grid spacing."""

    axes: list[tuple[float, float]] = []
    for neighbours in (
        ((row, column - 1), (row, column + 1)),
        ((row - 1, column), (row + 1, column)),
    ):
        options: list[tuple[float, float]] = []
        for rr, cc in neighbours:
            if not (0 <= rr < arrival.shape[0] and 0 <= cc < arrival.shape[1]):
                continue
            # Crack cells are terminal targets, never propagation nodes.
            if state[rr, cc] != ACCEPTED or crack_labels[rr, cc] != 0:
                continue
            step = float(np.linalg.norm(positions[row, column] - positions[rr, cc]))
            if np.isfinite(step) and step > 0:
                options.append((float(arrival[rr, cc]), step))
        if options:
            axes.append(min(options, key=lambda item: item[0]))

    if len(axes) == 1:
        return axes[0][0] + axes[0][1]
    if len(axes) != 2:
        return np.inf

    (first_time, first_step), (second_time, second_step) = axes
    a = 1.0 / first_step**2 + 1.0 / second_step**2
    b = -2.0 * (
        first_time / first_step**2 + second_time / second_step**2
    )
    c = (
        first_time**2 / first_step**2
        + second_time**2 / second_step**2
        - 1.0
    )
    discriminant = max(b * b - 4.0 * a * c, 0.0)
    candidate = (-b + np.sqrt(discriminant)) / (2.0 * a)
    if candidate < max(first_time, second_time):
        candidate = min(first_time + first_step, second_time + second_step)
    return float(candidate)


def single_source_eikonal_to_cracks(
    source: tuple[int, int],
    valid: np.ndarray,
    crack_labels: np.ndarray,
    positions: np.ndarray,
    normal: np.ndarray | None = None,
    *,
    require_bracketing: bool = True,
) -> EikonalCrackPair | None:
    """March from one material node until two distinct cracks are reached.

    When a non-zero normal is supplied, the selected crack contacts must lie
    on opposite sides of its axis. Crack cells terminate the front instead of
    allowing distance propagation through an opening.
    """

    if crack_labels.shape != valid.shape or positions.shape != (*valid.shape, 2):
        raise ValueError("valid, crack_labels and positions must share a grid")
    if not (0 <= source[0] < valid.shape[0] and 0 <= source[1] < valid.shape[1]):
        raise ValueError("source lies outside the grid")
    if not valid[source] or crack_labels[source] != 0:
        raise ValueError("source must be valid intact material")

    use_sides = False
    source_normal = np.zeros(2, dtype=float)
    if normal is not None:
        source_normal = np.asarray(normal, dtype=float)
        if source_normal.shape != (2,):
            raise ValueError("normal must contain two components")
        normal_norm = float(np.linalg.norm(source_normal))
        if np.isfinite(normal_norm) and normal_norm > np.finfo(float).eps:
            source_normal = source_normal / normal_norm
            use_sides = require_bracketing

    arrival = np.full(valid.shape, np.inf, dtype=float)
    state = np.full(valid.shape, FAR, dtype=np.uint8)
    arrival[source] = 0.0
    state[source] = ACCEPTED
    heap: list[tuple[float, int, int]] = []
    hits: dict[tuple[int, int], tuple[float, tuple[int, int]]] = {}

    def relax(row: int, column: int) -> None:
        for dr, dc in NEIGHBOURS_4:
            rr, cc = row + dr, column + dc
            if not (0 <= rr < valid.shape[0] and 0 <= cc < valid.shape[1]):
                continue
            if not valid[rr, cc] or state[rr, cc] == ACCEPTED:
                continue
            candidate = _single_source_eikonal_update(
                rr, cc, arrival, state, crack_labels, positions
            )
            if candidate < arrival[rr, cc]:
                arrival[rr, cc] = candidate
                state[rr, cc] = TRIAL
                heapq.heappush(heap, (candidate, rr, cc))

    def select_pair() -> EikonalCrackPair | None:
        if use_sides:
            negative = [
                (key, value) for key, value in hits.items() if key[1] < 0
            ]
            positive = [
                (key, value) for key, value in hits.items() if key[1] > 0
            ]
            combinations = (
                (left, right)
                for left in negative
                for right in positive
                if left[0][0] != right[0][0]
            )
        else:
            by_label: dict[int, tuple[float, tuple[int, int]]] = {}
            for (label, _), value in hits.items():
                if label not in by_label or value[0] < by_label[label][0]:
                    by_label[label] = value
            labelled = list(by_label.items())
            combinations = (
                (
                    ((first_label, 0), first_value),
                    ((second_label, 0), second_value),
                )
                for first_index, (first_label, first_value) in enumerate(labelled)
                for second_label, second_value in labelled[first_index + 1 :]
            )

        best: tuple[
            tuple[tuple[int, int], tuple[float, tuple[int, int]]],
            tuple[tuple[int, int], tuple[float, tuple[int, int]]],
        ] | None = None
        best_sum = np.inf
        for first, second in combinations:
            distance_sum = first[1][0] + second[1][0]
            if distance_sum < best_sum:
                best = first, second
                best_sum = distance_sum
        if best is None:
            return None

        (first_key, (first_distance, first_hit)), (
            second_key,
            (second_distance, second_hit),
        ) = best
        first_label, second_label = first_key[0], second_key[0]
        # Stable crack-pair ordering makes interpolation zones unambiguous.
        if first_label <= second_label:
            return EikonalCrackPair(
                source,
                first_label,
                second_label,
                first_distance,
                second_distance,
                first_hit,
                second_hit,
            )
        return EikonalCrackPair(
            source,
            second_label,
            first_label,
            second_distance,
            first_distance,
            second_hit,
            first_hit,
        )

    relax(*source)
    while heap:
        time, row, column = heapq.heappop(heap)
        if state[row, column] == ACCEPTED or time > arrival[row, column] + 1e-12:
            continue
        state[row, column] = ACCEPTED
        label = int(crack_labels[row, column])
        if label > 0:
            side = 0
            if use_sides:
                projection = float(
                    np.dot(positions[row, column] - positions[source], source_normal)
                )
                side = 1 if projection > 0 else -1 if projection < 0 else 0
            key = label, side
            if key not in hits or time < hits[key][0]:
                hits[key] = float(time), (row, column)
            selected = select_pair()
            if selected is not None:
                return selected
            continue
        relax(row, column)
    return None


def sample_eikonal_crack_spacing(
    valid: np.ndarray,
    cracks: np.ndarray,
    normals: np.ndarray,
    positions: np.ndarray,
    *,
    sample_count: int = 128,
    random_seed: int = 7,
    require_bracketing: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate the two-crack Eikonal metric at LHS material samples."""

    material = valid & (cracks == 0)
    sample_indices = latin_hypercube_nodes(
        material, positions, sample_count, random_seed
    )
    successful_indices: list[tuple[int, int]] = []
    pairs: list[EikonalCrackPair] = []
    for row, column in sample_indices:
        source = int(row), int(column)
        pair = single_source_eikonal_to_cracks(
            source,
            valid,
            cracks,
            positions,
            normals[source],
            require_bracketing=require_bracketing,
        )
        if pair is not None:
            successful_indices.append(source)
            pairs.append(pair)

    if not pairs:
        raise RuntimeError(
            "no LHS sample reached two distinct bracketed cracks; increase "
            "--samples or use --allow-same-side"
        )
    indices = np.asarray(successful_indices, dtype=np.int64)
    return {
        "requested_grid_indices": sample_indices,
        "grid_indices": indices,
        "positions": positions[indices[:, 0], indices[:, 1]],
        "crack_pairs": np.asarray(
            [(pair.crack_a, pair.crack_b) for pair in pairs], dtype=np.int32
        ),
        "distance_a": np.asarray([pair.distance_a for pair in pairs], dtype=float),
        "distance_b": np.asarray([pair.distance_b for pair in pairs], dtype=float),
        "spacing": np.asarray([pair.spacing for pair in pairs], dtype=float),
        "hit_a": np.asarray([pair.hit_a for pair in pairs], dtype=np.int64),
        "hit_b": np.asarray([pair.hit_b for pair in pairs], dtype=np.int64),
    }


def populate_eikonal_fields(
    valid: np.ndarray,
    cracks: np.ndarray,
    positions: np.ndarray,
    samples: dict[str, np.ndarray],
    *,
    neighbours: int = 8,
    power: float = 2.0,
    chunk_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Populate pair-aware distance and spacing fields using chunked IDW."""

    if neighbours < 1:
        raise ValueError("neighbours must be at least one")
    if power <= 0:
        raise ValueError("power must be greater than zero")
    material = valid & (cracks == 0) & np.all(np.isfinite(positions), axis=-1)
    target_indices = np.argwhere(material).astype(np.int64)
    target_positions = positions[target_indices[:, 0], target_indices[:, 1]]
    sample_positions = np.asarray(samples["positions"], dtype=float)
    sample_pairs = np.asarray(samples["crack_pairs"], dtype=np.int32)
    distance_a_samples = np.asarray(samples["distance_a"], dtype=float)
    distance_b_samples = np.asarray(samples["distance_b"], dtype=float)
    if not len(sample_positions):
        raise ValueError("at least one successful Eikonal sample is required")

    distance_a = np.full(valid.shape, np.nan, dtype=float)
    distance_b = np.full(valid.shape, np.nan, dtype=float)
    pair_field = np.zeros((*valid.shape, 2), dtype=np.int32)
    epsilon = np.finfo(float).eps

    for start in range(0, len(target_indices), chunk_size):
        stop = min(start + chunk_size, len(target_indices))
        targets = target_positions[start:stop]
        squared = np.sum(
            (targets[:, None, :] - sample_positions[None, :, :]) ** 2,
            axis=2,
        )
        closest_samples = np.argmin(squared, axis=1)
        assigned_pairs = sample_pairs[closest_samples]
        chunk_a = np.empty(len(targets), dtype=float)
        chunk_b = np.empty(len(targets), dtype=float)

        for pair in np.unique(assigned_pairs, axis=0):
            target_selection = np.all(assigned_pairs == pair, axis=1)
            sample_selection = np.all(sample_pairs == pair, axis=1)
            pair_squared = squared[target_selection][:, sample_selection]
            pair_a = distance_a_samples[sample_selection]
            pair_b = distance_b_samples[sample_selection]
            count = min(neighbours, len(pair_a))
            nearest = np.argpartition(pair_squared, count - 1, axis=1)[:, :count]
            nearest_squared = np.take_along_axis(pair_squared, nearest, axis=1)
            exact = nearest_squared[:, 0] <= epsilon
            weights = 1.0 / np.maximum(nearest_squared, epsilon) ** (power / 2.0)
            interpolated_a = np.sum(weights * pair_a[nearest], axis=1) / np.sum(
                weights, axis=1
            )
            interpolated_b = np.sum(weights * pair_b[nearest], axis=1) / np.sum(
                weights, axis=1
            )
            if np.any(exact):
                exact_nearest = nearest[exact, 0]
                interpolated_a[exact] = pair_a[exact_nearest]
                interpolated_b[exact] = pair_b[exact_nearest]
            chunk_a[target_selection] = interpolated_a
            chunk_b[target_selection] = interpolated_b

        indices = target_indices[start:stop]
        distance_a[indices[:, 0], indices[:, 1]] = chunk_a
        distance_b[indices[:, 0], indices[:, 1]] = chunk_b
        pair_field[indices[:, 0], indices[:, 1]] = assigned_pairs

    return {
        "distance_a": distance_a,
        "distance_b": distance_b,
        "spacing": distance_a + distance_b,
        "crack_pairs": pair_field,
    }


def calculate_stress_transfer(
    distance_a: np.ndarray,
    distance_b: np.ndarray,
    valid: np.ndarray,
    cracks: np.ndarray,
) -> np.ndarray:
    """Return a zero-at-cracks, unit-at-midspan stress-transfer factor."""

    if not (
        distance_a.shape == distance_b.shape == valid.shape == cracks.shape
    ):
        raise ValueError("distance, valid and crack arrays must have equal shapes")
    transfer = np.zeros(valid.shape, dtype=float)
    spacing = distance_a + distance_b
    material = (
        valid
        & (cracks == 0)
        & np.isfinite(distance_a)
        & np.isfinite(distance_b)
        & (spacing > 0)
    )
    transfer[material] = (
        4.0
        * distance_a[material]
        * distance_b[material]
        / spacing[material] ** 2
    )
    return np.clip(transfer, 0.0, 1.0)


def calculate_stress_field(
    strain: np.ndarray,
    valid: np.ndarray,
    cracks: np.ndarray,
    youngs_modulus: float | None = None,
    transfer: np.ndarray | None = None,
) -> np.ndarray:
    """Calculate tensile stress only in intact material between openings.

    ``sigma = E * max(strain, 0)`` is used when ``youngs_modulus`` is given.
    With no modulus the returned field is the normalized tensile-stress proxy
    ``max(strain, 0)``. Crack pixels and invalid/opening pixels are always zero.
    """

    if strain.shape != valid.shape or cracks.shape != valid.shape:
        raise ValueError("strain, valid and cracks must have equal shapes")
    if youngs_modulus is not None:
        if not np.isfinite(youngs_modulus) or youngs_modulus <= 0:
            raise ValueError("youngs_modulus must be finite and greater than zero")
        scale = float(youngs_modulus)
    else:
        scale = 1.0

    if transfer is not None and transfer.shape != strain.shape:
        raise ValueError("transfer must have the same shape as strain")
    stress = np.zeros(strain.shape, dtype=float)
    intact = valid & (cracks == 0) & np.isfinite(strain)
    stress[intact] = scale * np.maximum(strain[intact], 0.0)
    if transfer is not None:
        stress *= transfer
    return stress


def build_point_records(
    dic: dict[str, np.ndarray],
    geometry: dict[str, np.ndarray],
    cracks: np.ndarray,
    eikonal_fields: dict[str, np.ndarray],
    stress: np.ndarray,
    stress_transfer: np.ndarray,
) -> np.ndarray:
    """Build one flat, self-contained record for every sampled DIC point."""

    dtype = np.dtype(
        [
            ("material_id", "i8"),
            ("source_row", "i8"),
            ("source_column", "i8"),
            ("valid", "?"),
            ("original_x", "f8"),
            ("original_y", "f8"),
            ("displacement_u", "f8"),
            ("displacement_v", "f8"),
            ("displacement_magnitude", "f8"),
            ("normal_x", "f8"),
            ("normal_y", "f8"),
            ("modified_x", "f8"),
            ("modified_y", "f8"),
            ("crack_label", "i4"),
            ("crack_a", "i4"),
            ("crack_b", "i4"),
            ("distance_a", "f8"),
            ("distance_b", "f8"),
            ("crack_spacing", "f8"),
            ("stress_transfer", "f8"),
            ("stress", "f8"),
        ]
    )
    shape = dic["valid"].shape
    if stress.shape != shape or stress_transfer.shape != shape:
        raise ValueError("stress fields must have the same shape as the DIC grid")
    records = np.empty(dic["valid"].size, dtype=dtype)
    original = geometry["original_position"]
    displacement = geometry["displacement"]
    normals = geometry["normal"]
    modified = geometry["modified_position"]

    records["material_id"] = dic["material_id"].ravel()
    records["source_row"] = dic["source_row"].ravel()
    records["source_column"] = dic["source_column"].ravel()
    records["valid"] = dic["valid"].ravel()
    records["original_x"] = original[..., 0].ravel()
    records["original_y"] = original[..., 1].ravel()
    records["displacement_u"] = displacement[..., 0].ravel()
    records["displacement_v"] = displacement[..., 1].ravel()
    records["displacement_magnitude"] = geometry["displacement_magnitude"].ravel()
    records["normal_x"] = normals[..., 0].ravel()
    records["normal_y"] = normals[..., 1].ravel()
    records["modified_x"] = modified[..., 0].ravel()
    records["modified_y"] = modified[..., 1].ravel()
    records["crack_label"] = cracks.ravel()
    records["crack_a"] = eikonal_fields["crack_pairs"][..., 0].ravel()
    records["crack_b"] = eikonal_fields["crack_pairs"][..., 1].ravel()
    records["distance_a"] = eikonal_fields["distance_a"].ravel()
    records["distance_b"] = eikonal_fields["distance_b"].ravel()
    records["crack_spacing"] = eikonal_fields["spacing"].ravel()
    records["stress_transfer"] = stress_transfer.ravel()
    records["stress"] = stress.ravel()
    return records


def analyze(
    current_path: Path,
    reference_path: Path,
    field: str = "e1",
    stride: int = 3,
    percentile: float = 92.0,
    max_cracks: int = 6,
    youngs_modulus: float | None = None,
    sample_count: int = 128,
    random_seed: int = 7,
    require_bracketing: bool = True,
    interpolation_neighbours: int = 8,
) -> dict[str, object]:
    """Run the sampled single-source Eikonal spacing pipeline."""

    dic = load_dic(current_path, reference_path, field, stride)
    geometry = displacement_geometry(dic["X"], dic["Y"], dic["U"], dic["V"])
    likelihood, cracks = detect_cracks(
        dic["strain"],
        dic["valid"],
        dic["X"],
        dic["Y"],
        percentile,
        max_cracks,
    )
    eikonal_samples = sample_eikonal_crack_spacing(
        dic["valid"],
        cracks,
        geometry["normal"],
        geometry["modified_position"],
        sample_count=sample_count,
        random_seed=random_seed,
        require_bracketing=require_bracketing,
    )
    eikonal_fields = populate_eikonal_fields(
        dic["valid"],
        cracks,
        geometry["modified_position"],
        eikonal_samples,
        neighbours=interpolation_neighbours,
    )
    stress_transfer = calculate_stress_transfer(
        eikonal_fields["distance_a"],
        eikonal_fields["distance_b"],
        dic["valid"],
        cracks,
    )
    stress = calculate_stress_field(
        dic["strain"],
        dic["valid"],
        cracks,
        youngs_modulus,
        stress_transfer,
    )
    records = build_point_records(
        dic,
        geometry,
        cracks,
        eikonal_fields,
        stress,
        stress_transfer,
    )

    material_spacing = (
        records["valid"]
        & (records["crack_label"] == 0)
        & np.isfinite(records["crack_spacing"])
    )
    print(
        f"{current_path.name}: {int(cracks.max())} cracks, "
        f"{len(eikonal_samples['grid_indices'])}/{len(eikonal_samples['requested_grid_indices'])} "
        "LHS samples reached a crack pair"
    )
    if np.any(material_spacing):
        values = records["crack_spacing"][material_spacing]
        print(
            "  populated material spacing: "
            f"min={np.min(values):.3f}, median={np.median(values):.3f}, "
            f"max={np.max(values):.3f}"
        )

    return {
        **dic,
        **geometry,
        "likelihood": likelihood,
        "cracks": cracks,
        "crack_spacing": eikonal_fields["spacing"],
        "distance_a": eikonal_fields["distance_a"],
        "distance_b": eikonal_fields["distance_b"],
        "crack_pairs": eikonal_fields["crack_pairs"],
        "eikonal_samples": eikonal_samples,
        "stress_transfer": stress_transfer,
        "stress": stress,
        "youngs_modulus": youngs_modulus,
        "points": records,
    }


def save_results(path: Path, results: dict[str, object]) -> None:
    """Save dense Eikonal fields and their sparse samples without pickle."""

    samples: dict[str, np.ndarray] = results["eikonal_samples"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        points=results["points"],
        grid_shape=np.asarray(results["valid"].shape, dtype=np.int64),
        cracks=results["cracks"],
        crack_spacing=results["crack_spacing"],
        distance_a=results["distance_a"],
        distance_b=results["distance_b"],
        crack_pairs=results["crack_pairs"],
        stress_transfer=results["stress_transfer"],
        stress=results["stress"],
        youngs_modulus=np.asarray(
            np.nan if results["youngs_modulus"] is None else results["youngs_modulus"],
            dtype=float,
        ),
        lhs_requested_grid_indices=samples["requested_grid_indices"],
        lhs_grid_indices=samples["grid_indices"],
        lhs_positions=samples["positions"],
        lhs_crack_pairs=samples["crack_pairs"],
        lhs_distance_a=samples["distance_a"],
        lhs_distance_b=samples["distance_b"],
        lhs_spacing=samples["spacing"],
        lhs_hit_a=samples["hit_a"],
        lhs_hit_b=samples["hit_b"],
    )


def plot_results(results: dict[str, object], field: str):
    """Plot displacement, cracks, sampled Eikonal spacing, and tensile stress."""

    if plt is None:
        raise RuntimeError("Matplotlib is required for plotting")
    valid = results["valid"]
    cracks = results["cracks"]
    original = results["original_position"]
    displacement = results["displacement"]
    modified = results["modified_position"]
    magnitude = results["displacement_magnitude"]
    spacing = results["crack_spacing"]
    stress = results["stress"]
    eikonal_samples = results["eikonal_samples"]
    figure, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    displacement_ax, cracks_ax, spacing_ax, stress_ax = axes.ravel()

    sample = valid.copy()
    sample[np.indices(valid.shape)[0] % 5 != 0] = False
    sample[:, np.arange(valid.shape[1]) % 5 != 0] = False
    arrows = displacement_ax.quiver(
        original[..., 0][sample],
        original[..., 1][sample],
        displacement[..., 0][sample],
        displacement[..., 1][sample],
        magnitude[sample],
    )
    displacement_ax.set_title("Original points and U,V")
    figure.colorbar(arrows, ax=displacement_ax, label="displacement magnitude")

    crack_mask = cracks > 0
    cracks_ax.scatter(
        modified[..., 0][valid],
        modified[..., 1][valid],
        c=magnitude[valid],
        s=0.25,
        cmap="viridis",
    )
    cracks_ax.scatter(
        modified[..., 0][crack_mask],
        modified[..., 1][crack_mask],
        c=cracks[crack_mask],
        s=3,
        cmap="tab10",
    )
    cracks_ax.set_title(f"Modified positions and {field} cracks")

    spacing_mask = np.isfinite(spacing)
    unresolved = valid & ~crack_mask & ~spacing_mask
    if np.any(unresolved):
        spacing_ax.scatter(
            modified[..., 0][unresolved],
            modified[..., 1][unresolved],
            color="0.75",
            s=0.5,
            label="unresolved material",
        )
    spacing_artist = spacing_ax.scatter(
        modified[..., 0][spacing_mask],
        modified[..., 1][spacing_mask],
        c=spacing[spacing_mask],
        s=1.2,
        cmap="turbo",
    )
    figure.colorbar(spacing_artist, ax=spacing_ax, label="crack spacing")
    spacing_ax.scatter(
        eikonal_samples["positions"][:, 0],
        eikonal_samples["positions"][:, 1],
        facecolors="none",
        edgecolors="black",
        linewidths=0.6,
        s=18,
        label="successful LHS samples",
    )
    spacing_ax.set_title(
        "LHS single-source Eikonal crack-spacing field "
        f"({len(eikonal_samples['grid_indices'])} samples)"
    )

    stress_artist = stress_ax.imshow(stress, origin="upper", cmap="inferno")
    crack_rows, crack_columns = np.nonzero(crack_mask)
    stress_ax.scatter(crack_columns, crack_rows, color="cyan", s=0.7, label="zero-stress crack")
    if results["youngs_modulus"] is None:
        stress_label = "normalized tensile stress"
    else:
        stress_label = f"tensile stress (E={results['youngs_modulus']:g})"
    figure.colorbar(stress_artist, ax=stress_ax, label=stress_label)
    stress_ax.set_title("Stress transfer: zero at cracks/openings")
    stress_ax.set_xlabel("sampled column")
    stress_ax.set_ylabel("sampled row")

    for ax in (displacement_ax, cracks_ax, spacing_ax):
        ax.set_aspect("equal")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
    return figure


def bundled_stage(name: str) -> Path:
    """Return a path to one of the repository's bundled ETH stages."""

    root = Path(__file__).resolve().parents[1]
    return (
        root
        / "test"
        / "TESTDATA (ETH Zurich)"
        / "Test 1 (concrete - medium scale)"
        / name
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dic", type=Path, help="current MAT stage (default: Medium-08)")
    parser.add_argument(
        "--reference", type=Path, help="reference MAT stage (default: Medium-02)"
    )
    parser.add_argument("--field", default="e1", help="tensile field (default: e1)")
    parser.add_argument("--stride", type=int, default=3, help="grid stride (default: 3)")
    parser.add_argument(
        "--percentile", type=float, default=92.0, help="crack percentile (default: 92)"
    )
    parser.add_argument(
        "--max-cracks", type=int, default=6, help="maximum crack regions (default: 6)"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="number of Latin-hypercube material samples (default: 128)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=7,
        help="Latin-hypercube random seed (default: 7)",
    )
    parser.add_argument(
        "--allow-same-side",
        action="store_true",
        help="allow the two nearest cracks to lie on the same side of the normal",
    )
    parser.add_argument(
        "--interpolation-neighbours",
        type=int,
        default=8,
        help="same-pair IDW neighbours used to populate the field (default: 8)",
    )
    parser.add_argument(
        "--youngs-modulus",
        type=float,
        help=(
            "Young's modulus used for sigma=E*max(strain,0); "
            "omit for normalized stress"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("normal_crack_spacing_results.npz"),
        help="stored point/Eikonal-field data (default: normal_crack_spacing_results.npz)",
    )
    parser.add_argument("--plot", type=Path, help="optional output image")
    parser.add_argument("--show", action="store_true", help="open the plot window")
    args = parser.parse_args()

    results = analyze(
        current_path=args.dic or bundled_stage("Medium-08.mat"),
        reference_path=args.reference or bundled_stage("Medium-02.mat"),
        field=args.field,
        stride=args.stride,
        percentile=args.percentile,
        max_cracks=args.max_cracks,
        youngs_modulus=args.youngs_modulus,
        sample_count=args.samples,
        random_seed=args.random_seed,
        require_bracketing=not args.allow_same_side,
        interpolation_neighbours=args.interpolation_neighbours,
    )
    save_results(args.output, results)
    print(f"saved {args.output.resolve()}")

    if args.plot is not None or args.show:
        if plt is None:
            parser.error("Matplotlib is not installed; omit --plot/--show or install it")
        figure = plot_results(results, args.field)
        if args.plot is not None:
            args.plot.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(args.plot, dpi=180)
            print(f"saved {args.plot.resolve()}")
        if args.show:
            plt.show()
        else:
            plt.close(figure)


if __name__ == "__main__":
    main()
