"""Container and workflows for 2D floor-plan and DIC data."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


Comparison = Literal["above", "below", "absolute"]
GraphStrategy = Literal["grid", "knn"]


@dataclass
class Data2D(MutableMapping[str, Any]):
    """Dictionary-like holder for 2D analysis data.

    Floor-plan workflows use ``plan`` or ``raster``. DIC workflows use a 2D
    measurement field plus coordinate arrays and retain the original array
    indices so graph topology can follow the measurement lattice.
    """

    data: dict[str, Any] = field(default_factory=dict)
    plan: np.ndarray | None = None
    results: dict[str, Any] = field(default_factory=dict)
    columns: list[str] | None = None

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value

    def __delitem__(self, key: str) -> None:
        del self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    @classmethod
    def from_dic(
        cls,
        source: Mapping[str, Any] | Path | str,
        field: str = "eyy",
        *,
        coordinates: tuple[str, str] | None = ("X", "Y"),
        valid_mask: ArrayLike | None = None,
        mask_invalid_coordinates: bool = True,
    ) -> "Data2D":
        """Create a container from a ``loadmat`` mapping or a MAT-file path."""
        instance = cls()
        instance.import_dic(
            source,
            field=field,
            coordinates=coordinates,
            valid_mask=valid_mask,
            mask_invalid_coordinates=mask_invalid_coordinates,
        )
        return instance

    def import_dic(
        self,
        source: Mapping[str, Any] | Path | str,
        field: str = "eyy",
        *,
        coordinates: tuple[str, str] | None = ("X", "Y"),
        valid_mask: ArrayLike | None = None,
        mask_invalid_coordinates: bool = True,
    ) -> None:
        """Import gridded digital image correlation data.

        ``source`` may be the dictionary returned by ``scipy.io.loadmat`` or a
        path to a MAT file. All 2D arrays matching the selected field's shape
        are retained. If physical coordinates are unavailable, pass
        ``coordinates=None`` to use column/row pixel coordinates.

        The ETH data in ``notebooks/test.ipynb`` encodes invalid locations as
        dominant constant values in ``X`` and ``Y``. Those locations are
        detected automatically without treating the repeated rows/columns of
        ordinary pixel-coordinate grids as invalid.
        """
        values = self._load_dic_source(source)
        if field not in values:
            raise KeyError(f"DIC field {field!r} was not found.")

        field_array = np.asarray(values[field])
        if field_array.ndim != 2:
            raise ValueError(
                f"DIC field {field!r} must be a 2D array; got {field_array.shape}."
            )
        shape = field_array.shape
        dic_fields = {
            name: np.asarray(value)
            for name, value in values.items()
            if not name.startswith("__") and np.asarray(value).shape == shape
        }

        if coordinates is None:
            row_indices, column_indices = np.indices(shape, dtype=float)
            coordinate_arrays = (column_indices, row_indices)
            coordinate_names: tuple[str, str] | None = None
        else:
            if len(coordinates) != 2:
                raise ValueError("coordinates must contain exactly two field names.")
            missing = [name for name in coordinates if name not in dic_fields]
            if missing:
                raise KeyError(f"DIC coordinate field(s) not found: {missing}.")
            coordinate_arrays = tuple(np.asarray(dic_fields[name]) for name in coordinates)
            coordinate_names = coordinates

        valid = np.isfinite(field_array)
        for coordinate_array in coordinate_arrays:
            valid &= np.isfinite(coordinate_array)

        if mask_invalid_coordinates and coordinates is not None:
            for coordinate_array in coordinate_arrays:
                dominant = self._dominant_invalid_value(coordinate_array)
                if dominant is not None:
                    valid &= coordinate_array != dominant

        if valid_mask is not None:
            supplied_mask = np.asarray(valid_mask, dtype=bool)
            if supplied_mask.shape != shape:
                raise ValueError(
                    f"valid_mask must have shape {shape}; got {supplied_mask.shape}."
                )
            valid &= supplied_mask

        self.data.update(dic_fields)
        self.data["data_type"] = "dic"
        self.data["dic_fields"] = tuple(dic_fields)
        self.data["dic_field"] = field
        self.data["dic_coordinate_names"] = coordinate_names
        self.data["dic_coordinates"] = np.stack(coordinate_arrays, axis=-1)
        self.data["dic_valid_mask"] = valid

    @staticmethod
    def _load_dic_source(
        source: Mapping[str, Any] | Path | str,
    ) -> Mapping[str, Any]:
        if isinstance(source, Mapping):
            return source
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            from scipy.io import loadmat
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError(
                "Reading a MAT file requires SciPy. Pass an existing loadmat "
                "dictionary if SciPy is unavailable."
            ) from error
        return loadmat(path)

    @staticmethod
    def _dominant_invalid_value(
        array: NDArray[Any], minimum_fraction: float = 0.05
    ) -> float | None:
        finite_values = np.asarray(array)[np.isfinite(array)]
        if not len(finite_values):
            return None
        unique_values, counts = np.unique(finite_values, return_counts=True)
        dominant_index = int(np.argmax(counts))
        # A regular meshgrid repeats an x or y value once per row/column. Only
        # classify a value as an invalid-data sentinel when it substantially
        # exceeds that normal repetition as well as the fractional threshold.
        if counts[dominant_index] <= max(array.shape):
            return None
        if counts[dominant_index] / len(finite_values) < minimum_fraction:
            return None
        return unique_values[dominant_index]

    def dic_mask(
        self,
        threshold: float,
        field: str | None = None,
        *,
        comparison: Comparison = "above",
        valid_only: bool = True,
    ) -> NDArray[np.bool_]:
        """Return a threshold mask for a DIC field."""
        field_name, values = self._get_dic_field(field)
        if comparison == "above":
            selected = values > threshold
        elif comparison == "below":
            selected = values < threshold
        elif comparison == "absolute":
            selected = np.abs(values) > threshold
        else:
            raise ValueError("comparison must be 'above', 'below', or 'absolute'.")

        selected &= np.isfinite(values)
        if valid_only:
            selected &= self.data["dic_valid_mask"]
        self.results["dic_mask"] = selected
        self.results["dic_selection"] = {
            "field": field_name,
            "threshold": float(threshold),
            "comparison": comparison,
        }
        return selected

    def build_dic_grid(
        self,
        threshold: float = 5e-3,
        field: str | None = None,
        *,
        comparison: Comparison = "above",
    ) -> NDArray[np.float64]:
        """Select DIC cells and expose them as graph-ready physical points."""
        field_name, values = self._get_dic_field(field)
        selected = self.dic_mask(
            threshold, field_name, comparison=comparison, valid_only=True
        )
        indices = np.argwhere(selected).astype(np.int64)
        points = np.asarray(self.data["dic_coordinates"][selected], dtype=float)

        self.results["grid_bounds"] = points
        self.results["grid_indices"] = indices
        self.results["grid_values"] = np.asarray(values[selected])
        self.results["grid_confidence"] = np.asarray(values[selected])
        return points

    def _get_dic_field(
        self, field: str | None
    ) -> tuple[str, NDArray[np.generic]]:
        if self.data.get("data_type") != "dic":
            raise RuntimeError("No DIC data has been imported.")
        field_name = self.data["dic_field"] if field is None else field
        if field_name not in self.data.get("dic_fields", ()):
            raise KeyError(f"DIC field {field_name!r} was not imported.")
        return field_name, np.asarray(self.data[field_name])

    def import_image(
        self,
        filepath: Path | str,
        pagewidth: float = 21,
        crop_extents: list[float] | None = None,
        res: float = 50,
        thr: float = 0.7,
    ) -> None:
        """Import a black-and-white floor-plan image."""
        try:
            from .import_image import import_img
        except ImportError:  # pragma: no cover - direct script usage
            from import_image import import_img

        if crop_extents is None:
            crop_extents = [0, 1, 0, 1]
        raster = import_img(filepath, pagewidth, crop_extents, res, thr)
        self.data["raster"] = raster
        self.data["raster_res"] = res
        self.data["data_type"] = "floor_plan"

    def view_plan(self, dark: bool = False, **kwargs: Any) -> Any:
        """Plot the imported floor plan or the selected DIC field."""
        if self.data.get("data_type") == "dic":
            return self.view_dic(dark=dark, **kwargs)
        from utils.visualize_2d import view_baseplan

        if "raster" in self.data:
            return view_baseplan(
                self.data["raster"],
                dark,
                raster=True,
                res=self.data["raster_res"],
                **kwargs,
            )
        return view_baseplan(self.data.get("plan", self.plan), dark, **kwargs)

    def view_dic(
        self,
        field: str | None = None,
        *,
        threshold: float | None = None,
        comparison: Comparison = "above",
        dark: bool = False,
        ax: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Plot a DIC field in physical coordinates and optionally mask it."""
        import matplotlib.pyplot as plt

        field_name, values = self._get_dic_field(field)
        plot_values = values.astype(float, copy=True)
        plot_values[~self.data["dic_valid_mask"]] = np.nan
        if threshold is not None:
            selected = self.dic_mask(
                threshold, field_name, comparison=comparison, valid_only=True
            )
            plot_values[~selected] = np.nan

        if ax is None:
            _, ax = plt.subplots()
        if dark:
            ax.set_facecolor("black")
        coordinates = self.data["dic_coordinates"]
        artist = ax.pcolormesh(
            coordinates[..., 0],
            coordinates[..., 1],
            plot_values,
            shading="auto",
            **kwargs,
        )
        ax.set_aspect("equal")
        ax.set_xlabel(self.data["dic_coordinate_names"][0] if self.data["dic_coordinate_names"] else "column")
        ax.set_ylabel(self.data["dic_coordinate_names"][1] if self.data["dic_coordinate_names"] else "row")
        ax.set_title(field_name)
        return ax, artist

    def view_areas(
        self,
        grid: ArrayLike | None = None,
        show_grid: bool = False,
        dark: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot floor-plan areas, or selected DIC points for DIC data."""
        points = self.get_grid(grid)
        if self.data.get("data_type") == "dic":
            import matplotlib.pyplot as plt

            ax = kwargs.pop("ax", None)
            if ax is None:
                _, ax = plt.subplots()
            if dark:
                ax.set_facecolor("black")
            values = self.results.get("grid_values")
            artist = ax.scatter(points[:, 0], points[:, 1], c=values, **kwargs)
            ax.set_aspect("equal")
            return ax, artist

        from utils.visualize_2d import view_areas

        if "raster" in self.data:
            return view_areas(
                self.data["raster"],
                points,
                dark,
                show_grid,
                raster=True,
                res=self.data["raster_res"],
                **kwargs,
            )
        return view_areas(
            self.data.get("plan", self.plan), points, dark, show_grid, **kwargs
        )

    def detect_boundaries(
        self,
        return_dense: bool = False,
        res: float = 0.5,
        *,
        threshold: float = 5e-3,
        field: str | None = None,
        comparison: Comparison = "above",
    ) -> NDArray[np.float64]:
        """Create analysis points for the currently loaded 2D data.

        For DIC data this selects high-strain cells. Floor plans retain the
        original boundary-detection workflow.
        """
        if self.data.get("data_type") == "dic":
            return self.build_dic_grid(threshold, field, comparison=comparison)

        if "raster" in self.data:
            from .detect_boundaries_fmm import densify_grid, fmm_edges, identify_noninf

            raster = np.asarray(self.data["raster"], dtype=int)
            minima = raster.min(axis=0)
            shifted = raster - minima
            shape = tuple((shifted.max(axis=0) + 1).astype(int))
            raster_image = np.zeros(shape, dtype=bool)
            raster_image[shifted[:, 0], shifted[:, 1]] = True
            travel_data = fmm_edges(raster_image)
            grid, grid_value = identify_noninf(
                travel_data, self.data["raster_res"], res
            )
        else:
            from .detect_boundaries_2d import densify_grid, identify_noninf

            plan = self.data.get("plan", self.plan)
            if plan is None:
                raise RuntimeError("No floor plan or DIC data has been imported.")
            grid, grid_value = identify_noninf(plan, res)

        self.results["grid_bounds"] = grid
        self.results["grid_confidence"] = grid_value
        if return_dense:
            self.results["grid_dense"] = densify_grid(grid)
        return np.asarray(grid)

    def get_grid(self, grid: ArrayLike | None = None) -> NDArray[np.float64]:
        if grid is not None:
            points = np.asarray(grid, dtype=float)
        else:
            points = self.results.get("grid_dense")
            if points is None:
                points = self.results.get("grid_bounds")
        if points is None:
            raise RuntimeError(
                "No grid found. Run build_dic_grid or detect_boundaries first."
            )
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"grid must have shape [N, 2]; got {points.shape}.")
        return points

    def get_graph(
        self,
        grid: ArrayLike | None = None,
        *,
        strategy: GraphStrategy | None = None,
        k: int = 4,
        connectivity: int = 8,
        max_distance: float | None = None,
    ) -> NDArray[np.int64]:
        """Build and store a graph for the current grid.

        Thresholded DIC grids default to lattice connectivity. Other point sets
        use a bidirectional k-nearest-neighbour graph.
        """
        from .graph_2d import grid_graph, knn_graph

        use_dic_grid = grid is None and "dic_mask" in self.results
        points = self.get_grid(grid)
        selected_strategy = strategy or ("grid" if use_dic_grid else "knn")
        if selected_strategy == "grid":
            if not use_dic_grid:
                raise ValueError(
                    "The grid strategy requires a DIC mask from build_dic_grid."
                )
            indices, edges = grid_graph(
                self.results["dic_mask"], connectivity=connectivity
            )
            if not np.array_equal(indices, self.results["grid_indices"]):
                raise RuntimeError("DIC node ordering no longer matches the selected mask.")
        elif selected_strategy == "knn":
            edges = knn_graph(points, k=k, max_distance=max_distance)
        else:
            raise ValueError("strategy must be either 'grid' or 'knn'.")

        self.results["graph"] = {
            "nodes": points,
            "edges": edges,
            "strategy": selected_strategy,
        }
        return edges

    def graph_centrality(
        self,
        metric: str = "degree",
        *,
        scale: str = "linear",
        percentile: float = 95,
    ) -> NDArray[np.float64]:
        """Calculate and store a centrality metric for the current graph."""
        from .graph_2d import centrality

        graph = self.results.get("graph")
        if graph is None:
            self.get_graph()
            graph = self.results["graph"]
        values = centrality(
            graph["nodes"],
            graph["edges"],
            metric=metric,
            scale=scale,
            percentile=percentile,
        )
        self.results.setdefault("centrality", {})[metric] = values
        return values

    def visibility(
        self,
        dist_max: float,
        N: int,
        origin: np.ndarray,
        segments: np.ndarray | None = None,
        FOV: float | None = None,
        view_dir: float | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run a single-point floor-plan visibility workflow."""
        from .calculate_2d_sp import single_point

        segments_arr = self._segments_or_default(segments)
        result = single_point(
            dist_max,
            N,
            origin,
            segments_arr,
            FOV=FOV,
            view_dir=view_dir,
            **kwargs,
        )
        self._store_result(
            workflow="single_point",
            result=result,
            dist_max=dist_max,
            N=N,
            FOV=FOV,
            method=kwargs.get("method", "segments_angle"),
        )
        return result

    def visibility_batch(
        self,
        dist_max: float,
        N: int,
        origins: np.ndarray,
        segments: np.ndarray | None = None,
        FOV: float | None = None,
        view_dir: float | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run the batched floor-plan visibility workflow."""
        from .calculate_2d_sp import area_array

        origins_array = np.asarray(origins, dtype=float)
        segments_arr = self._segments_or_default(segments)
        result = area_array(
            dist_max,
            N,
            origins_array,
            segments_arr,
            FOV=FOV,
            view_dir=view_dir,
            **kwargs,
        )
        self.results["area"] = {
            "X": origins_array[:, 0],
            "Y": origins_array[:, 1],
            "result": result,
            "dist_max": dist_max,
            "N": N,
            "FOV": FOV,
            "method": kwargs.get("method", "corner"),
        }
        return result

    def calculate_boundary(
        self,
        dist_max: float,
        N: int,
        boundary_segments: np.ndarray,
        segments: np.ndarray | None = None,
        FOV: float | None = None,
        view_dir: float | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run the boundary-sampling floor-plan visibility workflow."""
        from .calculate_2d_sp import boundary

        scene_segments = self._segments_or_default(segments)
        result = boundary(
            dist_max,
            N,
            boundary_segments,
            segments=scene_segments,
            FOV=FOV,
            view_dir=view_dir,
            **kwargs,
        )
        self._store_result(
            workflow="boundary",
            result=result,
            dist_max=dist_max,
            N=N,
            FOV=FOV,
            method=kwargs.get("method", "segments_angle"),
        )
        return result

    def _segments_or_default(self, segments: np.ndarray | None) -> np.ndarray:
        if segments is not None:
            return np.asarray(segments, dtype=float)
        plan = self.data.get("plan", self.plan)
        if plan is None:
            raise ValueError("No segments were provided or imported.")
        return np.asarray(plan, dtype=float)

    def _store_result(self, *, workflow: str, result: Any, **metadata: Any) -> None:
        record = {"workflow": workflow, "result": result, **metadata}
        self.results.setdefault("workflows", []).append(record)
        self.data["last_result"] = record

    area_array = visibility_batch
    boundary = calculate_boundary
