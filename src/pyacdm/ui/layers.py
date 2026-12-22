"""Cache fields, compute spacing and manage colour scales."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..cracks import extract_branches
from ..detection import detect_cracks
from ..families import (
    FamilyDef,
    branch_props,
    membership,
)
from ..overlays import (
    OVERLAY_BY_KEY,
    OVERLAYS,
    Affine,
    Overlay,
    auto_levels,
    image_affine_aois,
    read_image,
)
from ..spacing import CrackSpacing, spacing_of
from ..vic import (
    load_frame,
    read_variables,
)
from .shared import (
    FrameView,
    _cmap,
)


class OverlayControls:
    """Cache fields, compute spacing and manage colour scales."""

    # ------------------------------------------------------------------ overlay data
    def _cache_field(self, key: tuple[str, str], a: np.ndarray):
        self._fields[key] = a
        self._fields.move_to_end(key)
        while len(self._fields) > self.FIELD_CACHE:
            self._fields.popitem(last=False)

    def _field_of(self, path: Path, name: str, ref=None) -> np.ndarray | None:
        """A grid variable of a VIC file (cached; read again for older files). ``name``
        includes the AOI suffix; ``ref`` is that AOI (shape check, default AOI 1)."""
        key = (str(path), name)
        if key in self._fields:
            self._fields.move_to_end(key)
            return self._fields[key]
        ref = ref or (self.processor.ref if self.processor else None)
        a = read_variables(path, [name]).get(name)
        if a is None or ref is None or a.shape != ref.shape:
            return None
        a = np.asarray(a, np.float32)
        self._cache_field(key, a)
        return a

    def _bw_of(self, path: Path) -> list[np.ndarray]:
        """Detected crack pixels per AOI; recomputed (current parameters) for files no longer
        cached. The reference stage has no cracks."""
        p = self.processor
        out = []
        for ref in p.refs:
            if Path(path) == p.ref.path:
                out.append(np.zeros(ref.shape, bool))
                continue
            key = (str(path), "__bw__" + ref.suffix)
            if key in self._fields:
                self._fields.move_to_end(key)
                out.append(self._fields[key])
                continue
            frame = load_frame(path, ref, self.settings.dic.strain_field)
            bw = np.asarray(
                detect_cracks(
                    frame.e1, frame.gamma, frame.sigma, ref.holes, self.settings.detection
                ),
                bool,
            )
            self._cache_field(key, bw)
            out.append(bw)
        return out

    def _image_of(self, path: Path) -> tuple[np.ndarray, Affine, Path]:
        """Camera image of a VIC file and its placement on the map (cached)."""
        key = str(path)
        if key in self._images:
            self._images.move_to_end(key)
            return self._images[key]
        img_path = self._locator.find(path)
        if img_path is None:
            raise LookupError(
                f"no camera image found for {path.name} - set the 'Camera images' folder"
            )
        img = read_image(img_path)
        items = []
        for r in self.processor.refs:  # fitted on the points of all AOIs
            s = r.suffix
            d = read_variables(path, ["u" + s, "v" + s, "sigma" + s])
            u, v, sg = (d.get(k + s) for k in ("u", "v", "sigma"))
            if u is None or v is None or u.shape != r.shape or v.shape != r.shape:
                u = v = sg = None
            items.append((r, u, v, sg))
        aff = image_affine_aois(items)
        if aff is None:
            raise ValueError("cannot place the image (too few valid DIC points)")
        out = (img, aff, img_path)
        self._images[key] = out
        while len(self._images) > self.IMAGE_CACHE:
            self._images.popitem(last=False)
        return out

    # ------------------------------------------------------------------ crack spacing
    def _sync_spacing_families(self):
        """Crack selection of the spacing overlay: 'all cracks' + the enabled families
        (kept by name); shown only with a spacing overlay."""
        cb = self.sp_cracks
        cb.setVisible(self._overlay().kind == "spacing")
        names = [f.name for f in self.settings.families if f.enabled]
        have = [cb.itemData(i) for i in range(1, cb.count())]
        if names == have:
            return
        cur = cb.currentData()
        cb.blockSignals(True)
        cb.clear()
        cb.addItem("all cracks", "")
        for nm in names:
            cb.addItem(f"family: {nm}", nm)
        cb.setCurrentIndex(max(0, cb.findData(cur)))
        cb.blockSignals(False)

    def _spacing_family(self) -> FamilyDef | None:
        name = self.sp_cracks.currentData() or ""
        if not name:
            return None
        return next((f for f in self.settings.families if f.enabled and f.name == name), None)

    def _spacing_key(self, path: Path) -> tuple:
        f = self._spacing_family()
        rule = (
            None
            if f is None
            else (f.incl_min, f.incl_max, f.len_min, f.len_max, tuple(f.area) if f.area else None)
        )
        return str(path), rule

    def _spacing_of(self, path: Path) -> tuple[list[CrackSpacing], list[int]]:
        """Crack spacing of a file, per AOI (cached), and the number of the first branch of
        each AOI. The branches are extracted again from the crack pixels (same numbering as
        on the map); with a family selected only its cracks are used."""
        key = self._spacing_key(path)
        if key in self._spacings:
            self._spacings.move_to_end(key)
            return self._spacings[key]
        fam = self._spacing_family()
        out, offs, n0 = [], [], 0
        for ref, bw in zip(self.processor.refs, self._bw_of(path)):
            br, nd = extract_branches(bw, ref)
            select = None
            if fam is not None:
                select = np.nonzero(membership(branch_props(br), [fam])[:, 0])[0]
            out.append(
                spacing_of(
                    ref,
                    branches=br,
                    nodes=nd,
                    select=select,
                    neighbours=self.settings.spacing.neighbours,
                    min_angle=self.settings.spacing.min_angle,
                )
            )
            offs.append(n0)
            n0 += len(br)
        self._spacings[key] = (out, offs)
        while len(self._spacings) > self.SPACING_CACHE:
            self._spacings.popitem(last=False)
        return out, offs

    def _draw_spacing(self, ov: Overlay, fv: FrameView | None, base, vs: str) -> tuple[str, bool]:
        if fv is None:
            self._draw_aoi()
            return f"{ov.label}: no file processed yet", False
        fam = self._spacing_family()
        fam_txt = f", cracks of family '{fam.name}'" if fam is not None else ""
        t0 = time.perf_counter()
        cached = self._spacing_key(fv.path) in self._spacings
        sps, _ = self._spacing_of(fv.path)
        attr = "spacing" if ov.key == "spacing" else "nearest"
        refs = self.processor.refs
        imgs = [
            np.where(np.isfinite(r.X), getattr(sp, attr), np.nan).astype(np.float32)
            for r, sp in zip(refs, sps)
        ]
        if base is not None:
            old, _ = self._spacing_of(base[0])
            imgs = [a - getattr(o, attr) for a, o in zip(imgs, old)]
        dt = time.perf_counter() - t0
        n_cr = sum(sp.n_cracks for sp in sps)
        vals = np.concatenate([i.ravel() for i in imgs])
        if not np.isfinite(vals).any():
            self._draw_aoi()
            why = (
                "not defined in both files"
                if base is not None
                else "fewer than two cracks"
                if n_cr < 2
                else "no point between two cracks"
            )
            return f"{ov.label} of {fv.name}{vs}{fam_txt}: {why}", False
        diff = base is not None
        lv = self._overlay_levels(ov, vals, diff)
        self._show_grids(imgs, lv)
        self._use_bar(ov, lv, diff)
        s = np.concatenate([sp.spacing[np.isfinite(sp.spacing)] for sp in sps])
        stat = ""
        if s.size:
            p5, med, p95 = np.percentile(s, [5, 50, 95])
            stat = f", spacing median {med:.1f} mm (5-95 %: {p5:.1f}-{p95:.1f} mm)"
        took = "" if cached else f", {1000 * dt:.0f} ms"
        return (
            f"{ov.label} of {fv.name}{vs}{fam_txt}: {n_cr} cracks{stat}{took}. "
            f"Hover a point for its two shortest paths."
        ), True

    # ------------------------------------------------------------------ colour bars
    def _overlay(self) -> Overlay:
        return OVERLAY_BY_KEY.get(self.bg_mode.currentData(), OVERLAYS[0])

    def _overlay_changed(self, *_):
        self.qs.setValue("overlay", self.bg_mode.currentData())
        self.qs.setValue("overlay_diff", self.diff_mode.currentData())
        self.diff_mode.setEnabled(self._overlay().kind != "aoi")
        self._sp_cell = None
        self._redraw_map()

    def _lock_toggled(self, on: bool):
        if on:
            self._w_levels = tuple(self.cbar.levels())
            if 3 in self._bars_shown:
                self._cam_levels = tuple(self.cam_cbar.levels())
            if self._bg_key and 2 in self._bars_shown:
                self._bg_levels[self._bg_key] = tuple(self.bg_cbar.levels())
        else:
            self._w_levels = None
            self._cam_levels = None
            self._bg_levels.clear()
            self._redraw_map()

    def _fix_scales(self):
        if not self.lock_cb.isChecked():
            self.lock_cb.blockSignals(True)
            self.lock_cb.setChecked(True)
            self.lock_cb.blockSignals(False)

    def _width_bar_dragged(self, bar):
        """The user moved the crack-width colour bar: keep that range and recolour."""
        self._w_levels = tuple(bar.levels())
        self._fix_scales()
        self._draw_cracks()

    def _bg_bar_dragged(self, bar):
        """The user moved the overlay colour bar (it has already re-levelled the image)."""
        if self._bg_key:
            self._bg_levels[self._bg_key] = tuple(bar.levels())
            self._fix_scales()

    def _bar_key(self, ov: Overlay, diff: bool) -> str:
        """Colour bar identity: values and differences keep separate ranges and maps."""
        return ov.key + (":diff" if diff else "")

    def _overlay_levels(
        self, ov: Overlay, values: np.ndarray, diff: bool = False
    ) -> tuple[float, float]:
        key = self._bar_key(ov, diff)
        if self.lock_cb.isChecked() and key in self._bg_levels:
            return self._bg_levels[key]
        lv = auto_levels(values, "diff" if diff else ov.key, ov.rounding)
        if self.lock_cb.isChecked():
            self._bg_levels[key] = lv
        return lv

    def _use_bar(self, ov: Overlay, levels: tuple[float, float], diff: bool = False):
        """Put the overlay's colour map, label and levels on the overlay colour bar (and
        thereby on the background image)."""
        key = self._bar_key(ov, diff)
        if self._bg_key != key:
            if self._bg_key:
                self._bg_cmaps[self._bg_key] = self.bg_cbar.colorMap()
            cmap = self._bg_cmaps.get(key) or _cmap("CET-D1" if diff else ov.cmap)
            self.bg_cbar.getAxis("left").setLabel(("Δ " if diff else "") + ov.unit)
            self.bg_cbar.rounding = ov.rounding
            self._bg_key = key
        else:
            cmap = self.bg_cbar.colorMap()  # keep a map picked with a right-click
        self.bg_cbar.setColorMap(cmap)
        self.bg_cbar.setLevels(levels)
