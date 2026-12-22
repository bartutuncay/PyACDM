"""Render backgrounds, crack geometry and hover details."""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsPathItem,
)

from ..cracks import join_lines
from ..overlays import (
    Overlay,
    _inverse,
    field_name,
    image_difference,
    warp_image,
)
from .shared import (
    AOI_LUT,
    MASK_DIFF_LUT,
    MASK_LUT,
    RED,
    FrameView,
    _qtransform,
)


class MapDrawing:
    """Render backgrounds, crack geometry and hover details."""

    # ------------------------------------------------------------------ map
    def _redraw_map(self, *_):
        try:
            self._draw_map()
        except Exception:  # noqa: BLE001
            self.log("Display error:\n" + traceback.format_exc(limit=3))

    def _current_view(self) -> FrameView | None:
        if self.history and self.current is not None:
            return self.history[self.current]
        return None

    def _draw_map(self):
        if self.processor is None:
            return
        if not np.isfinite(self.processor.ref.X).any():
            return
        ov = self._overlay()
        self._sync_spacing_families()
        try:
            note, bar = self._draw_background(ov, self._current_view())
        except Exception as exc:  # noqa: BLE001 - e.g. image missing: fall back to the AOI
            self._draw_aoi()
            note, bar = f"<span style='color:{RED}'>{ov.label}: {exc}</span>", False
        note += self._draw_under(ov, self._current_view())
        self.overlay_lbl.setText(note)
        self._show_bar(self.bg_cbar, 2, bar)
        self._draw_cracks()
        self._draw_panel(self._current_view())

    def _show_grids(self, images: list[np.ndarray], levels, lut=None):
        """One image per AOI on its own grid (lut: fixed look-up table instead of the bar's)."""
        for k, b in enumerate(self.bgs):
            if k < len(images):
                b.setVisible(True)
                b.setImage(images[k], levels=levels, autoLevels=False)
                if lut is not None:
                    b.setLookupTable(lut)
                b.setTransform(self._grid_trs[k])
            else:
                b.setVisible(False)

    def _draw_aoi(self, mask_bws: list[np.ndarray] | None = None):
        imgs = []
        for k, ref in enumerate(self.processor.refs):
            valid = np.isfinite(ref.X).astype(np.uint8)
            if mask_bws is not None:
                valid[mask_bws[k] & (valid > 0)] = 2
            imgs.append(valid)
        if mask_bws is not None:
            self._show_grids(imgs, (0, 2), MASK_LUT)
        else:
            self._show_grids(imgs, (0, 1), AOI_LUT)

    def _base(self, fv: FrameView | None) -> tuple[Path, str] | None:
        """The stage to subtract in difference mode: (path, description), or None."""
        mode = self.diff_mode.currentData()
        if mode == "value" or fv is None:
            return None
        ref = self.processor.ref.path
        if mode == "previous" and self.current:
            prev = self.history[self.current - 1]
            return prev.path, prev.name
        return ref, f"{ref.name} (reference)"

    def _draw_background(self, ov: Overlay, fv: FrameView | None) -> tuple[str, bool]:
        """Draw the overlay. Returns (note for the label under the toolbar, show colour bar)."""
        ref = self.processor.ref
        src = fv.path if fv is not None else ref.path
        src_txt = "" if fv is not None else " (reference stage)"
        base = self._base(fv) if ov.kind != "aoi" else None
        diff = base is not None
        vs = f" − {base[1]}" if diff else ""
        if diff and self.diff_mode.currentData() == "previous" and not self.current:
            vs += " (first file: compared with the reference)"
        if ov.kind != "aoi" and self.diff_mode.currentData() != "value" and fv is None:
            src_txt += " (no file processed yet: no difference)"
        if ov.kind == "aoi":
            self._draw_aoi()
            return "", False
        if ov.kind == "spacing":
            return self._draw_spacing(ov, fv, base, vs)
        if ov.kind == "mask":
            if fv is None:
                self._draw_aoi()
                return "Detected crack pixels: no file processed yet", False
            bw = self._bw_of(fv.path)
            if not diff:
                self._draw_aoi(bw)
                return "Detected crack pixels (red)", False
            old = self._bw_of(base[0])
            imgs = []
            for k, r in enumerate(self.processor.refs):
                img = np.isfinite(r.X).astype(np.uint8)
                inside = img > 0
                img[inside & bw[k] & old[k]] = 2
                img[inside & bw[k] & ~old[k]] = 3
                img[inside & ~bw[k] & old[k]] = 4
                imgs.append(img)
            self._show_grids(imgs, (0, 4), MASK_DIFF_LUT)
            n_new = sum(int((i == 3).sum()) for i in imgs)
            n_gone = sum(int((i == 4).sum()) for i in imgs)
            return (
                f"Crack pixels of {fv.name}{vs}: <span style='color:#dc0000'>new "
                f"({n_new})</span>, <span style='color:#f0aaaa'>unchanged</span>, "
                f"<span style='color:#285adc'>gone ({n_gone})</span>"
            ), False
        if ov.kind == "field":
            name = field_name(ov.key, ref.datatype, self.settings.dic.strain_field)
            if name is None:
                raise LookupError(f"not available for {ref.datatype} data")
            imgs = []
            for r in self.processor.refs:  # every AOI on its own grid
                nm = name + r.suffix
                a = self._field_of(src, nm, r)
                if a is None:
                    raise LookupError(f"'{nm}' not found in {src.name}")
                if diff:
                    b = self._field_of(base[0], nm, r)
                    if b is None:
                        raise LookupError(f"'{nm}' not found in {base[0].name}")
                    if ov.key == "sigma":
                        a = np.where((a < 0) | (b < 0), np.nan, a)
                    a = a - b
                img = np.where(np.isfinite(r.X), a * ov.scale, np.nan).astype(np.float32)
                if ov.key == "sigma" and not diff:
                    img[a < 0] = np.nan  # -1: no correlation
                imgs.append(img)
            lv = self._overlay_levels(ov, np.concatenate([i.ravel() for i in imgs]), diff)
            self._show_grids(imgs, lv)
            self._use_bar(ov, lv, diff)
            return f"{ov.label} ('{name}') of {src.name}{src_txt}{vs}", True
        # camera image
        img, aff, img_path = self._image_of(src)
        if diff:
            base_img = self._image_of(base[0])[2].name
            vs = vs.replace(base[1], base_img + (" (reference)" if base[0] == ref.path else ""))
            key = (str(src), str(base[0]))
            if key in self._diffs:
                self._diffs.move_to_end(key)
                img = self._diffs[key]
            else:
                old, old_aff, _ = self._image_of(base[0])
                img = image_difference(img, warp_image(old, old_aff, aff, img.shape))
                self._diffs[key] = img
                while len(self._diffs) > 2:
                    self._diffs.popitem(last=False)
        lv = self._overlay_levels(ov, img, diff)
        self._show_grids([img], lv)  # one camera image covers all AOIs
        self.bg.setTransform(_qtransform(aff))
        self._use_bar(ov, lv, diff)
        px = abs(aff.m11 * aff.m22 - aff.m12 * aff.m21) ** 0.5  # pixel size [mm]
        warn = ""
        if aff.rms > 3 * px:
            warn = f" <span style='color:{RED}'>(poor fit, the image may be misaligned)</span>"
        what = (
            f"Brightness change {img_path.name}{vs}, aligned on the specimen"
            if diff
            else f"Camera image {img_path.name}{src_txt}"
        )
        return (
            f"{what}, {img.shape[1]} x {img.shape[0]} px, placement residual {aff.rms:.3f} mm{warn}"
        ), True

    def _branch_colors(self, fv: FrameView) -> list[str]:
        """Colour of each branch: its (first) crack family, or black."""
        n = fv.n_branches
        if not self.fam_colors.isChecked() or not self.settings.families:
            return ["#000000"] * n
        M = self._members(fv)
        out = []
        for i in range(n):
            js = np.nonzero(M[i])[0]
            out.append(self.settings.families[js[0]].color if len(js) else "#000000")
        return out

    def _band_scale(self, fv: FrameView) -> float:
        """Band width / crack width. ACDM-RT: 60, 30 once w max reaches its threshold."""
        f = self.band_spin.value()
        if f > 0:
            return f
        return 30.0 if (np.isfinite(fv.wmax) and fv.wmax >= self.wmax_thr.value()) else 60.0

    def _draw_cracks(self):
        fv = self._current_view()
        if self.processor is None:
            return
        colors = self._branch_colors(fv) if fv is not None else []
        lw = self.linew_spin.value()
        # crack pattern, one line item per colour
        groups: dict[str, list] = {}
        if fv is not None and fv.n_branches and self.show_lines.isChecked():
            for (x, y), c in zip(fv.lines, colors):
                groups.setdefault(c, []).append((x, y))
        black = groups.pop("#000000", [])
        bx, by = join_lines(black)
        if fv is not None and fv.n_branches and self.show_lines.isChecked():
            bx, by = np.r_[bx, fv.node_lx], np.r_[by, fv.node_ly]
        self.lines.setPen(pg.mkPen("k", width=lw))
        self.lines.setData(bx, by)
        for c in list(self._line_items):
            if c not in groups:
                self.map.removeItem(self._line_items.pop(c))
        for c, ls in groups.items():
            it = self._line_items.get(c)
            if it is None:
                it = pg.PlotDataItem(connect="finite")
                it.setZValue(5)
                self.map.addItem(it)
                self._line_items[c] = it
            it.setPen(pg.mkPen(c, width=lw))
            it.setData(*join_lines(ls))
        vec = self.kin_style.currentData() == "vectors"
        self._draw_bands(fv if not vec else None, colors)
        self._draw_vectors(fv if vec else None)
        self._hide_hover()

        show_w = self.show_pts.isChecked()
        self._show_bar(self.cbar, 1, show_w)
        if fv is None or fv.n_branches == 0:
            self.points.setData([])
            self.maxpt.setData([])
            if show_w and not (self.lock_cb.isChecked() and self._w_levels):
                self.cbar.setLevels((0, max(self.wmax_thr.value(), 1e-3)))
            return
        ok = np.isfinite(fv.w) & np.isfinite(fv.X) & np.isfinite(fv.Y) & self._shown(fv.w)
        if show_w:
            w = fv.w[ok]
            if self.lock_cb.isChecked() and self._w_levels:
                lo, hi = self._w_levels
            else:
                lo, hi = 0.0, max(self.wmax_thr.value(), float(np.max(w)) if w.size else 0.0, 1e-3)
                if self.lock_cb.isChecked():
                    self._w_levels = (lo, hi)
            self.cbar.setLevels((lo, hi))
            if w.size:
                # same colour map and range as the bar (the bar may have been changed by the user)
                frac = np.clip((w - lo) / max(hi - lo, 1e-12), 0, 1)
                self.points.setData(
                    fv.X[ok],
                    fv.Y[ok],
                    brush=self.cbar.colorMap().map(frac, mode="qcolor"),
                    size=4 + 8 * frac,
                )
            else:
                self.points.setData([])
        else:
            self.points.setData([])
        if self.show_max.isChecked() and fv.max_xy and all(np.isfinite(fv.max_xy)):
            self.maxpt.setData([fv.max_xy[0]], [fv.max_xy[1]])
        else:
            self.maxpt.setData([])

    def _shown(self, w: np.ndarray) -> np.ndarray:
        """Crack widths drawn (min. width; 'off': all finite, also negative)."""
        with np.errstate(invalid="ignore"):
            if self.minw_spin.value() > self.minw_spin.minimum():
                return np.isfinite(w) & (w > self.minw_spin.value())
            return np.isfinite(w)

    def _kin_points(self, fv: FrameView) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ACDM ``Tab3_updatekinematicplot``: every crack point moved by scale x its crack
        displacement (opening across, sliding along the crack; 'sliding only' is drawn
        across the crack, as ACDM). Returns the moved points and which points are shown."""
        f = self.vec_spin.value()
        w = fv.w.astype(float)
        sl = np.nan_to_num(fv.slip.astype(float), nan=0.0)
        ok = self._shown(w) & np.isfinite(fv.X) & np.isfinite(fv.nx)
        wv = np.nan_to_num(w, nan=0.0)
        tx, ty = fv.ny.astype(float), -fv.nx.astype(float)  # along the crack
        comp = self.kin_comp.currentData()
        if comp == "opening":
            dx, dy = fv.nx * wv, fv.ny * wv
        elif comp == "sliding":
            dx, dy = fv.nx * sl, fv.ny * sl
        else:
            dx, dy = fv.nx * wv + tx * sl, fv.ny * wv + ty * sl
        kx = np.where(ok, fv.X + f * dx, np.nan)
        ky = np.where(ok, fv.Y + f * dy, np.nan)
        return kx, ky, ok

    def _draw_vectors(self, fv: FrameView | None):
        """Kinematic vectors as ACDM: red kinematic line through the moved crack points
        (gaps where there is no reliable value), grey help lines from every n-th crack point
        to its moved position."""
        if fv is None or not fv.n_branches or not self.show_kin.isChecked():
            self.help_item.setData([], [])
            self.kinl_item.setData([], [])
            return
        kx, ky, ok = self._kin_points(fv)
        hl = self.hl_spin.value()
        hx, hy, lx, ly = [], [], [], []
        for k in range(fv.n_branches):
            a, b = int(fv.off[k]), int(fv.off[k + 1])
            lx += [kx[a:b], [np.nan]]
            ly += [ky[a:b], [np.nan]]
            if hl > 0:
                j = np.arange(a, b, hl)
                j = j[ok[j]]
                if len(j):
                    seg = np.full((len(j), 3), np.nan)
                    hx.append(np.c_[fv.X[j], kx[j], seg[:, :1]].ravel())
                    hy.append(np.c_[fv.Y[j], ky[j], seg[:, :1]].ravel())
        self.kinl_item.setPen(pg.mkPen("r", width=max(1.0, self.linew_spin.value())))
        self.kinl_item.setData(np.concatenate(lx), np.concatenate(ly))
        if hx:
            self.help_item.setData(np.concatenate(hx), np.concatenate(hy))
        else:
            self.help_item.setData([], [])

    # ------------------------------------------------------------------ hover
    def _hide_hover(self):
        self._hover_k = None
        self._sp_cell = None
        for it in (
            self.hv_pt,
            self.hv_lines,
            self.hv_lines_b,
            self.hv_pts,
            self.hv_mov,
            self.hv_tip,
            self.hv_text,
        ):
            it.setVisible(False)

    def _hover(self, pos):
        """Values of the crack point under the mouse (ACDM data tip), with its kinematic
        reference points and their motion."""
        try:
            fv = self._current_view()
            if fv is None or not self.map.vb.sceneBoundingRect().contains(pos):
                self._hide_hover()
                return
            pt = self.map.vb.mapSceneToView(pos)
            if not fv.n_points:
                self._hover_spacing(fv, pt.x(), pt.y())
                return
            sx, sy = self.map.vb.viewPixelSize()
            cand = [(fv.X, fv.Y)]
            if self.show_kin.isChecked() and self.kin_style.currentData() == "vectors":
                kx, ky, _ = self._kin_points(fv)
                cand.append((kx, ky))
            best, kbest = np.inf, None
            for X, Y in cand:
                with np.errstate(invalid="ignore"):
                    d = np.hypot((X - pt.x()) / sx, (Y - pt.y()) / sy)
                if np.isfinite(d).any():
                    k = int(np.nanargmin(d))
                    if d[k] < best:
                        best, kbest = d[k], k
            if kbest is None or best > 10:
                self._hover_spacing(fv, pt.x(), pt.y())
                return
            if kbest != self._hover_k:
                self._show_hover(fv, kbest)
        except Exception:  # noqa: BLE001 - never disturb the mouse
            self._hide_hover()

    def _hover_spacing(self, fv: FrameView, x: float, y: float):
        """With a spacing overlay: the two shortest paths of the grid point under the mouse
        (to the two cracks enclosing it) and their lengths."""
        entry = (
            self._spacings.get(self._spacing_key(fv.path))
            if self._overlay().kind == "spacing"
            else None
        )
        if entry is None:
            self._hide_hover()
            return
        sps, offs = entry
        hit = None
        for k, (sp, aff) in enumerate(zip(sps, self._grid_affs)):
            if aff is None:
                continue
            Minv, t = _inverse(aff)
            a, b = Minv @ (np.array([x, y]) - t)
            j, i = int(np.floor(a)), int(np.floor(b))
            if (
                0 <= i < sp.spacing.shape[0]
                and 0 <= j < sp.spacing.shape[1]
                and np.isfinite(sp.spacing[i, j])
            ):
                hit = (k, i, j)
                break
        if hit is None:
            self._hide_hover()
            return
        cell = (str(fv.path), self.sp_cracks.currentData()) + hit
        if cell == self._sp_cell:
            return
        self._hide_hover()
        self._sp_cell = cell
        k, i, j = hit
        sp, ref = sps[k], self.processor.refs[k]
        pa, pb = sp.paths(i, j)
        X0, Y0 = float(ref.X[i, j]), float(ref.Y[i, j])
        self.hv_pt.setData([X0], [Y0])
        self.hv_pt.setVisible(True)
        ends_x, ends_y, cols = [], [], []
        for item, pth, col in ((self.hv_lines, pa, "#1565c0"), (self.hv_lines_b, pb, "#2e7d32")):
            if len(pth):
                item.setData(pth[:, 0], pth[:, 1])
                item.setVisible(True)
                ends_x.append(pth[-1, 0])
                ends_y.append(pth[-1, 1])
                cols.append(col)
        if ends_x:
            self.hv_pts.setData(ends_x, ends_y, brush=cols)
            self.hv_pts.setVisible(True)

        def branches_of(c):
            nos = [n + offs[k] + 1 for n in sp.members.get(int(c), [])]
            return (
                ("branch" + ("es" if len(nos) > 1 else "") + " " + ", ".join(map(str, nos)))
                if nos
                else f"crack {int(c)}"
            )

        aoi = f" (AOI {ref.aoi})" if len(self.processor.refs) > 1 else ""
        fam = self._spacing_family()
        html = (
            f"<div style='font-size:8pt'>"
            f"<b>Crack spacing [mm]: {float(sp.spacing[i, j]):.2f}</b>{aoi}<br>"
            f"<span style='color:#1565c0'>●</span> to {branches_of(sp.crack_a[i, j])}: "
            f"{float(sp.dist_a[i, j]):.2f} mm<br>"
            f"<span style='color:#2e7d32'>●</span> to {branches_of(sp.crack_b[i, j])}: "
            f"{float(sp.dist_b[i, j]):.2f} mm<br>"
            f"Point X, Y [mm]: {X0:.1f}, {Y0:.1f}<br>"
            f"<span style='color:#666'>shortest paths on the specimen, not crossing other "
            f"cracks{' of the family' if fam is not None else ''}</span></div>"
        )
        self.hv_text.setHtml(html)
        (x0, x1), (y0, y1) = self.map.vb.viewRange()
        self.hv_text.setAnchor((1 if X0 > (x0 + x1) / 2 else 0, 0 if Y0 > (y0 + y1) / 2 else 1))
        self.hv_text.setPos(X0, Y0)
        self.hv_text.setVisible(True)

    def _show_hover(self, fv: FrameView, k: int):
        self._hover_k = k
        self._sp_cell = None
        br = int(np.searchsorted(fv.off, k, side="right") - 1)
        j = k - int(fv.off[br])
        X, Y = float(fv.X[k]), float(fv.Y[k])
        f = self.vec_spin.value()
        self.hv_pt.setData([X], [Y])
        self.hv_pt.setVisible(True)
        P = fv.kin_pts[k] if fv.kin_pts is not None else np.full((4, 2), np.nan)
        D = fv.kin_disp[k] if fv.kin_disp is not None else np.full((4, 2), np.nan)
        has_ref = bool(np.all(np.isfinite(P)))
        if has_ref:
            # reference lines a1-a2 (lip A, blue) and b1-b2 (lip B, green)
            self.hv_lines.setData(P[0:2, 0], P[0:2, 1])
            self.hv_lines_b.setData(P[2:4, 0], P[2:4, 1])
            cols = ["#1565c0", "#1565c0", "#2e7d32", "#2e7d32"]
            self.hv_pts.setData(P[:, 0], P[:, 1], brush=cols)
            # their motion relative to the mean motion of the four points, x scale
            rel = D - np.nanmean(D, axis=0)
            T = P + f * rel
            mx = np.c_[P[:, 0], T[:, 0], np.full(4, np.nan)].ravel()
            my = np.c_[P[:, 1], T[:, 1], np.full(4, np.nan)].ravel()
            self.hv_mov.setData(mx, my)
            self.hv_tip.setData(T[:, 0], T[:, 1])
        for it in (self.hv_lines, self.hv_lines_b, self.hv_pts, self.hv_mov, self.hv_tip):
            it.setVisible(has_ref)

        def num(v, d):
            return "-" if not np.isfinite(v) else f"{v:.{d}f}"

        fams = ""
        if self.settings.families:
            M = self._members(fv)
            names = [self.settings.families[i].name for i in np.nonzero(M[br])[0]]
            fams = f"<br>Crack family: {', '.join(names) if names else '-'}"
        aoi = (
            f" (AOI {int(fv.b_aoi[br])})"
            if fv.b_aoi is not None and self.processor is not None and len(self.processor.refs) > 1
            else ""
        )
        ref_txt = (
            "<span style='color:#1565c0'>●</span> A / "
            "<span style='color:#2e7d32'>●</span> B: reference points, "
            f"<span style='color:#ff6f00'>—</span> their motion relative to each "
            f"other × {f:g}"
            if has_ref
            else "no reliable reference points"
        )
        html = (
            f"<div style='font-size:8pt'>"
            f"Branch No.: {br + 1}{aoi}<br>Index: {j + 1}<br>"
            f"DIC measuring stage: {fv.name}<br>"
            f"Crack inclination [°]: {num(float(fv.ori[k]), 3)}<br>"
            f"<b>Crack width [mm]: {num(float(fv.w[k]), 3)}</b><br>"
            f"Crack slip [mm]: {num(float(fv.slip[k]), 3)}<br>"
            f"Reliability index [mm]: {num(float(fv.rel[k]), 6)}{fams}<br>"
            f"<span style='color:#666'>{ref_txt}</span></div>"
        )
        self.hv_text.setHtml(html)
        (x0, x1), (y0, y1) = self.map.vb.viewRange()
        self.hv_text.setAnchor((1 if X > (x0 + x1) / 2 else 0, 0 if Y > (y0 + y1) / 2 else 1))
        self.hv_text.setPos(X, Y)
        self.hv_text.setVisible(True)

    def _draw_bands(self, fv: FrameView | None, colors: list[str]):
        """Crack kinematics as in ACDM-RT (``Tab3_updatecontourplot``, full displacement
        vector, filled): along each crack a band of half width scale/2 x crack width,
        perpendicular to the crack (Orientation_plot). Widths that are NaN, or not above
        the minimum width, are drawn as 0 (ACDM: MinCrackWidth)."""
        paths: dict[str, QPainterPath] = {}
        if fv is not None and fv.n_branches and self.show_kin.isChecked():
            half = self._band_scale(fv) / 2
            w = np.nan_to_num(fv.w.astype(float), nan=0.0)
            if self.minw_spin.value() > self.minw_spin.minimum():
                w[w <= self.minw_spin.value()] = 0.0
            dx, dy = half * w * fv.nx, half * w * fv.ny
            for k in range(fv.n_branches):
                a, b = int(fv.off[k]), int(fv.off[k + 1])
                if b - a < 2 or not np.any(w[a:b] > 0):
                    continue
                X, Y = fv.X[a:b], fv.Y[a:b]
                ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(dx[a:b]) & np.isfinite(dy[a:b])
                path = paths.setdefault(colors[k] if colors else "#000000", QPainterPath())
                # one polygon per run of consecutive valid points
                idx = np.nonzero(ok)[0]
                runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
                for r in runs:
                    if len(r) < 2:
                        continue
                    sl = slice(a + r[0], a + r[-1] + 1)
                    px, py = X[r[0] : r[-1] + 1], Y[r[0] : r[-1] + 1]
                    up = [
                        QPointF(float(x + u), float(y + v))
                        for x, y, u, v in zip(px, py, dx[sl], dy[sl])
                    ]
                    dn = [
                        QPointF(float(x - u), float(y - v))
                        for x, y, u, v in zip(px, py, dx[sl], dy[sl])
                    ]
                    path.addPolygon(QPolygonF(up + dn[::-1]))
                    path.closeSubpath()
        for c in list(self._band_items):
            if c not in paths:
                self.map.removeItem(self._band_items.pop(c))
        for c, path in paths.items():
            it = self._band_items.get(c)
            if it is None:
                it = QGraphicsPathItem()
                it.setPen(QPen(Qt.NoPen))
                it.setZValue(4)
                self.map.addItem(it)
                self._band_items[c] = it
            path.setFillRule(Qt.WindingFill)
            it.setBrush(QBrush(QColor(c)))
            it.setPath(path)
