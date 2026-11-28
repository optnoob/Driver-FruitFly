"""Pixels -> photoreceptor currents.

*** INVENTED INTERFACE ***

Real R1-R6 cells tile the eye as ~750 ommatidia, each with its own optical
axis set by corneal geometry. We do not have that geometry. What we have is
soma position, so we approximate retinotopy by ranking somata along the two
dominant principal axes of the photoreceptor cloud and binning that ranking
onto the observation grid.

That is a proxy, stated as such — the same caveat doomfly gives for its own
pixel-to-neuron mapping. Nothing here is a reconstruction of fly optics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Retina


class RetinaMap:
    """Fixed pixel -> photoreceptor binding, built once from node positions."""

    def __init__(self, nodes: pd.DataFrame, cfg: Retina) -> None:
        self.cfg = cfg
        w, h = cfg.shape

        types = nodes["type"].astype("string")
        # Exact match on the configured type names. Startswith would catch
        # R7/R8 subtypes and quietly widen the population.
        is_photo = types.isin(cfg.photoreceptor_types)
        photo = nodes.loc[is_photo & np.isfinite(nodes[["x", "y", "z"]]).all(axis=1)]

        if photo.empty:
            raise ValueError(
                f"no photoreceptors matched {cfg.photoreceptor_types!r}. "
                "Check the real cell-type vocabulary with inspect_data.py — "
                "MaleCNS may label these differently or lump R1-R6 as one type."
            )

        self.neuron_idx = photo["idx"].to_numpy(dtype=np.uint32)
        self.n_cells = len(self.neuron_idx)

        # --- PCA on soma positions -> a 2D sheet ---------------------------
        pos = photo[["x", "y", "z"]].to_numpy(dtype=np.float64)
        centred = pos - pos.mean(axis=0)
        # Right singular vectors are the principal axes; take the top two and
        # drop the third (the retina's depth, which carries no pixel meaning).
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        sheet = centred @ vt[:2].T  # (n_cells, 2)

        # --- rank -> grid, so each pixel gets a comparable share of cells ---
        # Ranking rather than linear scaling keeps the binning even when the
        # cloud is non-uniform, which it is near the eye margins.
        col = self._rank_to_bins(sheet[:, 0], w)
        row = self._rank_to_bins(sheet[:, 1], h)
        self.pixel_of = (row.astype(np.int64) * w + col.astype(np.int64)).astype(np.int64)

        # Per-pixel cell counts, for the UI's coverage readout. Pixels with no
        # cell inject nothing; we do not redistribute their drive.
        self.cells_per_pixel = np.bincount(self.pixel_of, minlength=w * h)
        self.coverage = float((self.cells_per_pixel > 0).mean())

    @staticmethod
    def _rank_to_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(len(values))
        frac = ranks / max(len(values) - 1, 1)
        return np.clip((frac * n_bins).astype(np.int64), 0, n_bins - 1)

    def on_frame(self, gray_stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """GrayscaleObservation -> (neuron indices, currents).

        `gray_stack` is (stack_size, W, H) as HighwayEnv emits it, newest last.
        """
        cfg = self.cfg
        stack = np.asarray(gray_stack, dtype=np.float32)
        if stack.ndim != 3:
            raise ValueError(f"expected (stack, W, H), got {stack.shape}")

        newest = stack[-1] / 255.0
        if stack.shape[0] >= 2:
            motion = np.abs(stack[-1] - stack[-2]) / 255.0
        else:
            motion = np.zeros_like(newest)

        drive = cfg.w_luminance * newest + cfg.w_motion * motion
        flat = drive.reshape(-1)
        if flat.size != self.cells_per_pixel.size:
            raise ValueError(
                f"observation {drive.shape} does not match configured "
                f"Retina.shape {cfg.shape}"
            )

        currents = (flat[self.pixel_of] * cfg.i_photo).astype(np.float32)
        return self.neuron_idx, currents

    def describe(self) -> dict:
        return {
            "kind": "INVENTED: PCA-ranked soma retinotopy, not fly optics",
            "n_photoreceptors": self.n_cells,
            "types": list(self.cfg.photoreceptor_types),
            "grid": list(self.cfg.shape),
            "pixel_coverage": round(self.coverage, 3),
            "color_unconnected": list(self.cfg.color_types),
        }
