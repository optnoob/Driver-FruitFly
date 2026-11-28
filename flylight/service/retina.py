"""Pixels -> 感光細胞電流。

*** INVENTED INTERFACE ***

真實的 R1-R6 以約 750 個小眼鋪滿複眼,每個有角膜幾何決定的光軸。我們沒有那個
幾何。手上有的是 soma 座標,所以用感光細胞雲的兩個主軸排序來近似視網膜拓撲。

那是個 proxy,並且明講 —— 與 doomfly 對自己的 pixel-to-neuron 映射所給的保留
相同。這裡沒有任何東西是蒼蠅光學的重建。

Layer: service。import types(CLAUDE.md §3)。
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from flylight.types.config import RetinaConfig
from flylight.types.connectome import NeuronGroup, NodeTable
from flylight.types.ports import Observation


class RetinaMap:
    """固定的 pixel -> 感光細胞綁定,由 soma 座標建一次。"""

    def __init__(self, nodes: NodeTable, cfg: RetinaConfig) -> None:
        self.cfg = cfg
        width, height = cfg.shape

        group = nodes.group(*cfg.photoreceptor_types)
        placed = group.has_position
        if not placed.any():
            raise ValueError(
                f"no photoreceptors with a measured position matched "
                f"{cfg.photoreceptor_types!r}. Check the real cell-type "
                "vocabulary with `flylight probe-schema` - MaleCNS may label "
                "these differently, or lump R1-R6 as one type."
            )

        self.group: NeuronGroup = group
        self.neuron_idx = group.indices[placed]
        xyz = group.xyz[placed]

        sheet = self._to_sheet(xyz)
        col = self._rank_to_bins(sheet[:, 0], width)
        row = self._rank_to_bins(sheet[:, 1], height)
        self.pixel_of = row * width + col

        self.cells_per_pixel = np.bincount(self.pixel_of, minlength=width * height)
        self.coverage = float((self.cells_per_pixel > 0).mean())
        logger.info(
            "retina.built", n_cells=len(self.neuron_idx),
            n_without_position=int((~placed).sum()),
            grid=list(cfg.shape), coverage=round(self.coverage, 3),
        )

    # ---- construction ----------------------------------------------------

    @staticmethod
    def _to_sheet(xyz: np.ndarray) -> np.ndarray:
        """PCA:取前兩個主軸,丟掉第三個(視網膜的深度,對 pixel 沒有意義)。"""
        centred = xyz.astype(np.float64) - xyz.mean(axis=0)
        _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
        sheet: np.ndarray = centred @ vt[:2].T
        return sheet

    @staticmethod
    def _rank_to_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
        """用排名而非線性縮放:即使細胞雲不均勻(複眼邊緣就是如此),
        每個 pixel 也能分到相近數量的細胞。
        """
        order = np.argsort(values, kind="stable")
        ranks = np.empty(values.size, dtype=np.float64)
        ranks[order] = np.arange(values.size)
        frac = ranks / max(values.size - 1, 1)
        return np.clip((frac * n_bins).astype(np.int64), 0, n_bins - 1)

    # ---- per-frame -------------------------------------------------------

    def on_frame(self, gray_stack: Observation) -> tuple[np.ndarray, np.ndarray]:
        """GrayscaleObservation -> (神經元 index, 電流)。

        gray_stack 是 (stack_size, W, H),最新一張在最後。
        """
        cfg = self.cfg
        stack = np.asarray(gray_stack, dtype=np.float32)
        if stack.ndim != 3:
            raise ValueError(f"expected (stack, W, H), got shape {stack.shape}")

        newest = stack[-1] / 255.0
        motion = self._motion(stack)

        drive = cfg.w_luminance * newest + cfg.w_motion * motion
        flat = drive.reshape(-1)
        if flat.size != self.cells_per_pixel.size:
            raise ValueError(
                f"observation {stack[-1].shape} does not match configured "
                f"RetinaConfig.shape {cfg.shape}"
            )

        currents = (flat[self.pixel_of] * cfg.i_photo).astype(np.float32)
        return self.neuron_idx, currents

    @staticmethod
    def _motion(stack: np.ndarray) -> np.ndarray:
        """畫面間差分 —— 蒼蠅視覺以運動為主。

        開放問題 6:highway-env 在**每次 reset** 都把 frame stack 歸零,只留最新
        一張。所以前一張若整張全黑,差分會是一個假的全亮暫態,等於每集開頭給
        蒼蠅一記最大視覺刺激。前一張全黑時就當作沒有運動資訊。

        真正全黑的場景也會走這條路 —— 那時運動量確實是 0,結果仍然正確。
        """
        if stack.shape[0] < 2:
            return np.zeros_like(stack[-1])
        previous = stack[-2]
        if not previous.any():
            return np.zeros_like(stack[-1])
        # 明寫型別:numpy 的運算子在 stub 裡回 Any,strict mypy 會擋。
        delta: np.ndarray = np.abs(stack[-1] - previous) / 255.0
        return delta

    def describe(self) -> dict[str, object]:
        return {
            "kind": "INVENTED: PCA-ranked soma retinotopy, not fly optics",
            "n_photoreceptors": int(self.neuron_idx.size),
            "types": list(self.cfg.photoreceptor_types),
            "grid": list(self.cfg.shape),
            "pixel_coverage": round(self.coverage, 3),
            "color_unconnected": list(self.cfg.color_types),
            "motion_suppressed_on_cold_stack": True,
        }
