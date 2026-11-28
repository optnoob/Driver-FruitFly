"""RustKernel — KernelPort 的實作,包住 flylight_kernel 擴充模組。

Layer: repo。這是唯一 import flylight_kernel 的地方(CLAUDE.md §3),
所以 service 可以在沒有 Rust toolchain 的機器上測試。
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from flylight.types.config import LIFConfig
from flylight.types.connectome import GraphArrays

if TYPE_CHECKING:
    from flylight.types.ports import KernelPort

_IMPORT_HINT = (
    "flylight_kernel is not built. Install the Rust toolchain "
    "(`winget install Rustlang.Rustup`, windows-gnu target needs no MSVC) "
    "then run `cd kernel && maturin develop --release`."
)


def _load_extension() -> Any:
    try:
        import flylight_kernel
    except ImportError as exc:  # pragma: no cover - depends on the toolchain
        raise ImportError(_IMPORT_HINT) from exc
    return flylight_kernel


class RustKernel:
    """事件驅動 LIF kernel。dt = 1 ms,故 1 step = 1 simsec。"""

    def __init__(self, graph: GraphArrays, lif: LIFConfig) -> None:
        ext = _load_extension()
        self._lif = lif
        self._n_neurons = graph.n_neurons
        self._n_edges = graph.n_edges

        # LIFConfig 的欄位名與 Params 的 kwargs 一致,故可直接展開;
        # 不一致時這裡會 TypeError,比靜默用到預設值好。
        params = ext.Params(**asdict(lif))
        self._inner = ext.Kernel.from_arrays(
            graph.row_ptr, graph.col_idx, graph.weight, params
        )
        logger.info(
            "kernel.loaded", n_neurons=self._n_neurons, n_edges=self._n_edges,
            substrate_mb=round(graph.nbytes / 1_048_576, 1), syn_gain=lif.syn_gain,
        )

    # ---- identity --------------------------------------------------------

    @property
    def n_neurons(self) -> int:
        return self._n_neurons

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def time_ms(self) -> float:
        return float(self._inner.time_ms)

    @property
    def lif(self) -> LIFConfig:
        return self._lif

    # ---- drive -----------------------------------------------------------

    def inject(self, indices: np.ndarray, currents: np.ndarray) -> None:
        """加外部電流。只作用於下一個 step —— kernel 每步都清掉 ext。

        dtype 在這裡轉,不在 service:PyO3 的 PyReadonlyArray 不做隱式轉型,
        傳錯型別只會得到一個難讀的 TypeError。
        """
        idx = np.ascontiguousarray(indices, dtype=np.uint32)
        cur = np.ascontiguousarray(currents, dtype=np.float32)
        if idx.size != cur.size:
            raise ValueError(
                f"indices ({idx.size}) and currents ({cur.size}) length mismatch"
            )
        if idx.size == 0:
            return  # 空注入是合法的(例如全黑畫面),不必跨 FFI
        self._inner.inject(idx, cur)

    def run(self, n_steps: int) -> None:
        """前進 n_steps 個模擬毫秒。整個迴圈在 Rust 裡,GIL 已釋放。"""
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps}")
        if n_steps:
            self._inner.run(n_steps)

    # ---- readout ---------------------------------------------------------

    def drain_spike_counts(self) -> np.ndarray:
        """取出並歸零。motor decode 專用 —— 它要的是剛好一個窗口。"""
        return np.asarray(self._inner.spike_counts())

    def peek_spike_counts(self) -> np.ndarray:
        """不歸零。給 UI —— 它不該吃掉 motor 依賴的那個窗口。"""
        return np.asarray(self._inner.peek_spike_counts())

    def voltages(self) -> np.ndarray:
        return np.asarray(self._inner.voltages())

    def reset(self, seed: int = 0, jitter: float = 0.0) -> None:
        self._inner.reset(seed, jitter)
        logger.info("kernel.reset", seed=seed, jitter=jitter)

    def __repr__(self) -> str:
        return (
            f"RustKernel(N={self._n_neurons:,}, E={self._n_edges:,}, "
            f"t={self.time_ms:.1f} ms)"
        )


def kernel_available() -> bool:
    """擴充模組是否已 build?CLI 用來給出可行動的訊息而不是 traceback。"""
    try:
        _load_extension()
    except ImportError:
        return False
    return True


if TYPE_CHECKING:
    # 編譯期確認 RustKernel 真的滿足 KernelPort。
    _: type[KernelPort] = RustKernel
