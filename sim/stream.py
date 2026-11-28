"""WebSocket broadcaster: ActivityFrame JSON to the UI.

Frame shape is the template's replay contract plus our live extras. The
template's validator rejects unknown/duplicate body IDs and out-of-order
timestamps — keep that, and note it checks format, not science.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from typing import Any

import numpy as np

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None


def encode_jpeg(rgb: np.ndarray, quality: int) -> str | None:
    """env.render() RGB array -> base64 JPEG for the UI's Environment panel."""
    try:
        from PIL import Image
    except ImportError:
        return None
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
        buf, format="JPEG", quality=quality
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_frame(
    *,
    t_ms: float,
    body_ids: np.ndarray,
    spike_counts: np.ndarray,
    window_ms: float,
    top_k: int,
    telemetry: dict,
    provenance: dict,
    env_jpeg: str | None = None,
) -> dict[str, Any]:
    """Top-K most active cells, normalised to [0, 1].

    Sending all ~166k values would be ~2 MB of JSON per frame; the UI already
    holds every soma position, so it only needs the active subset.
    """
    counts = np.asarray(spike_counts)
    active = np.flatnonzero(counts > 0)

    if len(active) > top_k:
        # argpartition, not argsort: we need the top K, not a full ordering.
        cut = np.argpartition(counts[active], -top_k)[-top_k:]
        active = active[cut]

    rates = counts[active] / (window_ms / 1000.0)
    # Normalise per frame so the UI's colour ramp always spans the data. This
    # means brightness is RELATIVE, not an absolute rate — the UI must say so.
    peak = float(rates.max()) if len(rates) else 0.0
    values = (rates / peak) if peak > 0 else np.zeros_like(rates)

    return {
        "t": round(t_ms, 1),
        "bodyIds": [int(b) for b in body_ids[active]],
        "values": [round(float(v), 4) for v in values],
        "peakRateHz": round(peak, 2),
        "activeCells": int((counts > 0).sum()),
        "windowMs": window_ms,
        "telemetry": telemetry,
        "provenance": provenance,
        "envFrame": env_jpeg,
    }


class Broadcaster:
    """Fan out frames to every connected client; drop, never block.

    The sim loop must not stall on a slow browser, so a client that cannot keep
    up loses frames rather than back-pressuring the fly.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._clients: set[Any] = set()
        self._server = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.dropped = 0

    async def _handler(self, ws) -> None:
        self._clients.add(ws)
        try:
            await ws.wait_closed()
        finally:
            self._clients.discard(ws)

    async def serve_forever(self) -> None:
        if websockets is None:
            raise RuntimeError("pip install websockets")
        self._loop = asyncio.get_running_loop()
        async with websockets.serve(self._handler, self.host, self.port) as server:
            self._server = server
            print(f"stream: ws://{self.host}:{self.port}")
            await asyncio.Future()

    def send(self, frame: dict) -> None:
        """Thread-safe, non-blocking. Called from the sim loop."""
        if not self._clients or self._loop is None:
            return
        payload = json.dumps(frame, separators=(",", ":"))

        def _fan_out() -> None:
            # websockets.broadcast writes to every open connection without
            # awaiting and skips any that are backed up — exactly the
            # drop-don't-block semantics we want.
            try:
                websockets.broadcast(self._clients, payload)
            except Exception:
                self.dropped += 1

        try:
            self._loop.call_soon_threadsafe(_fan_out)
        except RuntimeError:
            self.dropped += 1

    @property
    def n_clients(self) -> int:
        return len(self._clients)
