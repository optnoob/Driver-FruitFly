"""Broadcaster — ActivityFrame 的 WebSocket 廣播。

Layer: api。這是唯一 import websockets 的地方(CLAUDE.md §3)。

sim loop 不能卡在慢瀏覽器上,所以跟不上的 client 掉格而不是對蒼蠅施加背壓。
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import websockets
from loguru import logger

from flylight.types.activity import ActivityFrame
from flylight.types.config import StreamConfig


class Broadcaster:
    def __init__(self, cfg: StreamConfig) -> None:
        self.cfg = cfg
        self._clients: set[Any] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        # 在 loop 裡建立,由 stop() 跨 thread 設定。用 Event 而不是
        # loop.stop():後者會讓 asyncio.run 以
        # "Event loop stopped before Future completed" 收場。
        self._shutdown: asyncio.Event | None = None
        # 啟動失敗發生在背景 thread,呼叫端看不到。存下來,讓 start() 能把真正
        # 的原因(通常是 port 被佔用)講出來,而不是只給一個 timeout。
        self._startup_error: BaseException | None = None
        self.sent = 0
        self.dropped = 0

    # ---- lifecycle -------------------------------------------------------

    def start(self, timeout: float = 5.0) -> None:
        """在背景 thread 跑 event loop,讓 sim loop 留在主 thread。"""
        if self._thread is not None:
            raise RuntimeError("broadcaster already started")
        self._thread = threading.Thread(
            target=self._run_loop, name="flylight-ws", daemon=True
        )
        self._thread.start()
        started = self._ready.wait(timeout)

        # _run_loop sets _ready on failure too, so the error check has to come
        # first - otherwise a bind failure looks like a successful start.
        error = self._startup_error
        if error is None and started:
            return

        if isinstance(error, OSError) and error.errno in (48, 98, 10048):
            # EADDRINUSE on macOS / Linux / Windows respectively.
            raise OSError(
                f"port {self.cfg.port} is already in use - another worker is "
                "probably still running. Find it with "
                f"`netstat -ano | grep {self.cfg.port}` and stop that PID, or "
                "run with --no-stream."
            ) from error
        if error is not None:
            raise RuntimeError(f"websocket server failed to start: {error!r}") from error
        raise TimeoutError(f"websocket server did not start within {timeout}s")

    def _run_loop(self) -> None:
        asyncio.run(self._serve())

    async def _serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._shutdown = asyncio.Event()

        # bind 的錯誤要在這裡抓,而不是包住整個 asyncio.run():後者在收尾時會
        # 丟 RuntimeError('Event loop is closed'),把真正的 OSError 蓋掉。
        # 抓到就正常 return,讓 asyncio.run 乾淨結束。
        try:
            server = await websockets.serve(self._handler, self.cfg.host, self.cfg.port)
        except OSError as exc:
            self._startup_error = exc
            self._ready.set()  # 解除 start() 的等待,由它回報原因
            return

        async with server:
            logger.info("ws.listening", url=f"ws://{self.cfg.host}:{self.cfg.port}")
            self._ready.set()
            await self._shutdown.wait()
        logger.info("ws.stopped", sent=self.sent, dropped=self.dropped)

    async def _handler(self, ws: Any) -> None:
        self._clients.add(ws)
        logger.info("ws.client_connected", n_clients=len(self._clients))
        try:
            await ws.wait_closed()
        finally:
            self._clients.discard(ws)
            logger.info("ws.client_disconnected", n_clients=len(self._clients))

    def stop(self, timeout: float = 5.0) -> None:
        """乾淨收尾並 join 背景 thread,不留懸掛的 loop。"""
        loop, shutdown, thread = self._loop, self._shutdown, self._thread
        if loop is not None and shutdown is not None:
            loop.call_soon_threadsafe(shutdown.set)
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                logger.warning("ws.stop_timeout", timeout=timeout)
        self._thread = None
        self._loop = None
        self._shutdown = None
        self._clients.clear()
        self._ready.clear()

    # ---- send ------------------------------------------------------------

    @property
    def n_clients(self) -> int:
        return len(self._clients)

    def send(self, frame: ActivityFrame) -> bool:
        """thread-safe、非阻塞。沒有 client 時不做序列化 —— 那是每格 2 MB 的工作。"""
        if not self._clients or self._loop is None:
            return False

        payload = json.dumps(frame.to_dict(), separators=(",", ":"))

        def fan_out() -> None:
            # websockets.broadcast 不 await,且會跳過塞住的連線 ——
            # 正是我們要的「掉格而不阻塞」。
            try:
                websockets.broadcast(self._clients, payload)
                self.sent += 1
            except Exception as exc:  # noqa: BLE001 - 廣播失敗不該殺掉 sim loop
                self.dropped += 1
                logger.warning("ws.broadcast_failed", error=repr(exc))

        try:
            self._loop.call_soon_threadsafe(fan_out)
        except RuntimeError:
            # loop 已關閉(stop() 與 send() 競爭)。掉這一格就好。
            self.dropped += 1
            return False
        return True
