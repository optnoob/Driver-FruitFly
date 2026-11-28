"""API layer — 傳輸與進入點。import types / service(CLAUDE.md §3)。

    frames.py     TickResult -> ActivityFrame(top-K、每格正規化)
    ws_server.py  WebSocket 廣播。唯一 import websockets 的地方
    cli.py        所有子命令

這裡不 re-export:import flylight.api 不該把 websockets / PIL 一起拉進來。
"""
