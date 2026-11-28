"""Repo layer — IO 與 SDK adapter。只 import types(CLAUDE.md §3)。

每個外部依賴只有一個 adapter:
    pyarrow          -> feather_repo
    pandas (parquet) -> graph_repo
    flylight_kernel  -> kernel_adapter
    gymnasium        -> env_adapter

這裡不 re-export adapter 類別:import flylight.repo 不該把 gymnasium 和
Rust 擴充模組一起拉進來。各自 from flylight.repo.<module> import。
"""
