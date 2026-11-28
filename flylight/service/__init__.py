"""Service layer — 業務邏輯。import types / repo / bank(CLAUDE.md §3)。

三個 INVENTED 介面(retina / motor / reward)在此。它們不是蒼蠅的一部分,
是我們的工程選擇,各自的 describe() 會把這件事帶進 provenance 與 UI。

這裡不 re-export:import flylight.service 不該把 pyarrow / gymnasium /
Rust 擴充模組一起拉進來。各自 from flylight.service.<module> import。
"""
