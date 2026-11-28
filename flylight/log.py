"""Structured logging setup (CLAUDE.md §2)。

跨層的基礎設施,不屬於任何一層,也不 import 任何一層。

為什麼需要這個檔:loguru 的 `logger.info("event", k=v)` 會把 kwargs 放進
`record["extra"]`,但**預設的 sink 格式不會印出 extra**。所以不設定的話,
全專案的結構化欄位會靜默消失 —— 日誌看起來正常,資料卻沒了。

    from flylight.log import configure
    configure()            # 人讀的,帶 extra
    configure(json=True)   # 一行一筆 JSON,給日誌收集器
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

_CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss.SSS}</green> "
    "<level>{level: <7}</level> "
    "<cyan>{name}</cyan> "
    "<level>{message}</level>"
)


def _format_with_extra(record: Record) -> str:
    """只在有 extra 時才附上,避免每行都拖一個空 dict。"""
    line = _CONSOLE_FORMAT
    if record["extra"]:
        line += " <dim>{extra}</dim>"
    if record["exception"]:
        line += "\n{exception}"
    return line + "\n"


def configure(level: str = "INFO", *, json: bool = False) -> None:
    """重設 loguru 的 sink。重複呼叫是安全的(先 remove 再 add)。"""
    logger.remove()
    if json:
        # serialize=True 會把 extra 一併寫進 JSON,不需要自訂格式。
        logger.add(sys.stderr, level=level, serialize=True)
    else:
        logger.add(sys.stderr, level=level, format=_format_with_extra, colorize=True)


def silence() -> None:
    """測試用:完全關掉輸出,但保留 logger 可被呼叫。"""
    logger.remove()
