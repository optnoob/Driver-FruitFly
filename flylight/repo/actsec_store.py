"""ActsecStore — 把 Actsec_bank 的時間軸落地成 CSV。

Layer: repo。欄位對應上游的 save_actsec_csv:
    simsec / subjectID / groupID / exec_type / exec_detail

Rotation 14 天,對應上游 moderator_sql_store 的政策。先做 CSV;
flush_timeline / rotate 保留為接縫,日後換 SQL backend 不必動 bank/。
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from flylight.types.actions import ActsecRow
from flylight.types.config import CONFIG, StoreConfig

HEADER = ("simsec", "subjectID", "groupID", "exec_type", "exec_detail")
_STEM = "actsec-"
_SUFFIX = ".csv"
_DATE_FMT = "%Y-%m-%d"


class ActsecStore:
    # 預設值取自 CONFIG 而非在此 new 一個:單一真相來源(DRY)。
    def __init__(self, cfg: StoreConfig = CONFIG.store) -> None:
        self._dir = Path(cfg.directory)
        self._retention = timedelta(days=cfg.retention_days)

    @property
    def directory(self) -> Path:
        return self._dir

    def path_for(self, day: datetime | None = None) -> Path:
        """一天一檔。rotate 靠檔名的日期,不必開檔讀內容。"""
        stamp = (day or datetime.now(UTC)).strftime(_DATE_FMT)
        return self._dir / f"{_STEM}{stamp}{_SUFFIX}"

    # ---- write -----------------------------------------------------------

    def flush_timeline(
        self, rows: list[ActsecRow], day: datetime | None = None
    ) -> Path:
        """append。read_actsec() 是唯讀的,所以重複 flush 會重複寫 —— 呼叫端
        自己決定何時 flush(每集一次,或 run 結束一次)。
        """
        path = self.path_for(day)
        self._dir.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()

        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            if is_new:
                writer.writerow(HEADER)
            for row in rows:
                writer.writerow(
                    (
                        row["simsec"],
                        row["subjectID"],
                        "" if row["groupID"] is None else row["groupID"],
                        row["exec_type"],
                        # exec_detail 是嵌套的,CSV 塞不下,序列化成 JSON。
                        # sort_keys 讓同內容的兩筆在 diff 裡一致。
                        json.dumps(row["exec_detail"], sort_keys=True, default=str),
                    )
                )

        logger.info("actsec_store.flushed", path=str(path), n_rows=len(rows))
        return path

    # ---- read back -------------------------------------------------------

    def read_day(self, day: datetime | None = None) -> list[ActsecRow]:
        """讀回一天的紀錄。exec_detail 從 JSON 還原。"""
        path = self.path_for(day)
        if not path.exists():
            return []

        rows: list[ActsecRow] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for record in csv.DictReader(fh):
                group = record["groupID"]
                rows.append(
                    ActsecRow(
                        simsec=int(record["simsec"]),
                        subjectID=record["subjectID"],
                        groupID=group if group else None,
                        exec_type=record["exec_type"],
                        exec_detail=json.loads(record["exec_detail"] or "{}"),
                    )
                )
        return rows

    # ---- rotation --------------------------------------------------------

    def rotate(self, now: datetime | None = None) -> list[Path]:
        """刪掉超過保留期的檔,回傳被刪的清單。

        檔名無法解析成日期的一律留著 —— 寧可留下不明的檔,也不要誤刪別人的資料。
        """
        if not self._dir.exists():
            return []

        cutoff = (now or datetime.now(UTC)) - self._retention
        removed: list[Path] = []
        for path in sorted(self._dir.glob(f"{_STEM}*{_SUFFIX}")):
            stamp = path.stem.removeprefix(_STEM)
            try:
                day = datetime.strptime(stamp, _DATE_FMT).replace(tzinfo=UTC)
            except ValueError:
                logger.warning("actsec_store.unparseable_name", path=str(path))
                continue
            if day < cutoff:
                path.unlink()
                removed.append(path)

        if removed:
            logger.info(
                "actsec_store.rotated", n_removed=len(removed),
                retention_days=self._retention.days,
            )
        return removed
