"""Simsec_bank — 行使權帳戶(base class)。

Ported from AnchorAS_env06/sumo/simulatorV2/Simsec_bank.py (2026-11-27)。
原作者註解保留原文;本檔新增的部分另加註解(CLAUDE.md §3 最後一條)。

與原版的差異(刻意的,全部在此列明):
  1. 時間單位:AnchorAS 的 1 simsec = 1 SUMO 秒;本專案 1 simsec = 1 kernel step
     = 1 模擬毫秒(LIFConfig.dt_ms = 1.0)。整數 key 的角色不變。
  2. 新增 balance_cancel —— 被取消的 deposit 要留痕,read_actsec 會標 _cancelled。
     原版 TsSimsec_bank 有這本,base 沒有;移上來讓兩個子類共用。
  3. Utilies.list_calculate.are_all_lists_empty_before_threshold 不可用,
     改為本檔的 _all_empty_before(行為相同)。
  4. 嚴格型別 + loguru(CLAUDE.md §2);原版的 print/無註記型別已移除。
  5. isClearWithdrawn:原版有一條路徑會 fall through 回傳 None(balance_now 有該
     simsec、已清空、但更早的 simsec 仍未清)。這裡明確回傳 False。

Layer: bank。只 import types(CLAUDE.md §3)。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:  # pandas 只在 get_balanceAll 用到,不讓 bank 層硬依賴
    import pandas as pd


class futures:
    """一筆行使權。沿用原版的 class 名與欄位名,方便兩個 repo 對讀。"""

    __slots__ = ("exec_subject_id", "exec_type", "exec_detail")

    def __init__(self, exec_subject_id: str, exec_type: str, exec_detail: dict[str, Any]) -> None:
        self.exec_subject_id = exec_subject_id
        self.exec_type = exec_type
        self.exec_detail = exec_detail

    def __repr__(self) -> str:
        return f"futures({self.exec_subject_id}, {self.exec_type}, {self.exec_detail})"


def _all_empty_before(book: dict[int, list[futures]], threshold: int) -> bool:
    """threshold 之前的 simsec 是否都已清空?(取代 Utilies 的同名工具)"""
    return all(not futs for simsec, futs in book.items() if simsec < threshold)


class Simsec_bank:
    def __init__(self, account_name: str, current_simsec: int = 0) -> None:
        """所儲存的是 signal,一種'行使權'概念。

        其實可以用 bank and client pattern,但考慮到目前中心化程度高,又無需
        client 互相 transfer。
        """
        self.account_name = account_name
        self.balance_now: dict[int, list[futures]] = {}     # 該 simsec 的 deposit,未被使用過
        self.balance_past: dict[int, list[futures]] = {}    # 已被使用過,只能從 balance_now 匯入
        self.balance_cancel: dict[int, list[futures]] = {}  # 被取消的 deposit(新增,見檔頭 2.)

        self.current_simsec = current_simsec

    # ---- deposit / withdraw ------------------------------------------------

    def deposit_signal(
        self, exec_simsec: int | float, exec_subject_id: str, exec_type: str,
        exec_detail: dict[str, Any],
    ) -> bool:
        """Deposit signal(行使權)into the bank account. Ready to execute when time to execute."""
        assert isinstance(exec_simsec, (int, float)), "exec_simsec must be integer"
        simsec = int(exec_simsec)
        if simsec not in self.balance_now:
            self.balance_now[simsec] = []
            self.balance_past[simsec] = []
            self.balance_cancel[simsec] = []

        self.balance_now[simsec].append(futures(exec_subject_id, exec_type, exec_detail))
        return True

    def withdraw_signal(
        self, simsec: int, exec_subject_id: str | None = None, exec_type: str | None = None,
    ) -> list[futures]:
        """Withdraw signal(行使權)from the bank account. must be called according to
        simsec。跨步代表有 simsec 被 missed。

        信賴原則:Withdrawl signal item must be handled by caller(取得 signal-to-step,
        就要依據去 step 不能 pass 掉)。
        """
        if simsec not in self.balance_now:
            return []  # no futures found, so return empty list

        # 必須 iterate over 一份 copy:迴圈內會 mutate 原 list,
        # 若直接 iterate 原 list 會令 iterator 跳過相鄰的下一個 element,造成 signal 洩漏未 withdraw
        awaiting: list[futures] = list(self.balance_now[simsec])
        withdrawn = [f for f in awaiting if self._matches(f, exec_subject_id, exec_type)]
        for f in withdrawn:
            self.balance_now[simsec].remove(f)

        self.balance_past[simsec].extend(withdrawn)  # 必要
        return withdrawn

    def cancel_signal(
        self, simsec: int, exec_subject_id: str | None = None, exec_type: str | None = None,
    ) -> list[futures]:
        """撤銷尚未行使的 deposit。進 balance_cancel 而非 balance_past —— 沒做過的事
        不能混進做過的事裡,否則 read_actsec 的時間軸會說謊。
        """
        if simsec not in self.balance_now:
            return []
        awaiting: list[futures] = list(self.balance_now[simsec])
        cancelled = [f for f in awaiting if self._matches(f, exec_subject_id, exec_type)]
        for f in cancelled:
            self.balance_now[simsec].remove(f)
        self.balance_cancel[simsec].extend(cancelled)
        return cancelled

    @staticmethod
    def _matches(f: futures, subject_id: str | None, exec_type: str | None) -> bool:
        """原版的四條 if/elif 分支,抽成一個 predicate(DRY,CLAUDE.md §2)。

        兩者皆 None 代表 match all —— 與原版行為相同。
        """
        if subject_id is not None and f.exec_subject_id != subject_id:
            return False
        return not (exec_type is not None and f.exec_type != exec_type)

    # ---- 查帳 --------------------------------------------------------------

    def isClearWithdrawn(self, simsec: int) -> bool:
        """report boolean whether the balance on that simsec has been withdrawn?

        False 代表仍有行使權未被執行 —— 即 kernel 跨過了一個它沒套用的注入。
        如何處理此情況由 caller handle。
        """
        pending = self.balance_now.get(simsec)
        if pending:
            logger.warning(
                "simsec_bank.unwithdrawn",
                account=self.account_name, simsec=simsec, count=len(pending),
            )
            return False  # 檢查發現行使權 尚存在!
        # 該 simsec 已清(或從未登記),再檢查更早的 simsec 是否仍有未 clear
        return _all_empty_before(self.balance_now, simsec)

    def pending_count(self) -> int:
        """全帳尚未行使的筆數。紀錄型帳戶應恆為 0(存了就取)。"""
        return sum(len(futs) for futs in self.balance_now.values())

    def get_balanceAll(self) -> pd.DataFrame:
        """Return the current signal(行使權)of the account.

        :return: df of balance,index 為 simsec,欄位為 now / past / cancel 的筆數。
        """
        import pandas as pd  # 延後 import:bank 層不該為一個除錯用的視圖硬依賴 pandas

        simsecs = sorted(
            set(self.balance_now) | set(self.balance_past) | set(self.balance_cancel)
        )
        return pd.DataFrame(
            {
                "now": [len(self.balance_now.get(s, [])) for s in simsecs],
                "past": [len(self.balance_past.get(s, [])) for s in simsecs],
                "cancel": [len(self.balance_cancel.get(s, [])) for s in simsecs],
            },
            index=pd.Index(simsecs, name="simsec"),
        )

    def transfer(self, target_account: Simsec_bank, amount: int) -> None:
        """Transfer 行使權 to another account."""
        raise NotImplementedError  # 本專案沒有帳戶間移轉的需求

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.account_name!r}, "
            f"pending={self.pending_count()}, "
            f"executed={sum(len(v) for v in self.balance_past.values())})"
        )
