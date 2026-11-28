"""start.py — preflight logic.

start.py is stdlib-only and lives at the repo root, so it is imported here by
path rather than as a package module.

    $PY -m pytest tests/test_start.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_start():  # noqa: ANN202 - a module object
    spec = importlib.util.spec_from_file_location("flylight_start", ROOT / "start.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # 必須先進 sys.modules 再 exec:@dataclass 會用 sys.modules[cls.__module__]
    # 解析註解,模組還沒註冊的話會 AttributeError on None。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


start = _load_start()


# --- interpreter resolution ---------------------------------------------

def test_explicit_python_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLYLIGHT_PYTHON", "/from/env")
    assert start.resolve_python("/explicit") == Path("/explicit")


def test_env_var_is_next(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLYLIGHT_PYTHON", "/from/env")
    assert start.resolve_python(None) == Path("/from/env")


def test_falls_back_to_the_running_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    """絕不無聲地用錯的解譯器:找不到專案 env 就用正在跑的這個,
    後續的檢查會報出它缺什麼。
    """
    monkeypatch.delenv("FLYLIGHT_PYTHON", raising=False)
    monkeypatch.setattr(start, "DEFAULT_PYTHON", Path("/does/not/exist"))
    assert start.resolve_python(None) == Path(sys.executable)


# --- probing ------------------------------------------------------------

def test_probe_reports_success_and_output() -> None:
    ok, out = start.probe(Path(sys.executable), "print('hello')")
    assert ok is True
    assert out == "hello"


def test_probe_reports_failure_without_raising() -> None:
    ok, out = start.probe(Path(sys.executable), "raise SystemExit(3)")
    assert ok is False
    assert isinstance(out, str)


def test_probe_of_a_missing_interpreter_does_not_raise() -> None:
    ok, _ = start.probe(Path("/no/such/python"), "print(1)")
    assert ok is False


# --- individual checks --------------------------------------------------

def test_missing_interpreter_fails_with_a_fix() -> None:
    check = start.check_interpreter(Path("/no/such/python"))
    assert check.status == start.FAIL
    assert "FLYLIGHT_PYTHON" in check.fix


def test_running_interpreter_passes() -> None:
    assert start.check_interpreter(Path(sys.executable)).status == start.OK


def test_package_check_passes_in_this_env() -> None:
    """測試能跑,就代表 flylight 可 import。"""
    assert start.check_package(Path(sys.executable)).status == start.OK


def test_operating_point_warns_when_bias_cannot_fire() -> None:
    """i_bias=0 的預設值會讓視網膜下游完全不放電 —— 必須被說出來。"""
    check = start.check_operating_point(Path(sys.executable))
    assert check.status in (start.OK, start.WARN)
    if check.status == start.WARN:
        assert "v_thresh" in check.detail
        assert "i-bias" in check.fix


def test_ui_check_warns_rather_than_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """沒有 UI 不該阻止 worker 啟動,但 licence 的提醒要出現。"""
    monkeypatch.setattr(start, "UI_DIR", ROOT / "ui" / "does-not-exist")
    check = start.check_ui()
    assert check.status == start.WARN
    assert "ATTRIBUTION" in check.fix


# --- report / exit codes ------------------------------------------------

def test_report_counts_failures_and_warnings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    checks = [
        start.Check("a", start.OK, "fine"),
        start.Check("b", start.WARN, "iffy", "do x"),
        start.Check("c", start.FAIL, "broken", "do y"),
    ]
    fails, warns = start.report(checks)
    assert (fails, warns) == (1, 1)

    out = capsys.readouterr().out
    assert "do x" in out and "do y" in out


def test_check_mode_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """--check 絕不啟動任何東西。"""
    launched: list[object] = []
    monkeypatch.setattr(start, "run", lambda *a: launched.append(a) or 0)
    monkeypatch.setattr(
        start, "preflight", lambda _p, _bias=None: [start.Check("x", start.OK, "ok")]
    )
    assert start.main(["--check"]) == 0
    assert launched == []


def test_check_mode_returns_nonzero_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        start, "preflight", lambda _p, _bias=None: [start.Check("x", start.FAIL, "nope")]
    )
    assert start.main(["--check"]) == 1


def test_failures_block_launch_unless_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[object] = []
    monkeypatch.setattr(start, "run", lambda *a: launched.append(a) or 0)
    monkeypatch.setattr(
        start, "preflight", lambda _p, _bias=None: [start.Check("x", start.FAIL, "nope")]
    )

    assert start.main([]) == 1
    assert launched == [], "a failed preflight must not launch"

    assert start.main(["--force"]) == 0
    assert len(launched) == 1, "--force must override"


def test_warnings_do_not_block_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """警告代表「會啟動但看起來會動其實沒動」,所以放行但要講清楚。"""
    launched: list[object] = []
    monkeypatch.setattr(start, "run", lambda *a: launched.append(a) or 0)
    monkeypatch.setattr(
        start, "preflight", lambda _p, _bias=None: [start.Check("x", start.WARN, "blind")]
    )
    assert start.main([]) == 0
    assert len(launched) == 1
