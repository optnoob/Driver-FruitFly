#!/usr/bin/env python3
"""One-click launcher for FruitFlyLight.

    python start.py              preflight, then run the closed loop + UI
    python start.py --check      preflight only, change nothing
    python start.py --no-ui      Python worker only
    python start.py --actions 50 stop after 50 env actions

Deliberately **stdlib only**, and it does not import `flylight`. That way it
runs under *any* interpreter - including a bare `python` with none of the
project's dependencies - and can tell you which interpreter to use instead of
dying on an ImportError.

Nothing here is installed or downloaded automatically. Preflight reports what
is missing and the exact command to fix it; forking the UI template in
particular carries licence obligations (see ATTRIBUTION.md) and is your call.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# The project interpreter. See .claude/suggested_py_env.md for why this env
# exists (it is a conda clone of `rag`, so installing gymnasium does not
# disturb that one). Override with FLYLIGHT_PYTHON or --python.
DEFAULT_PYTHON = Path(r"C:\Users\USER\miniconda3\envs\fly6\python.exe")

UI_DIR = ROOT / "ui" / "app"
UI_URL = "http://localhost:5173"
WS_PORT = 8766

OK, WARN, FAIL = "ok", "warn", "fail"
_MARK = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


# ---- interpreter ---------------------------------------------------------

def resolve_python(explicit: str | None) -> Path:
    """Pick the interpreter to run the worker with.

    Preference: --python, then $FLYLIGHT_PYTHON, then the known project env,
    then whatever is running this script.
    """
    for candidate in (explicit, os.environ.get("FLYLIGHT_PYTHON")):
        if candidate:
            return Path(candidate)
    if DEFAULT_PYTHON.exists():
        return DEFAULT_PYTHON
    return Path(sys.executable)


def probe(python: Path, code: str) -> tuple[bool, str]:
    """Run a snippet in the target interpreter. Returns (ok, output)."""
    try:
        done = subprocess.run(
            [str(python), "-c", code],
            capture_output=True, text=True, timeout=120, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return done.returncode == 0, (done.stdout + done.stderr).strip()


# ---- preflight -----------------------------------------------------------

def check_interpreter(python: Path) -> Check:
    if not python.exists():
        return Check(
            "interpreter", FAIL, f"not found: {python}",
            "set FLYLIGHT_PYTHON to a Python 3.12 interpreter, or pass --python",
        )
    ok, out = probe(python, "import sys; print('.'.join(map(str, sys.version_info[:3])))")
    if not ok:
        return Check("interpreter", FAIL, f"{python} would not start: {out}")
    return Check("interpreter", OK, f"Python {out}  ({python})")


def check_package(python: Path) -> Check:
    ok, out = probe(python, "import flylight; print(flylight.__version__)")
    if not ok:
        return Check(
            "flylight package", FAIL, "not importable",
            f'"{python}" -m pip install -e .',
        )
    return Check("flylight package", OK, f"v{out}")


def check_kernel(python: Path) -> Check:
    ok, out = probe(
        python,
        "import flylight_kernel as k; print(k.__version__)",
    )
    if not ok:
        return Check(
            "Rust kernel", FAIL, "flylight_kernel is not built",
            "see the Rust section of .claude/suggested_py_env.md "
            "(needs PYO3_PYTHON and CONDA_PREFIX set, then "
            "`cd kernel && maturin develop --release`)",
        )
    return Check("Rust kernel", OK, f"flylight_kernel v{out}")


def check_graph(python: Path) -> Check:
    ok, out = probe(
        python,
        "from flylight.repo.graph_repo import GraphRepo;"
        "from flylight.log import silence; silence();"
        "g,n,m = GraphRepo().load();"
        "print(f'{g.n_neurons:,} neurons / {g.n_edges:,} edges')",
    )
    if not ok:
        missing = "graph.npz" in out or "No such file" in out or "missing" in out
        return Check(
            "connectome graph", FAIL,
            "not built" if missing else out.splitlines()[-1][:90],
            f'"{python}" -m flylight.api.cli probe-schema   '
            f'then  "{python}" -m flylight.api.cli build-graph'
            "  (needs the 1.05 GB download, see data/sources.json)",
        )
    return Check("connectome graph", OK, out)


def check_env_deps(python: Path) -> Check:
    ok, out = probe(
        python, "import gymnasium, highway_env, websockets, PIL; print('present')"
    )
    if not ok:
        return Check(
            "env + stream deps", FAIL, "missing gymnasium / highway-env / websockets / pillow",
            f'"{python}" -m pip install gymnasium highway-env websockets pillow',
        )
    return Check("env + stream deps", OK, "gymnasium, highway-env, websockets, pillow")


def check_retina(python: Path) -> Check:
    """How much of the visual field the fly can actually see.

    This is the one check most worth reading. Photoreceptor somata sit in the
    retina, outside the MaleCNS imaged volume, so almost none have coordinates
    and the PCA retinotopy binds almost nothing. The loop runs fine and shows
    you a car driving - it just is not seeing. See docs/plan/0002.
    """
    ok, out = probe(
        python,
        "from flylight.repo.graph_repo import GraphRepo;"
        "from flylight.service.retina import RetinaMap;"
        "from flylight.types.config import CONFIG;"
        "from flylight.log import silence; silence();"
        "_,n,_ = GraphRepo().load();"
        "r = RetinaMap(n, CONFIG.retina);"
        "total = len(n.group(*CONFIG.retina.photoreceptor_types));"
        "print(r.neuron_idx.size, total, round(r.coverage, 4))",
    )
    if not ok:
        return Check("retina coverage", WARN, "could not measure (graph not built?)")
    bound, total, coverage = out.split()
    pct = float(coverage) * 100
    if pct < 50:
        return Check(
            "retina coverage", WARN,
            f"{bound} of {total} photoreceptors bound, {pct:.1f}% of pixels - "
            "the fly is effectively BLIND",
            "known blocker, fix proposed in docs/plan/0002 (bind via the "
            "postsynaptic lamina cell's assignedOlHex coordinate)",
        )
    return Check("retina coverage", OK, f"{bound}/{total} bound, {pct:.0f}% of pixels")


def check_operating_point(python: Path, i_bias_override: float | None = None) -> Check:
    """With i_bias = 0 nothing downstream of the retina can fire at all.

    Honours --i-bias: warning about the default while the user is overriding it
    would just train them to ignore the warning.
    """
    ok, out = probe(
        python,
        "from flylight.types.config import CONFIG;"
        "print(CONFIG.lif.i_bias, CONFIG.lif.syn_gain, CONFIG.lif.v_thresh)",
    )
    if not ok:
        return Check("operating point", WARN, "could not read config")
    i_bias, syn_gain, v_thresh = (float(x) for x in out.split())
    if i_bias_override is not None:
        i_bias = i_bias_override
    if i_bias <= v_thresh:
        return Check(
            "operating point", WARN,
            f"i_bias={i_bias} does not exceed v_thresh={v_thresh}, so there is "
            "no tonic activity and NOTHING downstream of the retina will fire",
            "photoreceptors are inhibitory (histaminergic), so they need a "
            "baseline to suppress. Try --i-bias 1.05, and see "
            "`cli calibrate --help`",
        )
    via = " (from --i-bias)" if i_bias_override is not None else ""
    return Check(
        "operating point", OK, f"i_bias={i_bias}{via}, syn_gain={syn_gain}"
    )


def check_ui() -> Check:
    if not (UI_DIR / "package.json").exists():
        return Check(
            "UI", WARN, f"not set up at {UI_DIR.relative_to(ROOT)}",
            "see ui/README.md - fork cobanov/fly-connectome-template into "
            "ui/app, then copy ui/overlay/src over it. NOTE the template's "
            "licence requires visible attribution (ATTRIBUTION.md)",
        )
    if shutil.which("npm") is None:
        return Check("UI", WARN, "npm not on PATH", "install Node.js 22.18+")
    if not (UI_DIR / "node_modules").exists():
        return Check("UI", WARN, "dependencies not installed", f"cd {UI_DIR} && npm ci")
    return Check("UI", OK, str(UI_DIR.relative_to(ROOT)))


def preflight(python: Path, i_bias: float | None = None) -> list[Check]:
    checks = [check_interpreter(python)]
    if checks[0].status == FAIL:
        return checks
    checks.append(check_package(python))
    if checks[-1].status == FAIL:
        return checks
    checks += [
        check_kernel(python),
        check_env_deps(python),
        check_graph(python),
    ]
    if all(c.status != FAIL for c in checks):
        checks += [check_retina(python), check_operating_point(python, i_bias)]
    checks.append(check_ui())
    return checks


def report(checks: list[Check]) -> tuple[int, int]:
    print("\nFruitFlyLight preflight")
    print("=" * 72)
    for c in checks:
        print(f"{_MARK[c.status]} {c.name:<20} {c.detail}")
        if c.fix:
            print(f"       -> {c.fix}")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    print("=" * 72)
    # Flush before any child process inherits the terminal, or our buffered
    # output lands *after* the worker's and the report reads as an epilogue.
    sys.stdout.flush()
    return fails, warns


# ---- launch --------------------------------------------------------------

def start_ui() -> subprocess.Popen[bytes] | None:
    npm = shutil.which("npm")
    if npm is None or not (UI_DIR / "package.json").exists():
        return None
    print(f"starting UI dev server in {UI_DIR.relative_to(ROOT)} ...")
    return subprocess.Popen([npm, "run", "dev"], cwd=UI_DIR)


def run(python: Path, args: argparse.Namespace) -> int:
    ui = None if args.no_ui else start_ui()

    cmd = [str(python), "-m", "flylight.api.cli", "run"]
    if args.actions:
        cmd += ["--actions", str(args.actions)]
    if args.syn_gain is not None:
        cmd += ["--syn-gain", str(args.syn_gain)]
    if args.i_bias is not None:
        cmd += ["--i-bias", str(args.i_bias)]
    if args.no_ui:
        cmd += ["--no-stream"]

    if ui is not None:
        # Give Vite a moment to bind before pointing a browser at it.
        time.sleep(3)
        if not args.no_browser:
            webbrowser.open(UI_URL)
        print(f"UI:     {UI_URL}")
    print(f"stream: ws://127.0.0.1:{WS_PORT}")
    print(f"worker: {' '.join(cmd)}\n")
    sys.stdout.flush()  # see report(): the child inherits this terminal

    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130
    finally:
        if ui is not None:
            ui.terminate()
            try:
                ui.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ui.kill()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="preflight only")
    parser.add_argument("--no-ui", action="store_true", help="worker only")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--actions", type=int, default=0, help="0 = until Ctrl-C")
    parser.add_argument("--syn-gain", type=float, default=None)
    parser.add_argument(
        "--i-bias", type=float, default=None,
        help="background current. Needs to exceed v_thresh (1.0) or nothing "
             "downstream of the retina fires at all - try 1.05. Preflight "
             "warns about this.",
    )
    parser.add_argument("--python", default=None, help="interpreter to use")
    parser.add_argument(
        "--force", action="store_true",
        help="launch even if preflight found failures",
    )
    args = parser.parse_args(argv)

    python = resolve_python(args.python)
    fails, warns = report(preflight(python, args.i_bias))

    if args.check:
        print(f"{fails} failure(s), {warns} warning(s).")
        return 1 if fails else 0

    if fails and not args.force:
        print(f"{fails} failure(s) - fix the above, or re-run with --force.")
        return 1
    if warns:
        # Warnings mean it will start and look like it works while not really
        # working. Say so rather than let the output be mistaken for success.
        print(
            f"{warns} warning(s): it will start, but read them first - the fly "
            "may see nothing, or produce no activity at all."
        )
    return run(python, args)


if __name__ == "__main__":
    sys.exit(main())
