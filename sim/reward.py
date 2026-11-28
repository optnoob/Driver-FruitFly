"""Collision -> artificial aversive current into dopamine cells.

*** INVENTED INTERFACE ***

Shape borrowed from doomfly: a brief current into PPL101 on non-fatal damage.
PPL101 is a real dopaminergic cell type; the current is not a real signal.

v0 ships with plasticity OFF. The baseline has to be the fixed-weight fly,
with the aversive signal visible in the UI but changing nothing — doomfly's
own v6 learning candidate failed its visual, conditioning and survival checks,
so "learning is enabled" is not a claim to make casually.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Reward


class AversiveSignal:
    def __init__(self, nodes: pd.DataFrame, cfg: Reward, dt_ms: float) -> None:
        self.cfg = cfg
        self.dt_ms = dt_ms

        types = nodes["type"].astype("string")
        sel = nodes.loc[types == cfg.dopamine_type]
        if sel.empty:
            raise ValueError(
                f"no neurons of type {cfg.dopamine_type!r}. Confirm the real "
                "cell-type vocabulary with inspect_data.py."
            )
        self.idx = sel["idx"].to_numpy(dtype=np.uint32)
        self.currents = np.full(len(self.idx), cfg.i_aversive, dtype=np.float32)

        self.steps_remaining = 0
        self.events = 0

    def trigger(self) -> None:
        """Called on a collision. Restarts the window rather than stacking."""
        self.steps_remaining = max(1, round(self.cfg.duration_ms / self.dt_ms))
        self.events += 1

    def pending(self) -> bool:
        return self.steps_remaining > 0

    def apply(self, kernel) -> bool:
        """Inject for one action's worth of steps. Returns whether it fired.

        NOTE a limitation worth stating: the kernel's `ext` is cleared every
        step, but we only get to call inject() once per *action*. So a 200 ms
        aversive window currently lands as a single-step impulse at the start
        of each action rather than a sustained 200 ms current. Fixing it
        properly needs a per-neuron sustained-input slot in the kernel; until
        then the signal is briefer than the config claims.
        """
        if self.steps_remaining <= 0:
            return False
        kernel.inject(self.idx, self.currents)
        return True

    def tick(self, n_steps: int) -> None:
        self.steps_remaining = max(0, self.steps_remaining - n_steps)

    def describe(self) -> dict:
        return {
            "kind": "INVENTED: artificial aversive current, not a real signal",
            "dopamine_type": self.cfg.dopamine_type,
            "cells": len(self.idx),
            "duration_ms": self.cfg.duration_ms,
            "plasticity_enabled": self.cfg.plasticity_enabled,
            "known_limitation": "injected as an impulse per action, not a sustained window",
        }
