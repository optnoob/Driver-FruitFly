# Actsec — action accounting

Ported from `AnchorAS_env06` (`sumo/simulatorV2/Simsec_bank.py` +
`envs/actsec_bank.py`). Same `deposit_signal` / `withdraw_signal` /
`balance_now` / `balance_past` API and the same read-only timeline merge.
Original Chinese annotations are preserved verbatim in the ported base class;
new annotations continue in the same style.

**One account only.** Upstream splits `TsSimsec_bank` (what the traffic signal
must do) from `Actsec_bank` (what the env did). Here only the env-action half
is kept — there is no brain-side account for `inject` / `aversive` / `readout`
rights (user decision, 2026-11-28). See §5 for what that costs.

## 1. Time unit

| AnchorAS | FruitFlyLight |
|---|---|
| 1 simsec = 1 SUMO second | **1 simsec = 1 kernel step = 1 simulated ms** |

`LIFConfig.dt_ms` is 1.0, so the bank's integer key is the kernel's step
counter. At `policy_hz = 5` one env action spans 200 simsecs.

## 2. `Actsec_bank` — what the env layer did

Record-only: 存了就取 — `deposit` then immediately `withdraw` into
`balance_past`, so nothing ever sits pending.

| `exec_type` | subject | detail |
|---|---|---|
| `decide` | `motor` | `throttle`, `steering`, `rate_l`, `rate_r`, `rate_t`, `asymmetry`, `window_ms` |
| `step` | `env` | `speed`, `reward`, `action` |
| `collide` | `env` | `episode`, `speed_at_impact` |
| `reset` | `env` | `episode`, `reason`, `brain_state_kept` |
| `mismatch` | caller's choice | whatever anomaly the loop layer decided to record |

Two things the detail payloads buy:

- Every `decide` carries the DN firing rates it was decoded from, so a
  suspicious trajectory traces back to the spike window that produced it. The
  motor mapping is invented; this is how it stays auditable.
- Every `reset` states `brain_state_kept: True`. An episode boundary is an
  environment event, not a brain event, and the record says so rather than
  leaving it to be inferred.

## 3. No verification in the bank

Upstream's `verify_align` cross-reads the two books. It is **not** ported, and
neither is any other check (user decision, 2026-11-28): the bank records, it
does not judge.

`record_mismatch(simsec, subject_id, detail)` therefore stores whatever the
caller hands it, and deciding what counts as an anomaly belongs to
`service/fly_runner.py`. The obvious candidate once the loop exists is a
`decide` with no matching `step` on the same simsec, or the reverse — but that
is the runner's call to make, not the bank's.

`detail` is copied on the way in, so a caller mutating its own dict afterwards
cannot rewrite history.

## 4. Timeline

`read_actsec()` returns `balance_past` plus `balance_cancel` (suffixed
`_cancelled`), sorted by simsec. Read-only: it never withdraws or pops.

A stable sort preserves within-simsec call order, so `decide` precedes the
`step` it caused. Pending deposits never appear — but in a record-only account
there are none, by construction.

`balance_cancel` is empty in practice (存了就取 leaves no window in which to
cancel). It is still collected: if anything ever does cancel a record, the
timeline must say so rather than silently drop it.

### CSV schema

`repo/actsec_store.py`, columns mirroring `save_actsec_csv`:

```
simsec , subjectID , groupID , exec_type , exec_detail
```

`groupID` is the cell type or episode tag (the slot AnchorAS uses for `ppsid`).
Rotation: 14 days, matching the upstream TODO for a SQL store. CSV now;
`flush_timeline` / `rotate` are kept as the seam so a SQL backend drops in
without touching `bank/`.

## 5. Cost of having no brain-side account

With a `FlySimsec_bank` the dopamine window was 200 separate rights at simsec
`t..t+199`, drained one per step, so it was sustained by construction. Without
one, `service/reward.py` owns the window itself — and the kernel clears `ext`
every step while `run(n_steps)` loops entirely inside Rust, so Python cannot
inject mid-run.

A naive implementation would land the 200 ms signal as a single-step impulse.
**Settled at stage D** by chunking: `FlyRunner._advance` runs one `run(n)` when
the window is closed, and `n_steps` iterations of inject → `run(1)` →
`tick(1)` while it is open. 200 FFI crossings instead of 1, paid only during
the window. `AversiveSignal` injects but never advances the kernel, so the
per-step guarantee does not depend on call order.

See [ARCHITECTURE.md §8](ARCHITECTURE.md#8-resolved).

## 6. Not ported

- `transfer()` — stays `NotImplementedError`. Nothing moves rights between
  accounts.
- `verify_align()` — see §3. `has_executed()` went with it; it was extracted
  only to express that method's predicates.
- `TsSimsec_bank` and its vocabulary (`cutLig` / `grnOn` / `nocut` /
  `decision`) — the brain-side account is not wanted, and those types are
  specific to AnchorAS anyway.
- `couple` / `decouple` — no multi-agent coupling here. If a second fly is
  ever added, that is where it goes.
