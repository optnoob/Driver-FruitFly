/**
 * Environment panel — the template's designated swap point.
 *
 * Shows the HighwayEnv frame the fly is actually being shown, plus the two
 * invented interfaces that turn pixels into steering. Every number the brain
 * did not measure is labelled.
 *
 * Keeps the template's `{time}` prop so App.tsx needs no change here; `time`
 * is used only as the fallback display when no worker is connected.
 */

import { useFlyStream } from '../lib/flyStream'
import type { FlyFrame, Status } from '../lib/flyStream'

const STATUS_TEXT: Record<Status, string> = {
  connecting: 'connecting to sim worker…',
  live: 'live',
  disconnected: 'no sim worker — run `python start.py`',
}

/** Signed bar for values in [-1, 1], centred at zero. */
function Gauge({ label, value }: { label: string; value: number }) {
  const pct = Math.min(Math.abs(value), 1) * 50
  return (
    <div className="gauge">
      <div className="gauge-label">
        <span>{label}</span>
        <span className="gauge-value">
          {value >= 0 ? '+' : ''}
          {value.toFixed(2)}
        </span>
      </div>
      <div className="gauge-track">
        <div className="gauge-midline" />
        <div
          className="gauge-fill"
          style={{ left: value < 0 ? `${50 - pct}%` : '50%', width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

function Readout({ frame }: { frame: FlyFrame }) {
  const t = frame.telemetry
  const asym = t.rate_steer_right_hz - t.rate_steer_left_hz

  return (
    <div className="telemetry">
      <h3>
        Motor decode <span className="tag tag-invented">invented</span>
      </h3>
      <p className="caveat">
        DNp20 left/right asymmetry → steering, DNpe017 rate → throttle. An
        engineered assignment; neither cell's natural role is driving.
      </p>

      <dl className="rates">
        <div>
          <dt>DNp20 left</dt>
          <dd>{t.rate_steer_left_hz.toFixed(1)} Hz</dd>
        </div>
        <div>
          <dt>DNp20 right</dt>
          <dd>{t.rate_steer_right_hz.toFixed(1)} Hz</dd>
        </div>
        <div>
          <dt>asymmetry</dt>
          <dd>
            {asym >= 0 ? '+' : ''}
            {asym.toFixed(1)} Hz
          </dd>
        </div>
        <div>
          <dt>DNpe017</dt>
          <dd>{t.rate_throttle_hz.toFixed(1)} Hz</dd>
        </div>
      </dl>

      <Gauge label="steering" value={t.steering} />
      <Gauge label="throttle" value={t.throttle} />

      <h3>Environment</h3>
      <dl className="rates">
        <div>
          <dt>speed</dt>
          <dd>{t.speed.toFixed(1)} m/s</dd>
        </div>
        <div>
          <dt>episodes</dt>
          <dd>{t.episodes}</dd>
        </div>
        <div>
          <dt>collisions</dt>
          <dd>{t.collisions}</dd>
        </div>
        <div>
          <dt>actions</dt>
          <dd>{t.actions}</dd>
        </div>
      </dl>

      <h3>Kernel</h3>
      <dl className="rates">
        <div>
          <dt>active cells</dt>
          <dd>{frame.activeCells.toLocaleString('en-US')}</dd>
        </div>
        <div>
          <dt>peak rate</dt>
          <dd>{frame.peakRateHz.toFixed(1)} Hz</dd>
        </div>
        <div>
          <dt>ms / step</dt>
          <dd>{t.msPerStep.toFixed(2)}</dd>
        </div>
        <div>
          <dt>vs. realtime</dt>
          <dd>{t.realtimeFactor.toFixed(1)}×</dd>
        </div>
      </dl>

      {t.aversiveActive && (
        <p className="aversive">
          PPL101 aversive current active{' '}
          <span className="tag tag-invented">invented</span>
          <br />
          <span className="caveat">
            Plasticity is off in v0 — this signal is visible but changes
            nothing.
          </span>
        </p>
      )}
    </div>
  )
}

export function Environment({ time }: { time: number }) {
  const { frame, status, rejected } = useFlyStream()

  return (
    <div className="environment">
      <div className="panel-head">
        <span className={`status status-${status}`}>{STATUS_TEXT[status]}</span>
      </div>

      {frame?.envFrame ? (
        <img
          className="env-frame"
          src={`data:image/jpeg;base64,${frame.envFrame}`}
          alt="HighwayEnv scene as rendered to the fly's retina"
        />
      ) : (
        <div className="env-frame env-frame-empty">
          {status === 'live'
            ? 'worker connected, awaiting first frame'
            : `no signal · ${time.toFixed(1)} s`}
        </div>
      )}

      {/* Never render a stale frame as if it were current. */}
      {frame && status === 'live' ? (
        <Readout frame={frame} />
      ) : (
        <p className="caveat">
          No model connected, so no activity is shown. The brain view displays
          anatomy only.
        </p>
      )}

      {rejected > 0 && (
        <p className="caveat">{rejected} frame(s) rejected by the validator</p>
      )}
    </div>
  )
}
