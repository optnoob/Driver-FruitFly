/**
 * Provenance panel.
 *
 * Exists so the distinction between measured and invented is on screen rather
 * than buried in a README. Fed straight from `Fly.provenance()` in sim/loop.py.
 */

import { useFlyStream } from '../lib/flyStream'

const MEASURED: [string, string][] = [
  ['Wiring', 'MaleCNS v1.0 directed connectome'],
  ['Edge sign', 'from predicted presynaptic neurotransmitter'],
  ['Soma positions', 'measured 8 nm coordinates'],
]

export default function Provenance() {
  const { frame } = useFlyStream()
  const p = frame?.provenance

  return (
    <section className="panel provenance">
      <h2>What is and is not biological</h2>

      <h3>
        Measured <span className="tag tag-measured">from the fly</span>
      </h3>
      <ul>
        {MEASURED.map(([k, v]) => (
          <li key={k}>
            <strong>{k}</strong> — {v}
          </li>
        ))}
      </ul>

      <h3>
        Invented <span className="tag tag-invented">chosen by us</span>
      </h3>
      <ul>
        <li>
          <strong>Dynamics</strong> — LIF time constants, thresholds and
          synaptic gain are modelling choices, not measured physiology.
        </li>
        <li>
          <strong>Retina</strong> — pixels bind to R1–R6 by a PCA ranking of
          soma position. Real photoreceptors have optical axes set by corneal
          geometry we do not have.
        </li>
        <li>
          <strong>Motor</strong> — DNp20/DNpe017 → steering/throttle is an
          engineered assignment.
        </li>
        <li>
          <strong>Reward</strong> — collisions inject an artificial current
          into PPL101. Plasticity is disabled in v0.
        </li>
      </ul>

      <p className="caveat">
        This cannot demonstrate that a fly can drive, or learn to. Only the
        wiring comes from the animal; everything that produces motion is
        engineering. The brain view shows cell-body positions only — no
        neurites, no synaptic paths — and point brightness is normalised per
        frame, so it reads as relative activity, not absolute rate.
      </p>

      {p && (
        <dl className="rates">
          <div>
            <dt>neurons</dt>
            <dd>{p.nNeurons.toLocaleString()}</dd>
          </div>
          <div>
            <dt>edges</dt>
            <dd>{p.nEdges.toLocaleString()}</dd>
          </div>
          <div>
            <dt>dataset</dt>
            <dd>{p.dataset}</dd>
          </div>
          <div>
            <dt>licence</dt>
            <dd>{p.license}</dd>
          </div>
        </dl>
      )}

      {p?.attribution && (
        <p className="attribution-data">
          Connectome data: {p.attribution}. Used under CC BY 4.0.
        </p>
      )}
    </section>
  )
}
