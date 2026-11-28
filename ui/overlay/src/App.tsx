/**
 * MODIFIED from fly-connectome-template's src/App.tsx.
 *
 * The template is replay-driven: its own rAF clock advances `time`, and
 * `frameAt(replay, time)` picks a frame out of an uploaded JSON file. This
 * version adds a third source — a live WebSocket from the Python worker —
 * and prefers it when connected.
 *
 * What changed, and nothing else:
 *   - `useFlyStream()` + `restrictToAtlas()` provide a live frame.
 *   - `frame` is the live frame if streaming, otherwise the replay frame.
 *   - the playback controls and time slider are disabled while live, because
 *     the worker owns the clock; the local one would just disagree.
 *   - the model-status block reports LIVE, including how many body IDs the
 *     atlas could not draw.
 *
 * `BrainScene`, `FlyScene` and `Attribution` are untouched. Attribution stays
 * mounted: the template's licence requires it (see /ATTRIBUTION.md).
 */

import { useEffect, useRef, useState } from 'react';
import { BrainScene } from './components/BrainScene';
import { FlyScene } from './components/FlyScene';
import { Environment } from './components/Environment';
import { Attribution } from './components/Attribution';
import { asset, loadAtlas, type Atlas } from './lib/atlas';
import { frameAt, parseReplay, type ModelReplay } from './lib/replay';
import { restrictToAtlas, useFlyStream } from './lib/flyStream';

export function App() {
  const [atlas, setAtlas] = useState<Atlas | null>(null);
  const [error, setError] = useState('');
  const [replay, setReplay] = useState<ModelReplay | null>(null);
  const [playing, setPlaying] = useState(true), [time, setTime] = useState(0);
  const file = useRef<HTMLInputElement>(null);
  const duration = replay?.frames.at(-1)?.time ?? 30;

  const live = useFlyStream();
  const streaming = live.status === 'live' && live.frame !== null;

  useEffect(() => {
    const abort = new AbortController();
    void loadAtlas(abort.signal).then(setAtlas).catch(e => { if (!abort.signal.aborted) setError(String(e)); });
    return () => abort.abort();
  }, []);
  useEffect(() => {
    // The worker owns the clock while streaming; running ours too would make
    // the displayed time disagree with the frames being rendered.
    if (!playing || streaming) return;
    let previous = performance.now(), frame = 0;
    const step = (now: number) => {
      const delta = document.hidden ? 0 : Math.min(.1, (now - previous) / 1000); previous = now;
      setTime(value => Math.min(duration, value + delta));
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [playing, duration, streaming]);
  useEffect(() => { if (time >= duration) setPlaying(false); }, [time, duration]);

  const accept = (value: unknown) => {
    if (!atlas) throw Error('Wait for the atlas to load.');
    const validated = parseReplay(value, atlas.visibleIds);
    setReplay(validated); setTime(0); setPlaying(false); setError('');
  };
  const example = async () => {
    try { const response = await fetch(asset('examples/model-output.example.json')); if (!response.ok) throw Error('Example unavailable.'); accept(await response.json()); }
    catch (e) { setError(String(e)); }
  };

  // Live frames must be filtered to IDs the atlas actually draws, or they
  // silently do nothing. `dropped` makes that loss visible.
  const restricted = atlas ? restrictToAtlas(live.frame, atlas.visibleIds) : { frame: null, dropped: 0 };
  const frame = streaming ? restricted.frame : (replay ? frameAt(replay, time) : null);
  const shownTime = streaming ? (live.frame?.time ?? 0) : time;

  return <>
    <header><h1>FRUITFLYLIGHT</h1><span>HighwayEnv / MaleCNS anatomy / live LIF kernel</span><a href="https://github.com/cobanov/fly-connectome-template#readme">Template guide ↗</a></header>
    <main>
      <div className="toolbar">
        <span className="status">{streaming ? 'LIVE' : playing ? 'Running' : 'Paused'} · {shownTime.toFixed(2)} s</span>
        <div className="controls">
          <button disabled={streaming} onClick={() => { setTime(0); setPlaying(false); }}>Reset</button>
          <button disabled={streaming} onClick={() => { if (time >= duration) setTime(0); setPlaying(!playing); }}>{playing ? 'Pause' : 'Play'}</button>
          <button disabled={!atlas || streaming} onClick={() => void example()}>Load synthetic example</button>
          <button disabled={!atlas || streaming} onClick={() => file.current?.click()}>Load model JSON</button>
          {replay && !streaming && <button onClick={() => { setReplay(null); setTime(0); setPlaying(false); }}>Clear output</button>}
          <input ref={file} hidden type="file" accept=".json,application/json" onChange={async event => {
            const selected = event.target.files?.[0]; event.target.value = ''; if (!selected) return;
            try { if (selected.size > 10 * 1024 * 1024) throw Error('Replay must be under 10 MB.'); accept(JSON.parse(await selected.text())); } catch (e) { setError(String(e)); }
          }} />
        </div>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="workbench">
        <section className="panel environment-panel"><h2>01 / ENVIRONMENT <span>highway-v0</span></h2><Environment time={time} /><div className="panel-bottom">Gymnasium HighwayEnv · motor decode is an engineered assignment</div></section>
        <section className="panel brain-panel"><h2>02 / BRAIN SOMA ATLAS <span>MaleCNS v1.0</span></h2>
          {atlas ? <BrainScene atlas={atlas} frame={frame} /> : <p className="loading" role="status">Loading measured anatomy…</p>}
          <div className="panel-bottom">{atlas?.visibleIds.size.toLocaleString('en-US') ?? '…'} measured somata <a href={asset('data/brain-atlas/NOTICE.md')}>Data notice ↗</a></div>
        </section>
        <section className="panel fly-panel"><h2>03 / BODY <span>Flybody</span></h2><FlyScene /><div className="panel-bottom">Anatomical mesh · no motor simulation <span>Drag to rotate</span></div></section>
      </div>
      <section className="model-status" aria-label="Model provenance">
        <strong>{streaming ? 'LIVE LIF KERNEL' : replay ? `${replay.source.kind.toUpperCase()} OUTPUT` : 'ANATOMY ONLY'}</strong>
        {streaming && live.frame ? <>
          <p>
            {live.frame.provenance.nNeurons?.toLocaleString('en-US')} neurons ·{' '}
            {live.frame.provenance.nEdges?.toLocaleString('en-US')} edges ·{' '}
            {live.frame.provenance.environment}
          </p>
          <p>Normalization: per frame, relative to {live.frame.peakRateHz.toFixed(1)} Hz peak. Brightness is relative activity, not an absolute firing rate.</p>
          <p>
            {live.frame.values.length.toLocaleString('en-US')} of{' '}
            {live.frame.activeCells.toLocaleString('en-US')} active cells sent (top-K)
            {restricted.dropped > 0 && <> · {restricted.dropped.toLocaleString('en-US')} outside the drawn atlas</>}
          </p>
          <p>Only the wiring is measured. The dynamics, the pixel→photoreceptor mapping, the motor decoder and the reward are all engineering choices — see the ENVIRONMENT panel.</p>
        </> : <p>{replay ? replay.source.name : 'No neural model connected. No activity is generated by default. Start the worker with `python start.py`.'}</p>}
        {replay && !streaming && <><p>Normalization: {replay.source.normalization}</p><p>{replay.source.kind === 'synthetic' ? 'Demonstration values only; not neural activity and not driven by the stimulus.' : 'Source category is declared by the uploaded file, not independently verified by this viewer.'}</p></>}
        <label>Experiment time <input type="range" aria-label="Experiment time" disabled={streaming} min="0" max={duration} step=".01" value={streaming ? 0 : time} onChange={event => setTime(Number(event.target.value))} /><span>{streaming ? 'driven by the worker' : `${duration.toFixed(1)} s`}</span></label>
      </section>
      <details><summary>Scientific scope &amp; customization</summary><p>The atlas contains curated cell-body positions, not neurite morphology or synaptic edges. Points keep native proportions. Missing soma locations are never generated. The brain filter selects optic, central and descending classes; it is not a complete brain segmentation.</p><p>A lit point means that cell body's neuron fired — never that signal travelled along a path between points, because the atlas holds no edges.</p><p>Dataset creators: FlyEM / HHMI Janelia, University of Cambridge, MRC Laboratory of Molecular Biology and Google Research. <a href="https://male-cns.janelia.org/download/">MaleCNS data and publication</a>, CC BY 4.0. <a href={asset('data/brain-atlas/manifest.json')}>Exact source, filters and hashes</a>.</p><p>Template code has a custom attribution-required license. Keep the linked template/author credit in your web UI and repository README. Third-party assets retain their own licenses.</p></details>
    </main>
    <Attribution />
  </>;
}
