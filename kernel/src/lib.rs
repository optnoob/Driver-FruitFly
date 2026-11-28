//! FruitFlyLight — event-driven leaky integrate-and-fire kernel.
//!
//! Substrate: MaleCNS v1.0, ~166,700 neurons / ~25,582,938 directed edges,
//! held as a CSR matrix keyed by *presynaptic* index so that one spiking
//! neuron's outgoing weights are a single contiguous run.
//!
//! The dynamics below are a modelling choice, not measured fly physiology.
//! See `docs/INTERFACES.md`.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Neurons below this count are updated serially — rayon's fork/join overhead
/// exceeds the work for small graphs (and for unit tests).
const PARALLEL_THRESHOLD: usize = 8_192;

/// Free parameters of the LIF model. None of these are measured values.
#[pyclass]
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Integration step, ms. One step == one millisecond of simulated time.
    #[pyo3(get, set)]
    pub dt_ms: f32,
    /// Membrane time constant, ms.
    #[pyo3(get, set)]
    pub tau_m_ms: f32,
    /// Synaptic current decay constant, ms.
    #[pyo3(get, set)]
    pub tau_syn_ms: f32,
    #[pyo3(get, set)]
    pub v_rest: f32,
    #[pyo3(get, set)]
    pub v_reset: f32,
    #[pyo3(get, set)]
    pub v_thresh: f32,
    /// Absolute refractory period, ms.
    #[pyo3(get, set)]
    pub refrac_ms: f32,
    /// Scales raw synapse counts into membrane current. THE critical free
    /// parameter: too low and the net falls silent, too high and it seizes.
    #[pyo3(get, set)]
    pub syn_gain: f32,
    /// Constant leak current applied to every neuron (background drive).
    #[pyo3(get, set)]
    pub i_bias: f32,
}

#[pymethods]
impl Params {
    #[new]
    #[pyo3(signature = (
        dt_ms = 1.0,
        tau_m_ms = 20.0,
        tau_syn_ms = 5.0,
        v_rest = 0.0,
        v_reset = 0.0,
        v_thresh = 1.0,
        refrac_ms = 2.0,
        syn_gain = 0.01,
        i_bias = 0.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dt_ms: f32,
        tau_m_ms: f32,
        tau_syn_ms: f32,
        v_rest: f32,
        v_reset: f32,
        v_thresh: f32,
        refrac_ms: f32,
        syn_gain: f32,
        i_bias: f32,
    ) -> PyResult<Self> {
        if dt_ms <= 0.0 || tau_m_ms <= 0.0 || tau_syn_ms <= 0.0 {
            return Err(PyValueError::new_err("dt and time constants must be > 0"));
        }
        if v_thresh <= v_reset {
            return Err(PyValueError::new_err("v_thresh must exceed v_reset"));
        }
        Ok(Self {
            dt_ms,
            tau_m_ms,
            tau_syn_ms,
            v_rest,
            v_reset,
            v_thresh,
            refrac_ms,
            syn_gain,
            i_bias,
        })
    }

    fn __repr__(&self) -> String {
        format!("{self:?}")
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            dt_ms: 1.0,
            tau_m_ms: 20.0,
            tau_syn_ms: 5.0,
            v_rest: 0.0,
            v_reset: 0.0,
            v_thresh: 1.0,
            refrac_ms: 2.0,
            syn_gain: 0.01,
            i_bias: 0.0,
        }
    }
}

#[pyclass]
pub struct Kernel {
    // ---- immutable substrate (CSR by presynaptic row) ----
    row_ptr: Vec<u32>, // len N + 1
    col_idx: Vec<u32>, // len E
    weight: Vec<f32>,  // len E, signed by presynaptic neurotransmitter

    // ---- mutable state, all len N ----
    v: Vec<f32>,
    i_syn: Vec<f32>,
    ext: Vec<f32>,
    refrac: Vec<u16>,
    spike_count: Vec<u32>,

    // double-buffered spike lists, so (b) reads one while (d) fills the other
    spikes_cur: Vec<u32>,
    spikes_next: Vec<u32>,

    params: Params,
    // precomputed per-step decay factors
    syn_decay: f32,
    membrane_k: f32,
    refrac_steps: u16,

    n: usize,
    steps_elapsed: u64,
    // xorshift state for `reset(seed)` jitter
    rng: u64,
}

impl Kernel {
    fn recompute_derived(&mut self) {
        let p = self.params;
        self.syn_decay = (-p.dt_ms / p.tau_syn_ms).exp();
        self.membrane_k = p.dt_ms / p.tau_m_ms;
        self.refrac_steps = (p.refrac_ms / p.dt_ms).round().max(0.0) as u16;
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64* — deterministic given the seed, good enough for jitter.
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u32 << 24) as f32
    }

    /// One millisecond of simulated time. See `docs/ARCHITECTURE.md` §2.
    fn step_once(&mut self) {
        let n = self.n;
        let p = self.params;

        // ---- (a) synaptic current decays toward zero -------------------
        let decay = self.syn_decay;
        if n >= PARALLEL_THRESHOLD {
            self.i_syn.par_iter_mut().for_each(|c| *c *= decay);
        } else {
            self.i_syn.iter_mut().for_each(|c| *c *= decay);
        }

        // ---- (b) event-driven propagation ------------------------------
        // Serial by design. ~500 spikers x ~153 out-edges is ~77k adds, i.e.
        // microseconds. A parallel scatter would need atomics or 16 x 667 KB
        // thread-local buffers whose reduction (N x threads adds) costs more
        // than the scatter. Revisit only if mean rates go far above ~5 Hz.
        let gain = p.syn_gain;
        for &s in &self.spikes_cur {
            let lo = self.row_ptr[s as usize] as usize;
            let hi = self.row_ptr[s as usize + 1] as usize;
            // Slices hoist the bounds checks out of the inner loop.
            let targets = &self.col_idx[lo..hi];
            let weights = &self.weight[lo..hi];
            for (&t, &w) in targets.iter().zip(weights.iter()) {
                // SAFETY-equivalent: t < N is guaranteed by `from_arrays`,
                // which validates every column index at load time.
                self.i_syn[t as usize] += w * gain;
            }
        }

        // ---- (c) membrane update, (d) threshold ------------------------
        // Fused: both are per-neuron. The threshold crossings are collected
        // per-chunk then concatenated, which keeps (d) parallel without an
        // atomic push.
        let k = self.membrane_k;
        let refrac_steps = self.refrac_steps;

        // Take the spike buffer out of `self` so the field borrows below cannot
        // conflict with it; it goes back via `swap` at the end.
        let mut spikes_next = std::mem::take(&mut self.spikes_next);
        spikes_next.clear();

        let v = &mut self.v;
        let i_syn = &self.i_syn;
        let ext = &self.ext;
        let refrac = &mut self.refrac;
        let spike_count = &mut self.spike_count;

        // Chunked so each chunk owns a disjoint index range and can report its
        // own spikes; chunk size is a cache-residency guess, not tuned.
        const CHUNK: usize = 16_384;

        let fire = |v: &mut [f32],
                    refrac: &mut [u16],
                    spike_count: &mut [u32],
                    i_syn: &[f32],
                    ext: &[f32],
                    base: usize,
                    out: &mut Vec<u32>| {
            for i in 0..v.len() {
                if refrac[i] > 0 {
                    refrac[i] -= 1;
                    v[i] = p.v_reset; // clamped for the whole refractory period
                    continue;
                }
                let drive = i_syn[i] + ext[i] + p.i_bias;
                v[i] += (-(v[i] - p.v_rest) + drive) * k;
                if v[i] >= p.v_thresh {
                    v[i] = p.v_reset;
                    refrac[i] = refrac_steps;
                    spike_count[i] = spike_count[i].saturating_add(1);
                    out.push((base + i) as u32);
                }
            }
        };

        if n >= PARALLEL_THRESHOLD {
            let mut per_chunk: Vec<Vec<u32>> = v
                .par_chunks_mut(CHUNK)
                .zip(refrac.par_chunks_mut(CHUNK))
                .zip(spike_count.par_chunks_mut(CHUNK))
                .zip(i_syn.par_chunks(CHUNK))
                .zip(ext.par_chunks(CHUNK))
                .enumerate()
                .map(|(ci, ((((vc, rc), sc), ic), ec))| {
                    let mut out = Vec::new();
                    fire(vc, rc, sc, ic, ec, ci * CHUNK, &mut out);
                    out
                })
                .collect();
            // Chunks are in index order, so concatenating keeps spikes sorted —
            // which in turn keeps (b)'s row accesses monotonic next step.
            for mut c in per_chunk.drain(..) {
                spikes_next.append(&mut c);
            }
        } else {
            fire(v, refrac, spike_count, i_syn, ext, 0, &mut spikes_next);
        }

        // `spikes_cur` becomes the scratch buffer for the next step, so both
        // allocations are reused for the whole run.
        self.spikes_next = std::mem::replace(&mut self.spikes_cur, spikes_next);

        // ---- external input is per-tick, never sticky ------------------
        if n >= PARALLEL_THRESHOLD {
            self.ext.par_iter_mut().for_each(|e| *e = 0.0);
        } else {
            self.ext.iter_mut().for_each(|e| *e = 0.0);
        }

        self.steps_elapsed += 1;
    }
}

#[pymethods]
impl Kernel {
    /// Build from CSR arrays. Prefer `flylight.kernel.load_npz()` on the Python
    /// side, which reads `data/derived/graph.npz` and calls this.
    #[staticmethod]
    #[pyo3(signature = (row_ptr, col_idx, weight, params = None))]
    fn from_arrays(
        row_ptr: PyReadonlyArray1<u32>,
        col_idx: PyReadonlyArray1<u32>,
        weight: PyReadonlyArray1<f32>,
        params: Option<Params>,
    ) -> PyResult<Self> {
        let row_ptr = row_ptr.as_slice()?.to_vec();
        let col_idx = col_idx.as_slice()?.to_vec();
        let weight = weight.as_slice()?.to_vec();

        if row_ptr.len() < 2 {
            return Err(PyValueError::new_err("row_ptr must have length N + 1 >= 2"));
        }
        if col_idx.len() != weight.len() {
            return Err(PyValueError::new_err(format!(
                "col_idx ({}) and weight ({}) must be the same length",
                col_idx.len(),
                weight.len()
            )));
        }
        let n = row_ptr.len() - 1;
        let e = col_idx.len();
        if row_ptr[0] != 0 || row_ptr[n] as usize != e {
            return Err(PyValueError::new_err(
                "row_ptr must start at 0 and end at len(col_idx)",
            ));
        }
        // Validate once here so the hot inner loop in (b) needs no checks.
        if row_ptr.windows(2).any(|w| w[1] < w[0]) {
            return Err(PyValueError::new_err("row_ptr must be non-decreasing"));
        }
        if let Some(&bad) = col_idx.iter().find(|&&c| c as usize >= n) {
            return Err(PyIndexError::new_err(format!(
                "column index {bad} out of range for N = {n}"
            )));
        }

        let mut k = Self {
            row_ptr,
            col_idx,
            weight,
            v: vec![0.0; n],
            i_syn: vec![0.0; n],
            ext: vec![0.0; n],
            refrac: vec![0; n],
            spike_count: vec![0; n],
            spikes_cur: Vec::with_capacity(n / 32),
            spikes_next: Vec::with_capacity(n / 32),
            params: params.unwrap_or_default(),
            syn_decay: 0.0,
            membrane_k: 0.0,
            refrac_steps: 0,
            n,
            steps_elapsed: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
        };
        k.recompute_derived();
        let rest = k.params.v_rest;
        k.v.iter_mut().for_each(|x| *x = rest);
        Ok(k)
    }

    /// Add external current to specific neurons, applied on the next step only.
    /// Called by `retina.py` and `reward.py`; indices need not be unique.
    fn inject(&mut self, indices: PyReadonlyArray1<u32>, currents: PyReadonlyArray1<f32>) -> PyResult<()> {
        if indices.len() != currents.len() {
            return Err(PyValueError::new_err("indices and currents length mismatch"));
        }
        let idx = indices.as_slice()?;
        let cur = currents.as_slice()?;
        for (&i, &c) in idx.iter().zip(cur.iter()) {
            let i = i as usize;
            if i >= self.n {
                return Err(PyIndexError::new_err(format!(
                    "neuron index {i} out of range for N = {}",
                    self.n
                )));
            }
            self.ext[i] += c;
        }
        Ok(())
    }

    /// Advance `n_steps` milliseconds of simulated time.
    ///
    /// The GIL is released for the whole run, so this is one FFI crossing per
    /// *action* rather than per millisecond.
    fn run(&mut self, py: Python<'_>, n_steps: usize) {
        py.allow_threads(|| {
            for _ in 0..n_steps {
                self.step_once();
            }
        });
    }

    /// Spikes per neuron since the last call. Reading clears the accumulator,
    /// so `motor.py` gets exactly one window's worth.
    fn spike_counts<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let out = PyArray1::from_slice(py, &self.spike_count);
        self.spike_count.iter_mut().for_each(|c| *c = 0);
        out
    }

    /// Spike counts without clearing — for the UI, which must not consume the
    /// window that the motor decoder depends on.
    fn peek_spike_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.spike_count)
    }

    /// Indices that fired on the most recent step.
    fn last_spikes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.spikes_cur)
    }

    fn voltages<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.v)
    }

    /// Clear all state. `jitter` spreads initial voltages over
    /// [v_rest, v_rest + jitter) so the net does not start perfectly
    /// synchronised, which produces an artificial opening volley.
    #[pyo3(signature = (seed = 0, jitter = 0.0))]
    fn reset(&mut self, seed: u64, jitter: f32) {
        self.rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        self.i_syn.iter_mut().for_each(|x| *x = 0.0);
        self.ext.iter_mut().for_each(|x| *x = 0.0);
        self.refrac.iter_mut().for_each(|x| *x = 0);
        self.spike_count.iter_mut().for_each(|x| *x = 0);
        self.spikes_cur.clear();
        self.spikes_next.clear();
        self.steps_elapsed = 0;
        let (rest, n) = (self.params.v_rest, self.n);
        for i in 0..n {
            self.v[i] = rest + if jitter > 0.0 { self.next_f32() * jitter } else { 0.0 };
        }
    }

    #[getter]
    fn n_neurons(&self) -> usize {
        self.n
    }

    #[getter]
    fn n_edges(&self) -> usize {
        self.col_idx.len()
    }

    #[getter]
    fn steps_elapsed(&self) -> u64 {
        self.steps_elapsed
    }

    /// Simulated milliseconds since the last reset.
    #[getter]
    fn time_ms(&self) -> f64 {
        self.steps_elapsed as f64 * self.params.dt_ms as f64
    }

    #[getter]
    fn params(&self) -> Params {
        self.params
    }

    #[setter]
    fn set_params(&mut self, p: Params) {
        self.params = p;
        self.recompute_derived();
    }

    /// Resident bytes of the substrate, for the UI's status line.
    #[getter]
    fn substrate_bytes(&self) -> usize {
        self.row_ptr.len() * 4 + self.col_idx.len() * 4 + self.weight.len() * 4
    }

    fn __repr__(&self) -> String {
        format!(
            "Kernel(N={}, E={}, t={:.1} ms, substrate={:.0} MB)",
            self.n,
            self.col_idx.len(),
            self.time_ms(),
            self.substrate_bytes() as f64 / 1.048576e6
        )
    }
}

#[pymodule]
fn flylight_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Kernel>()?;
    m.add_class::<Params>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two neurons, 1 -> 0 with a strong weight. Drive 1 past threshold and 0
    /// must fire on a later step.
    fn chain() -> Kernel {
        let mut k = Kernel {
            row_ptr: vec![0, 0, 1],
            col_idx: vec![0],
            weight: vec![100.0],
            v: vec![0.0; 2],
            i_syn: vec![0.0; 2],
            ext: vec![0.0; 2],
            refrac: vec![0; 2],
            spike_count: vec![0; 2],
            spikes_cur: Vec::new(),
            spikes_next: Vec::new(),
            params: Params::default(),
            syn_decay: 0.0,
            membrane_k: 0.0,
            refrac_steps: 0,
            n: 2,
            steps_elapsed: 0,
            rng: 1,
        };
        k.recompute_derived();
        k
    }

    #[test]
    fn propagates_along_an_edge() {
        let mut k = chain();
        k.ext[1] = 100.0;
        for _ in 0..20 {
            k.step_once();
        }
        assert!(k.spike_count[1] > 0, "driven neuron never fired");
        assert!(k.spike_count[0] > 0, "spike did not cross the edge");
    }

    #[test]
    fn silent_net_stays_silent() {
        let mut k = chain();
        for _ in 0..100 {
            k.step_once();
        }
        assert_eq!(k.spike_count, vec![0, 0], "activity invented from nothing");
    }

    #[test]
    fn external_current_does_not_persist() {
        let mut k = chain();
        k.ext[1] = 100.0;
        k.step_once();
        assert_eq!(k.ext[1], 0.0, "ext must be cleared each step");
    }

    #[test]
    fn refractory_period_caps_rate() {
        let mut k = chain();
        k.params.refrac_ms = 5.0;
        k.recompute_derived();
        for _ in 0..100 {
            k.ext[1] = 1e6; // saturating drive
            k.step_once();
        }
        // 100 ms with a 5 ms refractory period allows at most ~17 spikes.
        assert!(k.spike_count[1] <= 20, "rate {} exceeds refractory cap", k.spike_count[1]);
    }

    #[test]
    fn inhibitory_edges_suppress() {
        let mut k = chain();
        k.weight[0] = -100.0;
        k.ext[1] = 100.0;
        for _ in 0..50 {
            k.step_once();
        }
        assert_eq!(k.spike_count[0], 0, "inhibited target should not fire");
    }
}
