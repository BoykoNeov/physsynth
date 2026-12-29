//! A plain open pipe end — how sound leaves a tube with no flange, as a small passive circuit.
//!
//! The end of a real pipe is neither the ideal `p = 0` nor a plain resistor. Low notes come back
//! almost whole and high ones mostly leave (the end radiates as `(ka)^2/4`), and the air just
//! outside moves with the air inside, so the tube acts longer than it is by `0.6127 a`. Levine &
//! Schwinger (1948) solved the case exactly; the analysis crate's `open_end` evaluates them.
//!
//! The circuit is Aarts's ("Passive network representation of the radiation impedance of an
//! unflanged circular pipe", arXiv 2612.05873, table 1, design B with five resonant branches): the
//! end's admittance over the tube's own `S / (rho0 c0)`, with `s = j ka`,
//!
//! ```text
//! Y(s) = 1/(s M) + G + 1/(R0 + s L0) + sum_i 1/(R_i + s L_i + 1/(s C_i))
//! ```
//!
//! Every part is positive, so it is passive whatever its accuracy, and `s` is dimensionless, so one
//! table serves every tube and gas. `M = 0.612701` and `G + 1/R0 = 1/(4 M^2)` give both
//! low-frequency limits. Measured against the exact theory (`tests/open_end.rs`): the impedance is
//! right to 0.08% for `ka <= 3.5` and 0.11% up to 3.83, where the first round higher mode starts to
//! travel and a one-dimensional tube stops being a tube (26 kHz at 8 mm).
//!
//! Each branch is stepped by the trapezoidal rule and is local to the end node, so the node's solve
//! stays one scalar equation and the bore's `lambda <= 1` is unchanged. The parts that store
//! (`M`, `L`, `C`) are counted in the bore's energy; what the resistors take is what has radiated.

/// `(L, R, 1/C)` of each series branch: the extra air's mass, the resistor–inductor, and the five
/// resonant ones.
pub const BRANCHES: [(f64, f64, f64); 7] = [
    (0.612701, 0.0, 0.0),
    (30.076, 15.120, 0.0),
    (3236.7, 36.305, 1.0 / 2.0987e-5),
    (49.349, 9.6663, 1.0 / 1.3078e-3),
    (0.57588, 3.2449, 1.0 / 0.10234),
    (6.2299, 9.0108, 1.0 / 9.4467e-3),
    (0.28908, 5.6016e-7, 1.0 / 0.034160),
];

/// The bare conductance beside them, `G`.
pub const CONDUCTANCE: f64 = 0.59981;

/// `(re, im)` of the end's admittance over `S / (rho0 c0)` at a complex `s a / c0`.
pub(crate) fn admittance(s: crate::complex::Cx) -> crate::complex::Cx {
    use crate::complex::cx;
    let one = cx(1.0, 0.0);
    BRANCHES
        .iter()
        .fold(cx(CONDUCTANCE, 0.0), |y, &(l, r, stiff)| {
            y + one / (s * l + cx(r, 0.0) + cx(stiff, 0.0) / s)
        })
}

/// One branch at the bore's timestep.
#[derive(Debug, Clone, Copy)]
struct Branch {
    l: f64,
    r: f64,
    stiff: f64,
    /// `k / 2L`: what a unit of drive adds to the branch's mean flow.
    push: f64,
    /// `1 + push (R + (k/2) / C)`.
    den: f64,
}

/// The open end of one tube at one timestep, in the tube's own units.
#[derive(Debug, Clone)]
pub struct OpenEnd {
    /// The timestep over the time sound takes to cross one radius.
    k: f64,
    /// `rho0 c0 / S`.
    z0: f64,
    /// `a / (c0 Z0)`: Joules per unit of the circuit's own energy.
    joules: f64,
    branches: [Branch; BRANCHES.len()],
    /// Flow out per unit of the node's mean pressure.
    gain: f64,
}

impl OpenEnd {
    /// Flow out per unit of the opening's mean pressure.
    pub(crate) fn gain(&self) -> f64 {
        self.gain
    }

    pub(crate) fn new(a: f64, c0: f64, z0: f64, k: f64) -> OpenEnd {
        let k = k * c0 / a;
        let branches = BRANCHES.map(|(l, r, stiff)| {
            let push = 0.5 * k / l;
            Branch {
                l,
                r,
                stiff,
                push,
                den: 1.0 + push * (r + 0.5 * k * stiff),
            }
        });
        let sum: f64 = branches.iter().map(|b| b.push / b.den).sum();
        OpenEnd {
            k,
            z0,
            joules: a / (c0 * z0),
            gain: (CONDUCTANCE + sum) / z0,
            branches,
        }
    }
}

/// What the air outside one end remembers: each branch's flow and its capacitor's pressure.
#[derive(Debug, Clone, Default)]
pub(crate) struct EndState {
    flow: [f64; BRANCHES.len()],
    held: [f64; BRANCHES.len()],
}

impl EndState {
    /// Solve the end node with its circuit: `p_rigid` is the node's step as if the end were shut,
    /// `a` its compliance rate. Returns the node's new pressure and the flow out, and adds what
    /// radiated to `radiated`.
    pub(crate) fn drain(
        &mut self,
        end: &OpenEnd,
        p_rigid: f64,
        p_old: f64,
        a: f64,
        radiated: &mut f64,
    ) -> (f64, f64) {
        let memory = self.memory(end);
        let b = 0.5 * end.gain;
        let p_new = (a * p_rigid - b * p_old - memory) / (a + b);
        let mean = 0.5 * (p_new + p_old);
        self.advance(end, mean, radiated);
        (p_new, end.gain * mean + memory)
    }

    /// The flow out over the next step if the pressure stayed at zero.
    pub(crate) fn memory(&self, end: &OpenEnd) -> f64 {
        end.branches
            .iter()
            .zip(self.flow.iter().zip(&self.held))
            .map(|(b, (&i, &v))| (i - b.push * v) / b.den)
            .sum::<f64>()
            / end.z0
    }

    /// Step the branches under the opening's mean pressure, booking what radiated.
    pub(crate) fn advance(&mut self, end: &OpenEnd, mean: f64, radiated: &mut f64) {
        let mut lost = CONDUCTANCE * mean * mean;
        for (b, (i, v)) in end
            .branches
            .iter()
            .zip(self.flow.iter_mut().zip(&mut self.held))
        {
            let flow = (*i + b.push * (mean - *v)) / b.den;
            *i = 2.0 * flow - *i;
            *v += end.k * b.stiff * flow;
            lost += b.r * flow * flow;
        }
        *radiated += end.joules * end.k * lost;
    }

    /// Energy held outside the end (J): the moving air and the resonant branches.
    pub(crate) fn energy(&self, end: &OpenEnd) -> f64 {
        let twice: f64 = end
            .branches
            .iter()
            .zip(self.flow.iter().zip(&self.held))
            .map(|(b, (&i, &v))| {
                let spring = if b.stiff > 0.0 { v * v / b.stiff } else { 0.0 };
                b.l * i * i + spring
            })
            .sum();
        0.5 * end.joules * twice
    }
}
