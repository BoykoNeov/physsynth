//! Musical controls for the acoustic bore — `docs/dev/wind-mapping-plan.md`.
//!
//! The bore page takes a tube length and the bell's resistance as a ratio `R/Z0`; a musician sets
//! a pitch and a ring time. This module maps one onto the other. It is an optional helper:
//! [`crate::bore::Params::new`] and its raw arguments are untouched.
//!
//! # Exact at every partial, by a special case
//!
//! The mapping is for a closed–radiating tube at `lambda = 1` (the bore page's only setting), and
//! there it is exact, in pitch and in ring time, at **every** partial. At `lambda = 1` the
//! staggered scheme carries a travelling wave without dispersion; the closed half-cell reflects it
//! with `+1`; and the bell's centred 1×1 solve ([`crate::bore::radiate_node`]) reflects it with
//! exactly
//!
//! ```text
//! rho = (R - Z0) / (R + Z0)
//! ```
//!
//! at every frequency. So one round trip, `2N` steps, multiplies the whole state by `-|rho|`: mode
//! `m` sounds at `(2m - 1) c0 / 4L` and every mode rings for
//!
//! ```text
//! T60 = (2L / c0) ln(1000) / (-ln|rho|)
//! ```
//!
//! The plan's §2 measured both on the one-step map's eigenvalues to `1e-9`. Inverting:
//!
//! ```text
//! L = c0 / (4 f0),     R/Z0 = tanh(3 ln10 L / (c0 T60))
//! ```
//!
//! # The branch
//!
//! `rho` and `1/rho` have the same modulus, so a ring time has two bells: `R < Z0` (`rho < 0`, the
//! open-like end) and `R > Z0` (`rho > 0`). The second makes the bell a closed end — the tube then
//! sounds a whole series an octave up, even harmonics included — so it is not the instrument asked
//! for. `tanh < 1` picks `R < Z0` by construction.
//!
//! Without a bell (the ideal open end) the tube loses nothing and rings forever; the pitch alone is
//! mapped there, the human's call (plan §3).
//!
//! # The reed: the note you hear, by a search on the tube's length
//!
//! A reed on the same tube plays flat of `c0 / 4L` — 62 cents on the reed page's default, a few
//! semitones on a short tube with a soft reed (plan §2) — and no closed form says by how much: the
//! note is a self-oscillation of a nonlinear system. The human's call (plan §3) is that the pitch
//! means the note the reed *plays*, so [`tune_reed_length`] searches the length: it runs the
//! caller's own rig, reads the note off the run's settled tail ([`read_played_note`]) and moves `L`
//! until the note lands within [`ReedSearch::tol_cents`]. The bell rides along: with a ring time,
//! the caller rebuilds it from each trial `L` ([`bell_ratio`]), not from `c0 / 4 f0`.
//!
//! A run is accepted only as **the tube's fundamental**: speaking, settled, and at or below the
//! tube's own note plus [`ReedSearch::squeak_cents`]. Every played fundamental the probe saw was
//! flat of the tube's note, and a squeak can be perfectly steady (plan §6), so "settled" alone
//! would let a squeak steer the search.

//!
//! # A tube with real losses: no closed form, but an exact one to solve
//!
//! Real walls ([`crate::wall_loss`]) and a real open end ([`crate::open_end`]) pull every partial
//! flat by its own amount and let each ring for its own time, so the closed forms above do not
//! hold. The scheme's own resonance condition still is one: [`tube_resonance`] solves it for a
//! complex frequency, for any loss the bore has but the flat `sigma`, and [`RealTube::length_for`] finds
//! the length whose first partial is the pitch. The ring times then follow from the tube's width —
//! the human's call, 2026-12-29 (`docs/dev/wind-loss-plan.md` §5).

use crate::bore::{End, ParamError, Params};
use crate::complex::{cx, Cx};
use crate::open_end;
use crate::tone_hole::{HoleError, ToneHole};
use crate::wall_loss::{WallAir, WallError};
use std::f64::consts::{LN_10, PI};

/// What [`tune_bore`] gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoreTuning {
    /// Tube length (m), `c0 / 4 f0`.
    pub l: f64,
    /// The bell's `R / Z0`, in `(0, 1)` — `None` when no ring time was asked for (the open end).
    pub r_ratio: Option<f64>,
}

/// Why a pitch or a ring time cannot be mapped.
#[derive(Debug, Clone, PartialEq)]
pub enum WindTuningError {
    /// An input was zero, negative or not finite. Names the input.
    NonPositive(&'static str),
}

impl std::fmt::Display for WindTuningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WindTuningError::NonPositive(name) => {
                write!(f, "{name} must be positive and finite.")
            }
        }
    }
}

impl std::error::Error for WindTuningError {}

/// Map a pitch and, with a bell, a ring time onto a closed–radiating bore at `lambda = 1`.
///
/// `t60` is the seconds for every partial's amplitude to fall 60 dB; `None` maps the pitch alone.
///
/// # Errors
/// [`WindTuningError::NonPositive`] when `f0`, `c0` or a given `t60` is not positive and finite.
pub fn tune_bore(f0: f64, t60: Option<f64>, c0: f64) -> Result<BoreTuning, WindTuningError> {
    for (name, v) in [("f0", Some(f0)), ("c0", Some(c0)), ("t60", t60)] {
        if let Some(v) = v {
            if !(v > 0.0 && v.is_finite()) {
                return Err(WindTuningError::NonPositive(name));
            }
        }
    }
    let l = c0 / (4.0 * f0);
    Ok(BoreTuning {
        l,
        r_ratio: t60.map(|t| bell_ratio(l, t, c0)),
    })
}

/// The bell's `R/Z0` that makes every partial of a closed–radiating bore of length `l` at
/// `lambda = 1` ring for `t60` seconds, on the open-like branch — `tanh(3 ln10 L / (c0 T60))`.
pub fn bell_ratio(l: f64, t60: f64, c0: f64) -> f64 {
    (3.0 * LN_10 * l / (c0 * t60)).tanh()
}

/// Partial `m` (from 1) of a closed–open or closed–radiating bore at `lambda = 1`, in Hz.
pub fn bore_partial(m: usize, l: f64, c0: f64) -> f64 {
    (2 * m - 1) as f64 * c0 / (4.0 * l)
}

/// The ring time (s) every partial of a closed–radiating bore at `lambda = 1` has with the bell at
/// `R/Z0 = r_ratio` — [`tune_bore`]'s inverse on its branch.
///
/// `-ln|rho| = 2 atanh(x)` with `x = min(r_ratio, 1/r_ratio)`, so a bell past `Z0` is read on the
/// other branch: the same ring time, but a closed end and another series. Infinite at `r_ratio = 0`
/// (nothing leaves), zero at `r_ratio = 1` (the anechoic bell sends nothing back).
pub fn bore_t60(l: f64, r_ratio: f64, c0: f64) -> f64 {
    let x = r_ratio.min(1.0 / r_ratio);
    3.0 * LN_10 * l / (c0 * x.atanh())
}

// == real losses =================================================================================

/// Partial `m` (from 1) of a tube closed on the left, as the scheme itself plays it: its frequency
/// (Hz) and ring time (s), both exact for the discrete bore whatever its walls, right end and
/// `lambda`. The ring time is infinite when nothing is lost.
///
/// With `zeta = exp(-s k)`, `d = (1 - zeta)/k` and `mean = (1 + zeta)/2` standing for a step's
/// difference and average, the pressure `cos(theta l)` solves every node but the last when
/// `-4 sin^2(theta/2) = (h/c0)^2 (d + mean v)(d + mean t) / zeta`, `v` and `t` being the walls'
/// drag on the flow and on the pressure. The last node's half cell and the end's admittance `Y`
/// then ask for
///
/// ```text
/// cot(N theta) = sin(theta) zeta / (M (d + mean v) mean Y)
/// ```
///
/// A tapered tube has no such shape in closed form: `march` solves its nodes one after another at a
/// trial frequency instead, from the closed end to the other, and the start is its lossless partial.
///
/// With tone holes the partials are counted as the peaks of [`input_impedance`], which is where a
/// reed finds them: past the frequency where open holes let the wave by, they are no longer even.
///
/// `None` when the left end is not closed, the right end is, the bore carries the flat `sigma`, or
/// there is no such partial (a tube so narrow that it does not ring).
pub fn tube_resonance(p: &Params, m: usize) -> Option<(f64, f64)> {
    if p.bc_left != End::Closed || p.bc_right == End::Closed || p.sigma != 0.0 || m == 0 {
        return None;
    }
    let one = cx(1.0, 0.0);
    let tapered = !p.is_cylinder() || p.tone_holes.is_some();
    let miss = |s: Cx| -> Cx {
        if tapered {
            return march(p, s, cx(0.0, 0.0));
        }
        let zeta = (s * -p.k).exp();
        let d = (one - zeta) * (1.0 / p.k);
        let mean = (one + zeta) * 0.5;
        let warped = d / mean;
        let (v, t) = match &p.walls {
            Some(w) => w.drag(warped, 0),
            None => (cx(0.0, 0.0), cx(0.0, 0.0)),
        };
        let series = d + mean * v;
        let x = series * (d + mean * t) * (p.h / p.c0 * (p.h / p.c0)) / zeta;
        // theta = 2 asin(z), z^2 = -x/4
        let z = (x * -0.25).sqrt();
        let log = (cx(-z.im, z.re) + (one - z * z).sqrt()).ln();
        let theta = cx(log.im, -log.re) * 2.0;
        let trig = |a: Cx| {
            let (u, w) = (cx(-a.im, a.re).exp(), cx(a.im, -a.re).exp());
            let sin = (u - w) * 0.5;
            (cx(sin.im, -sin.re), (u + w) * 0.5)
        };
        let (sn, cn) = trig(theta * p.n as f64);
        let y = match p.bc_right {
            End::Radiating => cx(1.0 / p.r_bell, 0.0),
            End::Unflanged => open_end::admittance(warped * (p.radius / p.c0)) * (1.0 / p.z0),
            _ => return cn / sn,
        };
        let out = series * mean * y * p.m[p.n - 1] / zeta;
        cn / sn - trig(theta).0 / out
    };
    // Secant steps from the lossless partial of a tube already lengthened by its end.
    let outside = match p.bc_right {
        End::Unflanged => open_end::BRANCHES[0].0 * p.radius,
        _ => 0.0,
    };
    let start = if p.tone_holes.is_some() {
        2.0 * PI * impedance_peak(p, m)?
    } else if tapered {
        lossless(p, m)? * p.l / (p.l + outside)
    } else {
        (2 * m - 1) as f64 * PI * p.c0 / (2.0 * (p.l + outside))
    };
    let mut s0 = cx(0.0, start);
    let mut s1 = cx(-0.01 * start, start);
    let mut g0 = miss(s0);
    let mut settled = false;
    for _ in 0..80 {
        let g1 = miss(s1);
        let slope = g1 - g0;
        if slope.abs() == 0.0 {
            settled = true;
            break;
        }
        let step = g1 * (s1 - s0) / slope;
        (s0, g0) = (s1, g1);
        s1 = s1 - step;
        if step.abs() <= 1e-12 * s1.abs() {
            settled = true;
            break;
        }
    }
    // A root of a neighbour's is not this partial.
    let near = (s1.im - start).abs() < 0.5 * PI * p.c0 / p.l && s1.im > 0.0;
    if !(settled && near) {
        return None;
    }
    let t60 = if s1.re < 0.0 {
        3.0 * LN_10 / -s1.re
    } else {
        f64::INFINITY
    };
    Some((s1.im / (2.0 * PI), t60))
}

/// How far a bore closed on the left is from ringing freely at the complex frequency `s`: with one
/// unit of pressure at the closed end and a flow `driven` into it, what is left over at the other.
///
/// The scheme's own steps with `p^n = P zeta^-n`, node by node: a segment's flow from the node before
/// it, the next node's pressure from the segment. `zeta`, `d` and `mean` as in [`tube_resonance`].
fn march(p: &Params, s: Cx, driven: Cx) -> Cx {
    let one = cx(1.0, 0.0);
    let zeta = (s * -p.k).exp();
    let d = (one - zeta) * (1.0 / p.k);
    let mean = (one + zeta) * 0.5;
    let warped = d / mean;
    let drag = |i: usize| match &p.walls {
        Some(w) => w.drag(warped, i),
        None => (cx(0.0, 0.0), cx(0.0, 0.0)),
    };
    // What the holes hang on the nodes: on each alone, and between it and the next.
    let zero = cx(0.0, 0.0);
    let (mut own, mut shared) = (Vec::new(), Vec::new());
    if let Some(holes) = &p.tone_holes {
        (own, shared) = (vec![zero; p.n + 1], vec![zero; p.n + 1]);
        for (j, (a, b), y) in holes.admittances(warped, p) {
            let y = y * mean / zeta;
            own[j] = own[j] + y * (a * a);
            own[j + 1] = own[j + 1] + y * (b * b);
            shared[j] = shared[j] + y * (a * b);
        }
    }
    let (mut pressure, mut flow, mut before) = (one, driven, zero);
    for j in 0..p.n {
        let (v, t) = drag(j);
        flow = flow - (d + mean * t) * pressure * p.c[j] / zeta;
        let push = (d + mean * v) * p.m[j];
        if let (Some(&y), Some(&next)) = (own.get(j), shared.get(j)) {
            let last = if j > 0 { shared[j - 1] } else { zero };
            // The next node pulls on this one, and it is this flow that sets it.
            flow = flow - (y + next) * pressure - last * before;
            flow = flow / (one - next * push);
        }
        before = pressure;
        pressure = pressure - push * flow;
    }
    let y = match p.bc_right {
        End::Radiating => cx(1.0 / p.r_bell, 0.0),
        End::Unflanged => open_end::admittance(warped * (p.radius / p.c0)) * (1.0 / p.z0),
        _ => return pressure,
    };
    // The end node's thermal layer; `drag` has no segment `n` to give.
    let t = p
        .walls
        .as_ref()
        .map_or(cx(0.0, 0.0), |w| w.node_drag(warped, p.n));
    flow - ((d + mean * t) * p.c[p.n] + mean * y) * pressure / zeta
}

/// The impedance (Pa s/m³) a steady flow into the closed left end meets at `f` Hz, for the discrete bore
/// itself. `None` as for [`tube_resonance`], and at or above half the sample rate.
pub fn input_impedance(p: &Params, f: f64) -> Option<Cx> {
    let fits = p.bc_left == End::Closed && p.bc_right != End::Closed && p.sigma == 0.0;
    if !(fits && f > 0.0 && f < 0.5 * p.fs) {
        return None;
    }
    let s = cx(0.0, 2.0 * PI * f);
    // What is left over is linear in the flow in, and must be nothing.
    let still = march(p, s, cx(0.0, 0.0));
    let driven = march(p, s, cx(1.0, 0.0)) - still;
    // `march` books a flow at the half step; the pressure it drives is the step's mean.
    let zeta = (s * -p.k).exp();
    Some(driven / still * -1.0 * ((cx(1.0, 0.0) + zeta) * 0.5) / zeta)
}

/// The `m`th peak of the input impedance from below (Hz).
fn impedance_peak(p: &Params, m: usize) -> Option<f64> {
    let step = p.c0 / (80.0 * p.l);
    let size = |f: f64| input_impedance(p, f).map(Cx::abs);
    let (mut before, mut here, mut found) = (0.0, size(step)?, 0);
    for i in 2.. {
        let next = size(i as f64 * step)?;
        if here > before && here >= next {
            found += 1;
            if found == m {
                // The top of the parabola through the three.
                let bend = before - 2.0 * here + next;
                return Some(((i - 1) as f64 + 0.5 * (before - next) / bend) * step);
            }
        }
        (before, here) = (here, next);
    }
    None
}

/// Partial `m` (rad/s) of the same shape without losses and ideally open, found by counting: the
/// marched pressure has changed sign once for every partial below the trial frequency.
fn lossless(p: &Params, m: usize) -> Option<f64> {
    let below = |w: f64| {
        let q = 2.0 / p.k * (0.5 * w * p.k).sin();
        let (mut pressure, mut flow, mut changes) = (1.0f64, 0.0, 0);
        for j in 0..p.n {
            flow += q * q * p.c[j] * pressure;
            let next = pressure - p.m[j] * flow;
            changes += usize::from((next > 0.0) != (pressure > 0.0));
            pressure = next;
        }
        changes
    };
    let (mut lo, mut hi) = (0.0, PI / p.k);
    if below(hi) < m {
        return None;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if below(mid) >= m {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Why a [`RealTube`] cannot be built or tuned.
#[derive(Debug, Clone, PartialEq)]
pub enum RealTubeError {
    /// An input was zero, negative or not finite. Names the input.
    NonPositive(&'static str),
    /// The bore refused the geometry.
    Tube(ParamError),
    /// The walls refused the gas.
    Walls(WallError),
    /// A tone hole does not fit.
    Holes(HoleError),
    /// No places for the holes play the scale on this tube.
    NoScale,
    /// A tube this narrow does not ring at this pitch: friction stops the air before it swings.
    Overdamped,
}

impl std::fmt::Display for RealTubeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RealTubeError::NonPositive(name) => write!(f, "{name} must be positive and finite."),
            RealTubeError::Tube(e) => write!(f, "{e}"),
            RealTubeError::Walls(e) => write!(f, "{e}"),
            RealTubeError::Holes(e) => write!(f, "{e}"),
            RealTubeError::NoScale => {
                write!(
                    f,
                    "no places for the tone holes play the scale on this tube."
                )
            }
            RealTubeError::Overdamped => write!(
                f,
                "a tube this narrow does not ring at this pitch: friction on its walls stops the \
                 air first."
            ),
        }
    }
}

impl std::error::Error for RealTubeError {}

/// How wide a cone is at its open end, for one at the end it is blown from
/// (`docs/dev/cone-bore-plan.md` §7): of the proportions a clarinet reed was tried on, the one whose
/// lowest note it holds over the widest range of breath, length and width.
pub const CONE_RATIO: f64 = 3.5;

/// How wide a bell is at its open end, for the tube it ends (`docs/dev/cone-bore-plan.md` §8): with
/// [`BELL_SHARE`], of the bells tried the one a 16 mm, 0.6 m tube carries with every partial
/// probed within 5 cents of the whole sound field's.
pub const BELL_RATIO: f64 = 3.0;
/// How much of the tube is its bell.
pub const BELL_SHARE: f64 = 0.25;

/// How many tone holes a [`RealTube`] has, if any.
pub const HOLES: usize = 6;
/// A tone hole's width over the tube's: 8 mm on a 16 mm tube, as a clarinet's lower ones about are.
pub const HOLE_RATIO: f64 = 0.5;
/// The wall it goes through, over the tube's radius: 4 mm on a 16 mm tube.
pub const HOLE_WALL: f64 = 0.5;
/// What each finger lifted, from the open end up, adds to the lowest note (semitones): a major scale.
pub const SCALE: [f64; HOLES] = [2.0, 4.0, 5.0, 7.0, 9.0, 11.0];

/// The shape of a [`RealTube`]. All scale with the length, so a tube twice as long sounds the same
/// partials an octave down, but for its losses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// As wide everywhere: odd harmonics only.
    Cylinder,
    /// A cone cut short to be blown, [`CONE_RATIO`] times as wide at the open end, behind a
    /// mouthpiece: a straight stretch a third as long as the missing tip, which so holds the tip's
    /// air. Without it the partials are 1 : 2.17 : 3.42 and the reed jumps off the first.
    Cone,
    /// A cylinder whose last [`BELL_SHARE`] flares as `cosh`, so without a corner, to [`BELL_RATIO`]
    /// times its width.
    Bell,
}

/// The tube of a wind instrument with real losses, but for its length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealTube {
    /// Cylinder, cone with its mouthpiece, or cylinder with a bell.
    pub shape: Shape,
    /// Bore radius (m), at the closed end if the tube tapers.
    pub radius: f64,
    /// Segments; the sample rate follows from `lambda = 1`.
    pub n: usize,
    /// The far end: [`End::Unflanged`] for a real one, [`End::Open`] for walls alone.
    pub end: End,
    /// Air density (kg/m^3).
    pub rho0: f64,
    /// Sound speed (m/s).
    pub c0: f64,
    /// What the walls need of the gas.
    pub air: WallAir,
    /// Its tone holes, from the closed end, if it has any. They stay where they are whatever length it is
    /// built at: [`Self::with_scale`] puts them where a length needs them.
    pub holes: Option<[ToneHole; HOLES]>,
}

impl RealTube {
    /// The radius (m) at the open end.
    pub fn open_radius(&self) -> f64 {
        match self.shape {
            Shape::Cylinder => self.radius,
            Shape::Cone => CONE_RATIO * self.radius,
            Shape::Bell => BELL_RATIO * self.radius,
        }
    }

    /// The bell of a tube of length `l` by itself: its length, and its radius and slope at `x` from where
    /// it starts. `None` for a shape without one.
    pub fn bell(&self, l: f64) -> Option<(f64, impl Fn(f64) -> (f64, f64))> {
        let (length, a) = (BELL_SHARE * l, self.radius);
        let m = BELL_RATIO.acosh() / length;
        (self.shape == Shape::Bell).then_some((length, move |x: f64| {
            (a * (m * x).cosh(), a * m * (m * x).sinh())
        }))
    }

    /// How much of the length is mouthpiece: none of a cylinder's.
    pub fn mouthpiece(&self) -> f64 {
        match self.shape {
            Shape::Cylinder | Shape::Bell => 0.0,
            // The tip is `1 / (CONE_RATIO - 1)` of the cone's length, and a cone holds the air of a
            // cylinder a third as long.
            Shape::Cone => {
                let share = 1.0 / (3.0 * (CONE_RATIO - 1.0));
                share / (1.0 + share)
            }
        }
    }

    /// A cone's radius (m) at a `share` of the way to the open end.
    fn cone_radius(&self, share: f64) -> f64 {
        let neck = self.mouthpiece();
        let along = (share - neck).max(0.0) / (1.0 - neck);
        self.radius * (1.0 + (CONE_RATIO - 1.0) * along)
    }

    /// The radius (m) at `x` from the closed end of a tube of length `l`.
    pub fn radius_at(&self, l: f64, x: f64) -> f64 {
        match (self.shape, self.bell(l)) {
            (Shape::Cone, _) => self.cone_radius(x / l),
            (_, Some((length, radius))) => radius((x - (l - length)).max(0.0)).0,
            _ => self.radius,
        }
    }

    /// The bore before its walls: shut on the left, `lambda = 1`.
    fn bare(&self, l: f64, end: End) -> Result<Params, RealTubeError> {
        let (fs, ends) = (self.c0 / (l / self.n as f64), Some((End::Closed, end)));
        match self.shape {
            Shape::Cylinder => Params::new(
                l,
                fs,
                self.n,
                self.radius,
                ends,
                0.0,
                0.0,
                self.rho0,
                self.c0,
            ),
            Shape::Cone => {
                let radii: Vec<f64> = (0..=self.n)
                    .map(|i| self.cone_radius(i as f64 / self.n as f64))
                    .collect();
                Params::tapered(l, fs, &radii, ends, 0.0, 0.0, self.rho0, self.c0)
            }
            Shape::Bell => {
                let (length, radius) = self.bell(l).expect("a bell");
                let radii: Vec<f64> = (0..=self.n)
                    .map(|i| radius((l * i as f64 / self.n as f64 - (l - length)).max(0.0)).0)
                    .collect();
                Params::tapered(l, fs, &radii, ends, 0.0, 0.0, self.rho0, self.c0)
            }
        }
        .map_err(RealTubeError::Tube)
    }

    /// The bore of length `l` (m) at `lambda = 1`: shut on the left, real walls.
    pub fn at(&self, l: f64) -> Result<Params, RealTubeError> {
        let p = self
            .bare(l, self.end)?
            .with_walls(self.air)
            .map_err(RealTubeError::Walls)?;
        match &self.holes {
            Some(holes) => p.with_tone_holes(holes).map_err(RealTubeError::Holes),
            None => Ok(p),
        }
    }

    /// A shut tone hole at `x` of a tube of length `l`: as wide for the tube there as anywhere, through a
    /// wall that is the same all along.
    fn hole_at(&self, l: f64, x: f64) -> ToneHole {
        ToneHole {
            x,
            radius: HOLE_RATIO * self.radius_at(l, x),
            height: HOLE_WALL * self.radius,
            open: false,
        }
    }

    /// The same tube with its holes open or shut, from the closed end.
    pub fn fingered(&self, open: &[bool; HOLES]) -> RealTube {
        let mut tube = *self;
        for (hole, &open) in tube.holes.iter_mut().flatten().zip(open) {
            hole.open = open;
        }
        tube
    }

    /// The same tube at length `l` with [`HOLES`] tone holes, all shut, placed so that lifting one finger
    /// after another from the open end plays [`SCALE`] above the note with every finger down.
    ///
    /// `reach` (m) is how much longer than its own first partial says the tube acts for whatever blows it
    /// ([`reed_reach`]), with no finger lifted, one, and so on: a reed's is not the same for all. At
    /// zero the scale is the tube's own notes'. Every hole is moved by what its note misses, as a length, all
    /// at once, until each is right to a hundredth of a cent with the others on.
    pub fn with_scale(&self, l: f64, reach: &[f64; HOLES + 1]) -> Result<RealTube, RealTubeError> {
        let quarter = |tube: &RealTube| -> Result<f64, RealTubeError> {
            let (f, _) = tube_resonance(&tube.at(l)?, 1).ok_or(RealTubeError::Overdamped)?;
            Ok(self.c0 / (4.0 * f))
        };
        // A cone's air moves half a wavelength long, counted from the tip it lacks, where a cylinder's moves a
        // quarter: a hole must go twice as far to be missed by as much.
        let far = if self.shape == Shape::Cone { 2.0 } else { 1.0 };
        let missing = match self.shape {
            Shape::Cone => far * quarter(self)? - l,
            _ => 0.0,
        };
        let mut tube = *self;
        tube.holes = Some(std::array::from_fn(|i| {
            let up = 2f64.powf(-SCALE[HOLES - 1 - i] / 12.0);
            self.hole_at(l, (l + missing) * up - missing - 1.5 * self.radius)
        }));
        for _ in 0..60 {
            let lowest = quarter(&tube)? + reach[0];
            let mut miss = [0.0; HOLES];
            for (count, up) in SCALE.iter().enumerate() {
                let hole = HOLES - 1 - count;
                let own = quarter(&tube.fingered(&std::array::from_fn(|i| i >= hole)))?;
                miss[hole] = lowest * 2f64.powf(-up / 12.0) - reach[count + 1] - own;
            }
            for (hole, miss) in tube.holes.iter_mut().flatten().zip(miss) {
                *hole = self.hole_at(l, hole.x + far * miss);
            }
            if miss.iter().all(|m| m.abs() < 2e-6 * l) {
                return Ok(tube);
            }
        }
        Err(RealTubeError::NoScale)
    }

    /// Partial `m` (Hz) of the same shape with nothing lost and `p = 0` at its open end. It goes
    /// exactly as `1 / l`.
    pub fn ideal_partial(&self, l: f64, m: usize) -> Result<f64, RealTubeError> {
        match self.shape {
            Shape::Cylinder => Ok((2 * m - 1) as f64 * self.c0 / (4.0 * l)),
            Shape::Cone | Shape::Bell => tube_resonance(&self.bare(l, End::Open)?, m)
                .map(|(f, _)| f)
                .ok_or(RealTubeError::Overdamped),
        }
    }

    /// The length whose first partial sounds at `f0` (Hz), to rounding.
    pub fn length_for(&self, f0: f64) -> Result<f64, RealTubeError> {
        for (name, v) in [("f0", f0), ("c0", self.c0)] {
            if !(v > 0.0 && v.is_finite()) {
                return Err(RealTubeError::NonPositive(name));
            }
        }
        // The first partial falls as 1 / (L + the end's own length): rescaling closes in on it.
        let mut l = self.c0 / (4.0 * f0);
        for _ in 0..200 {
            let (f, _) = tube_resonance(&self.at(l)?, 1).ok_or(RealTubeError::Overdamped)?;
            let next = l * f / f0;
            if (next / l - 1.0).abs() < 1e-12 {
                return Ok(next);
            }
            l = next;
        }
        Err(RealTubeError::Overdamped)
    }
}

/// How much longer (m) than its own first partial `own` says a tube acts under a reed that plays `played`
/// on it.
pub fn reed_reach(own: f64, played: f64, c0: f64) -> f64 {
    0.25 * c0 * (1.0 / played - 1.0 / own)
}

// == the reed: the played note ===================================================================

/// What one run of a reed rig sounded, read off its settled tail by [`read_played_note`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Heard {
    /// A note: its frequency over the tail, and how far the tail's second half sits from its
    /// first — the settledness.
    Note {
        /// Frequency over the whole tail (Hz).
        f: f64,
        /// Second half against the first, in cents.
        drift_cents: f64,
    },
    /// Below the speaking gate.
    Silent {
        /// The tail's AC rms over `p_closing`.
        level: f64,
    },
    /// Speaking, but a half-tail is too short to hold two periods of a note an octave below the
    /// tube's own.
    TooShort,
    /// Speaking, but nothing in the tail repeats: no lag correlates past [`PERIODIC_MIN`].
    Aperiodic,
}

/// Why [`period_frequency`] read no frequency.
enum NoPeriod {
    TooShort,
    Aperiodic,
}

/// A lag is the period when its autocorrelation is within this share of the best one.
pub const PERIOD_SHARE: f64 = 0.9;
/// Below this best autocorrelation there is no periodic note to read.
pub const PERIODIC_MIN: f64 = 0.5;

/// Normalised autocorrelation of `x` (mean already removed) at lag `t`.
fn autocorrelation(x: &[f64], t: usize) -> f64 {
    if t == 0 || t >= x.len() {
        return f64::NAN;
    }
    let (mut s, mut a, mut b) = (0.0, 0.0, 0.0);
    for i in 0..x.len() - t {
        s += x[i] * x[i + t];
        a += x[i] * x[i];
        b += x[i + t] * x[i + t];
    }
    s / (a * b).sqrt()
}

/// The lag in `lo..=hi` with the largest autocorrelation, and that value.
fn best_lag(x: &[f64], lo: usize, hi: usize) -> (usize, f64) {
    let mut best = (lo, autocorrelation(x, lo));
    for t in lo + 1..=hi {
        let r = autocorrelation(x, t);
        if r > best.1 {
            best = (t, r);
        }
    }
    best
}

/// The frequency (Hz) whose period repeats in `x` at sample rate `fs`, by autocorrelation, looked
/// for from two octaves above `f_hint` to two below.
///
/// **Not zero crossings.** A reed's wave is square-ish with odd harmonics as strong as a third of
/// the fundamental, and it rings at its edges: a plain crossing count read a note 27 cents flat as
/// 82 cents sharp, and a hysteresis count read a strong third harmonic as the note, an octave and
/// a half up (plan §6). Both called a played fundamental a squeak.
///
/// The search runs on a block-averaged copy (about 32 samples per period of `f_hint`), takes the
/// **smallest** lag within [`PERIOD_SHARE`] of the best (a period's multiples correlate as well as
/// the period), refines it at the full rate, and reads the final period at the largest multiple of
/// it that fits in half of `x`, with a parabola through the peak — `m` periods measured at once.
///
/// `x` must hold two periods of a note an octave below `f_hint` (`4 fs / f_hint` samples): a lag
/// the window cannot hold twice is not searched, and a period missing from the search would leave
/// a harmonic standing in for it.
fn period_frequency(x0: &[f64], fs: f64, f_hint: f64) -> Result<f64, NoPeriod> {
    if (x0.len() as f64) < 4.0 * fs / f_hint {
        return Err(NoPeriod::TooShort);
    }
    let n = x0.len() as f64;
    let mean = x0.iter().sum::<f64>() / n;
    let x: Vec<f64> = x0.iter().map(|v| v - mean).collect();
    let d = ((fs / (32.0 * f_hint)).floor() as usize).max(1);
    let xd: Vec<f64> = x
        .chunks_exact(d)
        .map(|c| c.iter().sum::<f64>() / d as f64)
        .collect();
    let lo = ((fs / (4.0 * f_hint) / d as f64).floor() as usize).max(1);
    let hi = ((4.0 * fs / f_hint / d as f64).ceil() as usize).min(xd.len() / 2);
    if hi < lo + 2 {
        return Err(NoPeriod::TooShort);
    }
    let r: Vec<f64> = (lo..=hi).map(|t| autocorrelation(&xd, t)).collect();
    let r_best = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // NaN (a silent copy) is no repeat either.
    if r_best.is_nan() || r_best <= PERIODIC_MIN {
        return Err(NoPeriod::Aperiodic);
    }
    let coarse = (1..r.len() - 1)
        .find(|&i| r[i] >= r[i - 1] && r[i] >= r[i + 1] && r[i] >= PERIOD_SHARE * r_best)
        .map(|i| (lo + i) * d)
        .ok_or(NoPeriod::Aperiodic)?;
    let (period, _) = best_lag(&x, coarse.saturating_sub(d + 1).max(1), coarse + d + 1);
    let m = (x.len() / 2 / period).max(1);
    let (peak, _) = best_lag(
        &x,
        (m * period).saturating_sub(m + 1).max(2),
        m * period + m + 1,
    );
    let (y0, y1, y2) = (
        autocorrelation(&x, peak - 1),
        autocorrelation(&x, peak),
        autocorrelation(&x, peak + 1),
    );
    let den = y0 - 2.0 * y1 + y2;
    let delta = if den != 0.0 {
        0.5 * (y0 - y2) / den
    } else {
        0.0
    };
    let f = fs * m as f64 / (peak as f64 + delta);
    if f.is_finite() {
        Ok(f)
    } else {
        Err(NoPeriod::Aperiodic)
    }
}

/// Read the note a reed rig played: `signal` is its mouthpiece pressure at `fs`, the tail is the
/// last `settle_frac` of it, and the rig speaks when the tail's AC rms over `p_closing` exceeds
/// `speak_gate` — the reed page's own two numbers, so this and the page's verdict cannot disagree.
/// `tube_note` (the tube's own `c0 / 4L`) only centres the search: a note two octaves either side
/// of it is not looked for.
pub fn read_played_note(
    signal: &[f64],
    fs: f64,
    p_closing: f64,
    settle_frac: f64,
    speak_gate: f64,
    tube_note: f64,
) -> Heard {
    let from = ((1.0 - settle_frac) * signal.len() as f64) as usize;
    let tail = &signal[from.min(signal.len())..];
    if tail.len() < 4 {
        return Heard::TooShort;
    }
    let n = tail.len() as f64;
    let m = tail.iter().sum::<f64>() / n;
    let level = (tail.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n).sqrt() / p_closing;
    if level.is_nan() || level <= speak_gate {
        return Heard::Silent { level };
    }
    let half = tail.len() / 2;
    let read = || -> Result<Heard, NoPeriod> {
        let a = period_frequency(&tail[..half], fs, tube_note)?;
        let b = period_frequency(&tail[half..], fs, tube_note)?;
        Ok(Heard::Note {
            f: period_frequency(tail, fs, tube_note)?,
            drift_cents: 1200.0 * (b / a).log2(),
        })
    };
    match read() {
        Ok(h) => h,
        Err(NoPeriod::TooShort) => Heard::TooShort,
        Err(NoPeriod::Aperiodic) => Heard::Aperiodic,
    }
}

/// How [`tune_reed_length`] searches; [`ReedSearch::default`] is what the reed page runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReedSearch {
    /// Accept a played note this close to the target (cents). The reader agrees with itself to
    /// ~0.01 cents over half a second, ~0.2 cents over a quarter at 56 Hz (plan §2).
    pub tol_cents: f64,
    /// A note further than this between its tail's two halves is not settled (cents).
    pub settle_cents: f64,
    /// A note this far above the tube's own `c0 / 4L` is not the tube's fundamental (cents).
    pub squeak_cents: f64,
    /// The shortest tube the caller can build (m).
    pub l_min: f64,
    /// The longest tube the caller can build (m).
    pub l_max: f64,
    /// Runs before giving up.
    pub max_runs: usize,
}

impl Default for ReedSearch {
    fn default() -> Self {
        ReedSearch {
            tol_cents: 0.1,
            settle_cents: 1.0,
            squeak_cents: 25.0,
            l_min: 0.1,
            l_max: 2.0,
            max_runs: 12,
        }
    }
}

/// The tube [`tune_reed_length`] found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReedTuning {
    /// Tube length (m).
    pub l: f64,
    /// The note the reed plays on it (Hz), as read.
    pub played: f64,
    /// The tube's own note `c0 / 4L` (Hz): the reed pulls the played note flat of it.
    pub tube_note: f64,
    /// Runs the search took.
    pub runs: usize,
}

/// Why no tube length puts the reed's played note on the target. Each carries the tube length
/// where it was found.
#[derive(Debug, Clone, PartialEq)]
pub enum ReedTuningError {
    /// An input was zero, negative or not finite. Names the input.
    NonPositive(&'static str),
    /// The reed does not speak.
    Silent {
        /// Tube length (m).
        l: f64,
        /// The tail's AC rms over `p_closing`.
        level: f64,
    },
    /// The run is too short to hold the periods a frequency needs.
    TooShort {
        /// Tube length (m).
        l: f64,
    },
    /// The reed speaks, but nothing it sounds repeats.
    Aperiodic {
        /// Tube length (m).
        l: f64,
    },
    /// The reed sounds well above the tube's own note: not the tube's fundamental.
    Squeak {
        /// Tube length (m).
        l: f64,
        /// What it sounds (Hz).
        played: f64,
        /// The tube's own note (Hz).
        tube_note: f64,
    },
    /// The note moves between the tail's two halves by more than [`ReedSearch::settle_cents`].
    Unsettled {
        /// Tube length (m).
        l: f64,
        /// What it sounds over the tail (Hz).
        played: f64,
        /// Second half against the first (cents).
        drift_cents: f64,
    },
    /// The target lies past what the reed plays on the shortest or the longest tube.
    OutOfReach {
        /// The length at the end of the range (m).
        l: f64,
        /// The note the reed plays there (Hz): the highest or the lowest it reaches.
        played: f64,
    },
    /// [`ReedSearch::max_runs`] runs and the note is not within tolerance.
    NoConvergence {
        /// The last length tried (m).
        l: f64,
        /// What it sounded (Hz).
        played: f64,
    },
    /// The caller's rig failed to run (its message).
    Run(String),
}

impl std::fmt::Display for ReedTuningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReedTuningError::NonPositive(name) => write!(f, "{name} must be positive and finite."),
            ReedTuningError::Silent { l, level } => write!(
                f,
                "the reed does not speak on a {l:.3} m tube (level {level:.3}): blow harder."
            ),
            ReedTuningError::TooShort { l } => write!(
                f,
                "the run is too short to read the note on a {l:.3} m tube: lengthen it."
            ),
            ReedTuningError::Aperiodic { l } => write!(
                f,
                "the reed speaks on a {l:.3} m tube, but nothing it sounds repeats: no note."
            ),
            ReedTuningError::Squeak {
                l,
                played,
                tube_note,
            } => write!(
                f,
                "the reed squeaks on a {l:.3} m tube: it sounds {played:.1} Hz, above the tube's \
                 own {tube_note:.1} Hz."
            ),
            ReedTuningError::Unsettled {
                l,
                played,
                drift_cents,
            } => write!(
                f,
                "the note does not settle on a {l:.3} m tube: about {played:.1} Hz, moving \
                 {drift_cents:+.1} cents across the run."
            ),
            ReedTuningError::OutOfReach { l, played } => write!(
                f,
                "out of reach: on a {l:.3} m tube, the end of the range, the reed plays \
                 {played:.2} Hz."
            ),
            ReedTuningError::NoConvergence { l, played } => write!(
                f,
                "the search did not land on the pitch: last {played:.2} Hz on a {l:.3} m tube."
            ),
            ReedTuningError::Run(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ReedTuningError {}

/// Find the tube length at which a reed plays `f0`, the human's call (plan §3).
///
/// `play(l)` runs the caller's rig on a tube of length `l` — the bell rebuilt from `l` when a ring
/// time is set — and reads it with [`read_played_note`]. The search starts at the tube's own
/// `c0 / 4 f0`, rescales `L` by the played note's miss (the note falls about as `1 / L`), then
/// takes secant steps on `ln f` against `ln L`. A step past the range plays the range's end
/// instead, and a fundamental there that still misses names the reach.
///
/// # Errors
/// [`ReedTuningError`]: the first run that is not the tube's fundamental ends the search with its
/// reason, as do a target past the range and [`ReedSearch::max_runs`] runs without landing.
pub fn tune_reed_length<F>(
    f0: f64,
    c0: f64,
    search: &ReedSearch,
    mut play: F,
) -> Result<ReedTuning, ReedTuningError>
where
    F: FnMut(f64) -> Result<Heard, String>,
{
    for (name, v) in [("f0", f0), ("c0", c0)] {
        if !(v > 0.0 && v.is_finite()) {
            return Err(ReedTuningError::NonPositive(name));
        }
    }
    let cents = |a: f64, b: f64| 1200.0 * (a / b).log2();
    let mut l = c0 / (4.0 * f0);
    let mut last: Option<(f64, f64)> = None;
    let mut run = 0;
    loop {
        run += 1;
        let at = l.clamp(search.l_min, search.l_max);
        let (f, drift_cents) = match play(at).map_err(ReedTuningError::Run)? {
            Heard::Silent { level } => return Err(ReedTuningError::Silent { l: at, level }),
            Heard::TooShort => return Err(ReedTuningError::TooShort { l: at }),
            Heard::Aperiodic => return Err(ReedTuningError::Aperiodic { l: at }),
            Heard::Note { f, drift_cents } => (f, drift_cents),
        };
        let tube_note = c0 / (4.0 * at);
        if cents(f, tube_note) > search.squeak_cents {
            return Err(ReedTuningError::Squeak {
                l: at,
                played: f,
                tube_note,
            });
        }
        if drift_cents.abs() > search.settle_cents {
            return Err(ReedTuningError::Unsettled {
                l: at,
                played: f,
                drift_cents,
            });
        }
        if cents(f, f0).abs() < search.tol_cents {
            return Ok(ReedTuning {
                l: at,
                played: f,
                tube_note,
                runs: run,
            });
        }
        if at != l {
            return Err(ReedTuningError::OutOfReach { l: at, played: f });
        }
        if run >= search.max_runs {
            return Err(ReedTuningError::NoConvergence { l: at, played: f });
        }
        let (x2, y2) = (at.ln(), f.ln());
        l = match last {
            Some((x1, y1)) if x2 != x1 && y2 != y1 => {
                (x2 + (f0.ln() - y2) * (x2 - x1) / (y2 - y1)).exp()
            }
            _ => at * f / f0,
        };
        last = Some((x2, y2));
    }
}
