//! The 3-D air box — a rectangular room of air on a Yee grid (HANDOFF §12.H).
//!
//! Port of the `AirBox` half of `physsynth/core/airbox.py`, the largest file in the project. That
//! module's docstring was the physics, and this one documented only what the translation had to
//! decide; the docstring is carried below verbatim, under "The physics", because the Python file
//! was deleted with the last of the Python (retirement plan §51). Its "still deferred" list is as
//! of the room's second batch: the surface ports and the wrappers that mount a plate or a membrane
//! in the room have landed since ([`crate::airbox_port`], [`crate::airbox_wrap`]).
//!
//! # The physics
//!
//! The **distributed** tier of the `exciter -> resonator -> body/radiation` abstraction's air node.
//! [`crate::radiation`] models the air as a **lumped port**: one volume-velocity terminal, one
//! impedance, one listening distance. That is enough for "how loud, how damped, how far", and
//! structurally cannot represent anything that depends on *where you are* — room modes, the finite
//! travel time across a space, the comb filtering of a direct sound against its reflections, more
//! than one listener, or any source that is not compact. This module is that missing dimension (all
//! three of them), and its headline claim is a **cross-tier** one:
//!
//! ```text
//! the distributed air *contains* the lumped air as its free-field limit.
//! ```
//!
//! Put the walls far enough away, drive an `AirBox` and an
//! [`crate::radiation::AirRadiation`] from the same source, and inside the window before
//! the first reflection arrives the box reproduces the monopole law
//! `p = rho0 Q''(t - r/c0) / (4 pi r)` — measured, not asserted. Then bring the walls in and get
//! everything the lumped tier cannot.
//!
//! **The physics — the bore's Yee cell, one dimension up.** Same two first-order conservation laws
//! as [`crate::bore`], now with a vector velocity and no area profile:
//!
//! ```text
//! rho0 du/dt = -grad p           (momentum / Euler)
//! dp/dt      = -rho0 c0^2 div u  (continuity / mass)
//! ```
//!
//! **State layout — node-centered pressure, face-centered velocity.** `p` lives at the
//! `(Nx+1)(Ny+1)(Nz+1)` grid nodes *including the walls*; `u_x` on the `Nx(Ny+1)(Nz+1)` faces
//! between neighbouring nodes in `x` (and likewise `u_y`, `u_z`), half a timestep offset in time.
//! This is the bore's layout tensored up, chosen over the cell-centered convention common in room
//! acoustics for one reason: **the bore's boundary machinery transfers unchanged.** A rigid wall is
//! the `h/2` half-cell trapezoidal node weight and needs no ghost stencil; an impedance wall is the
//! bore's radiating-end 1x1 collapse. Both are already proven in this repo. Uniform spacing `h` in
//! all three directions is **required**, not a convenience: an anisotropic grid breaks the
//! isotropic CFL and the tensor-cosine exactness the modal oracle rests on.
//!
//! **Leapfrog, with the adjoint pairing that makes the bore conserve**:
//!
//! ```text
//! u_x^{n+1/2} = u_x^{n-1/2} - (k / (rho0 h)) (p_{i+1} - p_i)^n      [and y, z]
//! p^{n+1}     = p^n - k rho0 c0^2 div(u^{n+1/2})
//! ```
//!
//! `lambda = c0 k / h <= 1/sqrt(3)` (the 3-D CFL); asserted at construction, rejected otherwise.
//! Unlike the 1-D string there is **no dispersionless lambda** — the fact the membrane batch
//! recorded for 2-D, one dimension worse. Do not tune toward the ceiling as if it were the string's
//! `lambda = 1`, because at `lambda = 1/sqrt(3)` exactly the reward and the price arrive together:
//!
//! * **The reward.** A mode whose wavevector lies along the grid **diagonal** — meaning
//!   `l/Nx = m/Ny = n/Nz`, which on a cube is just `l = m = n` — comes out at the *exact continuum*
//!   frequency (measured to 1e-16). Nothing else is exact at any `lambda`; axis-aligned propagation
//!   stays dispersive by ~0.4% per index everywhere.
//! * **The price.** The corner mode's dispersion argument `lambda sqrt(3)` reaches exactly 1, i.e.
//!   `omega_d k = pi`, and there the leapfrog's amplification matrix is **defective**. Broadband
//!   content then grows *linearly* in time (measured: peak amplitude x15 by 1000 steps, x88 by
//!   6000, with successive ratios tracking `1 + 1/n` — secular, not exponential). The energy
//!   identity survives this untouched, because the discrete energy is only positive
//!   **semi**-definite at the ceiling: the potential and kinetic terms grow together with
//!   cancelling signs, so `E` stays flat while the field does not. **A flat energy is therefore not
//!   a stability certificate at `lambda = lambda_max`** — the one place in this repo where that is
//!   true.
//!
//! So `lambda = 1/sqrt(3)` is *marginally* stable, and construction allows it deliberately (it is
//! the textbook CFL, and the diagonal exactness is a genuine reason to want it). For any run with
//! broadband content, stay strictly below: `0.9/sqrt(3)` is the default the test helpers use.
//!
//! **Energy — the cross-time product, in 3-D.** With the tensor-trapezoid node weight
//! `W_ijk = wx_i wy_j wz_k` (`w = h` interior, `h/2` at a wall, so an edge node carries
//! `h (h/2) (h/2)` and a corner `h^3/8`):
//!
//! ```text
//! E^n = 1/2 sum_nodes (W / (rho0 c0^2)) (p^n)^2
//!     + 1/2 rho0 sum_faces W_face u^{n+1/2} u^{n-1/2}
//! ```
//!
//! The velocity term is the **cross-time product** of the staggered variable, never the same-time
//! square — the string/bore lesson, and the reason a lossless run conserves to machine precision
//! instead of oscillating. It telescopes to exactly zero change per step because the divergence
//! uses the transpose of the gradient the momentum uses, and the weights cancel in the pairing.
//!
//! **One wall closure, three boundary types.** At a wall node the outward normal velocity is
//! `u_n = pbar / Z` with `pbar = (p^{n+1} + p^n)/2` — **centered**, i.e. implicit, the standing
//! VK/bow/radiation-load lesson. Substituted into that node's divergence it collapses to a scalar:
//!
//! ```text
//! p^{n+1} = (p_rigid - beta p^n) / (1 + beta),    beta = k rho0 c0^2 / (2 Z w_wall)
//! ```
//!
//! where `p_rigid` is the force-free rigid-wall update and `w_wall = h/2`. A node on an **edge or
//! corner touches two or three walls and simply sums their beta** (admittances add) — still 1x1, no
//! coupled solve anywhere. The two ideal ends fall out of the same line, and are this batch's entry
//! in the family's reduction ledger (alongside `R=0` -> bare body, `M_a=inf` -> `RadiatedBody`,
//! `sigma_1=0` -> model #2, `nonlinear=False` -> #5):
//!
//! ```text
//! Z = inf  =>  beta = 0    =>  exactly the rigid update (bit-identical) ;
//! Z = 0    =>  beta = inf  =>  p^{n+1} = 0, the open (pressure-release) face.
//! ```
//!
//! The same telescoping then leaves exactly the wall flux, `E^{n+1} - E^n = -k sum_wallnodes A_node
//! pbar^2 / Z <= 0`, so `E` alone is monotone and `E + dissipated` is flat. Note that a
//! locally-reacting `Z = rho0 c0` wall is matched at **normal incidence only** — obliquely it
//! reflects. It is a passive, closed-form-checkable absorber, not an anechoic chamber; the
//! free-field read-out is protected by *windowing*, never by absorption.
//!
//! **Source.** A **soft** (transparent) point source of volume velocity `q` (m^3/s), the continuity
//! equation's own source term: `p_src += k rho0 c0^2 q / W_src` folded into the pressure update. It
//! injects `integral p q dt`, booked on `injected_energy`, so the conserved statement is
//! `E + dissipated - injected = const` — what `energy` returns. A *hard* source (assigning
//! `p`) would not be passive and is not offered.
//!
//! **The room pushes back (batch 2): the port.** `inject` is a *read-out* source — it drives the
//! room and the room does not load it, exactly the position [`crate::radiation::AirRadiation`]
//! occupied in radiation batch 1. `RoomPort` and `RoomLoadedBody` close that loop. Within one step
//! an injection changes the pressure at its own nodes and nowhere else (propagation waits for the
//! next momentum sub-step), so the room seen from a port is a **Thevenin source**, `pbar =
//! pbar_free + R_room q`: a known open-circuit pressure carrying the room's whole history
//! *including every reflection*, in series with one positive constant. The body's rank-1 solve then
//! closes in a **single division**, and because `1 + G R_room >= 1` it is unconditionally passive —
//! no CFL of its own, no stability guard. The payoff is the thing no lumped `R(omega)` can produce
//! at any order: a **delayed echo** loading the body, rather than a decaying exponential. Still
//! deferred: PML, HRTF/ambisonics, scattering objects and non-rectangular geometry, viscothermal
//! air absorption, moving ports, overlapping ports, and the distributed *area* coupling (a body
//! radiating from every node rather than through one port).
//!
//! **Cost is a design constraint here, for the first time in this repo.** At `fs = 44.1 kHz` the
//! CFL forces `h >= sqrt(3) c0 / fs ~ 1.35 cm`, so a 1 m^3 room is ~74^3 nodes and one second of
//! audio is 44100 steps — minutes, not seconds. The modal oracles are rate-independent and run on
//! ~10x8x6 grids where they are free; genuinely audio-rate rooms belong in a diagnose script, not a
//! test suite. # The translation
//!
//! Node-centered pressure on `(Nx+1)(Ny+1)(Nz+1)` nodes, face-centered velocity on the
//! `Nx(Ny+1)(Nz+1)` (and `y`, `z`) faces between them, half a timestep offset in time — the
//! [`crate::bore`]'s Yee cell with two more dimensions and no area profile:
//!
//! ```text
//! u_x^{n+1/2} = u_x^{n-1/2} - (k / (rho0 h)) (p_{i+1} - p_i)^n      [and y, z]
//! p^{n+1}     = p^n - k rho0 c0^2 div(u^{n+1/2})
//! ```
//!
//! # This half of the file, and where the seam is
//!
//! `airbox.py` is 3,976 lines and holds three tiers above `AirBox` itself: the ports (`RoomPort`,
//! `SurfacePort`, `InteriorSurfacePort`) and the six `RoomLoaded*` / `RoomSuspended*` wrappers.
//! The lumped tier now *is* here — [`crate::airbox_port::RoomPort`] and
//! [`crate::airbox_wrap::RoomLoadedBody`], re-homed by the retirement's second batch, because a
//! class that lives only in the binding dies with the interpreter. The distributed tier is still
//! only in the binding. What the reference's tiers reach for is a **duck-typed private surface**
//! — `room._w`, `room._W`, `room._beta`, `room._open`, `room._has_walls`, `room._pending`,
//! `room._pending_ports`, `room._ports`, `room._cut_mask`, `room._cut_index`, `room._cuts`,
//! `room._register_cut`, `room._plane_axis` and `room._divergence` — fourteen private names, four
//! of which are **written from outside** (a test clears the three cut fields; a port appends to
//! `_pending_ports`). The binding therefore exposes every one of them as a settable attribute
//! rather than mirroring any of it in Rust: §12.2's finding ("a leading underscore is not a
//! statement about the interface") at its widest so far.
//!
//! # What is bit-identical, and what is not
//!
//! The field is: `p`, `ux`, `uy`, `uz` and both stored half-steps agree with the reference to the
//! bit, because every update is elementwise and every kernel below reproduces NumPy's evaluation
//! order rather than merely its algebra.
//!
//! The **energy books** are too, as of the tightening §31.11 parked. `acoustic_energy` sums a
//! whole volume with `np.sum` — pairwise blocking above 128 elements — and `step` books the wall
//! flux and the port injection the same way. This module was first written declining to match
//! that, on the grounds that transcribing NumPy's blocking would be a claim about a library
//! internal, and that it was affordable to decline because `dissipated` and `injected` are pure
//! bookkeeping that no timestep reads (§14.2's question answered "no"). §31.2 then found the
//! blocking is one fixed algorithm rather than a dispatched kernel — [`crate::reduce`] — and the
//! ports went through it because *their* sums do reach the update. The books now go through
//! [`reduce::sum_by`] as well: it costs no allocation, and a parity file that asserts `==` on the
//! energy ledgers is a sharper detector of a mis-transcribed booking than one that asserts
//! `1e-13`. What stays a tolerance is nothing in this file.
//!
//! # Two discrete outputs, and one transcendental
//!
//! `N = int(round(L / h))` and `node_index` are **decisions**, not numbers (§25.2): a wrong one is
//! a different room or a different source location, and every energy bar passes. Python's `round`
//! is half-to-**even** and Rust's `f64::round` is half-away-from-zero, so both go through
//! `round_ties_even` — the scar `membrane` and `radiation` already carry.
//!
//! `mode_shape` is a tensor cosine, and §22.1 makes `np.cos` a claim about the runner's CPU. It
//! seeds an *initial condition* through `set_mode`, so a last bit there is a different run rather
//! than a different read-out. The Python side therefore builds its three cosine vectors with
//! `math.cos` — §22.3's portable-spelling manoeuvre a sixth time, and free here at ~60 calls per
//! room.

use crate::airbox_port::RoomView;
use crate::fmt::py_float;
use crate::pyfloat::scalar_pow;
use crate::reduce;

/// Ambient air density (kg/m^3) — matches `crate::radiation` and `crate::bore`.
pub const RHO0_AIR: f64 = 1.2041;
/// Ambient speed of sound (m/s).
pub const C0_AIR: f64 = 343.0;

/// The six faces of the box, named `<axis><end>`.
pub const FACES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];
/// The three interior plane orientations, named by their normal axis.
pub const PLANES: [&str; 3] = ["x", "y", "z"];
/// Axis names, indexed by axis number.
pub const AXES: [&str; 3] = ["x", "y", "z"];

/// The slack in the CFL check, matching `airbox._LAMBDA_TOL`.
const LAMBDA_TOL: f64 = 1e-12;

/// The 3-D CFL ceiling `1 / sqrt(3)`.
///
/// Spelled as the division rather than as a literal so it is the same double as
/// `1.0 / np.sqrt(3.0)`: a fixture built exactly at the ceiling must construct on both sides or
/// raise on both.
#[inline]
pub fn lambda_max() -> f64 {
    1.0 / 3.0_f64.sqrt()
}

/// Python's `round()` — round-half-to-**even**, which Rust's `f64::round` is not.
///
/// `N` and `node_index` are discrete outputs (§25.2). See the module header.
#[inline]
fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// `(normal axis, end, in-plane axis 0, in-plane axis 1)` for a face index into [`FACES`].
///
/// The two in-plane axes are taken in increasing order — `x0` spans `(y, z)`, `y0` spans `(x, z)`,
/// `z0` spans `(x, y)`. No axis is mirrored on a high face.
pub fn face_axes(face: usize) -> (usize, usize, usize, usize) {
    let axis = face / 2;
    let end = face % 2;
    let (t0, t1) = other_axes(axis);
    (axis, end, t0, t1)
}

/// The two axes that are not `axis`, in increasing order.
#[inline]
pub fn other_axes(axis: usize) -> (usize, usize) {
    match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// Specific acoustic impedance `Z = zeta rho0 c0` from the normalized `zeta`.
#[inline]
pub fn impedance_from_zeta(zeta: f64, rho0: f64, c0: f64) -> f64 {
    zeta * rho0 * c0
}

/// A wall specification, per face: the three spellings `walls=` accepts, already parsed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wall {
    /// `"rigid"` — infinite impedance, zero admittance.
    Rigid,
    /// `"open"` — a pressure-release face, `p = 0` pinned.
    Open,
    /// A finite specific acoustic impedance `Z > 0` (Pa*s/m).
    Impedance(f64),
}

impl Wall {
    /// The impedance this wall carries, in the units `AirBox.walls` reports: `inf` for rigid,
    /// `0.0` for open.
    pub fn z(self) -> f64 {
        match self {
            Wall::Rigid => f64::INFINITY,
            Wall::Open => 0.0,
            Wall::Impedance(z) => z,
        }
    }

    /// Classify an impedance the way `_normalize_walls` does after it has produced its dict:
    /// `inf` is rigid, `0.0` is open, anything else is a live impedance.
    pub fn from_z(z: f64) -> Wall {
        if z.is_infinite() {
            Wall::Rigid
        } else if z == 0.0 {
            Wall::Open
        } else {
            Wall::Impedance(z)
        }
    }
}

/// A construction-time rejection. Every `Display` is the Python original's message verbatim,
/// because the suite matches on the text.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamError {
    /// One of `L`, `fs`, `h`, `rho0`, `c0` was not positive.
    NonPositiveScalar,
    /// `h` is coarser than the room on some axis.
    TooCoarse {
        /// The offending `h`.
        h: f64,
        /// The room, as passed.
        l: [f64; 3],
        /// The cell counts that came out.
        n: [i64; 3],
    },
    /// `lambda = c0 k / h > 1/sqrt(3)`. Carries the offending `lambda`.
    CflViolated(f64),
    /// A wall impedance was negative or NaN. Carries the face name and the value.
    BadImpedance(&'static str, f64),
    /// A point lies outside the room. Carries everything the message quotes.
    OutsideRoom {
        /// The offending point (m).
        point: [f64; 3],
        /// The node index it would have snapped to.
        index: [i64; 3],
        /// The room the grid spans (m).
        l_actual: [f64; 3],
        /// Cells per axis.
        n: [usize; 3],
    },
}

/// `str()` of a Python tuple of three floats.
fn tuple3(v: &[f64; 3]) -> String {
    format!(
        "({}, {}, {})",
        py_float(v[0]),
        py_float(v[1]),
        py_float(v[2])
    )
}

/// `str()` of a Python tuple of three ints.
fn itup3(v: &[i64; 3]) -> String {
    format!("({}, {}, {})", v[0], v[1], v[2])
}

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamError::NonPositiveScalar => {
                write!(f, "L, fs, h, rho0, c0 must all be positive.")
            }
            ParamError::TooCoarse { h, l, n } => write!(
                f,
                "h = {} is coarser than the room {}: N = {} has an axis with no cells. \
                 Refine h (or enlarge L) so every axis takes at least one cell.",
                py_float(*h),
                tuple3(l),
                itup3(n),
            ),
            ParamError::CflViolated(lam) => write!(
                f,
                "CFL violated: lambda = c0*k/h = {:.6} > 1/sqrt(3) = {:.6}. Raise fs, or coarsen \
                 the grid (increase h). Note 3-D has no dispersionless lambda \u{2014} do not tune \
                 toward the ceiling as if it were the string.",
                lam,
                lambda_max()
            ),
            ParamError::BadImpedance(face, z) => write!(
                f,
                "wall '{face}': impedance Z must be >= 0, got {}.",
                py_float(*z)
            ),
            ParamError::OutsideRoom {
                point,
                index,
                l_actual,
                n,
            } => write!(
                f,
                "point {} lies outside the room (0, 0, 0)..{} m. Nearest node index would be {}, \
                 valid range 0..{} per axis.",
                tuple3(point),
                tuple3(l_actual),
                itup3(index),
                itup3(&[n[0] as i64, n[1] as i64, n[2] as i64]),
            ),
        }
    }
}

impl std::error::Error for ParamError {}

/// One lossy face's contribution to the wall ledger: where it is, the per-node transverse area,
/// and its impedance.
#[derive(Debug, Clone)]
pub struct LossyFace {
    /// The face's normal axis.
    pub axis: usize,
    /// `0` for the low face, `1` for the high one.
    pub end: usize,
    /// Per-node area on the slab, in `(t0, t1)` C order: `w[t0][a] * w[t1][b]`.
    pub area: Vec<f64>,
    /// Flat pressure index of every node on the slab, in the same `(t0, t1)` C order — the order
    /// `np.sum(area * pbar[index] ** 2)` reduces in, which the wall book reproduces exactly.
    pub nodes: Vec<usize>,
    /// The face's specific acoustic impedance.
    pub z: f64,
}

/// The validated, immutable parameter set: everything about a room that is not its state.
#[derive(Debug, Clone)]
pub struct Params {
    /// Room dimensions as passed (m).
    pub l: [f64; 3],
    /// Sample rate (Hz).
    pub fs: f64,
    /// Grid spacing (m), uniform in all three directions.
    pub h: f64,
    /// Air density (kg/m^3).
    pub rho0: f64,
    /// Speed of sound (m/s).
    pub c0: f64,
    /// Timestep `1 / fs` (s).
    pub k: f64,
    /// Cells per axis.
    pub n: [usize; 3],
    /// The room the grid actually spans, `N h` (m).
    pub l_actual: [f64; 3],
    /// Courant number `c0 k / h`.
    pub lam: f64,
    /// Per-face impedance, in [`FACES`] order.
    pub walls: [f64; 6],
    /// Trapezoidal node weights per axis: `h` interior, `h/2` at each wall.
    pub w: [Vec<f64>; 3],
    /// Volume node weights, shape `(N0+1, N1+1, N2+1)`.
    pub wv: Vec<f64>,
    /// Face weights per axis: `h` along the normal, trapezoid transverse.
    pub wf: [Vec<f64>; 3],
    /// Per-node wall admittance `beta`, shape `(N0+1, N1+1, N2+1)`.
    pub beta: Vec<f64>,
    /// Pressure-release node mask, same shape.
    pub open: Vec<bool>,
    /// Whether any wall is not rigid — the branch `step` takes.
    pub has_walls: bool,
    /// The lossy faces, in [`FACES`] order.
    pub lossy: Vec<LossyFace>,
    /// The default injection node.
    pub source_index: [usize; 3],
    /// `k * rho0 * c0**2` — the compliance gain, formed once in Python's order.
    pub gain: f64,
}

/// Row-major flat index into a `(d0, d1, d2)` array.
#[inline]
pub fn flat(shape: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    (i * shape[1] + j) * shape[2] + k
}

impl Params {
    /// The pressure array's shape.
    #[inline]
    pub fn p_shape(&self) -> [usize; 3] {
        [self.n[0] + 1, self.n[1] + 1, self.n[2] + 1]
    }

    /// The velocity array's shape on `axis`: one *fewer* node along the normal.
    #[inline]
    pub fn u_shape(&self, axis: usize) -> [usize; 3] {
        let mut s = self.p_shape();
        s[axis] -= 1;
        s
    }

    /// Number of pressure nodes.
    #[inline]
    pub fn n_nodes(&self) -> usize {
        let s = self.p_shape();
        s[0] * s[1] * s[2]
    }

    /// Number of velocity faces on `axis`.
    #[inline]
    pub fn n_faces(&self, axis: usize) -> usize {
        let s = self.u_shape(axis);
        s[0] * s[1] * s[2]
    }

    /// Build and validate, in the original's order: shape, positivity, `N`, coarseness, CFL, then
    /// the walls. A call with two faults reports the same one the reference does.
    ///
    /// # The `c0 ** 2`
    ///
    /// `self.c0 ** 2` is a Python *scalar* power, i.e. libm's `pow`, and it is not `c0 * c0` —
    /// they disagree in 79 of 200,000 random positive doubles ([`crate::bore`] measured it, and
    /// §17.2 established that only an opaque call keeps them apart in `--release`). It multiplies
    /// the divergence at every timestep, so it goes through [`scalar_pow`].
    ///
    /// The compliance gain `k * rho0 * c0**2` is formed **once**, left to right, exactly as the
    /// three sites in the reference spell it: `(k * rho0) * pow(c0, 2)`.
    pub fn new(
        l: [f64; 3],
        fs: f64,
        h: f64,
        walls: [Wall; 6],
        source: Option<[f64; 3]>,
        rho0: f64,
        c0: f64,
    ) -> Result<Params, ParamError> {
        // `min(*L, fs, h, rho0, c0) <= 0`, with Python's `min` semantics (keep the first, replace
        // only on a strict `<`), so a NaN behaves the way the reference's does.
        let mut smallest = l[0];
        for &v in &[l[1], l[2], fs, h, rho0, c0] {
            if v < smallest {
                smallest = v;
            }
        }
        if smallest <= 0.0 {
            return Err(ParamError::NonPositiveScalar);
        }
        let k = 1.0 / fs;
        let counts = [
            py_round(l[0] / h) as i64,
            py_round(l[1] / h) as i64,
            py_round(l[2] / h) as i64,
        ];
        if counts.iter().copied().min().unwrap_or(0) < 1 {
            return Err(ParamError::TooCoarse { h, l, n: counts });
        }
        let n = [counts[0] as usize, counts[1] as usize, counts[2] as usize];
        let l_actual = [n[0] as f64 * h, n[1] as f64 * h, n[2] as f64 * h];
        let lam = c0 * k / h;
        if lam > lambda_max() + LAMBDA_TOL {
            return Err(ParamError::CflViolated(lam));
        }
        for (face, wall) in walls.iter().enumerate() {
            if let Wall::Impedance(z) = wall {
                if *z < 0.0 || z.is_nan() {
                    return Err(ParamError::BadImpedance(FACES[face], *z));
                }
            }
        }
        let wall_z = [
            walls[0].z(),
            walls[1].z(),
            walls[2].z(),
            walls[3].z(),
            walls[4].z(),
            walls[5].z(),
        ];

        let w = [trapezoid(n[0], h), trapezoid(n[1], h), trapezoid(n[2], h)];
        let shape = [n[0] + 1, n[1] + 1, n[2] + 1];
        let mut wv = vec![0.0; shape[0] * shape[1] * shape[2]];
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for kk in 0..shape[2] {
                    wv[flat(shape, i, j, kk)] = w[0][i] * w[1][j] * w[2][kk];
                }
            }
        }
        // Face weights: `h` along the normal, the transverse trapezoid product elsewhere. The
        // reference writes `self.h * broadcast(...)`, so `h` is the *left* factor.
        let mut wf: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, slot) in wf.iter_mut().enumerate() {
            let mut us = shape;
            us[axis] -= 1;
            let (t0, t1) = other_axes(axis);
            let mut buf = vec![0.0; us[0] * us[1] * us[2]];
            for i in 0..us[0] {
                for j in 0..us[1] {
                    for kk in 0..us[2] {
                        let idx = [i, j, kk];
                        buf[flat(us, i, j, kk)] = h * (w[t0][idx[t0]] * w[t1][idx[t1]]);
                    }
                }
            }
            *slot = buf;
        }

        let (beta, open, lossy, has_walls) = wall_closure(&wall_z, &w, shape, k, rho0, c0);

        let default_source = [0.5 * l_actual[0], 0.5 * l_actual[1], 0.5 * l_actual[2]];
        let point = source.unwrap_or(default_source);
        // Only reachable through an explicit `source=`; the default is the room's centre.
        let source_index = node_index(point, h, n).ok_or(ParamError::OutsideRoom {
            point,
            index: node_index_raw(point, h),
            l_actual,
            n,
        })?;

        Ok(Params {
            l,
            fs,
            h,
            rho0,
            c0,
            k,
            n,
            l_actual,
            lam,
            walls: wall_z,
            w,
            wv,
            wf,
            beta,
            open,
            has_walls,
            lossy,
            source_index,
            gain: (k * rho0) * scalar_pow(c0, 2.0),
        })
    }
}

/// Trapezoidal node weights on one axis: `h` interior, `h/2` at each wall.
///
/// The half-cell **is** the rigid-wall closure — the free-beam end-mass lesson, twice generalized.
pub fn trapezoid(n: usize, h: f64) -> Vec<f64> {
    let mut w = vec![h; n + 1];
    w[0] = 0.5 * h;
    let last = w.len() - 1;
    w[last] = 0.5 * h;
    w
}

/// Assemble the per-node `beta` field, the open-face mask and the lossy face list.
///
/// A node on an edge or corner touches several walls; their **admittances add**, so `beta` is a
/// plain sum over the faces that node belongs to and the solve stays 1x1. An `open` face wins over
/// any finite wall it shares a node with.
#[allow(clippy::type_complexity)]
fn wall_closure(
    walls: &[f64; 6],
    w: &[Vec<f64>; 3],
    shape: [usize; 3],
    k: f64,
    rho0: f64,
    c0: f64,
) -> (Vec<f64>, Vec<bool>, Vec<LossyFace>, bool) {
    let n_nodes = shape[0] * shape[1] * shape[2];
    let mut beta = vec![0.0; n_nodes];
    let mut open = vec![false; n_nodes];
    let mut lossy: Vec<LossyFace> = Vec::new();
    let gain = (k * rho0) * scalar_pow(c0, 2.0);
    for (face, &z) in walls.iter().enumerate() {
        if z.is_infinite() {
            continue; // rigid: zero admittance, contributes nothing anywhere
        }
        let (axis, end, t0, t1) = face_axes(face);
        let plane = if end == 0 { 0 } else { shape[axis] - 1 };
        if z == 0.0 {
            for_slab(shape, axis, plane, |idx| open[idx] = true);
            continue; // an ideal pressure-release face carries no energy and sheds none
        }
        let w_wall = if end == 0 {
            w[axis][0]
        } else {
            w[axis][w[axis].len() - 1]
        };
        let contribution = gain / ((2.0 * z) * w_wall);
        for_slab(shape, axis, plane, |idx| beta[idx] += contribution);
        let mut area = Vec::with_capacity(w[t0].len() * w[t1].len());
        for &a in &w[t0] {
            for &b in &w[t1] {
                area.push(a * b);
            }
        }
        let mut nodes = Vec::with_capacity(area.len());
        for_slab(shape, axis, plane, |idx| nodes.push(idx));
        lossy.push(LossyFace {
            axis,
            end,
            area,
            nodes,
            z,
        });
    }
    let has_walls = beta.iter().any(|&b| b != 0.0) || open.iter().any(|&o| o);
    (beta, open, lossy, has_walls)
}

/// Call `f` with the flat index of every node on the slab `axis == plane`, in `(t0, t1)` C order.
fn for_slab<F: FnMut(usize)>(shape: [usize; 3], axis: usize, plane: usize, mut f: F) {
    let (t0, t1) = other_axes(axis);
    let mut idx = [0usize; 3];
    idx[axis] = plane;
    for a in 0..shape[t0] {
        idx[t0] = a;
        for b in 0..shape[t1] {
            idx[t1] = b;
            f(flat(shape, idx[0], idx[1], idx[2]));
        }
    }
}

/// Index of the grid node nearest `point`, or `None` if it lies outside the room.
///
/// A **discrete** output: `py_round`, not `f64::round`. See the module header.
pub fn node_index(point: [f64; 3], h: f64, n: [usize; 3]) -> Option<[usize; 3]> {
    let raw = [
        py_round(point[0] / h) as i64,
        py_round(point[1] / h) as i64,
        py_round(point[2] / h) as i64,
    ];
    for (d, &i) in raw.iter().enumerate() {
        if i < 0 || i > n[d] as i64 {
            return None;
        }
    }
    Some([raw[0] as usize, raw[1] as usize, raw[2] as usize])
}

/// The same, but reporting the out-of-range triple the reference's message quotes.
pub fn node_index_raw(point: [f64; 3], h: f64) -> [i64; 3] {
    [
        py_round(point[0] / h) as i64,
        py_round(point[1] / h) as i64,
        py_round(point[2] / h) as i64,
    ]
}

// -- the kernels ---------------------------------------------------------------------------------

/// Discrete divergence at every node — the **transpose** of the momentum gradient.
///
/// Each node accumulates the face velocities on either side of it (a wall node sees only the one
/// face it has, which *is* the rigid closure), then divides by the **per-direction** weight `w_d`.
///
/// NumPy's spelling is `dx / wx + dy / wy + dz / wz`, which is `((dx/wx) + (dy/wy)) + (dz/wz)`
/// elementwise — three divisions and two additions per node, in that association. No reduction.
pub fn divergence(p: &Params, ux: &[f64], uy: &[f64], uz: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    divergence_into(p, ux, uy, uz, &mut out);
    out
}

/// [`divergence`] into a buffer the caller keeps, one grid row at a time: which faces a node has
/// is settled per row (per node only along `z`), so each row is a loop over slices.
fn divergence_into(p: &Params, ux: &[f64], uy: &[f64], uz: &[f64], out: &mut Vec<f64>) {
    let shape = p.p_shape();
    let [nx, ny, nz] = shape;
    out.resize(nx * ny * nz, 0.0);
    let (sx, sy, sz) = (p.u_shape(0), p.u_shape(1), p.u_shape(2));
    // `0.0 + a - b`, zero first: a lone `-0.0` face reads `+0.0`, as the per-node sum always did.
    let set = |row: &mut [f64], hi: Option<&[f64]>, lo: Option<&[f64]>, w: f64| match (hi, lo) {
        (Some(a), Some(b)) => {
            for ((o, &a), &b) in row.iter_mut().zip(a).zip(b) {
                *o = (0.0 + a - b) / w;
            }
        }
        (Some(a), None) => {
            for (o, &a) in row.iter_mut().zip(a) {
                *o = (0.0 + a) / w;
            }
        }
        (None, Some(b)) => {
            for (o, &b) in row.iter_mut().zip(b) {
                *o = (0.0 - b) / w;
            }
        }
        (None, None) => row.fill(0.0 / w),
    };
    let add = |row: &mut [f64], hi: Option<&[f64]>, lo: Option<&[f64]>, w: f64| match (hi, lo) {
        (Some(a), Some(b)) => {
            for ((o, &a), &b) in row.iter_mut().zip(a).zip(b) {
                *o += (0.0 + a - b) / w;
            }
        }
        (Some(a), None) => {
            for (o, &a) in row.iter_mut().zip(a) {
                *o += (0.0 + a) / w;
            }
        }
        (None, Some(b)) => {
            for (o, &b) in row.iter_mut().zip(b) {
                *o += (0.0 - b) / w;
            }
        }
        (None, None) => {
            for o in row {
                *o += 0.0 / w;
            }
        }
    };
    for (r, row) in out.chunks_exact_mut(nz).enumerate() {
        let (i, j) = (r / ny, r % ny);
        let x = |i: usize| &ux[flat(sx, i, j, 0)..][..nz];
        let hi = (i < sx[0]).then(|| x(i));
        let lo = (i > 0).then(|| x(i - 1));
        set(row, hi, lo, p.w[0][i]);
        let y = |j: usize| &uy[flat(sy, i, j, 0)..][..nz];
        let hi = (j < sy[1]).then(|| y(j));
        let lo = (j > 0).then(|| y(j - 1));
        add(row, hi, lo, p.w[1][j]);
        // Along z the face pair moves with the node; the two ends have one face each.
        let z = &uz[flat(sz, i, j, 0)..][..sz[2]];
        let wz = &p.w[2];
        let last = nz - 1;
        if last == 0 {
            row[0] += 0.0 / wz[0];
            continue;
        }
        row[0] += (0.0 + z[0]) / wz[0];
        for ((o, f), &w) in row[1..last].iter_mut().zip(z.windows(2)).zip(&wz[1..last]) {
            *o += (0.0 + f[1] - f[0]) / w;
        }
        row[last] += (0.0 - z[last - 1]) / wz[last];
    }
}

/// One momentum half-step `u^{+1/2} = u^{-1/2} - (k / (rho0 h)) grad p`, per axis.
///
/// Cut faces are zeroed here, which is the whole implementation of `add_cut`: this is the single
/// place both `step` and `set_state` produce velocities, so a cut room can never hold a live
/// velocity on a cut face at *any* half-step.
pub fn momentum(
    p: &Params,
    pressure: &[f64],
    u_prev: [&[f64]; 3],
    cuts: &[Vec<usize>; 3],
) -> [Vec<f64>; 3] {
    let mut out: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    momentum_into(p, pressure, u_prev, cuts, &mut out);
    out
}

/// [`momentum`] into buffers the caller keeps, a row at a time.
fn momentum_into(
    p: &Params,
    pressure: &[f64],
    u_prev: [&[f64]; 3],
    cuts: &[Vec<usize>; 3],
    out: &mut [Vec<f64>; 3],
) {
    let c = p.k / (p.rho0 * p.h);
    let [_, ny, nz] = p.p_shape();
    for (axis, buf) in out.iter_mut().enumerate() {
        let us = p.u_shape(axis);
        buf.resize(us[0] * us[1] * us[2], 0.0);
        // How far on the node across a face lies, and how many faces a row of them has.
        let (ahead, len) = ([ny * nz, nz, 1][axis], us[2]);
        if len == 0 {
            continue;
        }
        let rows = buf
            .chunks_exact_mut(len)
            .zip(u_prev[axis].chunks_exact(len));
        for (r, (row, was)) in rows.enumerate() {
            let at = (r / us[1] * ny + r % us[1]) * nz;
            let lo = &pressure[at..at + len];
            let hi = &pressure[at + ahead..at + ahead + len];
            for (((o, &u), &a), &b) in row.iter_mut().zip(was).zip(hi).zip(lo) {
                *o = u - c * (a - b);
            }
        }
    }
    apply_cut(out, cuts);
}

/// Zero the cut faces of a `(ux, uy, uz)` triple, in place — `O(cut faces)`.
pub fn apply_cut(u: &mut [Vec<f64>; 3], cuts: &[Vec<usize>; 3]) {
    for (axis, idx) in cuts.iter().enumerate() {
        for &i in idx {
            u[axis][i] = 0.0;
        }
    }
}

/// The pressure sub-step before source and walls: `p^{n+1} = p^n - k rho0 c0^2 div u`.
///
/// The reference writes `self.k * self.rho0 * self.c0**2 * self._divergence()`, which Python
/// evaluates as `((k * rho0) * pow(c0, 2)) * div` — the scalar gain formed first, once, then
/// broadcast. [`Params::gain`] is that scalar.
pub fn pressure_step(p: &Params, p_old: &[f64], div: &[f64]) -> Vec<f64> {
    p_old
        .iter()
        .zip(div.iter())
        .map(|(&po, &d)| po - p.gain * d)
        .collect()
}

/// A queued scalar injection: `(node, q)`.
pub type Injection = ([usize; 3], f64);

/// One queued **port** injection: the flat node set, the share each node takes, and `q`.
///
/// The scalar [`Injection`] drives a single node; a port spreads one volume velocity over a
/// staircased ball. The reference keeps the two in separate queues (`_pending` and
/// `_pending_ports`) and applies them in that order, so this crate does too.
#[derive(Clone, Debug)]
pub struct PortInjection {
    /// Flat C-order pressure-node indices the port covers.
    pub nodes: Vec<usize>,
    /// Per-node share of `q`, summing to 1.
    pub w: Vec<f64>,
    /// Volume velocity (m^3/s).
    pub q: f64,
}

/// A registered port's footprint, kept so a second port overlapping it can be refused.
///
/// This is `room._ports` reduced to what the refusal actually reads. The reference keeps the port
/// objects themselves and reaches back into each one to unstick it in `set_state`; the native room
/// cannot hold its ports (they are values the caller owns — see [`AirBox::epoch`]), so it keeps
/// the footprint and the label its message needs, and nothing else.
#[derive(Clone, Debug)]
pub struct PortClaim {
    /// Flat C-order pressure-node indices, sorted.
    pub nodes: Vec<usize>,
    /// How the existing port names itself in the refusal — its centre index.
    pub label: String,
}

/// One registered internal partition: the faces it blocks, on which plane, and who owns it.
///
/// The reference keeps this as `room._cuts`, a list of `(owner, axis, flat)` tuples, and the only
/// thing that reads it is the shared-face refusal in `_register_cut`. Reduced to that.
#[derive(Debug, Clone)]
pub struct CutRecord {
    /// The port that owns these faces, named the way its refusals name it, or `None` for a
    /// hand-placed cut.
    pub owner: Option<String>,
    /// The normal axis of the plane the cut sits on.
    pub axis: usize,
    /// The flat face offsets it blocks, ascending.
    pub faces: Vec<usize>,
}

/// A rejection from the internal-boundary machinery — `add_cut` and `_register_cut`.
///
/// The reference's third refusal, "extent must be a ((lo0, hi0), (lo1, hi1)) pair", has **no
/// variant here**: it is a claim about the shape of a Python argument, and [`AirBox::add_cut`]
/// takes `Option<[[i64; 2]; 2]>`, which the compiler enforces. See the retirement plan §14.
#[derive(Debug, Clone, PartialEq)]
pub enum CutError {
    /// The plane name is not one of `airbox_port::PLANES`. Carries it.
    UnknownPlane(String),
    /// The cut index is not a face index on that plane.
    CutIndexOutOfRange {
        /// The plane name, as passed.
        plane: String,
        /// The index asked for.
        index: i64,
        /// How many faces the plane has there.
        n_face: usize,
    },
    /// An extent range is not an inclusive node-index range inside the axis.
    BadExtent {
        /// The offending in-plane axis.
        axis: usize,
        /// The range's low end.
        lo: i64,
        /// Its high end.
        hi: i64,
        /// Cells on that axis, so the node range is `0..n_node`.
        n_node: usize,
    },
    /// This cut shares a velocity face with an existing one, and one of the two is a port's.
    CutSharesFace {
        /// The plane name.
        plane: String,
        /// The face index the cut sits at.
        index: i64,
        /// The first shared face, unravelled over the axis's face shape.
        face: [usize; 3],
        /// How many faces the two have in common.
        count: usize,
    },
}

impl std::fmt::Display for CutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CutError::UnknownPlane(plane) => write!(
                f,
                "unknown plane '{plane}'; expected ('x', 'y', 'z'). An interior plane is named by \
                 its normal axis alone \u{2014} it has no end, unlike a wall face ('x0', 'x1', \
                 'y0', 'y1', 'z0', 'z1')."
            ),
            CutError::CutIndexOutOfRange {
                plane,
                index,
                n_face,
            } => write!(
                f,
                "cut index {index} is out of range for plane '{plane}': the room has {n_face} \
                 face(s) there, so a cut sits at index 0..{} (face i lies between node planes i \
                 and i+1). The room's own walls are at NODE planes 0 and {n_face} and are already \
                 rigid \u{2014} they are not cut positions.",
                *n_face as i64 - 1
            ),
            CutError::BadExtent {
                axis,
                lo,
                hi,
                n_node,
            } => write!(
                f,
                "cut extent {lo}..{hi} on axis '{}' is not an inclusive node-index range inside \
                 0..{n_node}.",
                crate::airbox_port::AXES[*axis]
            ),
            CutError::CutSharesFace {
                plane,
                index,
                face,
                count,
            } => write!(
                f,
                "the cut on plane '{plane}' at index {index} shares face ({}, {}, {}) with an \
                 existing cut ({count} face(s) in common). A port's cut and its -q/+q pair are two \
                 halves of one object, so sharing faces makes the pairing ambiguous: the blocked \
                 path belongs to one plate and the injection to another, and every ledger stays \
                 green while one of them silently stops blocking.",
                face[0], face[1], face[2]
            ),
        }
    }
}

impl std::error::Error for CutError {}

/// Apply the queued scalar injections to `p_next` — `p_next[i] += gain * q / W[i]`.
pub fn inject_scalar(p: &Params, p_next: &mut [f64], pending: &[Injection]) {
    let shape = p.p_shape();
    for &(node, q) in pending {
        let idx = flat(shape, node[0], node[1], node[2]);
        p_next[idx] += (p.gain * q) / p.wv[idx];
    }
}

/// Apply one queued port injection: `p_next[nodes] += gain * q * w / W[nodes]`.
///
/// Node `n` takes the share `w[n]` of the volume velocity `q`. Python groups this as
/// `((gain * q) * w[n]) / W[node]` — the two scalars multiplied first, then the weight array, then
/// the elementwise division.
pub fn inject_port(p: &Params, p_next: &mut [f64], nodes: &[usize], w: &[f64], q: f64) {
    let gq = p.gain * q;
    for (n, &idx) in nodes.iter().enumerate() {
        p_next[idx] += (gq * w[n]) / p.wv[idx];
    }
}

/// Apply the wall closure to a freshly-updated pressure field, in place, and book the energy the
/// lossy faces absorbed onto `dissipated`.
///
/// `p_next = (p_next - beta p_old) / (1 + beta)`, then the open faces are pinned to zero. The wall
/// flux is booked at the centered pressure, `k A pbar^2 / Z >= 0` per face; an edge node pays into
/// every lossy face it belongs to, which is what summing admittances into `beta` already charged
/// it.
///
/// The per-face sum is `np.sum` over the contiguous `area * pbar[index] ** 2` — a `(t0, t1)`
/// C-order slab — and goes through [`reduce::sum_by`] in that order, so the book is bit-identical
/// (it reaches no timestep, so this is a sharper parity claim rather than a trajectory one).
///
/// `dissipated` is accumulated **per face**, not per step, because that is what the reference
/// does: with two lossy walls it forms `(D + f0) + f1`, and adding a per-step subtotal instead
/// would be `D + (f0 + f1)` — a different association, on a running accumulator. It costs nothing
/// to get right and the alternative is a claim in a comment that is quietly false.
pub fn apply_walls(p: &Params, p_next: &mut [f64], p_old: &[f64], dissipated: &mut f64) {
    for ((pn, &beta), &po) in p_next.iter_mut().zip(&p.beta).zip(p_old) {
        *pn = (*pn - beta * po) / (1.0 + beta);
    }
    for (i, &o) in p.open.iter().enumerate() {
        if o {
            p_next[i] = 0.0;
        }
    }
    for face in &p.lossy {
        let s = reduce::sum_by(face.nodes.len(), |a| {
            let idx = face.nodes[a];
            let pbar = 0.5 * (p_next[idx] + p_old[idx]);
            face.area[a] * (pbar * pbar)
        });
        *dissipated += (p.k * s) / face.z;
    }
}

/// Work done by one scalar injection: `k * 0.5 * (p_next + p_old) * q`.
#[inline]
pub fn booked_scalar(p: &Params, p_next: &[f64], p_old: &[f64], node: [usize; 3], q: f64) -> f64 {
    let idx = flat(p.p_shape(), node[0], node[1], node[2]);
    p.k * 0.5 * (p_next[idx] + p_old[idx]) * q
}

/// Work done by one port injection, booked from the room's **own** post-closure pressure.
///
/// `pbar_port` is `np.sum(w * 0.5 * (p_next[nodes] + p_old[nodes]))` over a contiguous gathered
/// vector, reproduced through [`reduce::sum_by`]. (`w * 0.5` first and `0.5 * (...)` first are
/// the same double: a multiply by one half is exact.)
pub fn booked_port(
    p: &Params,
    p_next: &[f64],
    p_old: &[f64],
    nodes: &[usize],
    w: &[f64],
    q: f64,
) -> f64 {
    let s = reduce::sum_by(nodes.len(), |n| {
        let idx = nodes[n];
        w[n] * (0.5 * (p_next[idx] + p_old[idx]))
    });
    p.k * s * q
}

/// Energy **stored in the air**: compliance `p^2` plus the **cross-time** inductive
/// `u^{n+1/2} u^{n-1/2}` term.
///
/// The four `np.sum`s are whole-array reductions of contiguous 3-D products, which NumPy
/// coalesces into one pairwise pass in C order; [`reduce::sum_by`] over the flat arrays is that
/// pass. The compliance denominator is `rho0 * c0**2`, the scalar power again.
pub fn acoustic_energy(p: &Params, pressure: &[f64], u: [&[f64]; 3], u_prev: [&[f64]; 3]) -> f64 {
    let spot = reduce::sum_by(pressure.len(), |i| p.wv[i] * pressure[i] * pressure[i]);
    let pot = 0.5 * spot / (p.rho0 * scalar_pow(p.c0, 2.0));
    let mut parts = [0.0; 3];
    for axis in 0..3 {
        parts[axis] = reduce::sum_by(u[axis].len(), |i| {
            p.wf[axis][i] * u[axis][i] * u_prev[axis][i]
        });
    }
    let kin = 0.5 * p.rho0 * (parts[0] + parts[1] + parts[2]);
    pot + kin
}

/// The rigid-room mode `cos(l pi i/Nx) cos(m pi j/Ny) cos(n pi k/Nz)` on the grid.
///
/// An **exact** eigenvector of the discrete Neumann Laplacian including at the `h/2` wall nodes.
/// The cosines use `f64::cos` (libm); the Python side uses `math.cos` for the same reason — see
/// the module header on §22.1.
pub fn mode_shape(p: &Params, idx: [usize; 3]) -> Vec<f64> {
    let shape = p.p_shape();
    let mut cos: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for axis in 0..3 {
        let nn = p.n[axis] as f64;
        let q = idx[axis] as f64;
        cos[axis] = (0..shape[axis])
            .map(|i| (((q * std::f64::consts::PI) * i as f64) / nn).cos())
            .collect();
    }
    let mut out = vec![0.0; shape[0] * shape[1] * shape[2]];
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for kk in 0..shape[2] {
                out[flat(shape, i, j, kk)] = cos[0][i] * cos[1][j] * cos[2][kk];
            }
        }
    }
    out
}

/// `mu^2 = (4/h^2) sum_d sin^2(l_d pi / (2 N_d))` — the spatial eigenvalue of mode `idx`.
pub fn mu_squared(p: &Params, idx: [usize; 3]) -> f64 {
    let mut s = 0.0;
    for (axis, &q) in idx.iter().enumerate() {
        let arg = (q as f64 * std::f64::consts::PI) / ((2 * p.n[axis]) as f64);
        let sn = arg.sin();
        s += scalar_pow(sn, 2.0);
    }
    4.0 * s / (p.h * p.h)
}

/// The **exact discrete** frequency (Hz) of mode `idx` — what the scheme will do.
pub fn mode_frequency(p: &Params, idx: [usize; 3]) -> f64 {
    let mu = mu_squared(p, idx).sqrt();
    let arg = (p.c0 * p.k * mu / 2.0).clamp(-1.0, 1.0);
    let omega = (2.0 / p.k) * arg.asin();
    omega / (2.0 * std::f64::consts::PI)
}

/// The **textbook** rigid rectangular-room frequency (Hz), on `l_actual`.
pub fn continuum_mode_frequency(p: &Params, idx: [usize; 3]) -> f64 {
    let mut s = 0.0;
    for (axis, &q) in idx.iter().enumerate() {
        s += scalar_pow(q as f64 / p.l_actual[axis], 2.0);
    }
    0.5 * p.c0 * s.sqrt()
}

/// The half-step-back velocity that makes `set_mode` exact: `u^{-1/2} = (k / (2 rho0 h)) grad p^0`.
///
/// Note it is **omega-free**. The plausible-looking continuum form is *nearly* right and leaves a
/// shape error that masquerades as scheme inaccuracy.
pub fn mode_velocity(p: &Params, p0: &[f64]) -> [Vec<f64>; 3] {
    let s = p.k / (2.0 * p.rho0 * p.h);
    let shape = p.p_shape();
    let mut out: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for axis in 0..3 {
        let us = p.u_shape(axis);
        let mut buf = vec![0.0; us[0] * us[1] * us[2]];
        for i in 0..us[0] {
            for j in 0..us[1] {
                for kk in 0..us[2] {
                    let mut hi = [i, j, kk];
                    hi[axis] += 1;
                    let d = p0[flat(shape, hi[0], hi[1], hi[2])] - p0[flat(shape, i, j, kk)];
                    buf[flat(us, i, j, kk)] = s * d;
                }
            }
        }
        out[axis] = buf;
    }
    out
}

// -- the native owning struct --------------------------------------------------------------------

/// A rectangular room of air, owning its own buffers — for Rust callers and `cargo test`.
///
/// The binding does **not** use this: its buffers must be Python-owned NumPy arrays (§9.3), and
/// its `_pending` / `_pending_ports` / `_cut_*` fields must be Python objects a client can write.
/// This is the thin shell over the kernels that keeps the crate testable without an interpreter.
#[derive(Debug, Clone)]
pub struct AirBox {
    /// The validated parameters.
    pub p: Params,
    /// Pressure field `p^n`.
    pub pressure: Vec<f64>,
    /// Velocity `u^{n+1/2}` per axis.
    pub u: [Vec<f64>; 3],
    /// Velocity `u^{n-1/2}` per axis.
    pub u_prev: [Vec<f64>; 3],
    /// Flat face indices cut on each axis — the union every kernel reads.
    pub cuts: [Vec<usize>; 3],
    /// Every cut as registered, which is what the shared-face refusal needs and `cuts` has lost.
    pub cut_records: Vec<CutRecord>,
    /// Cumulative energy absorbed by the walls (>= 0).
    pub dissipated: f64,
    /// Cumulative work done by the soft source.
    pub injected: f64,
    /// Steps taken.
    pub n: usize,
    /// Queued scalar injections for the next step.
    pub pending: Vec<Injection>,
    /// Queued port injections for the next step — the reference's `_pending_ports`.
    pub pending_ports: Vec<PortInjection>,
    /// The footprints of every port built on this room, for the disjointness refusal.
    pub claims: Vec<PortClaim>,
    /// Bumped by [`AirBox::set_state`], and the whole of how a port unsticks itself.
    ///
    /// The reference's `set_state` iterates `room._ports` and writes `_queued_at = -1` into each
    /// one. A native port is a value the caller owns, so the room cannot write into it. It carries
    /// this counter instead and a port records the epoch alongside the step it queued at, which
    /// makes the mark stale the moment the room is restarted. Same behaviour, no back-reference —
    /// see [`crate::airbox_port::RoomPort::require_ready`].
    pub epoch: u64,
    /// The pressure buffer the next step is written into, kept so a step allocates nothing.
    spare: Vec<f64>,
}

impl AirBox {
    /// A room at rest.
    pub fn new(p: Params) -> AirBox {
        let u: [Vec<f64>; 3] = [
            vec![0.0; p.n_faces(0)],
            vec![0.0; p.n_faces(1)],
            vec![0.0; p.n_faces(2)],
        ];
        AirBox {
            pressure: vec![0.0; p.n_nodes()],
            spare: Vec::new(),
            u_prev: u.clone(),
            u,
            cuts: [Vec::new(), Vec::new(), Vec::new()],
            cut_records: Vec::new(),
            dissipated: 0.0,
            injected: 0.0,
            n: 0,
            pending: Vec::new(),
            pending_ports: Vec::new(),
            claims: Vec::new(),
            epoch: 0,
            p,
        }
    }

    /// Set `p^0` (and optionally `u^{-1/2}`), deriving `u^{1/2}` by one consistent momentum
    /// half-step. Open faces are pinned to zero and the energy books reset.
    pub fn set_state(&mut self, p0: &[f64], u0: Option<[&[f64]; 3]>) {
        let mut p0v = p0.to_vec();
        for (i, &o) in self.p.open.iter().enumerate() {
            if o {
                p0v[i] = 0.0;
            }
        }
        let mut prev: [Vec<f64>; 3] = match u0 {
            Some(u) => [u[0].to_vec(), u[1].to_vec(), u[2].to_vec()],
            None => [
                vec![0.0; self.p.n_faces(0)],
                vec![0.0; self.p.n_faces(1)],
                vec![0.0; self.p.n_faces(2)],
            ],
        };
        apply_cut(&mut prev, &self.cuts);
        self.pressure = p0v;
        self.u = momentum(
            &self.p,
            &self.pressure,
            [&prev[0], &prev[1], &prev[2]],
            &self.cuts,
        );
        self.u_prev = prev;
        self.dissipated = 0.0;
        self.injected = 0.0;
        self.pending.clear();
        self.pending_ports.clear();
        self.epoch += 1;
        self.n = 0;
    }

    /// Queue a soft point injection of volume velocity `q` for the next [`AirBox::step`].
    pub fn inject(&mut self, q: f64, at: Option<[usize; 3]>) {
        self.pending.push((at.unwrap_or(self.p.source_index), q));
    }

    /// Advance one timestep: pressure (plus source and walls) first, then velocity.
    /// The injection book is a per-step **subtotal**, added to the running total once. That is the
    /// reference's association and it is only visible with two queued injections in one step —
    /// exactly what two instruments sharing one room do. `total + (t0 + t1)` is not
    /// `(total + t0) + t1`, and this crate said the latter until the port tier landed and made a
    /// two-source scene expressible.
    pub fn step(&mut self) {
        let queued = !self.pending.is_empty() || !self.pending_ports.is_empty();
        // [`divergence`], then [`pressure_step`] over it in the same buffer.
        let mut p_next = std::mem::take(&mut self.spare);
        divergence_into(&self.p, &self.u[0], &self.u[1], &self.u[2], &mut p_next);
        for (d, &po) in p_next.iter_mut().zip(&self.pressure) {
            *d = po - self.p.gain * *d;
        }
        if queued {
            inject_scalar(&self.p, &mut p_next, &self.pending);
            for inj in &self.pending_ports {
                inject_port(&self.p, &mut p_next, &inj.nodes, &inj.w, inj.q);
            }
        }
        if self.p.has_walls {
            apply_walls(&self.p, &mut p_next, &self.pressure, &mut self.dissipated);
        }
        if queued {
            let mut injected = 0.0;
            for &(node, q) in &self.pending {
                injected += booked_scalar(&self.p, &p_next, &self.pressure, node, q);
            }
            for inj in &self.pending_ports {
                injected +=
                    booked_port(&self.p, &p_next, &self.pressure, &inj.nodes, &inj.w, inj.q);
            }
            self.injected += injected;
            self.pending.clear();
            self.pending_ports.clear();
        }
        // The older velocity is finished with, so the next one is written over it.
        momentum_into(
            &self.p,
            &p_next,
            [&self.u[0], &self.u[1], &self.u[2]],
            &self.cuts,
            &mut self.u_prev,
        );
        std::mem::swap(&mut self.u, &mut self.u_prev);
        self.spare = std::mem::replace(&mut self.pressure, p_next);
        self.n += 1;
    }

    /// Energy stored in the air (Joules).
    pub fn acoustic_energy(&self) -> f64 {
        acoustic_energy(
            &self.p,
            &self.pressure,
            [&self.u[0], &self.u[1], &self.u[2]],
            [&self.u_prev[0], &self.u_prev[1], &self.u_prev[2]],
        )
    }

    /// The **conserved** total `acoustic + dissipated - injected` (Joules).
    pub fn energy(&self) -> f64 {
        self.acoustic_energy() + self.dissipated - self.injected
    }

    /// Everything a port kernel reads from this room, as borrowed slices.
    ///
    /// [`RoomView`] was written for the binding, which fills it from a *Python* room's attributes;
    /// it is the same struct here because the kernels behind it are the ones already asserted
    /// against NumPy. A room hands out a read-only view and a port never writes one: an injection
    /// goes on [`AirBox::pending_ports`] and [`AirBox::step`] does the work.
    pub fn view(&self) -> RoomView<'_> {
        RoomView {
            n: self.p.n,
            h: self.p.h,
            k: self.p.k,
            rho0: self.p.rho0,
            c0: self.p.c0,
            p: &self.pressure,
            u: [&self.u[0], &self.u[1], &self.u[2]],
            w: [&self.p.w[0], &self.p.w[1], &self.p.w[2]],
            node_w: &self.p.wv,
            beta: &self.p.beta,
            has_walls: self.p.has_walls,
        }
    }

    /// The axis an interior plane name names — `AirBox._plane_axis`.
    pub fn plane_axis(plane: &str) -> Result<usize, CutError> {
        crate::airbox_port::plane_axis(plane)
            .ok_or_else(|| CutError::UnknownPlane(plane.to_owned()))
    }

    /// Add a rigid, zero-thickness internal partition on a plane of velocity **faces**.
    ///
    /// `extent` is `((lo0, hi0), (lo1, hi1))`, inclusive node-index ranges on the plane's two
    /// in-plane axes in increasing axis order; `None` cuts the whole cross-section. Hand-placed
    /// cuts are additive and may overlap each other — the mask is a boolean union — but not a
    /// port's, which [`AirBox::register_cut`] refuses.
    pub fn add_cut(
        &mut self,
        plane: &str,
        index: i64,
        extent: Option<[[i64; 2]; 2]>,
    ) -> Result<(), CutError> {
        let axis = AirBox::plane_axis(plane)?;
        let n_face = self.p.n[axis];
        if !(0..n_face as i64).contains(&index) {
            return Err(CutError::CutIndexOutOfRange {
                plane: plane.to_owned(),
                index,
                n_face,
            });
        }
        let (t0, t1) = other_axes(axis);
        let mut sel: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (d, ax) in [t0, t1].into_iter().enumerate() {
            let n_node = self.p.n[ax];
            match extent {
                None => sel[d] = (0..=n_node).collect(),
                Some(e) => {
                    let (lo, hi) = (e[d][0], e[d][1]);
                    if !(0 <= lo && lo <= hi && hi <= n_node as i64) {
                        return Err(CutError::BadExtent {
                            axis: ax,
                            lo,
                            hi,
                            n_node,
                        });
                    }
                    sel[d] = (lo as usize..=hi as usize).collect();
                }
            }
        }
        // `np.meshgrid(sel0, sel1, indexing="ij")` then ravel: sel0 repeats, sel1 tiles.
        let mut i0 = Vec::with_capacity(sel[0].len() * sel[1].len());
        let mut i1 = Vec::with_capacity(sel[0].len() * sel[1].len());
        for &a in &sel[0] {
            for &b in &sel[1] {
                i0.push(a);
                i1.push(b);
            }
        }
        self.register_cut(None, axis, index as usize, &i0, &i1)
    }

    /// Cut the faces `(i0, i1)` on plane `axis` at `index`, additively — the one writer.
    ///
    /// `owner` names the port these faces belong to, or is `None` for a hand-placed cut. Two
    /// hand-placed cuts may overlap; anything sharing faces with a **port**'s cut is refused,
    /// because there the cut and the `-q`/`+q` pair are two halves of one object.
    ///
    /// The velocity fields are zeroed on the new faces here as well as inside `step`, so a cut
    /// added to a room already holding a live velocity takes effect immediately rather than at the
    /// next half-step.
    pub fn register_cut(
        &mut self,
        owner: Option<String>,
        axis: usize,
        index: usize,
        i0: &[usize],
        i1: &[usize],
    ) -> Result<(), CutError> {
        let (t0, t1) = other_axes(axis);
        let us = self.p.u_shape(axis);
        let mut faces: Vec<usize> = Vec::with_capacity(i0.len());
        for (&a, &b) in i0.iter().zip(i1.iter()) {
            let mut node = [0usize; 3];
            node[axis] = index;
            node[t0] = a;
            node[t1] = b;
            faces.push(flat(us, node[0], node[1], node[2]));
        }
        for record in &self.cut_records {
            if record.axis != axis || (owner.is_none() && record.owner.is_none()) {
                continue;
            }
            let mut shared: Vec<usize> = faces
                .iter()
                .filter(|f| record.faces.contains(f))
                .copied()
                .collect();
            shared.sort_unstable();
            shared.dedup();
            if let Some(&first) = shared.first() {
                return Err(CutError::CutSharesFace {
                    plane: crate::airbox_port::PLANES[axis].to_owned(),
                    index: index as i64,
                    face: crate::airbox_port::unravel(first, us),
                    count: shared.len(),
                });
            }
        }
        let mut sorted = faces.clone();
        sorted.sort_unstable();
        sorted.dedup();
        self.cut_records.push(CutRecord {
            owner,
            axis,
            faces: sorted.clone(),
        });
        self.cuts[axis].extend_from_slice(&sorted);
        self.cuts[axis].sort_unstable();
        self.cuts[axis].dedup();
        let cuts = self.cuts.clone();
        apply_cut(&mut self.u, &cuts);
        apply_cut(&mut self.u_prev, &cuts);
        Ok(())
    }

    /// How many velocity faces are currently cut — **reported, not tuned**.
    pub fn cut_faces(&self) -> usize {
        self.cuts.iter().map(|c| c.len()).sum()
    }

    /// Cut every face of the plane `axis == index`, the full cross-section.
    ///
    /// The unrestricted case of [`AirBox::add_cut`], kept because it is what the room's own bars
    /// use and it cannot fail: a hand-placed cut never collides with another hand-placed one.
    pub fn cut_plane(&mut self, axis: usize, index: usize) {
        let plane = crate::airbox_port::PLANES[axis];
        self.add_cut(plane, index as i64, None)
            .expect("a full-plane hand-placed cut at a valid index cannot be refused");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A room at a given **fraction of the CFL ceiling**, which is how the retired Python suite's
    /// `make_airbox` was parameterized (retirement plan §44; `tests/airbox_harness.rs` keeps it):
    /// `h` fixes the grid and the sample rate is solved for, so `cfl = 1.0` sits exactly on
    /// `lambda = 1/sqrt(3)`. Spelling the fixtures this way rather than in sample rates is what
    /// lets the bars below use the Python bars' own fixtures.
    fn params_at(l: [f64; 3], h: f64, cfl: f64, walls: [Wall; 6]) -> Params {
        let fs = C0_AIR * 3.0_f64.sqrt() / (cfl * h);
        Params::new(l, fs, h, walls, None, RHO0_AIR, C0_AIR).unwrap()
    }

    fn params(walls: [Wall; 6]) -> Params {
        // 0.30 x 0.24 x 0.18 m at h = 3 cm -> N = (10, 8, 6), lambda = 0.9/sqrt(3).
        params_at([0.30, 0.24, 0.18], 0.03, 0.9, walls)
    }

    /// The modal fixtures' room — `AIRBOX_ROOM_DEFAULT` at `AIRBOX_H_DEFAULT`, `N = (9, 7, 6)`.
    ///
    /// Three different, mutually incommensurate cell counts on purpose: a mode index cannot be
    /// confused with an axis, and the tensor-trapezoid weights only cancel in the energy pairing
    /// if each axis is weighted independently — a slip that shares one axis' weights survives a
    /// cube and dies here.
    fn modal_room(cfl: f64) -> Params {
        params_at([0.9, 0.7, 0.6], 0.1, cfl, rigid())
    }

    fn rigid() -> [Wall; 6] {
        [Wall::Rigid; 6]
    }

    /// Largest of `xs`, and NaN if any is — `np.max`. `fold(_, f64::max)` drops a NaN, so a field
    /// that blew up would read as small and pass every "worst of" bar below (§29's rule).
    fn nan_max<I: IntoIterator<Item = f64>>(xs: I) -> f64 {
        let mut m = f64::NEG_INFINITY;
        for x in xs {
            if x.is_nan() {
                return f64::NAN;
            }
            m = m.max(x);
        }
        m
    }

    /// Relative spread of the conserved total over **every** step of a run, the Python's
    /// `_drift` — not the end-to-end difference, which a total that wanders and comes back passes.
    fn spread(b: &mut AirBox, steps: usize) -> f64 {
        let e0 = b.energy();
        let (mut lo, mut hi) = (e0, e0);
        for _ in 0..steps {
            b.step();
            let e = b.energy();
            if e.is_nan() {
                return f64::NAN;
            }
            lo = lo.min(e);
            hi = hi.max(e);
        }
        (hi - lo) / e0.abs()
    }

    /// A cheap deterministic field, so `cargo test` needs no RNG dependency.
    fn noise(n: usize) -> Vec<f64> {
        let mut s: u64 = 0x2545_F491_4F6C_DD1D;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn the_grid_counts_and_the_courant_number() {
        let p = params(rigid());
        assert_eq!(p.n, [10, 8, 6]);
        assert_eq!(p.p_shape(), [11, 9, 7]);
        // The ceiling written here, not read off the model: a bar about a constant must not
        // import it (§29.3), or a moved ceiling moves the bar with it.
        assert!((p.lam - 0.9 / 3.0_f64.sqrt()).abs() < 1e-15);
        assert_eq!(p.source_index, [5, 4, 3]);
    }

    #[test]
    fn the_cfl_ceiling_is_allowed_and_a_hair_past_it_is_not() {
        let h = 0.03;
        let at = C0_AIR * 3.0_f64.sqrt() / h;
        assert!(Params::new([0.3, 0.24, 0.18], at, h, rigid(), None, RHO0_AIR, C0_AIR).is_ok());
        // Lowering fs raises lambda: the ceiling is a *floor* on the sample rate.
        let past = at / 1.001;
        assert!(matches!(
            Params::new([0.3, 0.24, 0.18], past, h, rigid(), None, RHO0_AIR, C0_AIR),
            Err(ParamError::CflViolated(_))
        ));
    }

    #[test]
    fn a_rigid_room_conserves_energy() {
        let mut box_ = AirBox::new(params(rigid()));
        let p0 = noise(box_.p.n_nodes());
        box_.set_state(&p0, None);
        let e0 = box_.energy();
        for _ in 0..2000 {
            box_.step();
        }
        let drift = (box_.energy() - e0).abs() / e0.abs();
        assert!(drift < 1e-12, "drift {drift:e}");
    }

    #[test]
    fn a_lossy_room_is_passive_and_the_ledger_closes() {
        let mut walls = rigid();
        walls[0] = Wall::Impedance(2.0 * RHO0_AIR * C0_AIR);
        walls[3] = Wall::Impedance(0.5 * RHO0_AIR * C0_AIR);
        let mut box_ = AirBox::new(params(walls));
        let p0 = noise(box_.p.n_nodes());
        box_.set_state(&p0, None);
        let e0 = box_.energy();
        let mut last = box_.acoustic_energy();
        for _ in 0..1000 {
            box_.step();
            let now = box_.acoustic_energy();
            assert!(now <= last * (1.0 + 1e-12), "acoustic energy rose");
            last = now;
        }
        assert!(box_.dissipated > 0.0);
        let drift = (box_.energy() - e0).abs() / e0.abs();
        assert!(drift < 1e-12, "ledger drift {drift:e}");
    }

    #[test]
    fn an_open_face_is_pinned_to_exactly_zero() {
        let mut walls = rigid();
        walls[3] = Wall::Open; // y1
        let mut box_ = AirBox::new(params(walls));
        let p0 = noise(box_.p.n_nodes());
        box_.set_state(&p0, None);
        let shape = box_.p.p_shape();
        for _ in 0..50 {
            box_.step();
            for i in 0..shape[0] {
                for k in 0..shape[2] {
                    assert_eq!(box_.pressure[flat(shape, i, shape[1] - 1, k)], 0.0);
                }
            }
        }
    }

    #[test]
    fn a_soft_source_books_exactly_what_it_puts_in() {
        let mut box_ = AirBox::new(params(rigid()));
        box_.set_state(&vec![0.0; box_.p.n_nodes()], None);
        for i in 0..200 {
            box_.inject(1e-3 * ((i as f64) * 0.1).sin(), None);
            box_.step();
        }
        assert!(box_.injected.abs() > 1e-12);
        let drift = box_.energy().abs() / box_.injected.abs();
        assert!(drift < 1e-10, "source ledger drift {drift:e}");
    }

    #[test]
    fn the_exact_discrete_mode_oscillates_at_its_own_frequency() {
        let p = params(rigid());
        let idx = [1, 0, 0];
        let f = mode_frequency(&p, idx);
        let shape_vec = mode_shape(&p, idx);
        let u0 = mode_velocity(&p, &shape_vec);
        let mut box_ = AirBox::new(p);
        box_.set_state(&shape_vec, Some([&u0[0], &u0[1], &u0[2]]));
        let probe = 0usize;
        for n in 1..=400 {
            box_.step();
            let want = (2.0 * std::f64::consts::PI * f * (n as f64) * box_.p.k).cos();
            assert!(
                (box_.pressure[probe] - want).abs() < 1e-11,
                "step {n}: {} vs {want}",
                box_.pressure[probe]
            );
        }
    }

    #[test]
    fn a_full_cut_makes_two_rooms_and_costs_no_energy() {
        let mut box_ = AirBox::new(params(rigid()));
        let p0 = noise(box_.p.n_nodes());
        box_.set_state(&p0, None);
        box_.cut_plane(2, 2);
        // Re-seed after the cut so the consistent start sees it.
        box_.set_state(&p0, None);
        let e0 = box_.energy();
        for _ in 0..500 {
            box_.step();
            for &i in &box_.cuts[2] {
                assert_eq!(box_.u[2][i], 0.0);
            }
        }
        let drift = (box_.energy() - e0).abs() / e0.abs();
        assert!(drift < 1e-12, "cut drift {drift:e}");
    }

    #[test]
    fn the_wall_admittances_add_at_an_edge() {
        let mut walls = rigid();
        let z = 3.0 * RHO0_AIR * C0_AIR;
        walls[0] = Wall::Impedance(z); // x0
        walls[2] = Wall::Impedance(z); // y0
        let p = params(walls);
        let shape = p.p_shape();
        let face_only = p.beta[flat(shape, 0, 3, 3)];
        let edge = p.beta[flat(shape, 0, 0, 3)];
        assert!(face_only > 0.0);
        // The x0 node weight and the y0 node weight are both h/2, so the edge is exactly twice.
        assert_eq!(edge, face_only + face_only);
    }

    #[test]
    fn round_is_half_to_even_where_rust_rounds_away() {
        // L / h = 2.5 lands on the tie: Python's round gives 2, f64::round gives 3.
        let h = 0.2;
        let p = Params::new([0.5, 0.5, 0.5], 5000.0, h, rigid(), None, RHO0_AIR, C0_AIR).unwrap();
        assert_eq!(p.n, [2, 2, 2]);
    }

    // -- the modal tier ---------------------------------------------------------------------
    //
    // A rigid rectangular room is the rare case whose eigenmodes are known in closed form **on
    // the grid** rather than only in the continuum: the tensor cosine is an exact eigenvector of
    // the discrete Neumann Laplacian including at the h/2 wall nodes. So these are machine-
    // precision assertions, not convergence rates — the tier above the membrane's Bessel bar.

    /// Seed the room in mode `idx` and return the frequency it is predicted to run at.
    fn set_mode(b: &mut AirBox, idx: [usize; 3]) -> f64 {
        let shape = mode_shape(&b.p, idx);
        let u0 = mode_velocity(&b.p, &shape);
        b.set_state(&shape, Some([&u0[0], &u0[1], &u0[2]]));
        mode_frequency(&b.p, idx)
    }

    /// Max deviation of the field from `amp * mode_shape`, relative to the mode's own scale.
    fn mode_error(b: &AirBox, idx: [usize; 3], amp: f64) -> f64 {
        let mode = mode_shape(&b.p, idx);
        let scale = nan_max(mode.iter().map(|v| v.abs()));
        let worst = nan_max(
            b.pressure
                .iter()
                .zip(mode.iter())
                .map(|(&p, &v)| (p - amp * v).abs()),
        );
        worst / scale
    }

    /// `sum(W a b)` — the node-weight inner product the tensor cosines are orthogonal under.
    fn weighted_dot(p: &Params, a: &[f64], b: &[f64]) -> f64 {
        reduce::sum_by(a.len(), |i| p.wv[i] * a[i] * b[i])
    }

    /// The relative distance between the scheme's frequency and the textbook room's.
    fn dispersion(p: &Params, idx: [usize; 3]) -> f64 {
        (mode_frequency(p, idx) / continuum_mode_frequency(p, idx) - 1.0).abs()
    }

    #[test]
    fn the_dc_mode_is_stationary() {
        // mu = 0, so a uniform pressure in a sealed rigid room never moves: the discrete
        // statement that the scheme conserves mass.
        let p = modal_room(0.9);
        assert_eq!(mode_frequency(&p, [0, 0, 0]), 0.0);
        let mut b = AirBox::new(p);
        set_mode(&mut b, [0, 0, 0]);
        for _ in 0..200 {
            b.step();
        }
        assert!(mode_error(&b, [0, 0, 0], 1.0) < 1e-12);
    }

    #[test]
    fn two_modes_superpose_without_talking() {
        // A linear room: start in a sum of two modes and each keeps its own frequency. A coupling
        // bug — a weight applied on the wrong axis, say — shows up as one mode bleeding into the
        // other long before it shows up in the energy, which sees only the total.
        let p = modal_room(0.9);
        let (a, c) = ([1usize, 0, 0], [0usize, 1, 2]);
        let (fa, fc) = (mode_frequency(&p, a), mode_frequency(&p, c));
        let (ma, mc) = (mode_shape(&p, a), mode_shape(&p, c));
        let p0: Vec<f64> = ma.iter().zip(mc.iter()).map(|(x, y)| x + y).collect();
        let u0 = mode_velocity(&p, &p0);
        let (na, nc) = (weighted_dot(&p, &ma, &ma), weighted_dot(&p, &mc, &mc));

        let mut b = AirBox::new(p);
        b.set_state(&p0, Some([&u0[0], &u0[1], &u0[2]]));
        let mut worst = 0.0f64;
        for t in 1..=300 {
            b.step();
            let phase = 2.0 * std::f64::consts::PI * (t as f64) * b.p.k;
            let ca = weighted_dot(&b.p, &b.pressure, &ma) / na;
            let cc = weighted_dot(&b.p, &b.pressure, &mc) / nc;
            worst = worst
                .max((ca - (phase * fa).cos()).abs())
                .max((cc - (phase * fc).cos()).abs());
        }
        assert!(worst < 1e-12, "modes talked: {worst:e}");
    }

    #[test]
    fn the_discrete_frequency_runs_flat_of_the_continuum_one() {
        // Yee dispersion is *negative* on this stencil — the grid always runs a mode slightly
        // flat. Worth its own assertion because a sign slip in the arcsin still converges at
        // order 2 and so survives the convergence bar below.
        let p = modal_room(0.9);
        for idx in [[1, 0, 0], [2, 1, 1], [3, 2, 1]] {
            let (fd, fc) = (mode_frequency(&p, idx), continuum_mode_frequency(&p, idx));
            assert!(fd < fc, "mode {idx:?}: {fd} is not below {fc}");
        }
    }

    #[test]
    fn the_frequency_converges_to_the_continuum_room_at_order_two() {
        // A pure closed-form comparison, no stepping: the modal bars above already proved the
        // scheme *runs* at `mode_frequency`, so what is left is that `mode_frequency` is the
        // room's. The oracle is the textbook rigid rectangular-room formula, evaluated here on
        // `l_actual` rather than on `l` because the grid spans the former.
        let l = [0.96, 0.72, 0.6];
        for idx in [[1usize, 0, 0], [1, 1, 0], [2, 1, 1]] {
            let errs: Vec<f64> = [8usize, 16, 32, 64]
                .iter()
                .map(|&n| {
                    let p = params_at(l, l[0] / n as f64, 0.9, rigid());
                    dispersion(&p, idx)
                })
                .collect();
            let rates: Vec<f64> = errs.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
            for &rate in &rates {
                assert!(
                    (1.9..2.1).contains(&rate),
                    "mode {idx:?}: rates {rates:?} (errs {errs:?})"
                );
            }
        }
    }

    #[test]
    fn axial_modes_are_dispersive_at_every_courant_number() {
        // No lambda makes an axis-aligned mode exact — the membrane's 2-D lesson one dimension
        // worse. Note the error does not simply worsen toward the ceiling (the spatial and
        // temporal errors partly cancel), so "smaller lambda is more accurate" is not the rule it
        // is in 1-D. It never reaches zero, and that is the claim.
        for cfl in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
            let err = dispersion(&modal_room(cfl), [2, 0, 0]);
            assert!(
                err > 1e-3,
                "cfl {cfl}: an axial mode came out dispersionless ({err:e})"
            );
        }
    }

    #[test]
    fn diagonal_modes_are_exact_at_the_ceiling() {
        // **The reward for sitting on the ceiling.** At lambda = 1/sqrt(3) exactly, a mode along
        // the grid diagonal runs at the *exact continuum* frequency: the arcsin and the sine
        // cancel identically. It is the only exactness available anywhere in 3-D.
        //
        // Exact **in exact arithmetic**: measured, the four modes come out at 1.1e-16, 3.3e-16,
        // 2.2e-16 and 1.1e-16 — a few ulps, not zero, because the cancellation runs through
        // `scalar_pow`, a square root, an arcsine and a sine. So the bar is 1e-14 (30x the worst
        // measured) and not `==`, while the axial modes at the same lambda are 4.3e-3 to 3.2e-1,
        // eleven orders away. The free-plate batch's scar, in a place it was not expected.
        let p = params_at([0.8, 0.8, 0.8], 0.1, 1.0, rigid());
        for q in [1usize, 2, 3, 8] {
            let err = dispersion(&p, [q, q, q]);
            assert!(err < 1e-14, "diagonal mode ({q},{q},{q}) off by {err:e}");
            let axial = dispersion(&p, [q, 0, 0]);
            assert!(
                axial > 1e-3,
                "only the diagonal should be exact, not ({q},0,0)"
            );
        }
    }

    #[test]
    fn the_exact_direction_is_the_grid_diagonal_not_l_equals_m() {
        // On a non-cube the exact direction is `l/Nx = m/Ny = n/Nz`, so `(0.9, 0.7, 0.6)` at
        // h = 0.1 has it at the **corner** mode (9, 7, 6) — and (1, 1, 1) is not it.
        //
        // The corner is the *sharper* of the two exact cases and comes out at exactly `0.0`,
        // where the cube's (q, q, q) above needs a 1e-14 bar: at the corner every axis reaches
        // `sin(pi/2)`, which is the one argument the sine returns without rounding, so the
        // cancellation is exact in doubles as well as in algebra.
        let p = modal_room(1.0);
        let corner = p.n;
        assert_eq!(corner, [9, 7, 6]);
        assert_eq!(dispersion(&p, corner), 0.0);
        assert!(dispersion(&p, [1, 1, 1]) > 1e-4);
    }

    // -- the ceiling's price, and the conservation identity away from it ---------------------

    /// Peak `|p|` within each of `windows` consecutive time windows, relative to the **first
    /// window's** peak.
    ///
    /// A *running* max only ever rises, so it cannot tell a bounded oscillation from a slowly
    /// growing one; windowed peaks can. Normalized by the first window rather than by the seed,
    /// so the ratios are a claim about the growth law rather than about the initial condition.
    fn window_peaks(b: &mut AirBox, windows: usize, steps: usize) -> Vec<f64> {
        let mut peaks = Vec::with_capacity(windows);
        for _ in 0..windows {
            let mut peak = 0.0f64;
            for _ in 0..steps {
                b.step();
                peak = nan_max(b.pressure.iter().map(|v| v.abs()).chain([peak]));
            }
            peaks.push(peak);
        }
        let first = peaks[0];
        peaks.iter().map(|p| p / first).collect()
    }

    #[test]
    fn the_ceiling_is_marginally_stable_and_the_energy_does_not_notice() {
        // **The price.** At lambda = 1/sqrt(3) the corner mode is defective, so broadband content
        // grows **linearly** — and the energy identity stays flat right through it, because the
        // discrete energy is only positive *semi*-definite there. A flat energy is not a
        // stability certificate at the ceiling; this is the one place in the repo where that
        // holds, so it is pinned rather than hidden.
        let mut b = AirBox::new(modal_room(1.0));
        let p0 = noise(b.p.n_nodes());
        b.set_state(&p0, None);
        let e0 = b.energy();
        let ratios = window_peaks(&mut b, 4, 2000);
        // Linear (secular) growth, asserted as **constant differences** rather than as the
        // sequence 1, 2, 3, 4. Measured the peaks are 1.00, 1.88, 2.79, 3.68 — the ratios sit
        // systematically below the integers because the first window's peak already contains some
        // growth, so `peak(i) = a + b i` normalized by `peak(1)` is `(a + b i)/(a + b)`, not `i`.
        // Asserting the integers would have been asserting `a` (a property of the seed) at a
        // threshold with 60-80% of it used up; the differences are 0.880, 0.907, 0.897 and are the
        // growth *law*, which is the claim.
        let diffs: Vec<f64> = ratios.windows(2).map(|w| w[1] - w[0]).collect();
        let (lo, hi) = diffs
            .iter()
            .fold((f64::MAX, 0.0f64), |(l, h), &d| (l.min(d), h.max(d)));
        assert!(hi / lo < 1.1, "growth is not linear: peaks {ratios:?}");
        assert!(ratios[3] > 3.0, "the field did not grow at all: {ratios:?}");
        let drift = (b.energy() - e0).abs() / e0.abs();
        assert!(
            drift < 1e-9,
            "the energy identity should survive it: {drift:e}"
        );
    }

    #[test]
    fn just_below_the_ceiling_the_field_is_bounded() {
        // The safe operating point: at 0.999 of the ceiling the defect is gone and the same
        // broadband run is flat across every window, where *at* the ceiling it is 4x by the last.
        let mut b = AirBox::new(modal_room(0.999));
        let p0 = noise(b.p.n_nodes());
        b.set_state(&p0, None);
        let ratios = window_peaks(&mut b, 4, 2000);
        assert!(ratios[3] < 1.4, "windowed peaks trend upward: {ratios:?}");
    }

    #[test]
    fn energy_is_conserved_at_every_courant_number() {
        // Conservation is an algebraic identity, not a special value of lambda. Stops just short
        // of the ceiling on purpose: *at* the ceiling the identity still holds but the field
        // grows linearly, so the relative drift loses digits to a growing field rather than to
        // the scheme — which is the test above, where it belongs.
        for cfl in [0.3, 0.6, 0.9, 0.999] {
            let mut b = AirBox::new(modal_room(cfl));
            let p0 = noise(b.p.n_nodes());
            b.set_state(&p0, None);
            let drift = spread(&mut b, 400);
            assert!(drift < 1e-12, "cfl {cfl}: drift {drift:e}");
        }
    }

    #[test]
    fn energy_is_conserved_at_every_aspect_ratio() {
        // The tensor-trapezoid weights only cancel in the energy pairing if every axis is
        // weighted independently; a slip that shares one axis' weights survives a cube.
        for l in [
            [0.9, 0.7, 0.6],
            [1.2, 0.3, 0.5],
            [0.6, 0.6, 0.6],
            [1.5, 0.2, 0.2],
        ] {
            let mut b = AirBox::new(params_at(l, 0.1, 0.9, rigid()));
            let p0 = noise(b.p.n_nodes());
            b.set_state(&p0, None);
            let drift = spread(&mut b, 400);
            assert!(drift < 1e-12, "room {l:?}: drift {drift:e}");
        }
    }

    // -- the wall closure's two reductions ---------------------------------------------------

    #[test]
    fn rigid_is_bit_identical_to_an_infinite_impedance() {
        // `walls="rigid"` and `Z = inf` are the same wall, and the equality is exact rather than
        // close — the family's standing bar for a reduction. The classification is the first half
        // of the claim and the trajectory is the second: `from_z` deciding correctly would still
        // leave a `has_walls` branch free to take the lossy path on an infinite impedance.
        assert_eq!(Wall::from_z(f64::INFINITY), Wall::Rigid);
        let mut a = AirBox::new(modal_room(0.9));
        let mut b = AirBox::new(params_at(
            [0.9, 0.7, 0.6],
            0.1,
            0.9,
            [Wall::from_z(f64::INFINITY); 6],
        ));
        let p0 = noise(a.p.n_nodes());
        a.set_state(&p0, None);
        b.set_state(&p0, None);
        for _ in 0..200 {
            a.step();
            b.step();
        }
        assert_eq!(a.pressure, b.pressure);
        assert_eq!(a.energy(), b.energy());
    }

    #[test]
    fn a_large_impedance_approaches_rigid() {
        // The *numerical* limit, as opposed to the classification above: a very stiff but finite
        // wall goes through the whole beta arithmetic and still tracks the rigid room. This is
        // the one that would catch a wrong power of `h` in `beta`.
        let mut stiff = AirBox::new(params_at(
            [0.9, 0.7, 0.6],
            0.1,
            0.9,
            [Wall::Impedance(1e12); 6],
        ));
        let mut rigid_box = AirBox::new(modal_room(0.9));
        let p0 = noise(stiff.p.n_nodes());
        stiff.set_state(&p0, None);
        rigid_box.set_state(&p0, None);
        for _ in 0..200 {
            stiff.step();
            rigid_box.step();
        }
        let scale = nan_max(rigid_box.pressure.iter().map(|v| v.abs()));
        let err = nan_max(
            stiff
                .pressure
                .iter()
                .zip(rigid_box.pressure.iter())
                .map(|(&x, &y)| (x - y).abs()),
        ) / scale;
        assert!(err < 1e-6, "a 1e12 wall is not nearly rigid: {err:e}");
    }

    // -- the cross-tier oracle: the distributed air contains the lumped air -------------------
    //
    // `crate::radiation` is an independent implementation of the same physics in a lower-
    // dimensional disguise. If the box is right it must reproduce it: put the walls far away,
    // drive a point source, and inside the window before the first reflection arrives the room
    // must obey `p = rho0 Qdd(t - r/c0) / (4 pi r)` — with `radiation`'s **own** gain constant, so
    // a fitted gain of 1 says the two tiers agree rather than "something proportional to 1/r".
    //
    // Two traps govern the measurement, and both were found by measuring rather than by reasoning:
    //
    // 1. **The reflection-free window is per-probe and hard-edged.** With pressure *on* the walls a
    //    rigid wall is a pressure antinode, so the first reflection arrives at full amplitude with
    //    no forgiving roll-off. At radius `r` in a box of side `L` with the source centred the clean
    //    window is `t in [r/c0, (L - r)/c0]`, which collapses to zero as `r -> L/2`. Running every
    //    probe to one global stop time truncates the far probes' pulses and turns the measured
    //    slope into -2.5.
    // 2. **The arrival time is fitted, not asserted.** `radiation`'s delay line is integer-sample
    //    and dispersionless; the FDTD arrival is dispersive with an O(h) effective source origin,
    //    so the two cannot agree on timing to better than a sample and it would be dishonest to
    //    demand it. Assert the gain, *report* the lag — and let the lag search run negative, or it
    //    pins at its boundary and inflates the residual.

    /// A Gaussian volume-velocity pulse `q(t)`, its derivative, and the duration that sizes the
    /// reflection-free window. `sigma = 1/(2 pi f0)` puts the spectral peak near `f0`; the centre
    /// is four standard deviations in so it starts and ends at numerical zero.
    fn gaussian_pulse(f0: f64) -> (impl Fn(f64) -> f64, impl Fn(f64) -> f64, f64) {
        let amplitude = 1e-3;
        let sigma = 1.0 / (2.0 * std::f64::consts::PI * f0);
        let t0 = 4.0 * sigma;
        let q = move |t: f64| amplitude * (-((t - t0) * (t - t0)) / (2.0 * sigma * sigma)).exp();
        let qdot = move |t: f64| {
            -amplitude * (t - t0) / (sigma * sigma)
                * (-((t - t0) * (t - t0)) / (2.0 * sigma * sigma)).exp()
        };
        (q, qdot, 8.0 * sigma)
    }

    /// Drive a centred point source in a big rigid room and fit `(gain, lag, residual)` per radius.
    ///
    /// The reference is `radiation`'s own monopole gain `rho0 / (4 pi r)`, evaluated at the
    /// **snapped** radius — exact here by construction, because the probes are placed on nodes.
    #[allow(clippy::type_complexity)]
    fn free_field_fit(cells_per_side: usize) -> (Vec<f64>, Vec<(f64, f64, f64)>) {
        let side = 1.0;
        let h = side / cells_per_side as f64;
        let p = params_at([side, side, side], h, 0.9, rigid());
        let (q, qdot, pulse_seconds) = gaussian_pulse(1400.0);
        let (fs, k) = (p.fs, p.k);
        let src = p.source_index;

        // Trap 1: size the radii so every probe gets a full pulse inside its own window.
        let r_max = 0.5 * (side - C0_AIR * pulse_seconds);
        let r_min = (6.0 * h).max(0.3 * r_max);
        let first = (r_min / h).ceil() as usize;
        let last = (r_max / h).floor() as usize;
        let stride = ((last - first + 1) / 6).max(1);
        let cells: Vec<usize> = (first..=last).step_by(stride).collect();
        let radii: Vec<f64> = cells.iter().map(|&c| c as f64 * h).collect();
        let shape = p.p_shape();
        let probes: Vec<usize> = cells
            .iter()
            .map(|&c| flat(shape, src[0] + c, src[1], src[2]))
            .collect();

        let steps = ((side - radii[0]) / C0_AIR / k).floor() as usize;
        let mut b = AirBox::new(p);
        b.set_state(&vec![0.0; b.p.n_nodes()], None);
        let mut rec = vec![vec![0.0f64; probes.len()]; steps];
        for (n, row) in rec.iter_mut().enumerate() {
            b.inject(q(n as f64 * k), None);
            b.step();
            for (j, &idx) in probes.iter().enumerate() {
                row[j] = b.pressure[idx];
            }
        }

        let fits = radii
            .iter()
            .enumerate()
            .map(|(j, &r)| {
                let gain_far = crate::radiation::AirParams::new(fs, r, RHO0_AIR, C0_AIR, true)
                    .unwrap()
                    .gain;
                // Trap 1 again: the window is this probe's, not the run's.
                let n_win = (((side - r) / C0_AIR / k).ceil() as usize).min(steps);
                let mut best: Option<(f64, f64, f64)> = None;
                for i in 0..121 {
                    // Trap 2: the lag search must be allowed to go negative.
                    let d = (-3.0 + 6.0 * i as f64 / 120.0) * k;
                    let refv: Vec<f64> = (0..n_win)
                        .map(|n| gain_far * qdot(n as f64 * k - r / C0_AIR - d))
                        .collect();
                    let (mut num, mut den) = (0.0, 0.0);
                    for n in 0..n_win {
                        num += rec[n][j] * refv[n];
                        den += refv[n] * refv[n];
                    }
                    let g = num / den;
                    let (mut worst, mut scale) = (0.0f64, 0.0f64);
                    for n in 0..n_win {
                        worst = worst.max((rec[n][j] - g * refv[n]).abs());
                        scale = scale.max((g * refv[n]).abs());
                    }
                    let err = worst / scale;
                    if best.is_none() || err < best.unwrap().2 {
                        best = Some((g, d / k, err));
                    }
                }
                best.unwrap()
            })
            .collect();
        (radii, fits)
    }

    #[test]
    fn the_free_field_reproduces_the_lumped_monopole_law() {
        // `gain == 1` at every radius **is** the 1/r law, because the reference already carries
        // `rho0 / (4 pi r)`. The lag is reported, never asserted as a physical claim — but it is
        // pinned as sub-sample, because a *whole* sample of offset would mean the source or the
        // read-out sits at the wrong instant.
        //
        // Measured over eleven probes from 12 to 33 cm: gain 0.9803 to 0.9968 (the bar is 3e-2,
        // carried across from the Python bar rather than fitted to this run), residual 0.077 to
        // 0.175, lag -0.25 to +0.25 samples. The gain drifts *down* with radius because the
        // dispersion accumulates over the path, which is the same trend the Python reports.
        let (radii, fits) = free_field_fit(48);
        assert!(radii.len() >= 5, "too few probes: {radii:?}");
        let report: Vec<String> = radii
            .iter()
            .zip(fits.iter())
            .map(|(r, (g, l, e))| format!("r={:.0}cm g={g:.4} lag={l:+.2}sa res={e:.3}", r * 100.0))
            .collect();
        for &(g, l, e) in &fits {
            assert!((g - 1.0).abs() < 3e-2, "{report:?}");
            assert!(e < 0.25, "{report:?}");
            assert!(
                l.abs() < 1.0,
                "the arrival is off by a whole sample or more: {report:?}"
            );
        }
        let (lo, hi) = fits
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &(_, l, _)| {
                (a.min(l), b.max(l))
            });
        assert!(
            hi - lo < 1.0,
            "the lag should barely move with r: {report:?}"
        );
    }

    #[test]
    fn the_free_field_gain_improves_with_refinement() {
        // Falls with refinement — and deliberately **not** stated as a convergence order. The radii
        // themselves move with the grid (trap 1 ties the usable range to `h` and to the pulse), so
        // the implied rate is not a property of the scheme; a fixed-radius study gives a different
        // number.
        let worst = |n| {
            free_field_fit(n)
                .1
                .iter()
                .fold(0.0f64, |m, &(g, _, _)| m.max((g - 1.0).abs()))
        };
        let (coarse, fine) = (worst(32), worst(48));
        assert!(fine < coarse, "coarse {coarse:e} -> fine {fine:e}");
    }

    // The row-wise kernels claim the per-node loops' bits; the loops, verbatim, are the reference.

    fn ref_divergence(p: &Params, ux: &[f64], uy: &[f64], uz: &[f64]) -> Vec<f64> {
        let shape = p.p_shape();
        let mut out = vec![0.0; shape[0] * shape[1] * shape[2]];
        let us = [p.u_shape(0), p.u_shape(1), p.u_shape(2)];
        let u = [ux, uy, uz];
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for kk in 0..shape[2] {
                    let node = [i, j, kk];
                    let mut acc = 0.0;
                    for axis in 0..3 {
                        let mut d = 0.0;
                        if node[axis] < us[axis][axis] {
                            d += u[axis][flat(us[axis], node[0], node[1], node[2])];
                        }
                        if node[axis] > 0 {
                            let mut m = node;
                            m[axis] -= 1;
                            d -= u[axis][flat(us[axis], m[0], m[1], m[2])];
                        }
                        let term = d / p.w[axis][node[axis]];
                        if axis == 0 {
                            acc = term;
                        } else {
                            acc += term;
                        }
                    }
                    out[flat(shape, i, j, kk)] = acc;
                }
            }
        }
        out
    }

    fn ref_momentum(
        p: &Params,
        pressure: &[f64],
        u_prev: [&[f64]; 3],
        cuts: &[Vec<usize>; 3],
    ) -> [Vec<f64>; 3] {
        let c = p.k / (p.rho0 * p.h);
        let shape = p.p_shape();
        let mut out: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for axis in 0..3 {
            let us = p.u_shape(axis);
            let mut buf = vec![0.0; us[0] * us[1] * us[2]];
            for i in 0..us[0] {
                for j in 0..us[1] {
                    for kk in 0..us[2] {
                        let mut hi = [i, j, kk];
                        hi[axis] += 1;
                        let d = pressure[flat(shape, hi[0], hi[1], hi[2])]
                            - pressure[flat(shape, i, j, kk)];
                        let idx = flat(us, i, j, kk);
                        buf[idx] = u_prev[axis][idx] - c * d;
                    }
                }
            }
            out[axis] = buf;
        }
        apply_cut(&mut out, cuts);
        out
    }

    #[test]
    fn the_row_kernels_match_the_node_loops_bit_for_bit() {
        let fill = |n: usize, seed: usize| -> Vec<f64> {
            (0..n)
                .map(|i| match (i + seed) % 13 {
                    4 => -0.0,
                    9 => 0.0,
                    r => ((i * 31 + seed) as f64 * 0.377).sin() * 10f64.powi(r as i32 - 6),
                })
                .collect()
        };
        for n in [[1, 1, 1], [1, 4, 2], [5, 1, 3], [6, 7, 1], [4, 5, 9]] {
            let p = {
                let h = 0.05;
                let l = n.map(|c: usize| c as f64 * h);
                Params::new(l, 20_000.0, h, rigid(), None, RHO0_AIR, C0_AIR).unwrap()
            };
            let u: [Vec<f64>; 3] = std::array::from_fn(|a| fill(p.n_faces(a), 5 * a + 1));
            let pr = fill(p.n_nodes(), 17);
            let cuts = [vec![0], Vec::new(), vec![p.n_faces(2) - 1]];
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&divergence(&p, &u[0], &u[1], &u[2])),
                bits(&ref_divergence(&p, &u[0], &u[1], &u[2])),
                "divergence {n:?}"
            );
            let slices = [&u[0][..], &u[1][..], &u[2][..]];
            let (got, want) = (
                momentum(&p, &pr, slices, &cuts),
                ref_momentum(&p, &pr, slices, &cuts),
            );
            for axis in 0..3 {
                assert_eq!(bits(&got[axis]), bits(&want[axis]), "momentum {n:?} {axis}");
            }
        }
    }
}
