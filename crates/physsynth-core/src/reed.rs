//! Single-reed mouthpiece — the wind leg's continuous **nonlinear exciter**.
//!
//! Port of `physsynth/core/reed.py`, the acoustic dual of the bowed string: a dynamic reed valve
//! driven by a steady mouth pressure self-oscillates against a [`crate::bore::Bore`], turning a
//! constant breath into a clarinet. That module's docstring was the physics and this header
//! documented only what the translation had to decide. The docstring was cut to a shim by
//! deletions 2–4 (`6c23a45`) and the shim went with the last of the Python (retirement plan §51),
//! so it is carried below, under "The physics", verbatim from `6c23a45^` save for its
//! cross-references, which now point at the native items.
//!
//! **The measured figures in the carried text are the Python implementation's.** They were
//! measured before the port and have not been re-measured on this one; re-measure, and save
//! the native print, before quoting any of them as a Rust result.
//!
//! # The physics
//!
//! This closes the `exciter -> resonator` loop for wind instruments: a **dynamic reed** valve
//! driven by a steady mouth pressure `p_m` self-oscillates against the air column of a
//! [`crate::bore::Bore`], turning a constant breath into a sustained tone — the clarinet. It is the
//! mirror of the bow (a constant bow speed self-oscillates the string into Helmholtz motion), and
//! it reuses every lesson the bow and the von-Kármán plate taught: an *implicit*, centered
//! nonlinearity solved to a **scalar** each step, an energy **balance** (not conservation — the
//! mouth is active), and machine-precision telescoping as the money test.
//!
//! **The physical model (Bilbao §9; Chatziioannou & van Walstijn; Dalmont/Kergomard).** The reed is
//! a damped harmonic oscillator whose tip displacement `y` opens/closes a channel of rest height
//! `H0`; the instantaneous opening is `H = H0 + y`. It is **inward-striking**: a positive pressure
//! drop across the reed `dp = p_m - p0` (mouth minus mouthpiece) pushes the reed *closed*, so
//!
//! ```text
//! mu (y'' + g y' + wr^2 y) = -dp ,          H = H0 + y ,          (reed, per unit area)
//! ```
//!
//! with `mu` the reed's areal mass, `wr` its resonance and `g = wr / Q` its damping. Statically the
//! reed shuts (`H -> 0`, `y = -H0`) at the **closing pressure** `p_closing = mu wr^2 H0` — the
//! natural pressure scale (the control is `gamma = p_m / p_closing`). Air jets through the open
//! channel by Bernoulli, and the moving reed sweeps its own volume, so the total flow **into the
//! bore** at the mouthpiece node is
//!
//! ```text
//! U = U_B - Sr y' ,     U_B = w H^+ sign(dp) sqrt(2 |dp| / rho) ,   H^+ = max(H, 0) .
//! ```
//!
//! `U_B` is the nonlinear jet (a passive resistor: `dp U_B >= 0` always); `-Sr y'` is the reed's
//! volume sweep (`Sr` the effective reed area — the **same** area that the pressure acts on, which
//! is exactly what makes the coupling reactive/lossless below). Blowing hard enough that the
//! descending branch of `U_B(dp)` overcomes the losses makes the whole thing oscillate — the
//! clarinet.
//!
//! **Why the reed-sweep flow is not optional.** Include `-Sr y'` and the reed-force work and the
//! bore sweep-flow work are the *same* reactive term with opposite sign — they cancel exactly,
//! leaving a clean, sign-definite energy budget. Drop it and that term floats free and the balance
//! is lost. The sweep is what makes the coupling energy-consistent, so `Sr` must be the one area
//! shared by the pressure force and the sweep.
//!
//! **Discrete scheme — the bow pattern, made two-field.** The reed is a centered leapfrog (`y''`
//! and the `g y'` damping centered, the spring `wr^2 y` explicit at `n` — the string's cross-time
//! potential), and the bore is its staggered p/U leapfrog. They couple only through the mouthpiece
//! half-cell node 0. The nonlinearity is evaluated at the **centered** pressure drop `dp_bar =
//! p_m - (p0^{n+1} + p0^n)/2` and the **centered** reed velocity `y' = (y^{n+1} - y^{n-1}) / 2k` —
//! the *same* two quantities appear in the reed force and the bore injection, so the reactive
//! coupling telescopes to machine precision (the von-Kármán/bow centering lesson; an off-center
//! pressure leaks O(k) energy). The reed's linear response is affine in `dp_bar`, so eliminating
//! `y^{n+1}` collapses the whole implicit step to **one scalar equation** for `dp_bar` (the bow's
//! rank-1 move):
//!
//! ```text
//! D dp_bar = C0const + p_pref0 U_B(dp_bar) ,
//! ```
//!
//! with `U_B` the only nonlinear term. Following the advisor's simplification, the **opening**
//! `H^+` is frozen explicit at `n` (it only scales the passive conductance, never the reactive
//! coupling), so the scalar residual carries a single `sqrt` cusp and no clamp kink — it is
//! strictly **monotone** in `dp_bar` (unique root), solved by a continuation-seeded Newton with a
//! guaranteed bracketing fallback (the `sqrt` gives infinite slope at `dp = 0`, so the fallback
//! fires more than the bow's did).
//!
//! **The node-0 half-cell injection.** The flow enters node 0's continuity `C0 dp0/dt = ... + U`,
//! so the pressure gain per step is `(k / C0) U` with `C0` the **half-cell** capacitance (`h/2`
//! node weight — the trapezoidal wall weight the bore already carries). Getting that `C0` right is
//! the node-0 gotcha: the wrong capacitance rescales the injected flow and the energy balance
//! drifts. The reed rides on the bore's `"closed"` end (a live half-cell DOF, like a rigid wall),
//! and the injection is applied **inside** [`crate::bore::Bore::step`] between the pressure and
//! momentum sub-steps (the `source` hook) so the velocity `U^{n+3/2}` sees the corrected node
//! pressure — the same ordering the radiating bell obeys.
//!
//! **Validation is an energy *balance* (the exciter money test).** The reed *stores* energy (it is
//! a mass-spring, unlike the bow's memoryless friction), so the conserved quantity is `E = E_bore +
//! E_reed`, and the exact discrete identity is
//!
//! ```text
//! E^n - E^0 = mouth_work - jet_loss - reed_damp_work   (+ any bore loss/radiation),
//! ```
//!
//! every dissipation channel sign-definite: `jet_loss = sum k dp_bar U_B >= 0` (Bernoulli),
//! `reed_damp_work = sum k mu Sr g y'^2 >= 0` (reed damping), `mouth_work = sum k p_m U` (the
//! breath, the *active* input). Unlike the bow (memoryless, so its balance is
//! residual-*independent* — force applied and booked from one number), the reed's two-field
//! coupling ties the bore node and the booked flow together only *at* the root: the per-step error
//! is `k p_bar R / p_pref0`, **linear in the scalar residual** `R`. So the balance both **requires
//! and verifies** a converged solve each step; it is machine precision because `newton_tol ~ 1e-10`
//! keeps `R` tiny (loosen it and the balance degrades in proportion). Lossless bore -> the identity
//! holds to ~1e-14. **But balance passes on a dead (wrong-sign) reed that rings down**, so the
//! independent oracle is the *signature*: self-sustained oscillation above a blowing threshold,
//! locked near the bore's `c/4L` with **odd** harmonics (the clarinet), decaying below threshold.
//!
//! Headless: delegates the air column to [`crate::bore::Bore`] and the scalar fallback to
//! [`crate::root::brentq`] (in the Python, SciPy's `brentq`).
//!
//! # This is the first ported model whose step is not a formula
//!
//! Everything ported so far evaluates a fixed expression. The reed solves a scalar equation each
//! timestep — a safeguarded Newton continuation-seeded from the previous step's answer, with a
//! bracketed Brent fallback for the `sqrt` cusp at `dp = 0`, where the derivative is infinite and
//! Newton stalls.
//!
//! **The fallback fires.** Measured over the configurations `tests/helpers.py` builds: 4-5 times
//! per 4,000 steps at the flagship `p_mouth = 1500 Pa`, 13 at `1800`, and 219 on a coarse `N = 40`
//! grid. So `crate::root::brentq` exists, transcribed from SciPy rather than reinvented, for the
//! reason written down there. Two consequences worth stating:
//!
//! - **Which branch a step took is part of the trajectory, not a diagnostic.** If Rust takes the
//!   fallback on a different step than Python, the two separate structurally rather than by
//!   rounding, and no energy bar sees it. The parity file that compared `fallbacks` step for
//!   step is long gone; the last comparison, against the Python's recorded fallback steps, matched
//!   every one (retirement plan §42.1), and `tests/reed_harness.rs` bounds their count.
//! - **The stall test is `!(|r_new| < |r|)`, not `|r_new| >= |r|`.** The original spells it
//!   `if not (abs(r_new) < abs(r))`, which is *true* when a residual is NaN. Spelling it the other
//!   way round would accept a NaN Newton step and iterate on it up to the cap — after which it
//!   reaches the same bracket and the same refusal, so the difference is cost, on NaN only.
//!
//! # The one-ulp compliance, preserved rather than tidied
//!
//! `reed` computes node 0's half-cell capacitance from the bore's **public** geometry — deliberately,
//! to avoid reaching into the bore's private update arrays — and the result is *not* bit-equal to
//! the bore's own `p_pref[0]`. The bore spells the compliance `rho0 * c0**2` (one libm `pow`); the
//! reed spells it `rho0 * c0 * c0` (two multiplies). Measured, they disagree by one ulp in 3,531 of
//! 3,552 tube/grid combinations, worst 4.1e-16 relative.
//!
//! That divergence predates the migration by a long way and its physical consequence is nil — it
//! scales an injection that is itself a correction. It is reproduced here, on both sides, because a
//! port that "fixed" the two spellings into agreement would be changing a number the acceptance
//! runs were taken with. Same class as the plan's `h ** 4` finding (§10.3), in Python-vs-Python
//! form. See `bore::Params::new` for the other half of it.
//!
//! # The coupling is energy-consistent only if one area does two jobs
//!
//! `Sr` is both the area the mouthpiece pressure acts on and the area the reed sweeps as it moves.
//! Because it is the same number, the reed-force work and the bore sweep-flow work are the same
//! reactive term with opposite sign and cancel exactly, which is what makes the balance identity
//! hold to machine precision. Two separate areas would be a different model that still looked
//! plausible.

use crate::bore::{self, Bore};
use crate::curl::{Curl, CurlError};
use crate::lay::{self, Lay, LayError};
use crate::pyfloat::scalar_pow;
use crate::root::{self, RootError};
use crate::tongue::{self, Tongue, TongueError};

/// A construction-time rejection. Every variant's `Display` is the Python original's message
/// verbatim, because the suite matches on the text.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamError {
    /// One of `f_reed`, `q_reed`, `mu`, `Sr`, `width`, `H0` was not positive.
    NonPositiveScalar,
    /// `newton_maxiter < 1`.
    BadMaxIter,
    /// The bore's left end is not `"closed"`. Carries the token it actually was.
    MouthpieceNotClosed(&'static str),
    /// `wr * k >= 2`. Carries the offending `wr * k`.
    CflViolated(f64),
}

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamError::NonPositiveScalar => {
                write!(f, "f_reed, q_reed, mu, Sr, width, H0 must all be positive.")
            }
            ParamError::BadMaxIter => write!(f, "newton_maxiter must be >= 1."),
            ParamError::MouthpieceNotClosed(got) => write!(
                f,
                "the reed rides on the bore's LEFT end, which must be 'closed' (a live half-cell \
                 mouthpiece DOF), got '{got}'. Use boundary=('closed', <far end>)."
            ),
            ParamError::CflViolated(wk) => write!(
                f,
                "reed CFL violated: wr*k = {wk:.3} >= 2 (reed too stiff for the timestep). \
                 Raise the sample rate (finer bore grid / larger lam) or lower f_reed."
            ),
        }
    }
}

impl std::error::Error for ParamError {}

/// The bracket expansion gave up. The original raises `RuntimeError` and says it should be
/// impossible for a monotone residual; carries the step number so the message can match.
#[derive(Debug, Clone, PartialEq)]
pub struct BracketFailure {
    /// The step at which it happened.
    pub step: usize,
    /// `None` if the bracket never changed sign; otherwise how the Brent call itself failed.
    pub cause: Option<RootError>,
}

impl std::fmt::Display for BracketFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.cause {
            None => write!(
                f,
                "reed pressure-drop residual failed to bracket at step {} \
                 (should be impossible for the monotone residual).",
                self.step
            ),
            Some(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for BracketFailure {}

/// SciPy's `brentq` tolerances, as `reed.py` passes them. `rtol` clears SciPy's own `4 * eps`
/// floor, which is why the original may pass it at all.
const BRENT_XTOL: f64 = 1e-13;
const BRENT_RTOL: f64 = 8.9e-16;

/// Quasi-static Bernoulli volume flow `U_B` (m³/s) through the reed channel.
///
/// `U_B = width * opening * sign(dp) * sqrt(2 |dp| / rho)` — the jet velocity times the channel
/// cross-section, signed by the pressure drop. `opening` is the *clamped* height `max(H0 + y, 0)`:
/// a shut reed passes no air. A passive resistor, because `dp * U_B >= 0` always.
pub fn bernoulli_flow(dp: f64, opening: f64, width: f64, rho: f64) -> f64 {
    if opening <= 0.0 {
        return 0.0;
    }
    // `width * opening * math.copysign(math.sqrt(2.0 * abs(dp) / rho), dp)`, left to right.
    (width * opening) * ((2.0 * dp.abs()) / rho).sqrt().copysign(dp)
}

/// The validated, immutable parameter set: everything about a reed that is not its state.
///
/// `p_mouth` is **not** here. The original documents it as mutable between steps (that is how an
/// attack is played), and nothing derived from it is cached — so it belongs with the state.
#[derive(Debug, Clone)]
pub struct Params {
    /// Timestep, taken from the bore.
    pub k: f64,
    /// Reed resonance (Hz), `wr = 2 pi f_reed`. A clarinet reed sits ~2-3 kHz, well above the bore
    /// fundamental (the bore, not the reed, sets the pitch — an *inward-striking* reed). Must
    /// satisfy `wr k < 2` (trivially true at the bore's oversampled rate).
    pub f_reed: f64,
    /// Reed quality factor; the damping rate is `g = wr / q_reed`. Clarinet reeds are heavily
    /// lip-damped (`q ~ 3-5`).
    pub q_reed: f64,
    /// Reed areal mass (kg/m²). With `f_reed` and `H0` it fixes the closing pressure
    /// `p_closing = mu wr^2 H0` — the pressure scale of the instrument.
    pub mu: f64,
    /// Effective reed area (m²) — the one area that both feels the pressure and sweeps volume.
    /// The energy identity requires it to be one shared area (see the module header).
    pub sr: f64,
    /// Effective channel width `w` (m) for the Bernoulli jet `U_B = w H^+ ...`.
    pub width: f64,
    /// Reed rest opening (m): the channel height at `y = 0` (no blowing). The reed beats shut when
    /// `H0 + y <= 0`: no flow, and what it meets there is [`Params::lay`].
    pub h0: f64,
    /// Air density, taken from the bore.
    pub rho: f64,
    /// Convergence tolerance on the scalar residual (Pa), `1e-10` by default. The energy balance
    /// is exact only up to this residual (per-step error `k p_bar R / p_pref0`), so keep it
    /// tight — loosening it degrades the balance in proportion.
    pub newton_tol: f64,
    /// Max safeguarded-Newton iterations before the bracketed fallback.
    pub newton_maxiter: usize,
    /// Angular reed resonance `2 pi f_reed`.
    pub wr: f64,
    /// Reed damping rate `wr / q_reed`.
    pub g: f64,
    /// Lumped reed mass `mu * Sr` (kg).
    pub mr: f64,
    /// Static closing pressure `mu wr^2 H0` (Pa) — the instrument's pressure scale.
    pub p_closing: f64,
    /// Injection prefactor `k / C_0` for node 0's half-cell. See the module header's one-ulp note.
    pub p_pref0: f64,
    /// Denominator of the reed leapfrog, `1 + gk/2`.
    pub den: f64,
    /// Coefficient of `y^n` in `y^{n+1}`.
    pub cy_n: f64,
    /// Coefficient of `y^{n-1}` in `y^{n+1}`.
    pub cy_prev: f64,
    /// Coefficient of `dp_bar` in `y^{n+1}`.
    pub c_reed: f64,
    /// Reactive stiffening of the scalar equation (>= 2), constant across the run.
    pub d: f64,
    /// The player's tongue, if there is one ([`Params::with_tongue`]).
    pub tongue: Option<Tongue>,
    /// What the reed shuts against, if anything ([`Params::with_lay`]).
    pub lay: Option<Lay>,
    /// How it curls onto that before it is shut, if it does ([`Params::with_curl`]).
    pub curl: Option<Curl>,
}

impl Params {
    /// Validate and derive, in the original's check order.
    ///
    /// `bore` is the air column the reed will ride on; its left end must be `"closed"` — a live
    /// half-cell mouthpiece DOF — and its `h`, `S_node[0]`, `rho0`, `c0` and `k` are read here.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bore: &bore::Params,
        f_reed: f64,
        q_reed: f64,
        mu: f64,
        sr: f64,
        width: f64,
        h0: f64,
        newton_tol: f64,
        newton_maxiter: i64,
    ) -> Result<Params, ParamError> {
        if f_reed <= 0.0 || q_reed <= 0.0 || mu <= 0.0 || sr <= 0.0 || width <= 0.0 || h0 <= 0.0 {
            return Err(ParamError::NonPositiveScalar);
        }
        if newton_maxiter < 1 {
            return Err(ParamError::BadMaxIter);
        }
        if bore.bc_left != bore::End::Closed {
            return Err(ParamError::MouthpieceNotClosed(bore.bc_left.name()));
        }

        let k = bore.k;
        let wr = 2.0 * std::f64::consts::PI * f_reed;
        let g = wr / q_reed;
        if wr * k >= 2.0 {
            return Err(ParamError::CflViolated(wr * k));
        }

        let mr = mu * sr;
        // `self.mu * self.wr * self.wr * self.H0`, left to right.
        let p_closing = ((mu * wr) * wr) * h0;

        // `(0.5 * bore.h) * bore.S_node[0] / (bore.rho0 * bore.c0 * bore.c0)`, the half cell being
        // `w[0]` so that a tapered tube's is its own. The denominator is
        // `(rho0 * c0) * c0` — NOT the bore's own `rho0 * c0**2`. See the module header.
        let c0_cap = (bore.w[0] * bore.s_node[0]) / ((bore.rho0 * bore.c0) * bore.c0);
        let mut p_pref0 = k / c0_cap;
        // Real walls stiffen node 0's own update; the reed's flow moves it by that much less.
        if let Some(w) = &bore.walls {
            p_pref0 /= w.node_gain(0);
        }

        let gk = g * k;
        let den = 1.0 + 0.5 * gk;
        // `(2.0 - (self.wr * self.k) ** 2) / self._den` — `** 2` is libm's `pow`, not a multiply
        // (plan §10.3; measured, `x ** 2 != x * x` in 79 of 200,007 random doubles). Through
        // `scalar_pow` and not a bare `powf(2.0)`, whose literal exponent LLVM folds back into a
        // multiply in release builds only (§17.2).
        let cy_n = (2.0 - scalar_pow(wr * k, 2.0)) / den;
        let cy_prev = (0.5 * gk - 1.0) / den;
        // `(self.k * self.k / self.mu) / self._den`.
        let c_reed = ((k * k) / mu) / den;
        // `2.0 + self._p_pref0 * self.Sr * self._c_reed / (2.0 * self.k)`.
        let d = 2.0 + ((p_pref0 * sr) * c_reed) / (2.0 * k);

        Ok(Params {
            k,
            f_reed,
            q_reed,
            mu,
            sr,
            width,
            h0,
            rho: bore.rho0,
            newton_tol,
            newton_maxiter: newton_maxiter as usize,
            wr,
            g,
            mr,
            p_closing,
            p_pref0,
            den,
            cy_n,
            cy_prev,
            c_reed,
            d,
            tongue: None,
            lay: None,
            curl: None,
        })
    }

    /// The reed with a tongue beside it, out of its way until [`ReedBore::move_tongue`] moves it.
    pub fn with_tongue(mut self, tongue: Tongue) -> Result<Params, TongueError> {
        tongue.check()?;
        self.tongue = Some(tongue);
        Ok(self)
    }

    /// The reed with a lay under it, which it meets when it shuts.
    pub fn with_lay(mut self, lay: Lay) -> Result<Params, LayError> {
        lay.check()?;
        self.lay = Some(lay);
        Ok(self)
    }

    /// The reed curling onto its lay as it closes. It then shuts at `1 + reach` of [`Params::p_closing`], which stays the plain
    /// spring's.
    pub fn with_curl(mut self, curl: Curl) -> Result<Params, CurlError> {
        curl.check()?;
        self.curl = Some(curl);
        Ok(self)
    }

    /// The opening over that at rest, for a reed at `y`; negative past shut.
    fn ajar(&self, y: f64) -> f64 {
        (self.h0 + y) / self.h0
    }

    /// The force (N) that would shut the reed were it a plain spring.
    fn closing_force(&self) -> f64 {
        self.p_closing * self.sr
    }

    /// The curl's push (N) over a step from `before` to `after`, and how fast it grows (N/m) as the reed closes.
    fn curl_push(&self, after: f64, before: f64) -> (f64, f64) {
        self.curl.map_or((0.0, 0.0), |c| {
            let (push, grows) = c.push(self.ajar(after), self.ajar(before));
            let scale = self.closing_force();
            (scale * push, scale / self.h0 * grows)
        })
    }

    /// How far past shut (m) a reed at `y` is; negative while it is open.
    fn past_shut(&self, y: f64) -> f64 {
        -(self.h0 + y)
    }

    /// The step's coefficients while something drags on the reed with `drag` (N s/m) against its velocity.
    fn dragged(&self, drag: f64) -> Params {
        let gk = self.g * self.k;
        let more = 0.5 * drag * self.k / self.mr;
        let den = self.den + more;
        let c_reed = self.c_reed * (self.den / den);
        Params {
            den,
            cy_n: self.cy_n * (self.den / den),
            cy_prev: (0.5 * gk + more - 1.0) / den,
            c_reed,
            d: 2.0 + self.p_pref0 * self.sr * c_reed / (2.0 * self.k),
            ..self.clone()
        }
    }
}

/// Everything about a reed that changes: the leapfrog history, the per-step observables and the
/// cumulative energy channels.
///
/// `p_mouth` lives here rather than in [`Params`] because the original documents it as mutable
/// between steps — that is how an attack is played.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Steady mouth (blowing) pressure `p_m` (Pa) — the control input. Oscillation needs it above a
    /// threshold fraction of the reed's closing pressure (`gamma = p_m / p_closing`; the clarinet
    /// speaks around `gamma ~ 1/3`). Change it between steps for an attack.
    pub p_mouth: f64,
    /// Reed tip displacement `y^n` (m).
    pub y: f64,
    /// `y^{n-1}`.
    pub y_prev: f64,
    /// The dp-independent part of `y^{n+1}`, stashed between the injection and the commit.
    pub y_new: f64,
    /// Centered pressure drop `dp_bar` of the last step (Pa); also the Newton continuation seed.
    pub dp: f64,
    /// Centered reed velocity of the last step (m/s).
    pub reed_velocity: f64,
    /// Total volume flow into the bore `U = U_B - Sr y'` (m³/s).
    pub flow: f64,
    /// The Bernoulli jet alone (m³/s).
    pub jet_flow: f64,
    /// Cumulative `sum k p_m U` — the active breath input (J).
    pub mouth_work: f64,
    /// Cumulative `sum k dp_bar U_B` — Bernoulli dissipation, `>= 0` (J).
    pub jet_loss: f64,
    /// Cumulative `sum k Mr g y'^2` — reed damping, `>= 0` (J).
    pub reed_damp_work: f64,
    /// How many steps handed off to the bracketed fallback.
    pub fallbacks: usize,
    /// Completed steps.
    pub n: usize,
    /// The tongue, when [`Params::tongue`] is one.
    pub tongue: tongue::State,
    /// The lay, when [`Params::lay`] is one.
    pub lay: lay::State,
    /// The push of the lay on the curled reed over the last step (N), opening it. Never negative.
    pub curl_force: f64,
}

impl State {
    /// A reed at rest, blown at `p_mouth`: `y = y' = 0`, channel fully open at `H0`.
    pub fn at_rest(p_mouth: f64) -> State {
        State {
            p_mouth,
            y: 0.0,
            y_prev: 0.0,
            y_new: 0.0,
            dp: 0.0,
            reed_velocity: 0.0,
            flow: 0.0,
            jet_flow: 0.0,
            mouth_work: 0.0,
            jet_loss: 0.0,
            reed_damp_work: 0.0,
            fallbacks: 0,
            n: 0,
            tongue: tongue::State::default(),
            lay: lay::State::default(),
            curl_force: 0.0,
        }
    }

    /// Current clamped channel opening `H^+ = max(H0 + y, 0)` (m).
    ///
    /// `0` when the reed beats shut. This is the value frozen explicit at `n` in the Bernoulli
    /// conductance each step — it scales the passive jet and never the reactive coupling, which is
    /// what leaves the scalar residual with a single `sqrt` cusp and no clamp kink.
    pub fn reed_opening(&self, p: &Params) -> f64 {
        (p.h0 + self.y).max(0.0)
    }

    /// Stored reed mechanical energy `E_reed` (J): kinetic plus the **cross-time** potential
    /// `1/2 Mr wr^2 y^n y^{n-1}`, matching the explicit spring. Positive-definite while `wr k < 2`.
    pub fn reed_energy(&self, p: &Params) -> f64 {
        let y_dot_back = (self.y - self.y_prev) / p.k;
        // `0.5*Mr*ydb*ydb + 0.5*Mr*wr*wr*(y*y_prev)`, each chain left to right.
        ((0.5 * p.mr) * y_dot_back) * y_dot_back
            + (((0.5 * p.mr) * p.wr) * p.wr) * (self.y * self.y_prev)
    }

    /// What the lay's spring holds (J): the mean of the two steps, as its force spans two.
    pub fn lay_energy(&self, p: &Params) -> f64 {
        p.lay.map_or(0.0, |l| {
            0.5 * (l.potential(p.past_shut(self.y)) + l.potential(p.past_shut(self.y_prev)))
        })
    }

    /// What the curled reed holds beyond its plain spring's (J), the mean of the two steps.
    pub fn curl_energy(&self, p: &Params) -> f64 {
        p.curl.map_or(0.0, |c| {
            let held = c.potential(p.ajar(self.y)) + c.potential(p.ajar(self.y_prev));
            0.5 * p.closing_force() * p.h0 * held
        })
    }

    /// Dimensionless blowing pressure `gamma = p_mouth / p_closing` — the clarinet control. The
    /// reed beats shut statically at `gamma = 1`; the note speaks around the small-oscillation
    /// threshold `gamma ~ 1/3` (Dalmont/Kergomard).
    pub fn gamma(&self, p: &Params) -> f64 {
        self.p_mouth / p.p_closing
    }
}

// -- the scalar coupling solve -----------------------------------------------------------------

/// `R(dp) = D (p_m - dp) - c_const - p_pref0 U_B(dp)` (Pa).
///
/// Strictly decreasing in `dp` — the linear term falls and the passive jet falls too — so the root
/// is unique.
pub fn residual(dp: f64, opening: f64, c_const: f64, p_mouth: f64, p: &Params) -> f64 {
    let u_b = bernoulli_flow(dp, opening, p.width, p.rho);
    (p.d * (p_mouth - dp) - c_const) - p.p_pref0 * u_b
}

/// Solve `R(dp) = 0`, returning `(dp, used_fallback)`.
///
/// Continuation-seeded Newton from `dp_seed` (last step's answer) with a guaranteed bracketing
/// fallback. `U_B ~ sign(dp) sqrt|dp|` has infinite slope at the origin, so a Newton step is
/// accepted only while it strictly shrinks `|R|`; otherwise the bracket takes over. Both give a
/// machine-precision root, so the applied flow — and the energy balance — is exact either way.
pub fn solve_dp(
    opening: f64,
    c_const: f64,
    dp_seed: f64,
    p_mouth: f64,
    step: usize,
    p: &Params,
) -> Result<(f64, bool), BracketFailure> {
    let sq = (2.0 / p.rho).sqrt();
    let mut dp = dp_seed;
    let mut r = residual(dp, opening, c_const, p_mouth, p);
    for _ in 0..p.newton_maxiter {
        if r.abs() <= p.newton_tol {
            return Ok((dp, false));
        }
        // `R'(dp) = -D - p_pref0 * w * opening * sqrt(2/rho) / (2 sqrt|dp|)`.
        let rp = if opening > 0.0 && dp.abs() > 1e-30 {
            let slope = ((p.width * opening) * sq) / (2.0 * dp.abs().sqrt());
            -p.d - p.p_pref0 * slope
        } else {
            -p.d
        };
        let dp_new = dp - r / rp;
        let r_new = residual(dp_new, opening, c_const, p_mouth, p);
        // `if not (abs(r_new) < abs(r))` — NaN-true, deliberately. See the module header.
        //
        // clippy wants `>=` here and it is WRONG about this one: the two spellings differ exactly
        // when a residual is NaN, and `!(a < b)` is the branch that bails out to the bracket at
        // once instead of iterating on NaN up to the cap. Nothing pins it — the cap ends in the
        // same refusal (`tests/reed.rs::the_stall_test_is_nan_true` asserts that refusal, §42.4).
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(r_new.abs() < r.abs()) {
            break; // stalled on the sqrt cusp -> robust bracket
        }
        dp = dp_new;
        r = r_new;
    }
    if r.abs() <= p.newton_tol {
        return Ok((dp, false));
    }
    Ok((bracketed_root(opening, c_const, p_mouth, step, p)?, true))
}

/// Bracket the unique root by expanding a window around `p_mouth` until `R` changes sign, then
/// hand it to [`root::brentq`].
///
/// `R(-inf) = +inf` and `R(+inf) = -inf` (the linear `-D dp` dominates the `sqrt` jet), so a
/// sign-changing bracket always exists and the failure below really is unreachable.
pub fn bracketed_root(
    opening: f64,
    c_const: f64,
    p_mouth: f64,
    step: usize,
    p: &Params,
) -> Result<f64, BracketFailure> {
    let mut span = p_mouth.abs().max(p.p_closing).max(1.0);
    let mut lo = p_mouth - span;
    let mut hi = p_mouth + span;
    let mut r_lo = residual(lo, opening, c_const, p_mouth, p);
    let mut r_hi = residual(hi, opening, c_const, p_mouth, p);
    let mut bracketed = false;
    for _ in 0..60 {
        // `if r_lo > 0.0 >= r_hi` — a chained comparison, so both halves must hold.
        if r_lo > 0.0 && 0.0 >= r_hi {
            bracketed = true;
            break;
        }
        span *= 2.0;
        lo = p_mouth - span;
        hi = p_mouth + span;
        r_lo = residual(lo, opening, c_const, p_mouth, p);
        r_hi = residual(hi, opening, c_const, p_mouth, p);
    }
    if !bracketed {
        return Err(BracketFailure { step, cause: None });
    }
    root::brentq(
        |dp| residual(dp, opening, c_const, p_mouth, p),
        lo,
        hi,
        BRENT_XTOL,
        BRENT_RTOL,
        root::DEFAULT_MAXITER,
    )
    .map_err(|e| BracketFailure {
        step,
        cause: Some(e),
    })
}

// -- the injection and the commit ----------------------------------------------------------------

/// The bore's `source` hook: correct the mouthpiece node `p_next[0]` for the reed flow and stash
/// the post-solve quantities for [`commit`] to book.
///
/// `p_next[0]` arrives as the bore's force-free (rigid-wall) half-cell step. With the reed's affine
/// response `y^{n+1} = y_hist + c_reed p_bar` eliminated, the node balance is the scalar
/// `D p_bar = C_const + p_pref0 U_B(dp_bar)` in `p_bar = (p0^{n+1} + p0^n)/2`. Solve it, write
/// `p0^{n+1} = 2 p_bar - p0^n`, and record everything from **post-solve** values — which is what
/// makes the energy balance exact rather than merely close.
///
/// `p_old` is `p0^n`, read before the bore committed anything.
pub fn inject(
    p_next: &mut [f64],
    p_old: f64,
    p: &Params,
    s: &mut State,
) -> Result<(), BracketFailure> {
    let p_rigid = p_next[0];
    let opening = s.reed_opening(p);
    // A tongue or a lay the reed is shut on changes the coefficients, and the tongue's own place adds a force.
    let (mut drag, mut known, mut touched) = (0.0, 0.0, false);
    if let Some(t) = &p.tongue {
        if s.tongue.meet(s.y) {
            drag = t.drag(p.k);
            known = s.tongue.known_force(t, p.k);
            touched = true;
        }
    }
    if let Some(l) = &p.lay {
        let grip = l.drag(p.past_shut(s.y));
        drag += grip;
        touched |= grip > 0.0;
    }
    let dragged = touched.then(|| p.dragged(drag));
    let p = dragged.as_ref().unwrap_or(p);

    // `y_hist` is the dp-independent part of `y^{n+1}`; `yd_hist` its part of `y' = (y+ - y-)/2k`.
    let mut y_hist = ((p.cy_n * s.y) + (p.cy_prev * s.y_prev)) - (p.c_reed * s.p_mouth);
    if dragged.is_some() {
        y_hist += (p.k * p.k / p.mr) * known / p.den;
    }
    let mut yd_hist = (y_hist - s.y_prev) / (2.0 * p.k);
    // `C_const` collects everything known: the node balance minus the reed-sweep history term.
    let mut c_const = (p_rigid + p_old) - ((p.p_pref0 * p.sr) * yd_hist);

    let (mut dp, mut used_fallback) = solve_dp(opening, c_const, s.dp, s.p_mouth, s.n, p)?;
    if p.lay.is_some() || p.curl.is_some() {
        // Where the reed would go with nothing in its way. If that is clear of the lay, that is where it goes.
        let free = y_hist + p.c_reed * (s.p_mouth - dp);
        (s.lay.force, s.curl_force) = solve_lay(free, y_hist, p_rigid + p_old, opening, p, s);
        let force = s.lay.force + s.curl_force;
        if force > 0.0 {
            // With the force known the step is the old one again, solved as tightly.
            y_hist += p.c_reed / p.sr * force;
            yd_hist = (y_hist - s.y_prev) / (2.0 * p.k);
            c_const = (p_rigid + p_old) - ((p.p_pref0 * p.sr) * yd_hist);
            let (found, fell) = solve_dp(opening, c_const, dp, s.p_mouth, s.n, p)?;
            dp = found;
            used_fallback |= fell;
        }
    }
    let p_bar = s.p_mouth - dp;
    p_next[0] = 2.0 * p_bar - p_old;

    let y_new = y_hist + p.c_reed * p_bar;
    let y_dot = (y_new - s.y_prev) / (2.0 * p.k);
    let u_b = bernoulli_flow(dp, opening, p.width, p.rho);
    let u_total = u_b - p.sr * y_dot;

    s.y_new = y_new;
    s.dp = dp;
    s.reed_velocity = y_dot;
    s.jet_flow = u_b;
    s.flow = u_total;
    s.fallbacks += usize::from(used_fallback);
    Ok(())
}

/// The lay's push (N), on the shut reed and on the curled one, over the coming step, given that the reed would go to `free` without it. `node` is the mouthpiece
/// node's pressure before the reed's flow, now and next.
///
/// Solved for the reed's next place `y`: the lay's force follows from `y`, the pressure from both, and the flow into
/// the node from that. What is left over in the node rises with `y`, and is zero somewhere between
/// `free` and where the lay's push there would put it.
fn solve_lay(free: f64, y_hist: f64, node: f64, opening: f64, p: &Params, s: &State) -> (f64, f64) {
    let before = p.past_shut(s.y_prev);
    let pushes = |y: f64| {
        let lay = p.lay.map_or((0.0, 0.0), |l| l.push(p.past_shut(y), before));
        (lay, p.curl_push(y, s.y_prev))
    };
    let push = |y: f64| {
        let (lay, curl) = pushes(y);
        (lay.0 + curl.0, lay.1 + curl.1)
    };
    let give = p.c_reed / p.sr;
    let most = push(free).0;
    if most <= 0.0 {
        return (0.0, 0.0);
    }
    let left = |y: f64| {
        let (force, grows) = push(y);
        let p_bar = (y - y_hist - give * force) / p.c_reed;
        let dp = s.p_mouth - p_bar;
        let jet = bernoulli_flow(dp, opening, p.width, p.rho);
        let sweep = p.sr * (y - s.y_prev) / (2.0 * p.k);
        let jet_slope = 0.5 * jet.abs() / dp.abs().max(1e-30);
        (
            2.0 * p_bar - node - p.p_pref0 * (jet - sweep),
            (1.0 + give * grows) / p.c_reed * (2.0 + p.p_pref0 * jet_slope)
                + p.p_pref0 * p.sr / (2.0 * p.k),
        )
    };
    let (mut lo, mut hi) = (free, free + give * most);
    let mut y = lo;
    for i in 0..200 {
        let (r, slope) = left(y);
        if r < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        // Newton's step, or the middle when that leaves the bracket. Newton arrives in a few steps or not at all:
        // across shut, where the lay's stiffness jumps, it can go to and fro for ever, so after a dozen it is the middle.
        let to = y - r / slope;
        let to = if to > lo && to < hi && i < 12 {
            to
        } else {
            0.5 * (lo + hi)
        };
        let moved = (to - y).abs();
        y = to;
        if moved <= 2.0 * f64::EPSILON * y.abs() || hi - lo <= 2.0 * f64::EPSILON * y.abs() {
            break;
        }
    }
    let (lay, curl) = pushes(y);
    (lay.0, curl.0)
}

/// Commit the reed leapfrog and book the energy channels, from the post-solve values.
///
/// The balance `E - E0 = mouth_work - jet_loss - reed_damp_work` is exact up to
/// `k p_bar R / p_pref0` — **linear in the scalar residual** — so it both requires and verifies a
/// converged solve each step.
pub fn commit(p: &Params, s: &mut State) {
    if let Some(l) = &p.lay {
        s.lay.loss += p.k * l.drag(p.past_shut(s.y)) * s.reed_velocity * s.reed_velocity;
    }
    s.y_prev = s.y;
    s.y = s.y_new;

    let k = p.k;
    s.mouth_work += (k * s.p_mouth) * s.flow;
    s.jet_loss += (k * s.dp) * s.jet_flow;
    // `k * self.Mr * self.g * self.reed_velocity ** 2` — `** 2` is libm's `pow`, and through
    // `scalar_pow` so that a release build does not fold the literal exponent (§17.2).
    s.reed_damp_work += ((k * p.mr) * p.g) * scalar_pow(s.reed_velocity, 2.0);
    if let Some(t) = &p.tongue {
        s.tongue.commit(t, k, s.reed_velocity);
    }
    s.n += 1;
}

// -- the native owning struct ----------------------------------------------------------------

/// A bore blown through a dynamic single reed.
///
/// The bore's **left** end must be closed (the mouthpiece is a live half-cell DOF the reed
/// drives); the far end is typically open (ideal) or radiating (a sounding bell). A little loss (a
/// radiating bell or `sigma > 0`) lets the note settle into a steady regime instead of growing
/// without bound. The natural pickup is the **mouthpiece pressure**
/// ([`Self::mouthpiece_pressure`]), the mouth side of the reed, whose waveform goes square-ish as
/// the note speaks; the bore's own read-outs give any interior node and, with a radiating end, the
/// bell's far field.
///
/// (Until retirement plan §51 the Python binding did not wrap this type: its bore had to be the
/// *Python object* the caller passed, so it held a handle to that and called the free functions
/// above.)
#[derive(Debug, Clone)]
pub struct ReedBore {
    p: Params,
    s: State,
    bore: Bore,
}

impl ReedBore {
    /// Build from a validated parameter set and an air column, at rest.
    pub fn new(p: Params, bore: Bore, p_mouth: f64) -> ReedBore {
        let mut s = State::at_rest(p_mouth);
        if let Some(t) = &p.tongue {
            s.tongue = tongue::State::held(t, t.away, 0.0);
        }
        ReedBore { p, s, bore }
    }

    /// The parameters.
    pub fn params(&self) -> &Params {
        &self.p
    }

    /// The reed state.
    pub fn state(&self) -> &State {
        &self.s
    }

    /// The reed state, mutable — `p_mouth` is meant to be changed between steps.
    pub fn state_mut(&mut self) -> &mut State {
        &mut self.s
    }

    /// The air column.
    pub fn bore(&self) -> &Bore {
        &self.bore
    }

    /// Move the fingers over the bore's tone holes ([`Bore::move_fingers`]).
    pub fn move_fingers(&mut self, heights: &[f64]) {
        self.bore.move_fingers(heights);
    }

    /// Have the tongue's face at `height` (m) over the reed's rest at the end of the next step; negative presses. To move it,
    /// call this at every step of the way. [`tongue::State::work`] books what that does.
    ///
    /// # Panics
    /// If the reed was not given a tongue ([`Params::with_tongue`]).
    pub fn move_tongue(&mut self, height: f64) {
        assert!(self.p.tongue.is_some(), "a reed with a tongue");
        self.s.tongue.next = height;
    }

    /// Start with the tongue already held at `height`, its spring as squeezed as the reed's place says and its books empty.
    ///
    /// # Panics
    /// If the reed was not given a tongue ([`Params::with_tongue`]).
    pub fn hold_tongue(&mut self, height: f64) {
        let t = self.p.tongue.as_ref().expect("a reed with a tongue");
        let y = 0.5 * (self.s.y + self.s.y_prev);
        self.s.tongue = tongue::State::held(t, height, y);
    }

    /// Advance one step: the bore's leapfrog with the reed injecting at node 0, then commit the
    /// reed state and book the energy channels.
    pub fn step(&mut self) -> Result<(), BracketFailure> {
        let p_old = self.bore.p()[0];
        // Destructured so the closure can hold `&mut self.s` while `self.bore` is stepping.
        let ReedBore { p, s, bore } = self;
        let mut failure: Option<BracketFailure> = None;
        {
            let mut hook = |p_next: &mut [f64]| {
                if let Err(e) = inject(p_next, p_old, p, s) {
                    failure = Some(e);
                }
            };
            bore.step(Some(&mut hook));
        }
        if let Some(e) = failure {
            return Err(e);
        }
        commit(&self.p, &mut self.s);
        Ok(())
    }

    /// Total stored energy `E_bore + E_reed` (J), and what the springs of the tongue and the lay hold — the quantity the balance identity tracks.
    ///
    /// **Not** conserved: the mouth is active. Assert
    /// `E^n - E^0 == mouth_work - jet_loss - reed_damp_work`, not conservation.
    pub fn energy(&self) -> f64 {
        self.bore.energy()
            + self.s.reed_energy(&self.p)
            + self.s.tongue.energy()
            + self.s.lay_energy(&self.p)
            + self.s.curl_energy(&self.p)
    }

    /// Pressure at the mouthpiece node `p0` (Pa) — the natural playing signal.
    pub fn mouthpiece_pressure(&self) -> f64 {
        self.bore.p()[0]
    }

    /// The balance residual `(E^n - E^0) - (mouth_work - jet_loss - reed_damp_work)`.
    ///
    /// The exciter money test. `energy()` already carries the bore's `radiated_energy`, so a
    /// radiating bell needs no extra term, and real walls and moving fingers book their own
    /// ([`Bore::wall_loss`], [`Bore::finger_work`]), as the tongue and the lay do ([`tongue::State`], [`lay::State`]) — but
    /// the flat `sigma` is booked nowhere, so this only closes for `sigma = 0`.
    pub fn balance_error(&self, e0: f64) -> f64 {
        (self.energy() + self.bore.wall_loss() - self.bore.finger_work() + self.s.tongue.loss
            - self.s.tongue.work
            + self.s.lay.loss
            - e0)
            - (self.s.mouth_work - self.s.jet_loss - self.s.reed_damp_work)
    }
}
