//! Exact resonances of tubes that are not cylinders — the ruler for the bore's cones and flares
//! (`docs/dev/cone-bore-plan.md`).
//!
//! In a lossless tube of radius `r(x)`, `psi = r p` turns Webster's equation into
//!
//! ```text
//! psi'' + (kappa^2 - r''/r) psi = 0,       omega = c0 kappa.
//! ```
//!
//! For a cone `r'' = 0`, so a wave travels undistorted; for an exponential or a catenoidal flare of
//! rate `m`, `r''/r = m^2` everywhere, so nothing below `c0 m` travels at all. Both leave plain sines,
//! and only the closed end sees the shape: `p' = 0` there reads `psi' = (r'/r) psi`.
//!
//! All are closed at `x = 0` and open (`p = 0`) at `x = L`. The equation is Webster's, one pressure
//! per cross-section: exact for a cone if `x` and `S` are read as the slant length and the spherical
//! cap, a low-frequency theory for a wide flare.

use crate::tube::{cx, wall_factors, Air, Cx};
use std::f64::consts::PI;

/// The `n`-th (from 1) `q` with `psi(L) = 0` and `psi'(0) = taper psi(0)`, where `psi = sin q(L - x)`:
/// the root of `q cos qL + taper sin qL = 0`.
///
/// `taper = r'(0)/r(0)`. Zero is a cylinder's odd quarter-waves; a cone coming to a point at the
/// closed end (`taper -> infinity`) has `q = n pi / L`, every harmonic.
///
/// # Panics
/// Unless `n >= 1`, `l > 0` and `1 + taper l > 0` (a cone may not close before its open end).
pub fn closed_open_wavenumber(l: f64, taper: f64, n: usize) -> f64 {
    assert!(n >= 1 && l > 0.0 && 1.0 + taper * l > 0.0);
    let quarter = (n as f64 - 0.5) * PI;
    if taper == 0.0 {
        return quarter / l;
    }
    // In y = qL, with qL = quarter + d: the root is where tan(d) = taper L / y, |d| < pi/2.
    let t = taper * l;
    let (mut lo, mut hi) = if t > 0.0 {
        (quarter, quarter + 0.5 * PI)
    } else {
        (quarter - 0.5 * PI, quarter)
    };
    // g has the sign of `d_root - d`, positive below the root.
    let g = |y: f64| {
        let d = y - quarter;
        t * d.cos() - y * d.sin()
    };
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if g(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi) / l
}

/// Resonance `n` (Hz) of a cone of length `l`, radius `r_closed` at the closed end and `r_open` at the
/// open one.
pub fn cone(l: f64, r_closed: f64, r_open: f64, c0: f64, n: usize) -> f64 {
    let taper = (r_open - r_closed) / (r_closed * l);
    c0 * closed_open_wavenumber(l, taper, n) / (2.0 * PI)
}

/// Resonance `n` (Hz) of the flare `r = r0 exp(m x)`.
pub fn exponential(l: f64, m: f64, c0: f64, n: usize) -> f64 {
    c0 * closed_open_wavenumber(l, m, n).hypot(m) / (2.0 * PI)
}

/// Resonance `n` (Hz) of the flare `r = r0 cosh(m x)`, which starts out as a cylinder.
pub fn catenoidal(l: f64, m: f64, c0: f64, n: usize) -> f64 {
    c0 * closed_open_wavenumber(l, 0.0, n).hypot(m) / (2.0 * PI)
}

/// Resonance of a tube of any shape with Kirchhoff's walls, closed at 0 and ideally open at `l`:
/// `(frequency in Hz, T60 in s)`, the one nearest `guess` (Hz).
///
/// There is no closed form once the wall layer changes along the tube, so the narrow-tube equations
/// `p' = -Z U`, `U' = -Y p` are integrated from the closed end (Runge-Kutta, `steps` of them) at a
/// complex frequency, and the frequency moved until the pressure vanishes at the open end.
pub fn lossy(
    radius: &dyn Fn(f64) -> f64,
    l: f64,
    air: &Air,
    guess: f64,
    steps: usize,
) -> (f64, f64) {
    let h = l / steps as f64;
    // The air's own scale, so that p and U are of one size.
    let miss = |w: Cx| -> Cx {
        let jw = cx(-w.im, w.re) * (1.0 / air.c0);
        // Per metre at `x`, with U in units of 1/(rho0 c0).
        let at = |x: f64| {
            let r = radius(x);
            let (series, shunt) = wall_factors(w, r, air);
            let s = PI * r * r;
            (jw * series * (1.0 / s), jw * shunt * s)
        };
        let slope = |(z, y): (Cx, Cx), (p, u): (Cx, Cx)| (z * u * -1.0, y * p * -1.0);
        let step = |(p, u): (Cx, Cx), (dp, du): (Cx, Cx), t: f64| (p + dp * t, u + du * t);
        let mut v = (cx(1.0, 0.0), cx(0.0, 0.0));
        let mut here = at(0.0);
        for i in 0..steps {
            let mid = at((i as f64 + 0.5) * h);
            let next = at((i as f64 + 1.0) * h);
            let k1 = slope(here, v);
            let k2 = slope(mid, step(v, k1, 0.5 * h));
            let k3 = slope(mid, step(v, k2, 0.5 * h));
            let k4 = slope(next, step(v, k3, h));
            for (k, share) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
                v = step(v, k, share * h / 6.0);
            }
            here = next;
        }
        v.0
    };
    let w = 2.0 * PI * guess;
    let (mut w0, mut w1) = (cx(w, 0.0), cx(0.99 * w, 0.01 * w));
    let mut g0 = miss(w0);
    for _ in 0..60 {
        let g1 = miss(w1);
        let d = g1 - g0;
        if d.abs() == 0.0 {
            break;
        }
        let move_by = g1 * (w1 - w0) / d;
        (w0, g0) = (w1, g1);
        w1 = w1 - move_by;
        if move_by.abs() <= 1e-13 * w1.abs() {
            break;
        }
    }
    (w1.re / (2.0 * PI), 1000f64.ln() / w1.im)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tube;

    const AIR: Air = Air {
        rho0: 1.1,
        c0: 351.0,
        mu: 1.9e-5,
        prandtl: 0.7,
        gamma: 1.4,
    };

    /// Each closed form against an integration of Webster's equation that knows nothing of it.
    #[test]
    fn the_closed_forms_solve_websters_equation() {
        let still = Air { mu: 0.0, ..AIR };
        let l = 0.7;
        type Shape = (Box<dyn Fn(f64) -> f64>, Box<dyn Fn(usize) -> f64>);
        let shapes: Vec<Shape> = vec![
            (
                Box::new(|x| 0.01 + 0.02 * x),
                Box::new(move |n| cone(l, 0.01, 0.024, 351.0, n)),
            ),
            (
                Box::new(|x| 0.02 - 0.02 * x),
                Box::new(move |n| cone(l, 0.02, 0.006, 351.0, n)),
            ),
            (
                Box::new(|x: f64| 0.01 * (2.5 * x).exp()),
                Box::new(move |n| exponential(l, 2.5, 351.0, n)),
            ),
            (
                Box::new(|x: f64| 0.01 * (2.5 * x).cosh()),
                Box::new(move |n| catenoidal(l, 2.5, 351.0, n)),
            ),
        ];
        for (radius, exact) in &shapes {
            for n in 1..=4 {
                let want = exact(n);
                let (f, _) = lossy(radius.as_ref(), l, &still, want * 1.01, 800);
                assert!((f / want - 1.0).abs() < 1e-8, "{n}: {f} vs {want}");
            }
        }
    }

    /// And the walls against the cylinder, where they have a closed form.
    #[test]
    fn a_lossy_cylinder_is_the_tubes() {
        for n in 1..=3 {
            let kappa = (n as f64 - 0.5) * PI / 0.5;
            let (f, t) = tube::resonance(kappa, 0.004, &AIR);
            let (g, u) = lossy(&|_| 0.004, 0.5, &AIR, kappa * AIR.c0 / (2.0 * PI), 400);
            assert!((g / f - 1.0).abs() < 1e-8 && (u / t - 1.0).abs() < 1e-7);
        }
    }

    #[test]
    fn a_cone_runs_from_the_odd_harmonics_to_all_of_them() {
        let ratio =
            |r0: f64| cone(1.0, r0, r0 + 0.05, 343.0, 2) / cone(1.0, r0, r0 + 0.05, 343.0, 1);
        assert!((ratio(1e4) - 3.0).abs() < 1e-4);
        assert!((ratio(1e-7) - 2.0).abs() < 1e-4);
    }
}
