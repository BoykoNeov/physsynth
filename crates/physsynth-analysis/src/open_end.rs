//! The exact theory of sound leaving a plain open pipe — the ruler for the bore's open end
//! (`docs/dev/wind-loss-plan.md`).
//!
//! A thin-walled pipe ending in free air, no flange, sends a plane wave back as
//! `r = -|r| exp(-2 j k l)`: a little weaker than it came, and as if the tube were longer by `l`.
//! Levine & Schwinger (1948) solved it exactly, for `ka` below 3.83, where the first round
//! higher mode starts to travel in the tube:
//!
//! ```text
//! ln|r| = -(2 ka / pi) int_0^ka  atan(-J1/Y1) / (x sqrt((ka)^2 - x^2)) dx
//! l / a = (1/pi) int_0^ka  ln(pi J1 sqrt(J1^2 + Y1^2)) / (x sqrt((ka)^2 - x^2)) dx
//!       + (1/pi) int_0^inf ln(1 / (2 I1 K1)) / (x sqrt(x^2 + (ka)^2)) dx
//! ```
//!
//! Their limits are `|r| = 1 - (ka)^2/2` and `l = 0.6127010 a` (the textbooks' `0.6133` is Levine and
//! Schwinger's own hand integration, a little high; Aarts, arXiv 2612.01816, has the corrected value).
//! Time dependence is `exp(+j omega t)`, as in [`crate::tube`].
//!
//! `Y1`, and `I1 K1`, are written here from their own series and integrals: [`crate::bessel`] has
//! neither `Y` nor `K`, and nothing else needs them.

use crate::bessel::{iv, j1};
use crate::tube::{cx, Cx};
use std::f64::consts::PI;

/// The first zero of `J1`, `ka` at which the theory (and the plane wave alone in the tube) ends.
pub const KA_MAX: f64 = 3.831705970207512;

const EULER: f64 = 0.577_215_664_901_532_9;

/// `Y1(x)` for `0 < x <= 4`, by its ascending series.
fn y1(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let (mut term, mut sum) = (0.5 * x, 0.0);
    // psi(k+1) + psi(k+2)
    let mut psi = 1.0 - 2.0 * EULER;
    for k in 0..40 {
        sum += term * psi;
        let n = (k + 1) as f64;
        term *= -q / (n * (n + 1.0));
        psi += 1.0 / n + 1.0 / (n + 1.0);
    }
    (2.0 / PI) * (0.5 * x).ln() * j1(x) - 2.0 / (PI * x) - sum / PI
}

/// `ln(1 / (2 I1(x) K1(x)))`: zero at the origin, `ln x` far out.
///
/// `K1`, and `I1` past `x = 2`, by the trapezoidal rule on their integrals with the exponentials
/// taken out, which converges exponentially; past `x = 40` by the product's own asymptotic series.
fn log_ik(x: f64) -> f64 {
    if x > 40.0 {
        let q = 1.0 / (x * x);
        return x.ln() - (-0.375 * q - (45.0 / 128.0) * q * q).ln_1p();
    }
    // The integral cancels at small x, where the series is exact.
    let i1 = if x < 2.0 {
        iv(1, x) * (-x).exp()
    } else {
        let n = 80;
        let term = |i: usize| {
            let c = (PI * (i as f64 + 0.5) / n as f64).cos();
            (x * (c - 1.0)).exp() * c
        };
        (0..n).map(term).sum::<f64>() / n as f64
    };
    // Past `top` K1's integrand is below exp(-60) of its start.
    let top = (1.0 + 60.0 / x).acosh();
    let m = 200;
    let h = top / m as f64;
    let g = |t: f64| (-x * (t.cosh() - 1.0)).exp() * t.cosh();
    let k1 = h * (0.5 * g(0.0) + (1..=m).map(|i| g(i as f64 * h)).sum::<f64>());
    -(2.0 * i1 * k1).ln()
}

/// `int_0^ka f(x) / (x sqrt((ka)^2 - x^2)) dx` for an `f` that vanishes at 0 like `x^2` (times a
/// logarithm): `x = ka sin(t)`, then a double-exponential rule, which the logarithm cannot slow.
fn inner(ka: f64, f: impl Fn(f64) -> f64) -> f64 {
    let h = 0.05;
    (-70..=70)
        .map(|i| {
            let u = i as f64 * h;
            let s = 0.5 * PI * u.sinh();
            // t / (pi/2) = 1 / (1 + exp(-2 s))
            let t = 0.5 * PI / (1.0 + (-2.0 * s).exp());
            let dt = 0.5 * PI * 0.25 * PI * u.cosh() / (s.cosh() * s.cosh());
            let sin = t.sin();
            // f/x is of order x here, below anything the sum can hold; and f itself is rounding.
            if ka * sin < 1e-9 {
                return 0.0;
            }
            h * dt * f(ka * sin) / (ka * sin)
        })
        .sum()
}

/// The end's reflection: `(|r|, l / a)` at `0 < ka < 3.83`.
pub fn reflection(ka: f64) -> (f64, f64) {
    // atan(-J1/Y1), followed through Y1's zero up to pi at J1's.
    let phase = inner(ka, |x| j1(x).atan2(-y1(x)));
    let near = inner(ka, |x| (PI * j1(x) * j1(x).hypot(y1(x))).ln());
    let h = 0.05;
    // x = exp(u)
    let far: f64 = (-600..=1000)
        .map(|i| {
            let x = (i as f64 * h).exp();
            h * log_ik(x) / x.hypot(ka)
        })
        .sum();
    ((-2.0 * ka / PI * phase).exp(), (near + far) / PI)
}

/// The end's impedance over the tube's own `rho0 c0 / S`, `(1 + r) / (1 - r)`.
pub fn impedance(ka: f64) -> Cx {
    let (mag, l) = reflection(ka);
    let r = cx(0.0, -2.0 * ka * l).exp() * -mag;
    let one = cx(1.0, 0.0);
    (one + r) / (one - r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn y1_and_the_product_match_tabulated_values() {
        // Abramowitz & Stegun, tables 9.1 and 9.8.
        for (x, want) in [
            (0.5, -1.471_472_392_670_243),
            (1.0, -0.781_212_821_300_288_7),
            (2.0, -0.107_032_431_540_937_55),
            (3.5, 0.410_188_417_887_511_3),
        ] {
            assert!((y1(x) - want).abs() < 1e-14, "Y1({x}) = {}", y1(x));
        }
        // I1(1) K1(1), I1(2) K1(2)
        for (x, i, k) in [
            (1.0, 0.565_159_103_992_485, 0.601_907_230_197_234_6),
            (2.0, 1.590_636_854_637_329, 0.139_865_881_816_522_43),
        ] {
            let want = -(2.0f64 * i * k).ln();
            assert!((log_ik(x) - want).abs() < 1e-13, "{x}");
        }
        // The two branches meet.
        assert!((log_ik(39.999_999) - log_ik(40.000_001)).abs() < 1e-7);
    }

    #[test]
    fn the_low_limits_are_levine_and_schwingers() {
        let (mag, l) = reflection(1e-3);
        assert!(((1.0 - mag) / 0.5e-6 - 1.0).abs() < 1e-4, "{mag}");
        // The published value (Aarts, arXiv 2612.01816), not the textbooks' 0.6133.
        let (_, still) = reflection(1e-5);
        assert!((still - 0.612_701_035_9).abs() < 1e-9, "{still}");
        assert!((l - 0.612_701).abs() < 1e-6, "{l}");
        let z = impedance(0.01);
        assert!((z.re / 0.25e-4 - 1.0).abs() < 2e-3, "{z:?}");
        assert!((z.im / 0.612_701e-2 - 1.0).abs() < 1e-3, "{z:?}");
    }
}
