//! The exact theory of sound in a narrow tube — the ruler for the bore's wall losses
//! (`docs/dev/wind-loss-plan.md`).
//!
//! Air rubbing on a tube's wall loses energy two ways: to viscosity, in a boundary layer the wall
//! holds still, and to heat, in one the wall holds at its own temperature. For a tube much narrower
//! than a wavelength both have a closed form (Kirchhoff 1868; Zwikker & Kosten 1949). With
//! `F(x) = 2 J1(z) / (z J0(z))`, `z^2 = -j x`, and the dimensionless frequencies
//! `x_v = omega a^2 / nu`, `x_t = Pr x_v`, the series impedance and shunt admittance per metre are
//!
//! ```text
//! Z = (j omega rho0 / S) / (1 - F(x_v)),     Y = (j omega S / (rho0 c0^2)) (1 + (gamma-1) F(x_t))
//! ```
//!
//! and a wave travels as `exp(-Gamma s)`, `Gamma = sqrt(Z Y)`. Time dependence is `exp(+j omega t)`.
//!
//! The frequency may be complex: a ringing mode has `omega = 2 pi f + j / tau`, and [`resonance`]
//! finds it. `J1/J0` comes from its continued fraction run downward, which needs neither Bessel
//! zeros nor tables — so it is independent of the zero sums the core's branch tables were fitted to
//! approximate.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number — just enough of one for this module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cx {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

/// `re + j im`.
pub const fn cx(re: f64, im: f64) -> Cx {
    Cx { re, im }
}

impl Cx {
    /// The modulus.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// The principal square root (`re >= 0`).
    pub fn sqrt(self) -> Cx {
        let r = self.abs();
        let re = (0.5 * (r + self.re)).max(0.0).sqrt();
        let im = (0.5 * (r - self.re)).max(0.0).sqrt();
        cx(re, im.copysign(self.im))
    }

    /// `exp(self)`.
    pub fn exp(self) -> Cx {
        let (s, c) = self.im.sin_cos();
        let e = self.re.exp();
        cx(e * c, e * s)
    }
}

impl Add for Cx {
    type Output = Cx;
    fn add(self, o: Cx) -> Cx {
        cx(self.re + o.re, self.im + o.im)
    }
}
impl Sub for Cx {
    type Output = Cx;
    fn sub(self, o: Cx) -> Cx {
        cx(self.re - o.re, self.im - o.im)
    }
}
impl Neg for Cx {
    type Output = Cx;
    fn neg(self) -> Cx {
        cx(-self.re, -self.im)
    }
}
impl Mul for Cx {
    type Output = Cx;
    fn mul(self, o: Cx) -> Cx {
        cx(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Mul<f64> for Cx {
    type Output = Cx;
    fn mul(self, o: f64) -> Cx {
        cx(self.re * o, self.im * o)
    }
}
impl Div for Cx {
    type Output = Cx;
    fn div(self, o: Cx) -> Cx {
        let d = o.re * o.re + o.im * o.im;
        cx(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

const ONE: Cx = cx(1.0, 0.0);

/// `F = 2 J1(z) / (z J0(z))` at `z^2 = -j x`: the share of the cross-section the wall has hold of.
///
/// `1` at `x = 0` (the layer fills the tube), falling as `2 / sqrt(j x)` once it is thin. In terms
/// of `q = z^2` the continued fraction is `F = 2/(2 - q/(4 - q/(6 - ...)))`, run downward from a
/// depth past `|z|`, where it has converged.
pub fn boundary_layer(x: Cx) -> Cx {
    // -j x
    let q = cx(x.im, -x.re);
    let depth = q.abs().sqrt() as usize + 60;
    let mut t = cx(2.0 * depth as f64, 0.0);
    for m in (1..depth).rev() {
        t = cx(2.0 * m as f64, 0.0) - q / t;
    }
    cx(2.0, 0.0) / t
}

/// The air in the tube.
#[derive(Debug, Clone, Copy)]
pub struct Air {
    /// Density (kg/m^3).
    pub rho0: f64,
    /// Sound speed in the open (m/s).
    pub c0: f64,
    /// Shear viscosity (Pa s).
    pub mu: f64,
    /// Prandtl number.
    pub prandtl: f64,
    /// Ratio of specific heats.
    pub gamma: f64,
}

/// The propagation constant `Gamma` (1/m) at a possibly complex `omega` (rad/s), tube radius `a`.
///
/// `Re` is the attenuation in nepers per metre, `Im` the wavenumber.
pub fn propagation(omega: Cx, a: f64, air: &Air) -> Cx {
    let xv = omega * (a * a * air.rho0 / air.mu);
    let xt = xv * air.prandtl;
    let series = ONE / (ONE - boundary_layer(xv));
    let shunt = ONE + boundary_layer(xt) * (air.gamma - 1.0);
    // jw/c sqrt(series shunt): the root is taken of a number near 1, so its branch is safe.
    let r = (series * shunt).sqrt();
    cx(-omega.im, omega.re) * r * (1.0 / air.c0)
}

/// The free resonance at real wavenumber `kappa` (rad/m): `(frequency in Hz, T60 in s)`.
///
/// A uniform tube with ideal closed and open ends keeps its lossless mode *shapes* under any wall
/// loss, so a mode is `Gamma(omega) = j kappa` solved for complex `omega`; `kappa = (2m-1) pi / 2L`
/// for a closed-open tube. Secant iteration from the lossless `kappa c0`.
pub fn resonance(kappa: f64, a: f64, air: &Air) -> (f64, f64) {
    let g = |w: Cx| propagation(w, a, air) - cx(0.0, kappa);
    let mut w0 = cx(kappa * air.c0, 0.0);
    let mut w1 = w0 * 0.99 + cx(0.0, 0.01 * w0.re);
    let mut g0 = g(w0);
    for _ in 0..60 {
        let g1 = g(w1);
        let d = g1 - g0;
        if d.abs() == 0.0 {
            break;
        }
        let step = g1 * (w1 - w0) / d;
        (w0, g0) = (w1, g1);
        w1 = w1 - step;
        if step.abs() <= 1e-15 * w1.abs() {
            break;
        }
    }
    (w1.re / (2.0 * std::f64::consts::PI), 1000f64.ln() / w1.im)
}
