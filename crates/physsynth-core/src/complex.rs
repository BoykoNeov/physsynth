//! Complex arithmetic: a numerical tool with no physics in it, which the analysis crate includes by
//! path rather than copy (its `lib.rs` says why).

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number — just enough of one for the wind theory.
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
        // The larger part first and the other from it: `r - |re|` cancels near the real axis.
        let big = (0.5 * (self.abs() + self.re.abs())).sqrt();
        if big == 0.0 {
            return cx(0.0, 0.0);
        }
        let small = 0.5 * self.im.abs() / big;
        let (re, im) = if self.re >= 0.0 {
            (big, small)
        } else {
            (small, big)
        };
        cx(re, im.copysign(self.im))
    }

    /// The principal logarithm.
    pub fn ln(self) -> Cx {
        cx(self.abs().ln(), self.im.atan2(self.re))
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
