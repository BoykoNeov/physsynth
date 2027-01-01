//! The lay: the facing of the mouthpiece, which the reed beats against and is pressed onto
//! (`docs/dev/tone-hole-plan.md` §13).
//!
//! Without it a reed blown past shut, or pressed past it by the tongue, goes on through the mouthpiece with nothing
//! under it but its own spring. With it the reed, once shut, squeezes a stiff spring that only pushes, and a dashpot that
//! grips as hard as the spring is squeezed (Hunt and Crossley): `F = K e^a (1 + c e')`, `e` being how far past shut it is.
//!
//! **The step.** The spring's force is the change of its energy over the change of `e` between the last step and
//! the next ([`crate::collision::contact_force_dg`]), so its work is its energy's change exactly, whatever the timestep, and it
//! never pulls. The dashpot takes its grip from where the reed is now, so it only adds to the reed's damping.
//! What is left is one equation for the reed's next place, always rising, so with one root ([`crate::reed::inject`]).
//! A reed clear of the lay before and after a step has the old step, to the bit.

use crate::collision::{contact_force_dg, contact_force_dg_deriv, contact_potential, PowPath};

/// A lay: how hard it is and how much of a blow it takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lay {
    /// Its spring `K` (N/m^a).
    pub stiffness: f64,
    /// `a`: 1 is a plain spring; more, one that stiffens as more of the reed lies on it.
    pub exponent: f64,
    /// `c` (s/m): the dashpot's share of the force per unit speed.
    pub loss: f64,
}

/// `stiffness` was not positive and finite, `exponent` not from 1 to 4, or `loss` negative or not finite.
#[derive(Debug, Clone, PartialEq)]
pub struct LayError;

impl std::fmt::Display for LayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a lay's stiffness must be positive, its exponent from 1 to 4, and its loss not negative."
        )
    }
}

impl std::error::Error for LayError {}

impl Lay {
    /// Whether the numbers can be a lay's.
    pub fn check(&self) -> Result<(), LayError> {
        let ok = self.stiffness > 0.0
            && self.stiffness.is_finite()
            && (1.0..=4.0).contains(&self.exponent)
            && self.loss >= 0.0
            && self.loss.is_finite();
        ok.then_some(()).ok_or(LayError)
    }

    /// What the spring holds (J), squeezed by `e`.
    pub fn potential(&self, e: f64) -> f64 {
        contact_potential(e, self.stiffness, self.exponent, PowPath::Scalar)
    }

    /// The dashpot (N s/m), squeezed by `e`.
    pub(crate) fn drag(&self, e: f64) -> f64 {
        if e > 0.0 {
            self.loss * self.stiffness * e.powf(self.exponent)
        } else {
            0.0
        }
    }

    /// The spring's force (N) over a step from `before` to `after`, and how fast it grows with `after`.
    pub(crate) fn push(&self, after: f64, before: f64) -> (f64, f64) {
        if after <= 0.0 && before <= 0.0 {
            return (0.0, 0.0);
        }
        // Closer together than this, the quotient's rounding is worse than the midpoint's error.
        let near = 1e-5 * after.abs().max(before.abs());
        let (k, a) = (self.stiffness, self.exponent);
        (
            contact_force_dg(after, before, k, a, near, PowPath::Scalar),
            contact_force_dg_deriv(after, before, k, a, near, PowPath::Scalar).max(0.0),
        )
    }
}

/// The lay's books.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct State {
    /// The spring's push on the reed over the last step (N), opening it. Never negative.
    pub force: f64,
    /// Heat the dashpot has taken (J).
    pub loss: f64,
}
