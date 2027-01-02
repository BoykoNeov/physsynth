//! The reed curling onto its lay (`docs/dev/tone-hole-plan.md` §14).
//!
//! The facing of a mouthpiece bends away from the reed, so a closing reed lies down on it from its root: what is left free is
//! shorter and stiffer, and the last of the opening takes more breath than the first. Gazengel, Dalmont, Gaillard,
//! Brasseur and Taillard (Acta Acustica 9, 5, 2025) measured 24 reeds and fitted the opening `s` (of its rest) at a
//! pressure `x` (of `P_M`, what would shut the reed were it a plain spring) with one number, `a`:
//!
//! ```text
//! s = 1 - x  to x = 1 - a ,   (1 + a - x)^2 / 4a  to x = 1 + a ,   then 0 .
//! ```
//!
//! Turned round, the plain spring holds `1 - s` of that and the lay the rest, which is a square:
//! `x - (1 - s) = (sqrt a - sqrt s)^2` for `s < a`, nothing above, `a` once shut.
//!
//! **The step.** As for [`crate::lay`], the force is its energy's change over the change of `s` from the last step to the
//! next. In `sqrt s` that is a ratio of polynomials with no small difference in it, so it is exact however small the move.
//! It gives back all it takes: the fit is of a reed moved slowly, and says nothing of a loss.

/// How a reed curls: `a`, the opening over that at rest at which the lay begins to take the reed up. Also the extra pressure that
/// shuts it, over the closing pressure of the plain spring. 0.4 for classic cane reeds, a third for jazz ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curl {
    /// `a`.
    pub reach: f64,
}

/// `reach` was not above 0 and at most 1.
#[derive(Debug, Clone, PartialEq)]
pub struct CurlError;

impl std::fmt::Display for CurlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a curl's reach must be above 0 and at most 1.")
    }
}

impl std::error::Error for CurlError {}

impl Curl {
    /// Whether the number can be a curl's.
    pub fn check(&self) -> Result<(), CurlError> {
        let ok = self.reach > 0.0 && self.reach <= 1.0;
        ok.then_some(()).ok_or(CurlError)
    }

    /// The lay's push at the opening `s`, over the plain spring's at shut.
    fn force(&self, s: f64) -> f64 {
        let short = self.reach.sqrt() - s.clamp(0.0, self.reach).sqrt();
        short * short
    }

    /// What the bent reed holds at the opening `s` beyond the plain spring's, in the same units.
    pub(crate) fn potential(&self, s: f64) -> f64 {
        let a = self.reach;
        let r = (s.clamp(0.0, a) / a).sqrt();
        a * a / 6.0 * (1.0 - r).powi(3) * (1.0 + 3.0 * r) + a * (-s).max(0.0)
    }

    /// The push over a step from the opening `before` to `after`, and how fast it grows as `after` closes.
    pub(crate) fn push(&self, after: f64, before: f64) -> (f64, f64) {
        let a = self.reach;
        if after >= a && before >= a {
            return (0.0, 0.0);
        }
        let (x, z) = (after.clamp(0.0, a), before.clamp(0.0, a));
        let (u, v) = (x.sqrt(), z.sqrt());
        // The mean over the part of the move that is on the lay and not yet shut.
        let inside = if u + v > 0.0 {
            a - 4.0 / 3.0 * a.sqrt() * (u * u + u * v + v * v) / (u + v) + 0.5 * (x + z)
        } else {
            a
        };
        let moved = after - before;
        let mean = if moved == 0.0 {
            self.force(after)
        } else {
            let shut = after.min(0.0) - before.min(0.0);
            ((x - z) / moved * inside + shut / moved * a).clamp(0.0, a)
        };
        // Only the solve's speed hangs on this one: a wrong slope finds the same place by halving.
        let grows = if after == x && before == z && u + v > 0.0 {
            2.0 / 3.0 * a.sqrt() * (u + 2.0 * v) / ((u + v) * (u + v)) - 0.5
        } else if moved != 0.0 {
            (mean - self.force(after)) / moved
        } else {
            0.0
        };
        (mean, grows.max(0.0))
    }
}
