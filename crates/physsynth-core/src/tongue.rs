//! The player's tongue on the reed (`docs/dev/tone-hole-plan.md` §12): what ends a note with the breath still on, and
//! starts the next.
//!
//! It is a soft pad between the lip side of the reed and wherever the player holds it: a spring and a dashpot,
//! which push only while pressed. Its face, left alone, would be at the height `t` over the reed's rest; the reed
//! is at `y`, and the pad is squeezed by `y - t` where that is positive. Pushed far enough down, the reed
//! shuts its channel and no breath enters.
//!
//! **The step.** The spring's energy is `psi^2 / 2` with `psi = sqrt(K) (y - t)`, carried between the steps as a state of its
//! own. Over a step it grows by `sqrt(K) k (y' - t')`, with the reed's own centred velocity, and the force is its mean
//! before and after. So the force is linear in the reed's next place, the pad only adds to the
//! coefficients of the reed's equation, and `psi^2 / 2` changes by exactly the work done on it, whatever the timestep.
//! What is left in the spring when the two part (of the order of one step's work) goes to [`State::loss`].
//!
//! The tongue is moved from outside, and its work is booked in [`State::work`].

/// A tongue: how stiff and how lossy its tip is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tongue {
    /// Its spring `K` (N/m).
    pub stiffness: f64,
    /// Its dashpot `R` (N s/m).
    pub resistance: f64,
    /// Where it waits (m) over the reed's rest.
    pub away: f64,
}

/// `stiffness` or `away` was not positive and finite, or `resistance` was negative or not finite.
#[derive(Debug, Clone, PartialEq)]
pub struct TongueError;

impl std::fmt::Display for TongueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a tongue's stiffness and the place it waits must be positive, and its resistance not negative."
        )
    }
}

impl std::error::Error for TongueError {}

impl Tongue {
    /// Whether the numbers can be a tongue's.
    pub fn check(&self) -> Result<(), TongueError> {
        let positive = |v: f64| v > 0.0 && v.is_finite();
        let ok = positive(self.stiffness)
            && positive(self.away)
            && self.resistance >= 0.0
            && self.resistance.is_finite();
        ok.then_some(()).ok_or(TongueError)
    }

    /// Force against the reed's relative velocity over one step (N s/m): the dashpot, and the spring's
    /// growth within the step.
    pub(crate) fn drag(&self, k: f64) -> f64 {
        self.resistance + 0.5 * self.stiffness * k
    }
}

/// Where the tongue is, and its books.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct State {
    /// Its height now (m) over the reed's rest, one step ago, and after the next step.
    pub at: f64,
    pub(crate) before: f64,
    pub(crate) next: f64,
    /// The square root of twice the spring's energy.
    pub(crate) psi: f64,
    /// Whether it presses on the reed.
    pub touching: bool,
    /// Heat it has taken (J).
    pub loss: f64,
    /// Work the player has done by moving it (J).
    pub work: f64,
}

impl State {
    /// Held still at `height`, against a reed that is at `y`.
    pub(crate) fn held(t: &Tongue, height: f64, y: f64) -> State {
        let squeezed = (y - height).max(0.0);
        State {
            at: height,
            before: height,
            next: height,
            psi: t.stiffness.sqrt() * squeezed,
            touching: squeezed > 0.0,
            ..State::default()
        }
    }

    /// What its spring holds (J).
    pub fn energy(&self) -> f64 {
        0.5 * self.psi * self.psi
    }

    /// Its velocity (m/s), centred like the reed's.
    pub(crate) fn velocity(&self, k: f64) -> f64 {
        (self.next - self.before) / (2.0 * k)
    }

    /// Is the reed, at `y`, against it for the coming step? Parting empties the spring.
    pub(crate) fn meet(&mut self, y: f64) -> bool {
        self.touching = y > self.at;
        if !self.touching {
            self.loss += self.energy();
            self.psi = 0.0;
        }
        self.touching
    }

    /// The force on the reed (N) that does not depend on where it goes.
    pub(crate) fn known_force(&self, t: &Tongue, k: f64) -> f64 {
        t.drag(k) * self.velocity(k) - t.stiffness.sqrt() * self.psi
    }

    /// Ends a step over which the reed moved at `reed_velocity`.
    pub(crate) fn commit(&mut self, t: &Tongue, k: f64, reed_velocity: f64) {
        if self.touching {
            let v = self.velocity(k);
            let rel = reed_velocity - v;
            let root = t.stiffness.sqrt();
            let psi = self.psi + root * k * rel;
            let force = -0.5 * root * (psi + self.psi) - t.resistance * rel;
            self.loss += k * t.resistance * rel * rel;
            self.work += k * force * v;
            self.psi = psi;
        }
        self.before = self.at;
        self.at = self.next;
    }
}
