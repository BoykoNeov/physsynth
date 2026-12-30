//! Tone holes — openings in the side of a [`crate::bore`], each open or under a finger
//! (`docs/dev/tone-hole-plan.md`).
//!
//! To a wave much longer than it is wide, a hole of radius `b` through a wall of thickness `t` is a
//! T-junction (Keefe 1982): a branch to the side, and a small *negative* mass in the tube itself, where
//! the flow finds more room. Here each is built from positive parts only.
//!
//! **The side branch** is a chain. The air turning into the hole and the chimney's near third,
//! as a mass; the air the chimney holds, as a spring; then, with no finger there, its far two thirds as
//! a mass and [`crate::open_end`]'s circuit for the air outside. That split of the chimney is the one that
//! gives a shut hole its volume and first mass, and an open one its whole length. Its walls rub as the
//! bore's do ([`crate::wall_loss`]).
//!
//! **The negative mass.** A segment lighter by a share `f` is the old one, `M`, with a mass
//! `M (1-f)/f` *beside* it, rubbed as `M` is. That one is positive for any `f < 1`, so nothing here can feed the wave. The
//! share is spread over the segments the hole spans, so it stays far below 1 on any grid.
//!
//! **The step.** Every branch is stepped by the trapezoidal rule and solved with the pressure at the two
//! nodes it touches, so the bore keeps `lambda <= 1`; the explicit scheme with a lighter segment would not.
//! A hole between two nodes hangs on both, in
//! proportion, behind the air it has to share with them: a mass `z (1-z) M` at a share `z` of the way. The unknown pressures form one symmetric
//! positive tridiagonal system.
//!
//! **A finger that moves** ([`Params::with_fingers`], [`crate::bore::Bore::move_fingers`]) hangs over its hole at a height `g`, and the
//! air leaves through the ring between them: a flat slit from the hole's radius `b` out to the finger's `b + w`, whose
//! air has a mass `rho ln(1 + w/b) / (2 pi g)` and rubs with `6 mu ln(1 + w/b) / (pi g^3)`, both beside what the hole has
//! with no finger. Both grow without bound as it lands. Between steps the masses change under the flow, each keeping its
//! momentum; the energy that takes or gives is the finger's work against the suction under it, and is booked
//! as that. At rest, up or down, the hole is the still one to the bit. **Not in it:** the air the finger itself
//! pushes (the pop of a key), the jet through a narrow slit, and the outside a hovering finger covers.
//!
//! The lengths are published fits (Lefebvre and Scavone 2012; Dalmont, Nederveen and Joly 2001;
//! Nederveen et al. 1998), as printed in arXiv 2409.04853, eqs. B4 to B10. **Not in it:** the inner
//! length's slow growth with frequency, sound going from one hole to the next through the air outside,
//! and the jets of a hole blown hard.

use crate::bore::Params;
use crate::complex::{cx, Cx};
use crate::open_end::{self, EndState, OpenEnd};
use crate::wall_loss::{Layer, BRANCHES};
use std::f64::consts::PI;

/// One hole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneHole {
    /// Its middle, from the bore's left end (m).
    pub x: f64,
    /// Its radius (m).
    pub radius: f64,
    /// The wall it is drilled through (m).
    pub height: f64,
    /// No finger on it.
    pub open: bool,
}

/// The finger over a hole, when it moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Finger {
    /// How far its pad reaches past the hole's edge (m).
    pub rim: f64,
    /// Its height when lifted all the way (m), where it is not felt any more.
    pub lift: f64,
}

/// What a finger does to its hole.
#[derive(Debug, Clone, Copy)]
struct Cover {
    /// How open the hole's own shape is: 0 shut, 1 with no finger there.
    open: f64,
    /// The slit's mass and drag.
    mass: f64,
    drag: f64,
}

impl Cover {
    /// A finger at `height` over `hole`; no finger at all without one.
    fn new(hole: &ToneHole, finger: Option<(Finger, f64)>, p: &Params) -> Cover {
        let clear = |open| Cover {
            open,
            mass: 0.0,
            drag: 0.0,
        };
        let Some((finger, height)) = finger else {
            return clear(if hole.open { 1.0 } else { 0.0 });
        };
        if height >= finger.lift {
            return clear(1.0);
        }
        if height <= 0.0 {
            return clear(0.0);
        }
        let ring = (finger.rim / hole.radius).ln_1p();
        let past = |power: i32| height.powi(-power) - finger.lift.powi(-power);
        let mass = p.rho0 * ring / (2.0 * PI) * past(1);
        let mu = p.walls.as_ref().map_or(0.0, |w| w.air().mu);
        // The air the hole moves with no finger there, against the slit's.
        let own = p.rho0 * (hole.height + 0.8 * hole.radius) / (PI * hole.radius * hole.radius);
        Cover {
            open: own / (own + mass),
            mass,
            drag: 6.0 * mu * ring / PI * past(3),
        }
    }
}

/// Why a hole was refused. Each carries its place in the list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HoleError {
    /// A radius or wall was not positive and finite.
    NonPositive(usize),
    /// Wider than the bore it opens.
    TooWide(usize),
    /// It reaches an end node, or past it.
    OffTheTube(usize),
    /// It overlaps the one before it, or the list is out of order.
    Overlaps(usize),
    /// The wall is so thin that the fits give an open hole no mass.
    TooThin(usize),
    /// A finger's rim or lift was not positive and finite.
    Finger,
}

impl std::fmt::Display for HoleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HoleError::NonPositive(i) => {
                write!(f, "tone hole {i}: radius and height must be positive.")
            }
            HoleError::TooWide(i) => write!(f, "tone hole {i} is wider than the bore."),
            HoleError::OffTheTube(i) => write!(
                f,
                "tone hole {i} must lie between the bore's second and last-but-one nodes."
            ),
            HoleError::Overlaps(i) => write!(
                f,
                "tone hole {i} must lie past the one before it, without overlap."
            ),
            HoleError::TooThin(i) => write!(f, "tone hole {i}: the wall is too thin."),
            HoleError::Finger => write!(f, "a finger's rim and lift must be positive."),
        }
    }
}

impl std::error::Error for HoleError {}

/// The corrections of one hole, as lengths (m).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lengths {
    /// `-t_a`: how much shorter the bore's own moving air acts.
    pub series: f64,
    /// `t_i`: the air turning into the hole.
    pub inner: f64,
    /// `t_m`: what the chimney gains at the bore, less what it lacks at the outside.
    pub matching: f64,
    /// `t_r`: the air moving outside.
    pub radiation: f64,
}

impl Lengths {
    /// Of a hole in a bore of radius `a` there.
    pub fn new(a: f64, hole: &ToneHole) -> Lengths {
        Lengths::part_open(a, hole, if hole.open { 1.0 } else { 0.0 })
    }

    fn part_open(a: f64, hole: &ToneHole, open: f64) -> Lengths {
        let (b, t) = (hole.radius, hole.height);
        let d = b / a;
        let shape = open * (0.35 - 0.06 * (2.7 * t / b).tanh())
            + (1.0 - open) * (0.12 + 0.17 * (2.4 * t / b).tanh());
        let inner = 0.822 + d * (-0.095 + d * (-1.566 + d * (2.138 + d * (-1.640 + d * 0.502))));
        let under = |r: f64| b * b / (8.0 * r) * (1.0 + 0.207 * (b / r) * (b / r) * (b / r));
        Lengths {
            series: shape * b * d * d,
            inner: inner * b,
            matching: under(a) - under(a + t),
            radiation: b * (0.8216 - 0.47 * (b / (a + t)).powf(0.8)),
        }
    }
}

/// A mass, or a spring, with its walls, at one timestep. Its *host* is a mass's flow or a spring's
/// pressure.
#[derive(Debug, Clone)]
struct Part {
    /// Inertance or compliance.
    size: f64,
    /// How much of it lies along a wall.
    rubbed: f64,
    wall: Option<Layer>,
    /// `2/k`.
    rate: f64,
    /// Force per unit of the host's mean.
    stiff: f64,
}

#[derive(Debug, Clone, Default)]
struct PartState {
    host: f64,
    memory: [f64; BRANCHES],
}

impl PartState {
    /// The flow, and what the walls remember of it, times `by`.
    fn scale(&mut self, by: f64) {
        self.host *= by;
        self.memory.iter_mut().for_each(|m| *m *= by);
    }
}

impl Part {
    fn new(size: f64, rubbed: f64, wall: Option<Layer>, k: f64) -> Part {
        let drag = wall.as_ref().map_or(0.0, |w| rubbed * w.rate(k));
        Part {
            stiff: 2.0 * size / k + drag,
            rate: 2.0 / k,
            size,
            rubbed,
            wall,
        }
    }

    /// The force there would be if the host's mean were zero.
    fn history(&self, s: &PartState) -> f64 {
        let pushed = self.wall.as_ref().map_or(0.0, |w| w.memory(&s.memory));
        -self.rate * self.size * s.host - self.rubbed * pushed
    }

    /// Step under the host's `mean`; the power lost.
    fn advance(&self, s: &mut PartState, mean: f64) -> f64 {
        s.host = 2.0 * mean - s.host;
        let wall = self.wall.as_ref();
        wall.map_or(0.0, |w| self.rubbed * w.advance(&mut s.memory, mean))
    }

    fn energy(&self, s: &PartState) -> f64 {
        let held = self.wall.as_ref().map_or(0.0, |w| w.stored(&s.memory));
        0.5 * (self.size * s.host * s.host + self.rubbed * held)
    }

    /// This mass was `old` a step ago: its flow keeps its momentum. Returns the energy that put in.
    fn replace(&self, old: &Part, s: &mut PartState) -> f64 {
        if self.size == old.size && self.rubbed == old.rubbed {
            return 0.0;
        }
        let before = old.energy(s);
        s.scale(old.size / self.size);
        self.energy(s) - before
    }

    /// The force per unit of host at a complex frequency, as the trapezoidal rule sees it.
    fn at(&self, s: Cx) -> Cx {
        let drag = |w: &Layer| w.drag(s, 2.0 / self.rate) * self.rubbed;
        s * self.size + self.wall.as_ref().map_or(cx(0.0, 0.0), drag)
    }
}

/// One hole's side branch.
#[derive(Debug, Clone)]
struct Side {
    near: Part,
    air: Part,
    /// The far part of the chimney with what a finger over it leaves, and that finger's drag; none under a
    /// finger that is down.
    out: Option<(Part, f64)>,
    /// The air outside. A finger that lands leaves it ringing.
    end: OpenEnd,
    /// Flow into the hole per unit of the bore's mean pressure there.
    gain: f64,
    /// Flow into the hole per unit of `q` in the chimney.
    beyond: f64,
    radius: f64,
}

#[derive(Debug, Clone, Default)]
struct SideState {
    near: PartState,
    air: PartState,
    far: PartState,
    outside: EndState,
}

/// What a side branch asks of a step before the pressures are known.
#[derive(Debug, Clone, Copy, Default)]
struct Asked {
    /// Flow in at zero pressure.
    flow: f64,
    near: f64,
    /// Flow out at zero pressure in the chimney.
    out: f64,
}

impl Side {
    fn new(a: f64, hole: &ToneHole, cover: Cover, between: f64, p: &Params) -> Option<Side> {
        let (b, t) = (hole.radius, hole.height);
        let area = PI * b * b;
        let len = Lengths::part_open(a, hole, cover.open);
        let (mass, spring) = (p.rho0 / area, area / (p.rho0 * p.c0 * p.c0));
        let layer = |thermal: bool| {
            let air = p.walls.as_ref()?.air();
            Some(if thermal {
                Layer::thermal(air, b, p.rho0, p.k)
            } else {
                Layer::viscous(air, b, p.rho0, p.k)
            })
        };
        // The walls rub on the chimney's own length only.
        let chimney = t + len.matching;
        let (mut turning, mut leaving) = (len.inner + chimney / 3.0, 2.0 * chimney / 3.0);
        let shut = cover.open == 0.0;
        if !shut {
            // The circuit brings its own moving air, a bare pipe's, which is too much beside a wall. What
            // a short chimney cannot give back, the air turning in does: the two move as one there.
            leaving += len.radiation - open_end::BRANCHES[0].0 * b;
            turning += cover.open * leaving.min(0.0);
            leaving = leaving.max(0.0);
        }
        if turning <= 0.0 {
            return None;
        }
        let near = Part::new(mass * turning + between, mass * t / 3.0, layer(false), p.k);
        let air = Part::new(spring * chimney, spring * t, layer(true), p.k);
        let end = OpenEnd::new(b, p.c0, p.rho0 * p.c0 / area, p.k);
        let out = (!shut).then(|| {
            let mass_out = mass * leaving + cover.mass;
            let mut far = Part::new(mass_out, 2.0 * mass * t / 3.0, layer(false), p.k);
            far.stiff += cover.drag;
            (far, cover.drag)
        });
        let leaves = |(far, _): &(Part, f64)| 1.0 / (far.stiff + 1.0 / end.gain());
        let beyond = air.stiff + out.as_ref().map_or(0.0, leaves);
        Some(Side {
            gain: 1.0 / (near.stiff + 1.0 / beyond),
            beyond,
            near,
            air,
            out,
            end,
            radius: b,
        })
    }

    fn ask(&self, s: &SideState) -> Asked {
        let end = &self.end;
        let out = self.out.as_ref().map_or(0.0, |(far, _)| {
            let pull = s.outside.memory(end) / end.gain() - far.history(&s.far);
            pull / (far.stiff + 1.0 / end.gain())
        });
        let taken = self.air.history(&s.air) + out;
        let near = self.near.history(&s.near);
        Asked {
            flow: self.gain * (taken / self.beyond - near),
            near,
            out,
        }
    }

    /// Step under the bore's mean pressure. Returns the flow out of the hole and the power lost to its
    /// walls.
    fn advance(&self, s: &mut SideState, asked: Asked, p: f64, radiated: &mut f64) -> (f64, f64) {
        let flow = self.gain * p + asked.flow;
        let held = p - self.near.stiff * flow - asked.near;
        let mut lost = self.near.advance(&mut s.near, flow) + self.air.advance(&mut s.air, held);
        let end = &self.end;
        let Some((far, drag)) = &self.out else {
            // What moved outside when the finger came down rings on alone.
            let mouth = -s.outside.memory(end) / end.gain();
            s.outside.advance(end, mouth, radiated);
            return (0.0, lost);
        };
        let out = held / (far.stiff + 1.0 / end.gain()) + asked.out;
        let mouth = (out - s.outside.memory(end)) / end.gain();
        lost += far.advance(&mut s.far, out) + drag * out * out;
        s.outside.advance(end, mouth, radiated);
        (out, lost)
    }

    fn energy(&self, s: &SideState) -> f64 {
        let far = (self.out.as_ref()).map_or(0.0, |(far, _)| far.energy(&s.far));
        let past = far + s.outside.energy(&self.end);
        self.near.energy(&s.near) + self.air.energy(&s.air) + past
    }

    /// This branch was `old` a step ago. Returns the energy the finger put in.
    fn replace(&self, old: &Side, s: &mut SideState) -> f64 {
        let near = self.near.replace(&old.near, &mut s.near);
        near + match (&old.out, &self.out) {
            (Some((old, _)), Some((new, _))) => new.replace(old, &mut s.far),
            (Some((old, _)), None) => -old.energy(&std::mem::take(&mut s.far)),
            _ => 0.0,
        }
    }

    fn admittance(&self, s: Cx, p: &Params) -> Cx {
        let one = cx(1.0, 0.0);
        let mut past = self.air.at(s);
        if let Some((far, drag)) = &self.out {
            let zh = p.rho0 * p.c0 / (PI * self.radius * self.radius);
            let end = one / open_end::admittance(s * (self.radius / p.c0)) * zh;
            past = past + one / (far.at(s) + end + cx(*drag, 0.0));
        }
        one / (self.near.at(s) + one / past)
    }
}

/// The holes of one bore at one timestep.
#[derive(Debug, Clone)]
pub struct Holes {
    list: Vec<ToneHole>,
    /// What moves over them, and how high over each.
    finger: Option<Finger>,
    heights: Vec<f64>,
    /// Each hole's branch, the node before it, and its share of the way to the next.
    sides: Vec<(Side, usize, f64)>,
    /// The masses beside the bore's segments, each with its segment.
    beside: Vec<(usize, Part)>,
    k: f64,
    /// The nodes the branches touch: the first, and for each its `C/k` with its walls.
    first: usize,
    rate: Vec<f64>,
    /// The tridiagonal system, factored: its pivots, and each row's multiplier of the one before.
    pivot: Vec<f64>,
    below: Vec<f64>,
}

/// The holes' memory.
#[derive(Debug, Clone)]
pub(crate) struct HoleState {
    sides: Vec<SideState>,
    beside: Vec<PartState>,
    lost: f64,
    owed: f64,
    /// Energy the fingers put in.
    worked: f64,
}

impl Holes {
    pub(crate) fn new(p: &Params, list: &[ToneHole]) -> Result<Option<Holes>, HoleError> {
        Holes::under(p, list, None, &[])
    }

    /// The same holes on `p`, which has changed since.
    pub(crate) fn again(&self, p: &Params) -> Result<Option<Holes>, HoleError> {
        Holes::under(p, &self.list, self.finger, &self.heights)
    }

    /// The same holes, each under a finger that can move, up or down as the hole is open or shut.
    pub(crate) fn with_fingers(&self, p: &Params, finger: Finger) -> Result<Holes, HoleError> {
        let good = |x: f64| x > 0.0 && x.is_finite();
        if !(good(finger.rim) && good(finger.lift)) {
            return Err(HoleError::Finger);
        }
        let at = |heights: Vec<f64>| {
            let made = Holes::under(p, &self.list, Some(finger), &heights);
            made.map(|h| h.unwrap_or_else(|| self.clone()))
        };
        // If it can be built with every hole open, it can with any of them part of the way.
        at(vec![finger.lift; self.list.len()])?;
        let up = |h: &ToneHole| if h.open { finger.lift } else { 0.0 };
        at(self.list.iter().map(up).collect())
    }

    /// With the fingers at these heights (m), or `None` if they are there already.
    pub(crate) fn moved(&self, p: &Params, heights: &[f64]) -> Option<Holes> {
        let finger = self.finger.expect("these holes have no fingers that move");
        assert_eq!(heights.len(), self.list.len(), "one height for each hole");
        assert!(
            heights.iter().all(|h| !h.is_nan()),
            "a height is not a number"
        );
        let heights: Vec<f64> = heights.iter().map(|h| h.clamp(0.0, finger.lift)).collect();
        if heights == self.heights {
            return None;
        }
        Holes::under(p, &self.list, Some(finger), &heights).expect("built open before")
    }

    fn under(
        p: &Params,
        list: &[ToneHole],
        finger: Option<Finger>,
        heights: &[f64],
    ) -> Result<Option<Holes>, HoleError> {
        let (mut sides, mut beside) = (Vec::new(), Vec::new());
        let mut reached = p.h;
        for (i, hole) in list.iter().enumerate() {
            let (b, t) = (hole.radius, hole.height);
            if !(b > 0.0 && b.is_finite() && t > 0.0 && t.is_finite()) {
                return Err(HoleError::NonPositive(i));
            }
            let (left, right) = (hole.x - b, hole.x + b);
            if !(left >= p.h && right <= p.l - p.h) {
                return Err(HoleError::OffTheTube(i));
            }
            if left < reached {
                return Err(HoleError::Overlaps(i));
            }
            reached = right;
            let place = hole.x / p.h;
            let node = (place as usize).min(p.n - 2);
            let share = place - node as f64;
            let a = (1.0 - share) * p.r_node[node] + share * p.r_node[node + 1];
            if b > a {
                return Err(HoleError::TooWide(i));
            }
            // What the segment's own air adds on the way in from both nodes, seen from the hole.
            let between = share * (1.0 - share) * p.m[node];
            let cover = Cover::new(hole, finger.zip(heights.get(i).copied()), p);
            let side = Side::new(a, hole, cover, between, p).ok_or(HoleError::TooThin(i))?;
            sides.push((side, node, share));

            let lighter = Lengths::part_open(a, hole, cover.open).series / (2.0 * b);
            for j in (left / p.h) as usize..p.n {
                let (from, to) = (j as f64 * p.h, (j + 1) as f64 * p.h);
                let covered = to.min(right) - from.max(left);
                if covered <= 0.0 {
                    break;
                }
                let f = lighter * covered / p.h;
                let mass = p.m[j] * (1.0 - f) / f;
                // Rubbed as the segment is: a loop of the two with no drag in one would let a steady flow
                // settle there.
                let wall = p.walls.as_ref().map(|w| w.segment(j).clone());
                beside.push((j, Part::new(mass, mass, wall, p.k)));
            }
        }
        if list.is_empty() {
            return Ok(None);
        }
        let touched = || (sides.iter().map(|s| s.1)).chain(beside.iter().map(|b| b.0));
        let first = touched().min().unwrap_or(0);
        let last = touched().max().unwrap_or(0) + 1;
        let gain = |l: usize| p.walls.as_ref().map_or(1.0, |w| w.node_gain(l));
        let rate: Vec<f64> = (first..=last).map(|l| p.c[l] / p.k * gain(l)).collect();

        let mut pivot: Vec<f64> = rate.iter().map(|r| 2.0 * r).collect();
        let mut below = vec![0.0; pivot.len()];
        let mut hang = |node: usize, w: (f64, f64), g: f64| {
            let i = node - first;
            pivot[i] += g * w.0 * w.0;
            pivot[i + 1] += g * w.1 * w.1;
            below[i + 1] += g * w.0 * w.1;
        };
        for (side, node, share) in &sides {
            hang(*node, (1.0 - share, *share), side.gain);
        }
        for (j, mass) in &beside {
            hang(*j, (1.0, -1.0), 1.0 / mass.stiff);
        }
        for i in 1..pivot.len() {
            let off = below[i];
            below[i] = off / pivot[i - 1];
            pivot[i] -= below[i] * off;
        }
        Ok(Some(Holes {
            list: list.to_vec(),
            finger,
            heights: heights.to_vec(),
            sides,
            beside,
            k: p.k,
            first,
            rate,
            pivot,
            below,
        }))
    }

    /// The holes as given, before any finger moved.
    pub fn list(&self) -> &[ToneHole] {
        &self.list
    }

    /// Each branch at a complex frequency `s`, as the trapezoidal rule sees it: the node before it, what
    /// it weighs that node and the next by, and its admittance.
    pub(crate) fn admittances(&self, s: Cx, p: &Params) -> Vec<(usize, (f64, f64), Cx)> {
        let sides = (self.sides.iter())
            .map(|(side, node, share)| (*node, (1.0 - share, *share), side.admittance(s, p)));
        let beside =
            (self.beside.iter()).map(|(j, mass)| (*j, (1.0, -1.0), cx(1.0, 0.0) / mass.at(s)));
        sides.chain(beside).collect()
    }
}

impl HoleState {
    pub(crate) fn at_rest(h: &Holes) -> HoleState {
        HoleState {
            sides: vec![SideState::default(); h.sides.len()],
            beside: vec![PartState::default(); h.beside.len()],
            lost: 0.0,
            owed: 0.0,
            worked: 0.0,
        }
    }

    /// The fingers moved since the last step: the holes were `old` and are `new`.
    pub(crate) fn replace(&mut self, old: &Holes, new: &Holes) {
        let sides = new.sides.iter().zip(&old.sides).zip(&mut self.sides);
        let beside = new.beside.iter().zip(&old.beside).zip(&mut self.beside);
        self.worked += sides.map(|((n, o), s)| n.0.replace(&o.0, s)).sum::<f64>()
            + beside.map(|((n, o), s)| n.1.replace(&o.1, s)).sum::<f64>();
    }

    /// Energy the fingers put into the air by moving, so far (J).
    pub(crate) fn worked(&self) -> f64 {
        self.worked
    }

    /// Solve the holes with the nodes they touch. On entry `p_next` is the step the bore would take
    /// without them. Returns the flow out of all of them, and adds what radiated to `radiated`.
    pub(crate) fn step(
        &mut self,
        h: &Holes,
        p_old: &[f64],
        p_next: &mut [f64],
        radiated: &mut f64,
    ) -> f64 {
        let count = h.pivot.len();
        // The unknown is each node's mean over the step.
        let mut mean: Vec<f64> = (h.first..h.first + count)
            .zip(&h.rate)
            .map(|(l, r)| r * (p_next[l] + p_old[l]))
            .collect();
        let asked: Vec<Asked> = (h.sides.iter().zip(&self.sides))
            .map(|((side, _, _), s)| side.ask(s))
            .collect();
        for ((_, node, share), a) in h.sides.iter().zip(&asked) {
            mean[node - h.first] -= (1.0 - share) * a.flow;
            mean[node - h.first + 1] -= share * a.flow;
        }
        for ((j, mass), s) in h.beside.iter().zip(&self.beside) {
            let flow = -mass.history(s) / mass.stiff;
            mean[j - h.first] -= flow;
            mean[j - h.first + 1] += flow;
        }
        for i in 1..count {
            mean[i] -= h.below[i] * mean[i - 1];
        }
        mean[count - 1] /= h.pivot[count - 1];
        for i in (1..count).rev() {
            mean[i - 1] = mean[i - 1] / h.pivot[i - 1] - h.below[i] * mean[i];
        }

        let (mut out, mut lost) = (0.0, 0.0);
        for (((side, node, share), a), s) in h.sides.iter().zip(asked).zip(&mut self.sides) {
            let i = node - h.first;
            let p = (1.0 - share) * mean[i] + share * mean[i + 1];
            let (flow, heat) = side.advance(s, a, p, radiated);
            out += flow;
            lost += heat;
        }
        for ((j, mass), s) in h.beside.iter().zip(&mut self.beside) {
            let i = j - h.first;
            let push = mean[i] - mean[i + 1] - mass.history(s);
            lost += mass.advance(s, push / mass.stiff);
        }
        for (i, m) in mean.iter().enumerate() {
            p_next[h.first + i] = 2.0 * m - p_old[h.first + i];
        }
        self.book(h.k * lost);
        out
    }

    /// Add to the loss, keeping what rounding would drop.
    fn book(&mut self, loss: f64) {
        let sum = self.lost + loss;
        self.owed += if self.lost >= loss {
            (self.lost - sum) + loss
        } else {
            (loss - sum) + self.lost
        };
        self.lost = sum;
    }

    /// Energy lost to the walls of the chimneys, and of the masses beside the bore's, so far (J).
    pub(crate) fn lost(&self) -> f64 {
        self.lost + self.owed
    }

    /// Energy held in the holes and by the masses beside the bore's (J).
    pub(crate) fn energy(&self, h: &Holes) -> f64 {
        let sides = h.sides.iter().zip(&self.sides);
        let beside = h.beside.iter().zip(&self.beside);
        sides.map(|((side, _, _), s)| side.energy(s)).sum::<f64>()
            + beside.map(|((_, m), s)| m.energy(s)).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wall_loss::AIR;

    /// A mass that grows along its whole wall slows, and the layer on that wall slows with it: its energy
    /// falls as its flow does, and the wall's pull on each kilogram as well.
    #[test]
    fn a_mass_that_changes_takes_its_walls_along() {
        let k = 1.3e-5;
        let part = |size: f64| Part::new(size, size, Some(Layer::viscous(AIR, 3e-3, 1.1, k)), k);
        let (old, new) = (part(210.0), part(777.0));
        let mut s = PartState::default();
        for mean in [2e-5, 7e-5, 3e-5, -1e-5] {
            old.advance(&mut s, mean);
        }
        let (energy, pull) = (old.energy(&s), old.history(&s) / old.size);
        let work = new.replace(&old, &mut s);
        let slower = 210.0 / 777.0;
        assert!((new.energy(&s) / energy / slower - 1.0).abs() < 1e-14);
        assert!((work / energy / (slower - 1.0) - 1.0).abs() < 1e-14);
        assert!((new.history(&s) / new.size / pull / slower - 1.0).abs() < 1e-14);
    }
}
