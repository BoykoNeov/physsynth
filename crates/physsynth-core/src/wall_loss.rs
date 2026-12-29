//! Wall losses for the bore — viscosity and heat, as a finite set of passive branches.
//!
//! Air rubbing along a tube loses energy to the wall in two boundary layers: a viscous one, which
//! acts on the flow, and a thermal one, which acts on the pressure. Both layers thin as
//! `1/sqrt(omega)`, so the loss grows as `sqrt(omega)` and high partials die first; both also carry
//! an equal reactance, which pulls every partial flat. The exact narrow-tube theory (Kirchhoff;
//! Zwikker & Kosten) writes each layer as an **infinite sum of positive first-order relaxations**,
//!
//! ```text
//! Z(w) = jwM [ 1 + 8 beta/(jw) + sum_i w_i / (s_i + jw/beta) ],          beta   = nu / a^2
//! Y(w) = jwC [ 1 + (gamma - 1) sum_i w_i / (s_i + jw/beta_t) ],          beta_t = beta / Pr
//! ```
//!
//! and [`VISCOUS`] and [`THERMAL`] are 14-term replacements for the two sums. They are functions of
//! the dimensionless `omega / beta` alone, so one table serves every radius and gas. Positive `w`
//! and `s` make every term an ordinary resistor with an ordinary inductor or capacitor, so the wall
//! is passive term by term, whatever the fit's accuracy. `docs/dev/wind-loss-plan.md` has the
//! derivation, the scheme and the measurements.
//!
//! **Validity.** The kernels are fitted over `0.1 <= omega a^2/nu <= 1e7` (worst error 5.9e-4 and
//! 1.0e-3); a 20 mm tube at 20 kHz sits at 3.4e6. Below the range both sums are already constant.
//!
//! **Memory starts empty**: a bore set to a pressure bump begins as if the air had just been
//! compressed, before any heat reached the wall.

use crate::bore::Params;
use crate::complex::{cx, Cx};

/// Branches in each table.
pub const BRANCHES: usize = 14;

/// `(w, s)` for the viscous kernel, `sum 4/(j_{2,n}^2 + jx)`. From the analysis crate's
/// `wall_loss_fit` example, sorted slowest first.
pub const VISCOUS: [(f64, f64); BRANCHES] = [
    (4.095204724688727, 26.539543962795037),
    (5.5367539610674585, 79.7046003615257),
    (9.554280992548925, 218.22286510481436),
    (16.445285714519343, 615.2699561423524),
    (28.00086573402879, 1755.271570878742),
    (47.541592600394324, 5028.056706070874),
    (80.6621839229964, 14430.196016563099),
    (136.8312630517217, 41456.34389291271),
    (232.11697789411966, 119173.71161031694),
    (393.9743258725748, 342786.23158922134),
    (671.6046080504007, 987953.3063928642),
    (1182.8922956830163, 2887064.2509360993),
    (2623.342539414311, 9382042.970914526),
    (21767.948507917376, 77445707.02663037),
];

/// `(w, s)` for the thermal kernel, `sum 4/(j_{0,n}^2 + jx)`.
pub const THERMAL: [(f64, f64); BRANCHES] = [
    (4.010213811297327, 5.789469436681574),
    (4.469345703220913, 31.74167057806026),
    (6.995302025368332, 99.03598566158125),
    (12.315417381336566, 300.27726491632274),
    (21.65137686013235, 919.6132786660751),
    (37.990749612773115, 2824.70034310226),
    (66.63938670777596, 8683.84622682185),
    (116.88816943528234, 26705.860355274173),
    (205.0343054469699, 82146.20588651428),
    (359.7732781135233, 252739.39577478473),
    (633.1295630516748, 778583.8491951821),
    (1142.1717143457658, 2423601.5329411016),
    (2518.8005898414367, 8261289.719430611),
    (20462.216668140587, 68745810.4464613),
];

/// The gas properties the walls need, beyond the bore's own density and sound speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WallAir {
    /// Shear viscosity (Pa s).
    pub mu: f64,
    /// Prandtl number: how much thicker the viscous layer is than the thermal one, squared.
    pub prandtl: f64,
    /// Ratio of specific heats.
    pub gamma: f64,
}

/// Dry air near 20 C.
pub const AIR: WallAir = WallAir {
    mu: 1.81e-5,
    prandtl: 0.71,
    gamma: 1.4,
};

/// Why a wall was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum WallError {
    /// `mu` or `Pr` was not positive and finite.
    NonPositive,
    /// `gamma` was not above 1.
    BadGamma,
    /// The bore already carries the flat placeholder loss.
    SigmaToo,
}

impl std::fmt::Display for WallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WallError::NonPositive => write!(f, "wall loss: mu and prandtl must be positive."),
            WallError::BadGamma => {
                write!(f, "wall loss: gamma (specific heats) must be above 1.")
            }
            WallError::SigmaToo => write!(
                f,
                "wall loss: sigma is the flat placeholder these walls replace; set sigma = 0."
            ),
        }
    }
}

impl std::error::Error for WallError {}

/// One relaxation, discretised by the trapezoidal rule at the bore's timestep.
#[derive(Debug, Clone, Copy)]
struct Branch {
    /// `theta = k rate / 2`.
    theta: f64,
    /// Loss conductance per unit of the host element, `w beta` (1/s).
    r: f64,
    /// Energy the memory holds per unit of the host element, `w / s`.
    store: f64,
}

impl Branch {
    /// The branch's mean over the step, given its old value and the host's mean.
    fn mean(&self, old: f64, host: f64) -> f64 {
        (old + self.theta * host) / (1.0 + self.theta)
    }
    /// What the branch adds to the host's drag, once its own update is eliminated.
    fn gain(&self) -> f64 {
        self.r / (1.0 + self.theta)
    }
}

/// One set of branches with what does not relax: the walls of a segment, or of a node.
#[derive(Debug, Clone)]
pub(crate) struct Layer {
    /// Poiseuille's steady drag, `8 beta` (1/s); none on a node.
    steady: f64,
    branches: [Branch; BRANCHES],
    /// Half the summed drag over a step.
    half: f64,
}

impl Layer {
    /// The viscous layer of a tube of radius `a`.
    pub(crate) fn viscous(air: WallAir, a: f64, rho0: f64, k: f64) -> Layer {
        let beta = air.mu / (rho0 * a * a);
        Layer::new(&VISCOUS, beta, 1.0, 8.0 * beta, k)
    }

    /// The thermal layer of a tube of radius `a`.
    pub(crate) fn thermal(air: WallAir, a: f64, rho0: f64, k: f64) -> Layer {
        let beta = air.mu / (rho0 * a * a);
        Layer::new(&THERMAL, beta / air.prandtl, air.gamma - 1.0, 0.0, k)
    }

    /// Twice `half` over the step: the drag per unit of the host's mean.
    pub(crate) fn rate(&self, k: f64) -> f64 {
        2.0 * self.half / k
    }

    /// What the memories push back with.
    pub(crate) fn memory(&self, q: &[f64; BRANCHES]) -> f64 {
        self.branches
            .iter()
            .zip(q)
            .map(|(b, &q)| b.gain() * q)
            .sum()
    }

    /// Advance the memories under the host's mean; the power lost per unit of host.
    pub(crate) fn advance(&self, q: &mut [f64; BRANCHES], host: f64) -> f64 {
        self.steady * host * host + relax(&self.branches, q, host)
    }

    /// Twice the energy the memories hold, per unit of host.
    pub(crate) fn stored(&self, q: &[f64; BRANCHES]) -> f64 {
        stored(&self.branches, q)
    }

    /// The drag at a complex frequency, as the trapezoidal rule at step `k` sees it.
    pub(crate) fn drag(&self, s: Cx, k: f64) -> Cx {
        let relaxing = self.branches.iter().fold(cx(0.0, 0.0), |acc, b| {
            acc + s * b.r / (s + cx(2.0 * b.theta / k, 0.0))
        });
        cx(self.steady, 0.0) + relaxing
    }

    fn new(table: &[(f64, f64); BRANCHES], beta: f64, scale: f64, steady: f64, k: f64) -> Layer {
        let branches = table.map(|(w, s)| Branch {
            theta: 0.5 * k * s * beta,
            r: scale * w * beta,
            store: scale * w / s,
        });
        let total = branches.iter().map(Branch::gain).sum::<f64>();
        Layer {
            steady,
            half: 0.5 * k * (steady + total),
            branches,
        }
    }
}

/// The walls of one tube at one timestep.
#[derive(Debug, Clone)]
pub struct Walls {
    air: WallAir,
    k: f64,
    /// One per segment, or a single one for all of a cylinder's.
    flow: Vec<Layer>,
    /// One per node, or a single one for all of a cylinder's.
    heat: Vec<Layer>,
}

/// The layer at place `i`.
#[inline]
fn at(layers: &[Layer], i: usize) -> &Layer {
    &layers[if layers.len() == 1 { 0 } else { i }]
}

impl Walls {
    /// The walls of a tube with these radii at its nodes, holding air of density `rho0`, stepped at
    /// `k`. A segment's radius is the geometric mean of its two nodes', as its area is.
    pub(crate) fn new(air: WallAir, radii: &[f64], rho0: f64, k: f64) -> Result<Walls, WallError> {
        let positive = |v: f64| v > 0.0 && v.is_finite();
        if !positive(air.mu) || !positive(air.prandtl) {
            return Err(WallError::NonPositive);
        }
        if !(air.gamma > 1.0 && air.gamma.is_finite()) {
            return Err(WallError::BadGamma);
        }
        let viscous = |a: f64| Layer::viscous(air, a, rho0, k);
        let thermal = |a: f64| Layer::thermal(air, a, rho0, k);
        let (flow, heat) = if radii.iter().all(|&r| r == radii[0]) {
            (vec![viscous(radii[0])], vec![thermal(radii[0])])
        } else {
            let segments = radii.windows(2).map(|r| viscous((r[0] * r[1]).sqrt()));
            let nodes = radii.iter().map(|&r| thermal(r));
            (segments.collect(), nodes.collect())
        };
        Ok(Walls { air, k, flow, heat })
    }

    /// The gas these walls were built for.
    pub fn air(&self) -> WallAir {
        self.air
    }

    /// What the walls add to segment `j`'s inertia and to node `j`'s compliance, per unit of each, at
    /// a complex frequency `s` (1/s) as the trapezoidal rule sees it.
    pub(crate) fn drag(&self, s: Cx, j: usize) -> (Cx, Cx) {
        (at(&self.flow, j).drag(s, self.k), self.node_drag(s, j))
    }

    /// Node `l`'s half of [`Self::drag`], which the last node has and no segment shares.
    pub(crate) fn node_drag(&self, s: Cx, l: usize) -> Cx {
        at(&self.heat, l).drag(s, self.k)
    }

    /// The viscous layer of segment `j`.
    pub(crate) fn segment(&self, j: usize) -> &Layer {
        at(&self.flow, j)
    }

    /// `1 + B`: how much stiffer the thermal layer makes node `l`'s own update.
    ///
    /// A volume flow injected into a node moves its new pressure by `(k / C) / node_gain`, which is
    /// what the bell's drain and the reed's flow both need to know.
    pub fn node_gain(&self, l: usize) -> f64 {
        1.0 + at(&self.heat, l).half
    }
}

/// The memory of every wall branch, and the running total of what the walls took.
#[derive(Debug, Clone)]
pub(crate) struct WallState {
    flow: Vec<[f64; BRANCHES]>,
    heat: Vec<[f64; BRANCHES]>,
    /// Energy lost to the walls so far (J), and what rounding has kept back from it.
    lost: f64,
    owed: f64,
}

impl WallState {
    pub(crate) fn at_rest(params: &Params) -> WallState {
        WallState {
            flow: vec![[0.0; BRANCHES]; params.n],
            heat: vec![[0.0; BRANCHES]; params.nodes()],
            lost: 0.0,
            owed: 0.0,
        }
    }

    /// Energy lost to the walls so far (J).
    pub(crate) fn lost(&self) -> f64 {
        self.lost + self.owed
    }

    /// Book one sub-step's loss. Compensated: a long render adds hundreds of thousands of small
    /// losses to a large total, and plain addition drifted past `1e-10` of it.
    fn book(&mut self, loss: f64) {
        let sum = self.lost + loss;
        self.owed += if self.lost >= loss {
            (self.lost - sum) + loss
        } else {
            (loss - sum) + self.lost
        };
        self.lost = sum;
    }

    /// The force-free pressure step with the thermal layer: on entry `p_next` is the plain
    /// adiabatic step `p - (k/C) div U`; on exit it has the layer's flow solved in.
    ///
    /// The memories are *not* advanced here — a reed or a bell may still move a node — but in
    /// [`Self::commit_heat`], from the pressure the step ends with.
    pub(crate) fn pressure(&self, w: &Walls, p: &[f64], p_next: &mut [f64]) {
        for (l, ((next, &old), heat)) in p_next.iter_mut().zip(p).zip(&self.heat).enumerate() {
            let wall = at(&w.heat, l);
            let pairs = wall.branches.iter().zip(heat);
            let memory: f64 = pairs.map(|(b, &q)| b.gain() * q).sum();
            *next = (*next - wall.half * old + w.k * memory) / (1.0 + wall.half);
        }
    }

    /// Advance the thermal memories to the committed pressure and book the heat lost.
    pub(crate) fn commit_heat(&mut self, w: &Walls, p: &[f64], p_next: &[f64], params: &Params) {
        let mut lost = 0.0;
        for (l, heat) in self.heat.iter_mut().enumerate() {
            let mean = 0.5 * (p_next[l] + p[l]);
            lost += w.k * params.c[l] * relax(&at(&w.heat, l).branches, heat, mean);
        }
        self.book(lost);
    }

    /// One momentum step with the viscous layer, advancing its memories and booking the loss.
    pub(crate) fn momentum(
        &mut self,
        w: &Walls,
        p: &[f64],
        u_prev: &[f64],
        out: &mut [f64],
        params: &Params,
    ) {
        let mut lost = 0.0;
        for (j, flow) in self.flow.iter_mut().enumerate() {
            let wall = at(&w.flow, j);
            let pairs = wall.branches.iter().zip(&*flow);
            let memory: f64 = pairs.map(|(b, &q)| b.gain() * q).sum();
            let push = params.u_pref[j] * (p[j + 1] - p[j]);
            out[j] = ((1.0 - wall.half) * u_prev[j] - push + w.k * memory) / (1.0 + wall.half);
            let mean = 0.5 * (out[j] + u_prev[j]);
            let drag = wall.steady * mean * mean + relax(&wall.branches, flow, mean);
            lost += w.k * params.m[j] * drag;
        }
        self.book(lost);
    }

    /// Energy stored in the air column and in the walls' memories (J).
    ///
    /// The kinetic term is the bore's cross-time product with the loss taken back out,
    /// `U (U + (k/M) dp)`: the spelling whose change per step is exactly minus a sum of squares. With
    /// no loss it *is* the cross-time product. See the plan's §2.
    pub(crate) fn energy(&self, w: &Walls, p: &[f64], u: &[f64], params: &Params) -> f64 {
        let mut e = 0.0;
        for (l, ((&c, &pl), heat)) in params.c.iter().zip(p).zip(&self.heat).enumerate() {
            e += c * (pl * pl + stored(&at(&w.heat, l).branches, heat));
        }
        for (j, flow) in self.flow.iter().enumerate() {
            let free = u[j] + params.u_pref[j] * (p[j + 1] - p[j]);
            e += params.m[j] * (u[j] * free + stored(&at(&w.flow, j).branches, flow));
        }
        0.5 * e
    }
}

/// Advance one set of memories under the host's mean; returns the power lost per unit of host.
fn relax(branches: &[Branch; BRANCHES], memory: &mut [f64; BRANCHES], host: f64) -> f64 {
    let mut lost = 0.0;
    for (b, q) in branches.iter().zip(memory) {
        let mean = b.mean(*q, host);
        *q = 2.0 * mean - *q;
        lost += b.r * (host - mean) * (host - mean);
    }
    lost
}

/// Twice the energy one set of memories holds, per unit of host.
fn stored(branches: &[Branch; BRANCHES], memory: &[f64; BRANCHES]) -> f64 {
    branches
        .iter()
        .zip(memory)
        .map(|(b, &q)| b.store * q * q)
        .sum()
}
