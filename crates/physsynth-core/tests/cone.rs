//! The bore with a shape (`docs/dev/cone-bore-plan.md`): cones and flares against exact theory, stable
//! to `lambda = 1` whatever the shape, their books closed with walls and real open ends.
//!
//! The ruler is `physsynth_analysis::horn`: closed forms without losses, and with them an integration
//! of Kirchhoff's narrow-tube equations that never sees the core's areas or branch tables.

use physsynth_analysis::horn;
use physsynth_analysis::tube::{self, cx, Cx};
use physsynth_core::bore::{Bore, End, ParamError, Params};
use physsynth_core::open_end::{BRANCHES, CONDUCTANCE};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::wall_loss::{WallAir, AIR, THERMAL, VISCOUS};
use physsynth_core::wind_tuning::{tube_resonance, RealTube, Shape, CONE_RATIO};
use std::f64::consts::PI;

/// A gas unlike air in every number.
const GAS: WallAir = WallAir {
    mu: 3.1e-5,
    prandtl: 0.52,
    gamma: 1.66,
};
const CLOSED_OPEN: (End, End) = (End::Closed, End::Open);

#[derive(Clone)]
struct Rig {
    l: f64,
    lam: f64,
    radii: Vec<f64>,
    ends: (End, End),
    r_bell: f64,
    rho0: f64,
    c0: f64,
    walls: Option<WallAir>,
}

impl Rig {
    fn new(l: f64, n: usize, radius: impl Fn(f64) -> f64) -> Rig {
        let radii = (0..=n).map(|i| radius(l * i as f64 / n as f64)).collect();
        Rig {
            l,
            lam: 1.0,
            radii,
            ends: CLOSED_OPEN,
            r_bell: 0.0,
            rho0: 1.2041,
            c0: 343.0,
            walls: None,
        }
    }
    fn n(&self) -> usize {
        self.radii.len() - 1
    }
    fn fs(&self) -> f64 {
        self.c0 * self.n() as f64 / (self.lam * self.l)
    }
    fn params(&self) -> Params {
        let p = Params::tapered(
            self.l,
            self.fs(),
            &self.radii,
            Some(self.ends),
            0.0,
            self.r_bell,
            self.rho0,
            self.c0,
        )
        .unwrap();
        match self.walls {
            Some(air) => p.with_walls(air).unwrap(),
            None => p,
        }
    }
}

fn bump(p: &Params) -> Vec<f64> {
    let (c, w) = (0.3 * p.l, 0.06 * p.l);
    p.grid()
        .iter()
        .map(|x| (-((x - c) / w).powi(2) / 2.0).exp())
        .collect()
}

fn started(p: Params) -> Bore {
    let p0 = bump(&p);
    let u0 = vec![0.0; p.n];
    let mut b = Bore::new(p);
    b.set_state(&p0, &u0);
    b
}

#[test]
fn equal_radii_are_the_cylinder_bit_for_bit() {
    // Off every default, and a radius and a step that are no power of two.
    let mut rig = Rig::new(0.37, 23, |_| 0.0037);
    (rig.lam, rig.rho0, rig.c0, rig.r_bell) = (0.83, 0.71, 402.0, 7.0e4);
    for ends in [
        (End::Closed, End::Unflanged),
        (End::Unflanged, End::Radiating),
    ] {
        for walls in [None, Some(GAS)] {
            (rig.ends, rig.walls) = (ends, walls);
            let mut plain = Params::new(
                rig.l,
                rig.fs(),
                rig.n(),
                0.0037,
                Some(ends),
                0.0,
                rig.r_bell,
                rig.rho0,
                rig.c0,
            )
            .unwrap();
            if let Some(air) = walls {
                plain = plain.with_walls(air).unwrap();
            }
            let shaped = rig.params();
            assert!(shaped.is_cylinder());
            assert_eq!(
                (&plain.c, &plain.m, &plain.w),
                (&shaped.c, &shaped.m, &shaped.w)
            );
            let (mut a, mut b) = (started(plain), started(shaped));
            for _ in 0..500 {
                a.step(None);
                b.step(None);
            }
            assert_eq!(a.p(), b.p());
            assert_eq!(a.energy(), b.energy());
            assert_eq!(a.wall_loss(), b.wall_loss());
        }
    }
}

/// A pulse running up a cone keeps its shape exactly, falling as one over the radius.
#[test]
fn a_cone_carries_a_wave_without_error_at_lambda_one() {
    let n = 200;
    let rig = Rig::new(0.9, n, |x| 0.002 + 0.03 * x);
    let p = rig.params();
    // `psi = r p`, lopsided and with content up to the grid's own limit. It sums to zero, or the air
    // it leaves flowing behind it would push on the closed end.
    let psi = |i: i64| match i {
        20 => 1.0,
        21 => -0.4,
        22 => -0.8,
        25 => 0.2,
        _ => 0.0,
    };
    let at = |l: usize, step: i64| psi(l as i64 - step) / rig.radii[l];
    let p0: Vec<f64> = (0..=n).map(|l| at(l, 0)).collect();
    // The flow half a step earlier is what the pulse, coming from the left for ever, has pushed.
    let u0: Vec<f64> = (0..n)
        .map(|j| {
            let past = (1..60).map(|t| at(j + 1, -t) - at(j, -t));
            -p.u_pref[j] * past.sum::<f64>()
        })
        .collect();
    let mut b = Bore::new(p);
    b.set_state(&p0, &u0);
    for step in 1..=150 {
        b.step(None);
        let worst = (0..=n)
            .map(|l| ((b.p()[l] - at(l, step)) * rig.radii[l]).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-11, "step {step}: {worst:e}");
    }
}

/// A shape nobody would build: neighbouring radii up to 3 times apart.
fn jagged(i: usize) -> f64 {
    0.004 + 0.008 * ((i * i * 7 + 3 * i) % 11) as f64 / 10.0
}

#[test]
fn every_shape_conserves_its_energy_up_to_lambda_one() {
    let l = 0.6;
    let mut rigs = vec![
        ("near a point", Rig::new(l, 32, |x| 0.0002 + 0.03 * x)),
        ("closing", Rig::new(l, 50, |x| 0.02 - 0.03 * x)),
        ("flare", Rig::new(l, 64, |x| 0.006 * (4.0 * x).exp())),
        ("jagged", Rig::new(l, 40, |_| 0.0)),
    ];
    rigs[3].1.radii = (0..=40).map(jagged).collect();
    let ends = [
        CLOSED_OPEN,
        (End::Open, End::Closed),
        (End::Open, End::Open),
        (End::Closed, End::Radiating),
        (End::Radiating, End::Closed),
        (End::Unflanged, End::Closed),
        (End::Unflanged, End::Unflanged),
    ];
    for (name, rig) in &rigs {
        for ends in ends {
            for (lam, walls) in [(1.0, None), (0.7, None), (1.0, Some(GAS)), (0.7, Some(AIR))] {
                let rig = Rig {
                    ends,
                    lam,
                    walls,
                    r_bell: 3.0e5,
                    rho0: 0.9,
                    c0: 380.0,
                    ..rig.clone()
                };
                let mut b = started(rig.params());
                // The start-up half step has already lost a little to the walls.
                let e0 = b.energy() + b.wall_loss();
                let (mut worst, mut last) = (0.0f64, e0);
                for _ in 0..6000 {
                    b.step(None);
                    let e = b.energy();
                    assert!(b.acoustic_energy() > -1e-13 * e0, "{name} {ends:?}");
                    assert!(walls.is_none() || e <= last + 1e-13 * e0, "{name}: gained");
                    worst = worst.max(((e + b.wall_loss()) / e0 - 1.0).abs());
                    last = e;
                }
                assert!(worst < 1e-10, "{name} {ends:?} {lam} {walls:?}: {worst:e}");
                if walls.is_some() {
                    assert!(b.wall_loss() > 0.01 * e0);
                }
            }
        }
    }
}

type Profile = (Box<dyn Fn(f64) -> f64>, Box<dyn Fn(usize) -> f64>);

/// The partials of each shape with a closed form, in cents off it, and their convergence.
#[test]
fn the_partials_are_the_exact_ones_and_close_in_at_second_order() {
    let (l, c0) = (0.6, 351.0);
    let shapes: [Profile; 4] = [
        (
            Box::new(|x| 0.006 + 0.03 * x),
            Box::new(move |m| horn::cone(l, 0.006, 0.024, c0, m)),
        ),
        (
            Box::new(|x| 0.02 - 0.02 * x),
            Box::new(move |m| horn::cone(l, 0.02, 0.008, c0, m)),
        ),
        (
            Box::new(|x: f64| 0.006 * (3.0 * x).exp()),
            Box::new(move |m| horn::exponential(l, 3.0, c0, m)),
        ),
        (
            Box::new(|x: f64| 0.006 * (3.0 * x).cosh()),
            Box::new(move |m| horn::catenoidal(l, 3.0, c0, m)),
        ),
    ];
    for (i, (radius, exact)) in shapes.iter().enumerate() {
        for m in [1, 2, 3, 6] {
            let miss = |n: usize| {
                let rig = Rig {
                    c0,
                    ..Rig::new(l, n, radius)
                };
                let (f, t60) = tube_resonance(&rig.params(), m).unwrap();
                assert!(t60 > 1e6, "a lossless tube rang down in {t60} s");
                1200.0 * (f / exact(m)).log2()
            };
            let (coarse, fine) = (miss(64), miss(128));
            println!("shape {i} partial {m}: {coarse:+.4} c, {fine:+.4} c");
            assert!(coarse.abs() < 0.15);
            assert!((3.8..4.2).contains(&(coarse / fine)), "{coarse} {fine}");
        }
    }
}

/// The scheme's equations written out again: what is left over at the far end, and the pressure there,
/// from the pressure and flow the closed end starts with, at a complex frequency `s`.
fn marched(rig: &Rig, s: Cx, mut pressure: Cx, mut flow: Cx) -> (Cx, Cx) {
    let (k, walls) = (1.0 / rig.fs(), rig.walls.unwrap());
    let one = cx(1.0, 0.0);
    let zeta = (s * -k).exp();
    let (d, mean) = ((one - zeta) * (1.0 / k), (one + zeta) * 0.5);
    let warped = d / mean;
    let table = |t: &[(f64, f64)], beta: f64| {
        t.iter().fold(cx(0.0, 0.0), |a, &(w, r)| {
            a + warped * w / (cx(r, 0.0) + warped * (1.0 / beta))
        })
    };
    let beta = |a: f64| walls.mu / (rig.rho0 * a * a);
    let heat = |l: usize| table(&THERMAL, beta(rig.radii[l]) / walls.prandtl) * (walls.gamma - 1.0);
    let drag = |j: usize| {
        let b = beta((rig.radii[j] * rig.radii[j + 1]).sqrt());
        cx(8.0 * b, 0.0) + table(&VISCOUS, b)
    };
    let stiff = rig.rho0 * rig.c0 * rig.c0;
    let h = rig.l / rig.n() as f64;
    let area = |a: f64, b: f64| PI * a * b;
    let volume = |l: usize| {
        let r = &rig.radii;
        let near = |i: usize| area(r[l], r[l]) + area(r[l], r[i]);
        let left = if l > 0 { near(l - 1) } else { 0.0 };
        let right = if l < rig.n() { near(l + 1) } else { 0.0 };
        0.25 * h * (left + right)
    };
    let tail = rig.radii[rig.n()];
    let y = if rig.ends.1 == End::Radiating {
        cx(1.0 / rig.r_bell, 0.0)
    } else {
        let x = warped * (tail / rig.c0);
        let circuit = BRANCHES.iter().fold(cx(CONDUCTANCE, 0.0), |y, &(l, r, k)| {
            y + one / (x * l + cx(r, 0.0) + cx(k, 0.0) / x)
        });
        circuit * (area(tail, tail) / (rig.rho0 * rig.c0))
    };
    for j in 0..rig.n() {
        flow = flow - (d + mean * heat(j)) * pressure * (volume(j) / stiff) / zeta;
        let push = rig.rho0 * h / area(rig.radii[j], rig.radii[j + 1]);
        pressure = pressure - (d + mean * drag(j)) * flow * push;
    }
    let n = rig.n();
    let node = (d + mean * heat(n)) * (volume(n) / stiff) + mean * y;
    (flow - node * pressure / zeta, pressure)
}

/// The scheme answers a kick at the closed end, at a complex frequency, as its own equations marched
/// node by node say: every radius in its place, in the areas, both wall layers and the end.
#[test]
fn a_shaped_tube_with_walls_and_a_real_end_answers_as_its_equations_say() {
    let mut rig = Rig::new(0.41, 24, |x| 0.0021 + 0.02 * x + 0.05 * x * x);
    (rig.lam, rig.rho0, rig.c0) = (0.8, 0.71, 402.0);
    for (ends, walls) in [
        ((End::Closed, End::Unflanged), GAS),
        ((End::Closed, End::Unflanged), AIR),
        ((End::Closed, End::Radiating), GAS),
    ] {
        (rig.ends, rig.r_bell, rig.walls) = (ends, 9.0e5, Some(walls));
        let p = rig.params();
        for f in [0.0, 170.0, 900.0, 5200.0] {
            let s = cx(80.0, 2.0 * PI * f);
            let mut b = Bore::new(p.clone());
            b.step(Some(&mut |p_next: &mut [f64]| p_next[0] += 1.0));
            let (mut first, mut last) = (cx(0.0, 0.0), cx(0.0, 0.0));
            for n in 0..(45.0 / (s.re * p.k)) as usize {
                let z = (s * (-(n as f64) * p.k)).exp();
                (first, last) = (first + z * b.p()[0], last + z * b.p()[p.n]);
                b.step(None);
            }

            let (one, none) = (cx(1.0, 0.0), cx(0.0, 0.0));
            let zeta = (s * -p.k).exp();
            let (r0, r1) = (rig.radii[0], rig.radii[1]);
            let volume = 0.25 * rig.l / rig.n() as f64 * PI * r0 * (r0 + r1);
            let compliance = volume / (rig.rho0 * rig.c0 * rig.c0);
            // The kick lands after the node's own solve: a flow of `C gain / k` into it.
            let gain = p.walls.as_ref().unwrap().node_gain(0);
            let kick = one * (compliance * gain / p.k) / zeta;
            let (a, b) = (marched(&rig, s, one, none), marched(&rig, s, none, kick));
            let start = b.0 / a.0 * -1.0;
            let end = start * a.1 + b.1;
            let miss = |got: Cx, want: Cx| (got - want).abs() / want.abs();
            let (near, far) = (miss(first, start), miss(last, end));
            println!("{ends:?} f {f}: {near:.1e} at the kick, {far:.1e} at the end");
            assert!(near < 1e-10 && far < 1e-9, "f {f}: {near:e} {far:e}");
        }
    }
}

/// At a solved resonance those equations hold with nothing driving them, the end node's walls included.
#[test]
fn a_solved_resonance_leaves_nothing_over_in_the_equations() {
    let mut rig = Rig::new(0.41, 24, |x| 0.0021 + 0.02 * x + 0.05 * x * x);
    (rig.lam, rig.rho0, rig.c0, rig.walls) = (0.8, 0.71, 402.0, Some(GAS));
    for (end, r_bell) in [(End::Unflanged, 0.0), (End::Radiating, 2.0e4)] {
        (rig.ends, rig.r_bell) = ((End::Closed, end), r_bell);
        for m in [1, 2, 4] {
            let (f, t60) = tube_resonance(&rig.params(), m).unwrap();
            let left = |f: f64| {
                let s = cx(-(1000f64.ln()) / t60, 2.0 * PI * f);
                marched(&rig, s, cx(1.0, 0.0), cx(0.0, 0.0)).0.abs()
            };
            let share = left(f) / left(1.01 * f);
            println!("{end:?} {m}: {share:.1e}");
            assert!(share < 1e-8, "{end:?} {m}: {share:e}");
        }
    }
}

#[test]
fn a_tube_read_backwards_is_the_same_tube() {
    let mut rig = Rig::new(0.5, 31, |x| 0.003 + 0.04 * x * x);
    (rig.ends, rig.r_bell, rig.walls) = ((End::Unflanged, End::Radiating), 2.0e5, Some(GAS));
    let mut back = rig.clone();
    back.radii.reverse();
    back.ends = (End::Radiating, End::Unflanged);
    let (mut a, mut b) = (Bore::new(rig.params()), Bore::new(back.params()));
    let p0 = bump(a.params());
    let q0: Vec<f64> = p0.iter().rev().copied().collect();
    a.set_state(&p0, &[0.0; 31]);
    b.set_state(&q0, &[0.0; 31]);
    for _ in 0..60 {
        a.step(None);
        b.step(None);
    }
    for (x, y) in a.p().iter().zip(b.p().iter().rev()) {
        assert!((x - y).abs() < 1e-12, "{x} {y}");
    }
    assert!((a.energy() / b.energy() - 1.0).abs() < 1e-11);
    // And not because everything has died.
    assert!(a.acoustic_energy() > 1e-3 * a.radiated_energy());
}

#[test]
fn the_solver_for_shapes_agrees_with_the_cylinders_closed_form() {
    let mut rig = Rig::new(0.5, 64, |_| 0.008);
    rig.lam = 0.9;
    for (ends, r_bell) in [
        (CLOSED_OPEN, 0.0),
        ((End::Closed, End::Unflanged), 0.0),
        ((End::Closed, End::Radiating), 9.0e4),
    ] {
        (rig.ends, rig.r_bell, rig.walls) = (ends, r_bell, Some(AIR));
        let mut bent = rig.clone();
        // Enough to be a shape, too little to hear.
        bent.radii[3] *= 1.0 + 1e-13;
        assert!(!bent.params().is_cylinder());
        for m in [1, 2, 5] {
            let (f, t) = tube_resonance(&rig.params(), m).unwrap();
            let (g, u) = tube_resonance(&bent.params(), m).unwrap();
            assert!(
                (g / f - 1.0).abs() < 1e-9 && (u / t - 1.0).abs() < 1e-7,
                "{ends:?} {m}"
            );
        }
    }
}

#[test]
fn a_shaped_tubes_walls_pull_and_ring_as_kirchhoffs_do() {
    let l = 0.6;
    type Named = (&'static str, fn(f64) -> f64);
    let shapes: [Named; 3] = [
        ("cone", |x| 0.003 + 0.02 * x),
        ("closing", |x| 0.012 - 0.015 * x),
        ("flare", |x| 0.004 * (2.5 * x).cosh()),
    ];
    for (name, radius) in shapes {
        for air in [AIR, GAS] {
            let mut rig = Rig::new(l, 256, radius);
            (rig.rho0, rig.c0) = (1.1, 351.0);
            let bare = rig.params();
            rig.walls = Some(air);
            let lossy = rig.params();
            let theory = tube::Air {
                rho0: 1.1,
                c0: 351.0,
                mu: air.mu,
                prandtl: air.prandtl,
                gamma: air.gamma,
            };
            for m in [1, 2, 4] {
                let (f0, _) = tube_resonance(&bare, m).unwrap();
                let (f, t60) = tube_resonance(&lossy, m).unwrap();
                let (want, ring) = horn::lossy(&radius, l, &theory, f0, 500);
                let still = tube::Air { mu: 0.0, ..theory };
                let (free, _) = horn::lossy(&radius, l, &still, f0, 500);
                // The pull alone, so that the grid's own error is not charged to the walls.
                let (pull, exact) = (1200.0 * (f / f0).log2(), 1200.0 * (want / free).log2());
                println!("{name} {m}: pull {pull:.3} c vs {exact:.3}; T60 {t60:.4} vs {ring:.4} s");
                assert!(exact < -3.0);
                assert!((pull / exact - 1.0).abs() < 5e-3, "{pull} vs {exact}");
                assert!((t60 / ring - 1.0).abs() < 5e-3, "{t60} vs {ring}");
            }
        }
    }
}

fn reed_on(p: Params) -> ReedBore {
    let r = reed::Params::new(&p, 2300.0, 3.5, 0.06, 1.3e-4, 0.013, 4.4e-4, 1e-10, 60).unwrap();
    let blow = 0.5 * r.p_closing;
    ReedBore::new(r, Bore::new(p), blow)
}

#[test]
fn the_reeds_books_close_on_a_cone() {
    let mut rig = Rig::new(0.6, 96, |x| 0.005 + 0.02 * x);
    (rig.ends, rig.rho0) = ((End::Closed, End::Unflanged), 0.9);
    for walls in [None, Some(GAS)] {
        rig.walls = walls;
        let mut r = reed_on(rig.params());
        let mut worst = 0.0f64;
        for _ in 0..12_000 {
            r.step().unwrap();
            worst = worst.max((r.balance_error(0.0) / r.state().mouth_work).abs());
        }
        println!("balance {worst:.1e}");
        assert!(worst < 1e-10, "{worst:e}");
        assert!(r.bore().radiated_energy() > 0.0);
    }
}

/// The settled note (Hz): the first lag at which the mouthpiece pressure repeats itself.
fn note(mut r: ReedBore) -> f64 {
    let fs = r.bore().params().fs;
    let y: Vec<f64> = (0..70_000)
        .map(|_| {
            r.step().unwrap();
            r.mouthpiece_pressure()
        })
        .collect();
    let y = &y[y.len() - 8000..];
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let y: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let window = 6000;
    let size = |d: usize| y[d..d + window].iter().map(|v| v * v).sum::<f64>();
    let same: Vec<f64> = (0..1500)
        .map(|d| (0..window).map(|i| y[i] * y[i + d]).sum::<f64>() / (size(0) * size(d)).sqrt())
        .collect();
    let peak = |d: &usize| same[*d] > same[d - 1] && same[*d] >= same[d + 1];
    let best = (30..1499).filter(peak).map(|d| same[d]).fold(0.0, f64::max);
    assert!(best > 0.95, "no steady note: {best}");
    let lag = (30..1499).filter(peak).find(|&d| same[d] > 0.98 * best);
    fs / lag.unwrap() as f64
}

/// A saxophone's mouthpiece holds about the air its cone would have held on to its point. With it the
/// partials are the full series and the reed sounds the first; cut the cone bare and it squeaks.
#[test]
fn a_reed_on_a_cone_needs_a_mouthpiece_to_sound_its_fundamental() {
    let (r0, slope, cone, mouth) = (0.006, 0.02, 0.6, 0.05);
    let tip = r0 * r0 * (r0 / slope) / 3.0;
    let real = |rig: Rig| Rig {
        ends: (End::Closed, End::Unflanged),
        walls: Some(AIR),
        ..rig
    };
    let bare = real(Rig::new(cone, 128, |x| r0 + slope * x)).params();
    let whole = real(Rig::new(cone + mouth, 128, |x| {
        if x < mouth {
            (tip / mouth).sqrt()
        } else {
            r0 + slope * (x - mouth)
        }
    }))
    .params();
    let cents = |a: f64, b: f64| 1200.0 * (a / b).log2();
    let tuned = |p: &Params| [1, 2, 3].map(|m| tube_resonance(p, m).unwrap().0);
    let (b, w) = (tuned(&bare), tuned(&whole));
    let (note_b, note_w) = (note(reed_on(bare)), note(reed_on(whole)));
    println!("bare {b:.1?} plays {note_b:.1}; with a mouthpiece {w:.1?} plays {note_w:.1}");
    assert!(b[1] / b[0] > 2.2 && w[1] / w[0] < 2.1);
    assert!(cents(note_w, w[0]).abs() < 60.0);
    assert!(cents(note_b, b[1]).abs() < 60.0);
}

/// The pages' cone (plan §7): off its defaults in width, grid, gas and length.
const PAGE_CONE: RealTube = RealTube {
    shape: Shape::Cone,
    radius: 0.0067,
    n: 150,
    end: End::Unflanged,
    rho0: 0.9,
    c0: 371.0,
    air: GAS,
    holes: None,
};

/// Partial `m` of a cylinder of length `neck` running into a cone of length `cone`, both exact: the
/// pressure `cos kx` and `sin(k (L - x)) / r` meet with the same slope.
fn necked_cone(neck: f64, cone: f64, ratio: f64, c0: f64, m: usize) -> f64 {
    let taper = (ratio - 1.0) / cone;
    let miss = |k: f64| {
        (k * cone).cos() * k * (k * neck).cos()
            + (k * cone).sin() * (taper * (k * neck).cos() - k * (k * neck).sin())
    };
    let step = 0.01 / (neck + cone);
    let mut found = 0;
    let mut k = step;
    loop {
        if (miss(k) > 0.0) != (miss(k + step) > 0.0) {
            found += 1;
            if found == m {
                break;
            }
        }
        k += step;
    }
    let (mut lo, mut hi, rising) = (k, k + step, miss(k) < 0.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if (miss(mid) < 0.0) == rising {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    c0 * lo / (2.0 * PI)
}

#[test]
fn the_pages_cone_has_the_shape_it_says() {
    let l = 0.83;
    let p = PAGE_CONE.at(l).unwrap();
    assert!(p.walls.is_some() && p.bc_right == End::Unflanged);
    assert!((p.r_node[0] - 0.0067).abs() < 1e-15 && (p.radius - 3.5 * 0.0067).abs() < 1e-15);
    assert_eq!((CONE_RATIO, PAGE_CONE.open_radius()), (3.5, p.radius));
    // The mouthpiece holds what the cone would have gone on to hold, had it come to its point.
    let neck = PAGE_CONE.mouthpiece() * l;
    let slope = 2.5 * 0.0067 / (l - neck);
    let tip = PI / 3.0 * 0.0067f64.powi(2) * (0.0067 / slope);
    assert!((PI * 0.0067f64.powi(2) * neck / tip - 1.0).abs() < 1e-12);
    for (i, r) in p.r_node.iter().enumerate() {
        let x = l * i as f64 / 150.0;
        let want = 0.0067 + slope * (x - neck).max(0.0);
        assert!((r - want).abs() < 1e-14, "node {i}: {r} vs {want}");
    }
    let straight = RealTube {
        shape: Shape::Cylinder,
        ..PAGE_CONE
    };
    assert_eq!(
        (straight.mouthpiece(), straight.open_radius()),
        (0.0, 0.0067)
    );
    assert!(straight.at(l).unwrap().is_cylinder());
}

#[test]
fn the_pages_cone_sounds_nearly_every_harmonic() {
    let l = 0.83;
    let ratios = |f: [f64; 4]| f.map(|x| x / f[0]);
    let ideal = [1, 2, 3, 4].map(|m| PAGE_CONE.ideal_partial(l, m).unwrap());
    let neck = PAGE_CONE.mouthpiece() * l;
    for (m, f) in ideal.iter().enumerate() {
        let exact = necked_cone(neck, l - neck, 3.5, 371.0, m + 1);
        let cents = 1200.0 * (f / exact).log2();
        println!("partial {}: {f:.3} Hz, {cents:+.4} cents off", m + 1);
        assert!(cents.abs() < 0.1, "partial {}: {cents}", m + 1);
        // Exactly as 1 / l: what lets a pitch search start from one tube's note.
        let far = PAGE_CONE.ideal_partial(3.0 * l, m + 1).unwrap();
        assert!((3.0 * far / f - 1.0).abs() < 1e-10);
    }
    let bare = [1, 2, 3, 4].map(|m| horn::cone(l, 1.0, 3.5, 371.0, m));
    println!("{:.3?} bare {:.3?}", ratios(ideal), ratios(bare));
    let (with, without) = (ratios(ideal), ratios(bare));
    assert!(with[1] < 2.035 && with[2] < 3.15 && with[3] < 4.34);
    assert!(without[1] > 2.15);
    // A cylinder's are the closed form it always had.
    let straight = RealTube {
        shape: Shape::Cylinder,
        ..PAGE_CONE
    };
    assert_eq!(straight.ideal_partial(l, 3), Ok(5.0 * 371.0 / (4.0 * l)));
}

#[test]
fn the_tuned_cone_sounds_its_pitch() {
    for (tube, f0) in [
        (PAGE_CONE, 233.0),
        (
            RealTube {
                end: End::Open,
                ..PAGE_CONE
            },
            91.0,
        ),
    ] {
        let l = tube.length_for(f0).unwrap();
        let (f, _) = tube_resonance(&tube.at(l).unwrap(), 1).unwrap();
        assert!((f / f0 - 1.0).abs() < 1e-11, "{f} for {f0}");
        // Over half as long again as a cylinder, and shorter than the ideal cone at this pitch.
        assert!(l > 1.5 * 371.0 / (4.0 * f0));
        assert!(tube.ideal_partial(l, 1).unwrap() > 1.001 * f0);
    }
}

#[test]
fn a_shape_that_is_no_tube_is_refused() {
    let with = |radii: &[f64], fs: f64| {
        Params::tapered(0.5, fs, radii, Some(CLOSED_OPEN), 0.0, 0.0, 1.2, 343.0).err()
    };
    assert_eq!(
        with(&[0.01, 0.0, 0.01], 1e3),
        Some(ParamError::BadProfile(1))
    );
    assert_eq!(
        with(&[0.01, 0.01, f64::NAN], 1e3),
        Some(ParamError::BadProfile(2))
    );
    assert_eq!(
        with(&[-0.01, 0.01, 0.01], 1e3),
        Some(ParamError::BadProfile(0))
    );
    assert_eq!(with(&[], 1e3), Some(ParamError::TooFewSegments));
    assert_eq!(with(&[0.01, 0.02], 1e3), Some(ParamError::TooFewSegments));
    assert_eq!(with(&[0.01, 0.02, 0.03], 1e4), None);
    assert!(matches!(
        with(&[0.01, 0.02, 0.03], 1e3),
        Some(ParamError::CflViolated(_))
    ));
    assert!(ParamError::BadProfile(7).to_string().contains("node 7"));
}
