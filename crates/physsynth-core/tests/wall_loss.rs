//! The bore's real walls (`docs/dev/wind-loss-plan.md`): the books, the exact narrow-tube theory,
//! and the reed on a lossy tube. The theory is `physsynth_analysis::tube`, which evaluates Bessel
//! ratios by continued fraction and never sees the core's branch tables.

use physsynth_analysis::tube::{self, boundary_layer, cx, Cx};
use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::wall_loss::{WallAir, WallError, AIR, THERMAL, VISCOUS};
use std::f64::consts::PI;

const DRIFT_TOL: f64 = 1e-10;
/// A gas unlike air in every number, so a dropped or hard-wired one shows.
const GAS: WallAir = WallAir {
    mu: 3.1e-5,
    prandtl: 0.52,
    gamma: 1.66,
};

/// One tube, everything off the family's usual rig.
#[derive(Clone, Copy)]
struct Rig {
    l: f64,
    n: usize,
    lam: f64,
    a: f64,
    ends: (End, End),
    r_bell: f64,
    rho0: f64,
    c0: f64,
    air: WallAir,
}

const HOME: Rig = Rig {
    l: 0.5,
    n: 64,
    lam: 1.0,
    a: 0.008,
    ends: (End::Closed, End::Open),
    r_bell: 0.0,
    rho0: 1.2041,
    c0: 343.0,
    air: AIR,
};

impl Rig {
    fn bare(self) -> Params {
        let fs = self.c0 * self.n as f64 / (self.lam * self.l);
        Params::new(
            self.l,
            fs,
            self.n,
            self.a,
            Some(self.ends),
            0.0,
            self.r_bell,
            self.rho0,
            self.c0,
        )
        .unwrap()
    }
    fn params(self) -> Params {
        self.bare().with_walls(self.air).unwrap()
    }
    fn theory(self) -> tube::Air {
        tube::Air {
            rho0: self.rho0,
            c0: self.c0,
            mu: self.air.mu,
            prandtl: self.air.prandtl,
            gamma: self.air.gamma,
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
    let mut b = Bore::new(p);
    let p0 = bump(b.params());
    let u0 = vec![0.0; b.params().n];
    b.set_state(&p0, &u0);
    b
}

/// Closed-open mode `m`'s shape at the nodes, and its wavenumber.
fn mode(p: &Params, m: usize) -> (Vec<f64>, f64) {
    let kappa = (2 * m - 1) as f64 * PI / (2.0 * p.l);
    let mut shape: Vec<f64> = p.grid().iter().map(|x| (kappa * x).cos()).collect();
    shape[p.n] = 0.0;
    (shape, kappa)
}

#[test]
fn what_the_air_loses_the_walls_and_the_bell_have_booked() {
    let bell = 5.0e4;
    let both = (End::Radiating, End::Radiating);
    let rigs = [
        HOME,
        Rig { lam: 0.6, ..HOME },
        Rig {
            ends: (End::Closed, End::Closed),
            ..HOME
        },
        Rig {
            ends: (End::Open, End::Closed),
            air: GAS,
            ..HOME
        },
        Rig {
            ends: (End::Closed, End::Radiating),
            r_bell: bell,
            ..HOME
        },
        Rig {
            ends: both,
            r_bell: bell,
            lam: 0.9,
            air: GAS,
            rho0: 0.7,
            c0: 410.0,
            ..HOME
        },
        // A capillary: the boundary layer fills it and the walls overdamp everything.
        Rig { a: 2e-4, ..HOME },
        Rig { a: 2e-5, ..HOME },
    ];
    for (i, rig) in rigs.into_iter().enumerate() {
        let mut b = started(rig.params());
        let potential = 0.5
            * b.params()
                .c
                .iter()
                .zip(b.p())
                .map(|(c, p)| c * p * p)
                .sum::<f64>();
        let mut last = b.energy();
        let mut stored = b.acoustic_energy();
        let mut worst = ((last + b.wall_loss()) / potential - 1.0).abs();
        for n in 0..4000 {
            b.step(None);
            let e = b.energy();
            assert!(
                e <= last + 1e-15 * potential,
                "rig {i} gained energy at step {n}"
            );
            stored = b.acoustic_energy();
            assert!(
                stored >= -1e-15 * potential,
                "rig {i}: negative stored energy {stored:e}"
            );
            worst = worst.max(((e + b.wall_loss()) / potential - 1.0).abs());
            last = e;
        }
        let share = b.wall_loss() / potential;
        println!(
            "rig {i}: drift {worst:.1e}, walls took {share:.3}, left {:.1e}",
            stored / potential
        );
        assert!(worst < DRIFT_TOL, "rig {i}: {worst:e}");
        assert!(share > 0.01, "rig {i}: the walls took only {share:e}");
    }
}

/// `sum p^n zeta^n` over the mode's amplitude after a unit kick, times nothing else: the scheme's
/// response at the complex frequency `s`, read from the simulation.
fn heard(rig: Rig, m: usize, s: Cx) -> Cx {
    let p = rig.params();
    let (shape, _) = mode(&p, m);
    let k = p.k;
    let steps = (45.0 / (s.re * k)) as usize;
    let mut b = Bore::new(p);
    let mut kick = |p_next: &mut [f64]| {
        for (x, y) in p_next.iter_mut().zip(&shape) {
            *x += y;
        }
    };
    b.step(Some(&mut kick));
    let mut sum = cx(0.0, 0.0);
    for n in 0..steps {
        sum = sum + (s * (-(n as f64) * k)).exp() * b.p()[0];
        b.step(None);
    }
    sum
}

/// The same number in closed form. `viscous` and `thermal` are the wall's series and shunt terms,
/// per unit of the segment's inertia and the node's compliance, at a complex frequency.
fn predicted(
    rig: Rig,
    m: usize,
    s: Cx,
    viscous: &dyn Fn(Cx) -> Cx,
    thermal: &dyn Fn(Cx) -> Cx,
) -> Cx {
    let p = rig.params();
    let (_, kappa) = mode(&p, m);
    let one = cx(1.0, 0.0);
    let zeta = (s * -p.k).exp();
    let d = (one - zeta) * (1.0 / p.k);
    let mean = (one + zeta) * 0.5;
    let warped = d / mean;
    let series = d + mean * viscous(warped);
    let shunt = d + mean * thermal(warped);
    let q = 2.0 * rig.c0 / p.h * (0.5 * kappa * p.h).sin();
    // The kick lands after the node's own solve, so it is worth `node_gain / k` of source.
    let source = p.walls.as_ref().unwrap().node_gain(0) / p.k;
    series * source / (series * shunt + zeta * (q * q))
}

#[test]
fn the_scheme_answers_at_every_frequency_as_the_exact_theory_says() {
    let odd = Rig {
        l: 0.37,
        n: 24,
        lam: 0.8,
        a: 0.0031,
        rho0: 0.71,
        c0: 402.0,
        air: GAS,
        ..HOME
    };
    for rig in [HOME, odd] {
        let beta = rig.air.mu / (rig.rho0 * rig.a * rig.a);
        let beta_t = beta / rig.air.prandtl;
        let g1 = rig.air.gamma - 1.0;
        let one = cx(1.0, 0.0);
        let table = |t: &[(f64, f64)], s: Cx, b: f64| {
            t.iter().fold(cx(0.0, 0.0), |acc, &(w, r)| {
                acc + s * w / (cx(r, 0.0) + s * (1.0 / b))
            })
        };
        // x = w / beta with s = jw.
        let layer = |s: Cx, b: f64| boundary_layer(cx(s.im / b, -s.re / b));
        for (m, f) in [(1, 0.0), (1, 171.0), (2, 90.0), (3, 2100.0), (7, 5000.0)] {
            let s = cx(60.0, 2.0 * PI * f);
            let got = heard(rig, m, s);
            let ours = predicted(
                rig,
                m,
                s,
                &|s| cx(8.0 * beta, 0.0) + table(&VISCOUS, s, beta),
                &|s| table(&THERMAL, s, beta_t) * g1,
            );
            let exact = predicted(
                rig,
                m,
                s,
                &|s| s * (one / (one - layer(s, beta)) - one),
                &|s| s * layer(s, beta_t) * g1,
            );
            // How far the walls move the answer at all: the scale the fit error is judged on.
            let none = predicted(rig, m, s, &|_| cx(0.0, 0.0), &|_| cx(0.0, 0.0));
            let rounding = (got - ours).abs() / ours.abs();
            let fit = (got - exact).abs() / (none - exact).abs();
            println!("m {m} f {f}: table {rounding:.1e}, theory {fit:.1e} of the walls' effect");
            assert!(rounding < 1e-10, "{rounding:e}");
            assert!(fit < 2e-3, "{fit:e}");
        }
    }
}

/// Frequency (Hz) and ring time (s) of one decaying sinusoid, from the two-term recurrence
/// `y(n+m) - c1 y(n) + c2 y(n-m) = 0` in least squares.
fn ring(y: &[f64], stride: usize, k: f64) -> (f64, f64) {
    let (mut a, mut b, mut c, mut p, mut q) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for n in stride..y.len() - stride {
        let (u, v, w) = (y[n], -y[n - stride], y[n + stride]);
        a += u * u;
        b += u * v;
        c += v * v;
        p += u * w;
        q += v * w;
    }
    let det = a * c - b * b;
    let (c1, c2) = ((p * c - q * b) / det, (a * q - b * p) / det);
    let t = stride as f64 * k;
    let rate = -0.5 * c2.ln() / t;
    let f = (0.5 * c1 / c2.sqrt()).acos() / (2.0 * PI * t);
    (f, 1000f64.ln() / rate)
}

#[test]
fn a_struck_partial_sounds_and_rings_as_kirchhoffs_tube_does() {
    let narrow = Rig {
        l: 0.584,
        a: 0.004,
        rho0: 1.1,
        c0: 351.0,
        air: GAS,
        ..HOME
    };
    for rig in [Rig { n: 128, ..HOME }, Rig { n: 128, ..narrow }] {
        let mut rings = Vec::new();
        for m in [1, 2, 3] {
            let p = rig.params();
            let (shape, kappa) = mode(&p, m);
            let k = p.k;
            let mut b = Bore::new(p);
            b.set_state(&shape, &vec![0.0; rig.n]);
            let period = 2.0 * PI / (kappa * rig.c0) / k;
            let mut y = Vec::new();
            for n in 0..(13.0 * period) as usize {
                b.step(None);
                if n as f64 > 3.0 * period {
                    y.push(b.p()[0]);
                }
            }
            let (f, t60) = ring(&y, (0.25 * period) as usize, k);
            let (f_want, t_want) = tube::resonance(kappa, rig.a, &rig.theory());
            let lossless = kappa * rig.c0 / (2.0 * PI);
            let (miss, pull) = (
                1200.0 * (f / f_want).log2(),
                1200.0 * (f_want / lossless).log2(),
            );
            println!("m {m}: pull {pull:.2} c, miss {miss:+.3} c; T60 {t60:.4} vs {t_want:.4} s");
            assert!(pull < -5.0);
            assert!(
                miss.abs() < 0.01 * pull.abs(),
                "{miss} cents off a pull of {pull}"
            );
            assert!((t60 / t_want - 1.0).abs() < 0.01, "{t60} vs {t_want}");
            rings.push(t60);
        }
        // The point of the exercise: high partials die first.
        assert!(
            rings[1] < 0.65 * rings[0] && rings[2] < 0.85 * rings[1],
            "{rings:?}"
        );
    }
}

fn reed_on(rig: Rig, walls: bool, gamma: f64) -> ReedBore {
    let p = if walls { rig.params() } else { rig.bare() };
    let r = reed::Params::new(&p, 2300.0, 3.5, 0.06, 1.3e-4, 0.013, 4.4e-4, 1e-10, 60).unwrap();
    let blow = gamma * r.p_closing;
    ReedBore::new(r, Bore::new(p), blow)
}

#[test]
fn the_reeds_books_close_on_a_tube_with_walls() {
    let bell = (End::Closed, End::Radiating);
    for rig in [
        Rig { n: 128, ..HOME },
        Rig {
            n: 100,
            a: 0.004,
            ends: bell,
            r_bell: 9.0e4,
            air: GAS,
            rho0: 0.9,
            ..HOME
        },
    ] {
        let mut r = reed_on(rig, true, 0.5);
        let mut worst = 0.0f64;
        for _ in 0..12_000 {
            r.step().unwrap();
            worst = worst.max((r.balance_error(0.0) / r.state().mouth_work).abs());
        }
        let share = r.bore().wall_loss() / r.state().mouth_work;
        println!("balance {worst:.1e}; the walls took {share:.3} of the breath's work");
        assert!(worst < 1e-10, "{worst:e}");
        assert!(share > 1e-3);
    }
}

/// The settled note: interpolated upward crossings of the mean, over the run's last part.
fn note(mut r: ReedBore, steps: usize) -> (f64, f64) {
    let k = r.bore().params().k;
    let y: Vec<f64> = (0..steps)
        .map(|_| {
            r.step().unwrap();
            r.mouthpiece_pressure()
        })
        .collect();
    let y = &y[steps * 6 / 10..];
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let rms = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
    // Count half-periods by a band at half the rms, so edge ringing cannot add a crossing.
    let (mut high, mut ups) = (y[0] > mean, Vec::new());
    for (n, v) in y.iter().enumerate() {
        if high && *v < mean - 0.5 * rms {
            high = false;
        } else if !high && *v > mean + 0.5 * rms {
            high = true;
            ups.push(n as f64);
        }
    }
    let f = (ups.len() - 1) as f64 / ((ups[ups.len() - 1] - ups[0]) * k);
    (f, rms)
}

#[test]
fn a_reed_speaks_on_a_tube_with_walls_and_plays_flatter() {
    let rig = Rig { n: 128, ..HOME };
    let steps = 60_000;
    let (f_bare, rms_bare) = note(reed_on(rig, false, 0.5), steps);
    let (f_wall, rms_wall) = note(reed_on(rig, true, 0.5), steps);
    let pull = 1200.0 * (f_wall / f_bare).log2();
    println!("bare {f_bare:.3} Hz rms {rms_bare:.0}; walls {f_wall:.3} Hz rms {rms_wall:.0}; {pull:.1} c");
    // The tube's own partials drop by 27, 16, 12, ... cents; the note is locked to all of them.
    assert!((-30.0..-10.0).contains(&pull), "{pull}");
    assert!(rms_wall > 0.5 * rms_bare);
}

#[test]
fn walls_are_optional_and_refuse_what_they_cannot_be() {
    let p = HOME.bare();
    let with = |air: WallAir| p.clone().with_walls(air).err();
    assert_eq!(
        with(WallAir { mu: 0.0, ..AIR }),
        Some(WallError::NonPositive)
    );
    assert_eq!(
        with(WallAir {
            mu: f64::NAN,
            ..AIR
        }),
        Some(WallError::NonPositive)
    );
    assert_eq!(
        with(WallAir {
            prandtl: -1.0,
            ..AIR
        }),
        Some(WallError::NonPositive)
    );
    assert_eq!(
        with(WallAir { gamma: 1.0, ..AIR }),
        Some(WallError::BadGamma)
    );
    let flat = Params::new(0.5, 4e4, 32, 0.008, Some(HOME.ends), 3.0, 0.0, 1.2, 343.0).unwrap();
    let e = flat.with_walls(AIR).err().unwrap();
    assert_eq!(e, WallError::SigmaToo);
    assert!(e.to_string().contains("sigma = 0"));

    let mut bare = started(p);
    bare.step(None);
    assert_eq!(bare.wall_loss(), 0.0);
}

#[test]
fn a_fresh_start_forgets_the_last_run() {
    let mut b = started(HOME.params());
    for _ in 0..300 {
        b.step(None);
    }
    assert!(b.wall_loss() > 0.0);
    let p0 = bump(b.params());
    b.set_state(&p0, &vec![0.0; HOME.n]);
    let mut fresh = started(HOME.params());
    for _ in 0..50 {
        b.step(None);
        fresh.step(None);
    }
    assert_eq!(b.p(), fresh.p());
    assert_eq!(b.wall_loss(), fresh.wall_loss());
}
