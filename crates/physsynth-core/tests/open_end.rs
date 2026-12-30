//! The bore's real open end (`docs/dev/wind-loss-plan.md` §7): the books, the exact theory of
//! Levine & Schwinger, and the tuned real tube. The theory is `physsynth_analysis::open_end`, which
//! integrates Bessel functions and never sees the core's circuit.

use physsynth_analysis::open_end::{self as theory, impedance};
use physsynth_analysis::tube::{self, cx, Cx};
use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::open_end::{BRANCHES, CONDUCTANCE};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::wall_loss::{WallAir, AIR};
use physsynth_core::wind_tuning::{
    bore_partial, bore_t60, tube_resonance, RealTube, RealTubeError, Shape,
};
use std::f64::consts::PI;

const GAS: WallAir = WallAir {
    mu: 3.1e-5,
    prandtl: 0.52,
    gamma: 1.66,
};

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
    walls: Option<WallAir>,
}

const HOME: Rig = Rig {
    l: 0.5,
    n: 64,
    lam: 1.0,
    a: 0.008,
    ends: (End::Closed, End::Unflanged),
    r_bell: 0.0,
    rho0: 1.2041,
    c0: 343.0,
    walls: None,
};
/// Everything off the family's usual numbers.
const ODD: Rig = Rig {
    l: 0.37,
    n: 45,
    lam: 0.8,
    a: 0.0131,
    rho0: 0.71,
    c0: 402.0,
    walls: Some(GAS),
    ..HOME
};

impl Rig {
    fn params(self) -> Params {
        let fs = self.c0 * self.n as f64 / (self.lam * self.l);
        let p = Params::new(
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
        .unwrap();
        match self.walls {
            Some(air) => p.with_walls(air).unwrap(),
            None => p,
        }
    }
}

/// The circuit's impedance over `Z0`, written out here rather than asked of the core.
fn circuit(ka: f64) -> Cx {
    let one = cx(1.0, 0.0);
    let y = BRANCHES
        .iter()
        .fold(cx(CONDUCTANCE, 0.0), |y, &(l, r, stiff)| {
            y + one / cx(r, ka * l - stiff / ka)
        });
    one / y
}

#[test]
fn the_circuit_is_levine_and_schwingers_end() {
    for (top, bar) in [(3.5, 9e-4), (theory::KA_MAX - 1e-3, 1.3e-3)] {
        let (mut worst, mut at) = (0.0, 0.0);
        for i in 1..=400 {
            let ka = top * i as f64 / 400.0;
            let z = impedance(ka);
            let e = (circuit(ka) - z).abs() / z.abs();
            if e > worst {
                (worst, at) = (e, ka);
            }
        }
        println!("ka <= {top:.3}: {worst:.2e} at {at:.2}");
        assert!(worst < bar, "{worst:e} at {at}");
    }
    // The two low limits, to the table's five digits.
    let m = BRANCHES[0].0;
    assert!((m - theory::reflection(1e-5).1).abs() < 1e-6);
    let steady = CONDUCTANCE + 1.0 / BRANCHES[1].1;
    assert!((steady * 4.0 * m * m - 1.0).abs() < 1e-5);
    // Positive parts, so passive.
    assert!(BRANCHES
        .iter()
        .all(|&(l, r, c)| l > 0.0 && r >= 0.0 && c >= 0.0));
}

fn started(p: Params) -> Bore {
    let mut b = Bore::new(p);
    let (c, w) = (0.3 * b.params().l, 0.06 * b.params().l);
    let p0: Vec<f64> = b
        .params()
        .grid()
        .iter()
        .map(|x| (-((x - c) / w).powi(2) / 2.0).exp())
        .collect();
    b.set_state(&p0, &vec![0.0; b.params().n]);
    b
}

#[test]
fn what_leaves_the_end_is_booked() {
    let rigs = [
        HOME,
        Rig { a: 0.04, ..HOME },
        Rig { a: 3e-4, ..HOME },
        ODD,
        Rig { walls: None, ..ODD },
        Rig {
            ends: (End::Unflanged, End::Closed),
            ..ODD
        },
        Rig {
            ends: (End::Unflanged, End::Unflanged),
            ..ODD
        },
        Rig {
            ends: (End::Radiating, End::Unflanged),
            r_bell: 4e4,
            ..ODD
        },
    ];
    for (i, rig) in rigs.into_iter().enumerate() {
        let mut b = started(rig.params());
        // The walls' first toll is booked by the start itself.
        let e0 = b.energy() + b.wall_loss();
        let (mut worst, mut last) = (0.0f64, 0.0);
        for n in 0..4000 {
            b.step(None);
            worst = worst.max(((b.energy() + b.wall_loss()) / e0 - 1.0).abs());
            assert!(b.acoustic_energy() > -1e-14 * e0);
            assert!(
                b.radiated_energy() >= last,
                "rig {i} took sound back at {n}"
            );
            last = b.radiated_energy();
        }
        println!("rig {i}: drift {worst:.1e}, radiated {:.3}", last / e0);
        assert!(worst < 1e-10, "rig {i}: {worst:e}");
        assert!(last > 1e-4 * e0, "rig {i} radiated {:e}", last / e0);
    }
}

/// `sum y^n zeta^n` of the mouth's pressure and the flow out, after a unit kick at the mouth.
fn heard(rig: Rig, s: Cx) -> (Cx, Cx) {
    let mut b = Bore::new(rig.params());
    let k = b.params().k;
    let mut kick = |p_next: &mut [f64]| p_next[0] += 1.0;
    b.step(Some(&mut kick));
    let (mut end, mut flow) = (cx(0.0, 0.0), cx(0.0, 0.0));
    let last = rig.n;
    for n in 0..(45.0 / (s.re * k)) as usize {
        let z = (s * (-(n as f64) * k)).exp();
        end = end + z * b.p()[last];
        flow = flow + z * b.u_out();
        b.step(None);
    }
    (end, flow)
}

/// The bar that pins the circuit's step: the flow out over the end's pressure, read from the
/// simulation at complex frequencies, is the circuit's admittance to rounding.
#[test]
fn the_simulated_end_has_the_circuits_admittance() {
    for rig in [HOME, ODD] {
        let p = rig.params();
        let one = cx(1.0, 0.0);
        for f in [0.0, 170.0, 2000.0, 9000.0, 13000.0] {
            let s = cx(80.0, 2.0 * PI * f);
            let (end, flow) = heard(rig, s);
            let zeta = (s * -p.k).exp();
            let mean = (one + zeta) * 0.5;
            let warped = (one - zeta) / mean * (rig.a / (p.k * rig.c0));
            let y = BRANCHES
                .iter()
                .fold(cx(CONDUCTANCE, 0.0), |y, &(l, r, stiff)| {
                    y + one / (warped * l + cx(r, 0.0) + cx(stiff, 0.0) / warped)
                });
            let e = (flow * p.z0 / (end * mean) - y).abs() / y.abs();
            println!("f {f}: {e:.1e}");
            assert!(e < 1e-9, "f {f}: {e:e}");
        }
    }
}

/// Frequency (Hz) and ring time (s) of one decaying sinusoid, from `y(n+m) - c1 y(n) + c2 y(n-m)`
/// in least squares, `stride` being ten periods and a quarter: a long stride reads the decay finely.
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
    (
        (20.0 * PI + (0.5 * c1 / c2.sqrt()).acos()) / (2.0 * PI * t),
        1000f64.ln() / (-0.5 * c2.ln() / t),
    )
}

/// The lowest partial left alone: run until the others, which die first, have gone. (With walls the
/// boundary layers settle more slowly than any partial: the last 2e-5 of the ring time here, and in a
/// narrow tube all that is left by the time the others have gone.)
#[test]
fn the_tube_rings_at_the_resonance_solved_for_it() {
    for rig in [Rig { a: 0.03, ..HOME }, Rig { a: 0.03, ..ODD }] {
        let p = rig.params();
        let (f, t60) = tube_resonance(&p, 1).unwrap();
        let (_, next) = tube_resonance(&p, 2).unwrap();
        assert!(next < 0.8 * t60);
        let k = p.k;
        let mut b = started(p);
        // Wait for the second to be 1e-8 of the first.
        let wait = 8.0 / 3.0 / (1.0 / next - 1.0 / t60);
        let skip = (wait / k) as usize;
        let mut y = Vec::new();
        for n in 0..skip + (40.0 / (f * k)) as usize {
            b.step(None);
            if n >= skip {
                y.push(b.p()[0]);
            }
        }
        let (f_run, t_run) = ring(&y, (10.25 / (f * k)) as usize, k);
        println!("{f:.4} Hz {t60:.4} s; run {f_run:.4} {t_run:.4}");
        assert!((f_run / f - 1.0).abs() < 1e-6, "{f_run} vs {f}");
        assert!((t_run / t60 - 1.0).abs() < 1e-4, "{t_run} vs {t60}");
    }
}

/// The same partials from theory alone: `tan(k L) = -Z / (j Z0)` with the exact end at the partial's
/// own pitch and the exact walls — no grid, no circuit, no fitted table.
#[test]
fn a_real_tubes_partials_are_the_exact_theorys() {
    for rig in [
        Rig {
            n: 256,
            walls: Some(AIR),
            ..HOME
        },
        Rig {
            n: 256,
            lam: 1.0,
            ..ODD
        },
    ] {
        let air = rig.walls.unwrap();
        let air = tube::Air {
            rho0: rig.rho0,
            c0: rig.c0,
            mu: air.mu,
            prandtl: air.prandtl,
            gamma: air.gamma,
        };
        for m in [1, 2, 3, 5, 8] {
            let (f, t60) = tube_resonance(&rig.params(), m).unwrap();
            // One round trip returns the wave as it left: 2 Gamma L = ln(-r) + j (2m-1) pi, with
            // ln(r) continued off the real axis by its own leading powers, ka and (ka)^2.
            let turn = (2 * m - 1) as f64 * PI;
            let mut w = cx(turn * rig.c0 / (2.0 * rig.l), 0.0);
            for _ in 0..200 {
                let ka = w.re * rig.a / rig.c0;
                let (mag, end) = theory::reflection(ka);
                let round = tube::propagation(w, rig.a, &air) * (2.0 * rig.l);
                let lean = w * (1.0 / w.re);
                let end = lean * lean * mag.ln() + cx(0.0, turn) - lean * cx(0.0, 2.0 * ka * end);
                let miss = round - end;
                // d(round)/dw is about 2 j L / c0.
                w = w - miss / cx(0.0, 2.0 * rig.l / rig.c0);
            }
            let (f_want, t_want) = (w.re / (2.0 * PI), 1000f64.ln() / w.im);
            let lossless = bore_partial(m, rig.l, rig.c0);
            let (miss, pull) = (
                1200.0 * (f / f_want).log2(),
                1200.0 * (f_want / lossless).log2(),
            );
            println!("m {m}: pull {pull:.1} c, miss {miss:+.3} c, T60 {t60:.4} vs {t_want:.4}");
            assert!(pull < -20.0);
            assert!(miss.abs() < 0.01 * pull.abs(), "m {m}: {miss} of {pull}");
            assert!(
                (t60 / t_want - 1.0).abs() < 0.005,
                "m {m}: {t60} vs {t_want}"
            );
        }
    }
}

/// With a resistor for a bell and no walls the resonance has a closed form at `lambda = 1`.
#[test]
fn the_solver_meets_the_closed_forms() {
    let z0 = HOME.params().z0;
    for ratio in [1e-3, 0.03, 0.4] {
        let p = Rig {
            ends: (End::Closed, End::Radiating),
            r_bell: ratio * z0,
            ..HOME
        }
        .params();
        for m in [1, 2, 7] {
            let (f, t60) = tube_resonance(&p, m).unwrap();
            assert!((f / bore_partial(m, 0.5, 343.0) - 1.0).abs() < 1e-12, "{f}");
            assert!((t60 / bore_t60(0.5, ratio, 343.0) - 1.0).abs() < 1e-9);
        }
    }
    let open = Rig {
        ends: (End::Closed, End::Open),
        ..HOME
    };
    let (f, t60) = tube_resonance(&open.params(), 3).unwrap();
    assert!((f / bore_partial(3, 0.5, 343.0) - 1.0).abs() < 1e-12 && t60 > 1e8);
    // Not this tube's to answer.
    for ends in [(End::Closed, End::Closed), (End::Open, End::Unflanged)] {
        assert_eq!(tube_resonance(&Rig { ends, ..HOME }.params(), 1), None);
    }
    assert_eq!(tube_resonance(&open.params(), 0), None);
    let flat = Params::new(0.5, 4e4, 32, 0.008, Some(HOME.ends), 3.0, 0.0, 1.2, 343.0).unwrap();
    assert_eq!(tube_resonance(&flat, 1), None);
}

#[test]
fn the_tuned_tube_sounds_its_pitch() {
    let odd = RealTube {
        shape: Shape::Cylinder,
        radius: 0.0061,
        n: 90,
        end: End::Unflanged,
        rho0: 0.9,
        c0: 371.0,
        air: GAS,
        holes: None,
    };
    let home = RealTube {
        shape: Shape::Cylinder,
        radius: 0.008,
        n: 128,
        end: End::Unflanged,
        rho0: 1.2041,
        c0: 343.0,
        air: AIR,
        holes: None,
    };
    let walls_only = RealTube {
        end: End::Open,
        ..home
    };
    for (tube, f0) in [(home, 146.83), (odd, 611.0), (walls_only, 60.0)] {
        let l = tube.length_for(f0).unwrap();
        let (f, _) = tube_resonance(&tube.at(l).unwrap(), 1).unwrap();
        assert!((f / f0 - 1.0).abs() < 1e-12, "{f} for {f0}");
        // Shorter than the ideal tube, by the end's air and the walls' drag.
        assert!(l < 0.999 * tube.c0 / (4.0 * f0));
    }
    // The width sets the ring times: a wide tube's walls take less, but its end gives more, and the
    // high partials feel that first.
    let t = |mm: f64, m: usize| {
        let tube = RealTube {
            radius: 0.5e-3 * mm,
            ..home
        };
        tube_resonance(&tube.at(tube.length_for(146.83).unwrap()).unwrap(), m)
            .unwrap()
            .1
    };
    for mm in [4.0, 16.0, 30.0, 40.0, 80.0] {
        println!("{mm} mm: {:.3} {:.3} {:.3} s", t(mm, 1), t(mm, 3), t(mm, 5));
    }
    assert!(t(4.0, 1) < t(16.0, 1) && t(16.0, 1) < t(30.0, 1));
    assert!(t(80.0, 5) < t(30.0, 5));
    assert!(t(16.0, 5) < 0.4 * t(16.0, 1));

    let straw = RealTube {
        radius: 2e-5,
        ..home
    };
    assert_eq!(straw.length_for(100.0), Err(RealTubeError::Overdamped));
    assert_eq!(home.length_for(-1.0), Err(RealTubeError::NonPositive("f0")));
    assert!(matches!(
        RealTube { n: 1, ..home }.length_for(100.0),
        Err(RealTubeError::Tube(_))
    ));
}

#[test]
fn a_reeds_books_close_on_a_real_tube() {
    for rig in [
        Rig {
            n: 128,
            walls: Some(AIR),
            ..HOME
        },
        Rig {
            n: 110,
            a: 0.0062,
            ..ODD
        },
    ] {
        let p = rig.params();
        let r = reed::Params::new(&p, 2300.0, 3.5, 0.06, 1.3e-4, 0.013, 4.4e-4, 1e-10, 60).unwrap();
        let blow = 0.5 * r.p_closing;
        let mut r = ReedBore::new(r, Bore::new(p), blow);
        let mut worst = 0.0f64;
        let mut late: f64 = 0.0;
        for n in 0..20_000 {
            r.step().unwrap();
            worst = worst.max((r.balance_error(0.0) / r.state().mouth_work).abs());
            if n > 19_000 {
                late = late.max((r.mouthpiece_pressure()).abs());
            }
        }
        println!("balance {worst:.1e}, late peak {late:.0} Pa");
        assert!(worst < 1e-10, "{worst:e}");
        assert!(late > 0.1 * r.params().p_closing, "the reed fell silent");
    }
}

#[test]
fn a_fresh_start_forgets_the_air_outside() {
    let mut b = started(ODD.params());
    for _ in 0..300 {
        b.step(None);
    }
    let p0 = started(ODD.params()).p().to_vec();
    b.set_state(&p0, &vec![0.0; ODD.n]);
    let mut fresh = started(ODD.params());
    for _ in 0..50 {
        b.step(None);
        fresh.step(None);
    }
    assert_eq!(b.p(), fresh.p());
    assert_eq!(b.radiated_energy(), fresh.radiated_energy());
}

#[test]
fn the_real_end_goes_by_its_name() {
    assert_eq!(End::parse("unflanged"), Some(End::Unflanged));
    assert_eq!(End::Unflanged.name(), "unflanged");
}
