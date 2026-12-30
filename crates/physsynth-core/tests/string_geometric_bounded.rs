//! Why the geometrically exact string blew up at large `lam_long`, and the weight that stops it
//! (`docs/dev/scientific-hurdles.md` §6).
//!
//! Its energy is conserved whatever the step, so the energy report cannot see the blow-up coming.
//! What can is whether that energy bounds the motion: [`Params::energy_margin`].

use physsynth_core::string_geometric::{GeometricString, ParamError, Params};
use std::f64::consts::PI;

const L: f64 = 0.8;
const T: f64 = 180.0;
const RHO: f64 = 0.006;

/// Off the suite's canonical string, lossless, with the two polarizations detuned.
fn string(n: usize, ea: f64, lam_long: f64, theta: f64) -> Params {
    let fs = (ea / RHO).sqrt() * n as f64 / (L * lam_long);
    Params::new(
        L,
        T,
        RHO,
        fs,
        n as i64,
        ea,
        1.7,
        Some(2.3),
        0.0,
        0.0,
        None,
        None,
        theta,
        true,
        1e-15,
        60,
        false,
    )
    .unwrap()
}

fn plucked(p: Params, amp: f64) -> GeometricString {
    let x = p.grid();
    let zero = vec![0.0; p.nodes()];
    let tri = |peak: f64| -> Vec<f64> {
        x.iter()
            .map(|&xi| (xi / peak).min((L - xi) / (L - peak)))
            .collect()
    };
    let u: Vec<f64> = tri(0.2 * L).iter().map(|v| amp * v).collect();
    let w: Vec<f64> = tri(0.4 * L).iter().map(|v| 0.3 * amp * v).collect();
    let mut s = GeometricString::new(p);
    s.set_state(&u, &w, &zero, &[zero.clone(), zero.clone(), zero.clone()]);
    s
}

/// `rho/2 h sum d^2`, `d` a field's difference over the step.
fn kinetic(p: &Params, f: &[f64], prev: &[f64]) -> f64 {
    let d2: f64 = f.iter().zip(prev).map(|(a, b)| (a - b).powi(2)).sum();
    0.5 * p.rho * p.h * d2 / (p.k * p.k)
}

/// The whole potential of one instant, from the stretch alone: `EA/2 (Lambda - Lambda0)^2` less its
/// value at rest, and the bending.
fn potential(p: &Params, f: [&[f64]; 3]) -> f64 {
    let rest = 1.0 - p.t / p.ea;
    let mut v = 0.0;
    for i in 0..p.n {
        let d = |g: &[f64]| (g[i + 1] - g[i]) / p.h;
        let stretch = (1.0 + d(f[2])).hypot(d(f[0]).hypot(d(f[1])));
        v += 0.5 * p.ea * ((stretch - rest).powi(2) - (1.0 - rest).powi(2));
    }
    for (g, kappa) in [(f[0], p.kappa_u), (f[1], p.kappa_w)] {
        for i in 1..p.n {
            let curve = (g[i + 1] - 2.0 * g[i] + g[i - 1]) / (p.h * p.h);
            v += 0.5 * p.rho * (kappa * curve).powi(2);
        }
    }
    v * p.h
}

/// `E` is the mean of two potentials that cannot be negative, and for each field its kinetic energy
/// less a piece the time averaging takes. Checked on motions no string would make, where nothing is
/// small; then the margin against the worst piece there is, the zigzag.
#[test]
fn the_energy_is_the_potential_and_what_the_averaging_leaves_of_the_motion() {
    for (theta, theta_long, lam_long) in [(0.28, 0.28, 0.7), (0.31, 0.5, 6.0), (0.28, 0.37, 11.0)] {
        let p = string(14, 7.0e4, lam_long, theta)
            .with_theta_long(theta_long)
            .unwrap();
        let mut s = GeometricString::new(p.clone());
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut field = || -> Vec<f64> {
            let mut f: Vec<f64> = (0..p.nodes())
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    0.03 * ((seed >> 33) as f64 / 2f64.powi(31) - 0.5)
                })
                .collect();
            f[0] = 0.0;
            f[p.n] = 0.0;
            f
        };
        for f in [&mut s.u, &mut s.w, &mut s.v] {
            *f = field();
        }
        for f in [&mut s.u_prev, &mut s.w_prev, &mut s.v_prev] {
            *f = field();
        }
        let now = potential(&p, [&s.u, &s.w, &s.v]);
        let before = potential(&p, [&s.u_prev, &s.w_prev, &s.v_prev]);
        assert!(now > 0.0 && before > 0.0);
        let mut e = 0.5 * (now + before);
        let c2 = |t: f64| t / p.rho;
        for (f, prev, c2, kappa, theta) in [
            (&s.u, &s.u_prev, c2(T), 1.7, theta),
            (&s.w, &s.w_prev, c2(T), 2.3, theta),
            (&s.v, &s.v_prev, c2(7.0e4), 0.0, theta_long),
        ] {
            let d: Vec<f64> = f.iter().zip(prev).map(|(a, b)| a - b).collect();
            let slope: f64 = d.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
            let curve: f64 = d
                .windows(3)
                .map(|w| (w[2] - 2.0 * w[1] + w[0]).powi(2))
                .sum();
            let h2 = p.h * p.h;
            let stiff = c2 * slope / h2 + kappa * kappa * curve / (h2 * h2);
            e += kinetic(&p, f, prev) - 0.5 * p.rho * p.h * (0.5 - theta) * stiff;
        }
        let got = s.energy();
        assert!((got / e - 1.0).abs() < 1e-11, "{got} vs {e}");
    }
    // The fastest zigzag a grid holds, `sin(m pi / N)` with `m = N - 1`, falls just short of the bound.
    let worst = |p: &Params, stiff: f64, theta: f64| {
        let s2 = (0.5 * PI * (p.n - 1) as f64 / p.n as f64).sin().powi(2);
        1.0 - (0.5 - theta) * p.k * p.k * stiff * 4.0 * s2 / (p.h * p.h)
    };
    let p = string(60, 7.0e4, 3.0, 0.28);
    let zigzag = worst(&p, 7.0e4 / RHO, 0.28);
    assert!(p.energy_margin() < zigzag && p.energy_margin() > 1.01 * zigzag);
    // With the longitudinal field at 1/2 the stiffer polarization is what is left.
    let p = string(60, 7.0e4, 30.0, 0.28).with_theta_long(0.5).unwrap();
    let (lam, mu) = ((T / RHO).sqrt() * p.k / p.h, 2.3 * p.k / (p.h * p.h));
    let want = 1.0 - 0.22 * (4.0 * lam * lam + 16.0 * mu * mu);
    assert!((p.energy_margin() - want).abs() < 1e-12 * want.abs());
    // The default runs out at 1.066, where the warning had been put by trial.
    for (lam_long, bounded) in [(1.06, true), (1.07, false)] {
        assert_eq!(
            string(20, 7.0e4, lam_long, 0.28).energy_margin() > 0.0,
            bounded
        );
    }
}

/// Past the default's margin the string runs away with its books balanced until the solver fails too.
/// At one half on the longitudinal field alone, the same string conserves, and never moves faster
/// than its energy allows.
#[test]
fn half_on_the_longitudinal_field_stops_the_blow_up() {
    for (lam_long, amp) in [(10.0, 6e-3), (18.0, 4e-3)] {
        let run = |p: Params| {
            let margin = p.energy_margin();
            let mut s = plucked(p, amp);
            let e0 = s.energy();
            let (mut drift, mut fastest, mut unsolved) = (0.0f64, 0.0f64, 0);
            for _ in 0..200 {
                let r = s.step().unwrap().unwrap();
                // `tol_abs` is 1e-15 of the seed: this is a step not solved to 1e-12.
                let failed = r.residual.is_nan() || r.residual > 1e3 * r.tol_abs;
                // And the report says so: stopping at rounding must not cover for it.
                assert_eq!(r.converged, !failed, "{:e} of {:e}", r.residual, r.tol_abs);
                unsolved += usize::from(failed);
                drift = drift.max((s.energy() / e0 - 1.0).abs());
                let moving = kinetic(&s.p, &s.u, &s.u_prev)
                    + kinetic(&s.p, &s.w, &s.w_prev)
                    + kinetic(&s.p, &s.v, &s.v_prev);
                fastest = fastest.max(moving / e0);
            }
            println!("lam_long {lam_long}: margin {margin:.2}, drift {drift:.1e}, fastest {fastest:.2e}, {unsolved} unsolved");
            (margin, drift, fastest, unsolved)
        };
        let old = run(string(24, 9.0e4, lam_long, 0.28));
        assert!(old.0 < 0.0 && old.1 > 1.0 && old.2 > 1e3 && old.3 > 0);
        let new = run(string(24, 9.0e4, lam_long, 0.28)
            .with_theta_long(0.5)
            .unwrap());
        assert!(new.0 > 0.0);
        assert!(new.1 < 1e-10, "drift {:e}", new.1);
        assert!(new.2 * new.0 <= 1.0 + 1e-9, "{} of E", new.2);
        assert_eq!(new.3, 0);
    }
}

/// `EA = T` makes the string linear, and a longitudinal mode then steps as
/// `2 cos(w k)` with `2 - 2 cos(w k) = s / (1 + theta s)`, `s = (c k)^2 (4/h^2) sin^2(m pi / 2N)`.
#[test]
fn each_field_steps_at_its_own_weight() {
    let (n, m) = (20usize, 7.0);
    let base = string(n, T, 1.3, 0.28);
    let p = base.clone().with_theta_long(0.45).unwrap();
    assert_eq!((p.theta, p.theta_long), (0.28, 0.45));
    let zero = vec![0.0; n + 1];
    let mode: Vec<f64> = (0..=n)
        .map(|i| 1e-3 * (m * PI * i as f64 / n as f64).sin())
        .collect();
    let ratio = |p: &Params, longitudinal: bool| {
        let mut s = GeometricString::new(p.clone());
        let (u, v) = if longitudinal {
            (&zero, &mode)
        } else {
            (&mode, &zero)
        };
        s.set_state(u, &zero, v, &[zero.clone(), zero.clone(), zero.clone()]);
        let read = |s: &GeometricString| {
            if longitudinal {
                (s.v[3], s.v_prev[3])
            } else {
                (s.u[3], s.u_prev[3])
            }
        };
        for _ in 0..4 {
            s.step().unwrap();
        }
        let (now, before) = read(&s);
        s.step().unwrap();
        (read(&s).0 + before) / now
    };
    // The longitudinal read-out is this string's whole energy, at the same weight.
    let mut s = GeometricString::new(p.clone());
    s.set_state(
        &zero,
        &zero,
        &mode,
        &[zero.clone(), zero.clone(), zero.clone()],
    );
    s.step().unwrap();
    assert!((s.longitudinal_energy() / s.energy() - 1.0).abs() < 1e-12);

    let grid = 4.0 / (p.h * p.h) * (0.5 * m * PI / n as f64).sin().powi(2);
    let law = |stiff: f64, theta: f64| {
        let s = p.k * p.k * stiff;
        2.0 - s / (1.0 + theta * s)
    };
    let along = T / RHO * grid;
    assert!((ratio(&p, true) - law(along, 0.45)).abs() < 1e-10);
    assert!((ratio(&base, true) - law(along, 0.28)).abs() < 1e-10);
    assert!((law(along, 0.45) - law(along, 0.28)).abs() > 1e-2);
    assert!((ratio(&p, false) - law(along + 1.7 * 1.7 * grid * grid, 0.28)).abs() < 1e-10);

    // Its own weight given back is the string it was, to the bit.
    assert_eq!(base.clone().with_theta_long(0.28).unwrap(), base);
    for bad in [0.0, -0.1, 1.1] {
        assert_eq!(
            base.clone().with_theta_long(bad).err(),
            Some(ParamError::BadTheta(bad))
        );
    }
    assert!(base.with_theta_long(f64::NAN).is_err());
}

/// Above about 4 most steps cannot meet the bar: it is 1e-15 of the motion, and rounding alone leaves
/// more where `lam_long^2` multiplies the longitudinal field. They are solved, and the solver says so
/// and stops, where it used to factor sixty times and report a failure.
#[test]
fn a_step_solved_to_rounding_is_reported_solved_and_stops_there() {
    let mut s = plucked(
        string(24, 9.0e4, 14.0, 0.28).with_theta_long(0.5).unwrap(),
        8e-3,
    );
    let (mut missed, mut worst, mut most) = (0, 0.0f64, 0);
    for _ in 0..200 {
        let r = s.step().unwrap().unwrap();
        assert!(r.converged);
        assert_eq!(r.at_rounding, r.residual > r.tol_abs);
        most = most.max(r.iters);
        if r.at_rounding {
            missed += 1;
            worst = worst.max(1e-15 * r.residual / r.tol_abs);
        }
    }
    println!(
        "{missed} of 200 above the bar, the worst at {worst:.1e}, {most} factorizations at most"
    );
    assert!(missed > 100 && worst < 1e-13 && most < 30);
    assert_eq!(s.n_not_converged, 0);
}
