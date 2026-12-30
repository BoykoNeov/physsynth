//! The pages' third tube: a cylinder ending in a bell (`docs/dev/cone-bore-plan.md` §8).
//!
//! The bore itself carries any shape and `tests/cone.rs` holds it to that. Here is what is the bell's:
//! its outline, its partials against a closed form, its walls against Kirchhoff's integrated tube, its
//! books, and the note it is tuned to.

use physsynth_analysis::horn;
use physsynth_analysis::tube::Air;
use physsynth_core::bore::{Bore, End};
use physsynth_core::wall_loss::WallAir;
use physsynth_core::wind_tuning::{tube_resonance, RealTube, Shape, BELL_RATIO, BELL_SHARE};
use std::f64::consts::PI;

const GAS: WallAir = WallAir {
    mu: 2.3e-5,
    prandtl: 0.66,
    gamma: 1.33,
};

/// Off the pages' defaults in width, grid and gas.
const TUBE: RealTube = RealTube {
    shape: Shape::Bell,
    radius: 0.0067,
    n: 160,
    end: End::Unflanged,
    rho0: 0.9,
    c0: 371.0,
    air: GAS,
    holes: None,
};

/// The radius the pages promise: straight for three quarters, then `cosh` to three times the width.
fn radius(x: f64, l: f64) -> f64 {
    let rate = (3.0 + 8f64.sqrt()).ln() / (0.25 * l);
    0.0067 * (rate * (x - 0.75 * l).max(0.0)).cosh()
}

#[test]
fn the_bell_has_the_shape_it_says() {
    let l = 0.83;
    let p = TUBE.at(l).unwrap();
    assert_eq!(
        (BELL_RATIO, BELL_SHARE, TUBE.mouthpiece()),
        (3.0, 0.25, 0.0)
    );
    assert!((TUBE.open_radius() - 0.0201).abs() < 1e-15 && (p.radius - 0.0201).abs() < 1e-14);
    assert!(p.walls.is_some() && p.bc_right == End::Unflanged);
    for (i, r) in p.r_node.iter().enumerate() {
        let want = radius(l * i as f64 / 160.0, l);
        assert!((r / want - 1.0).abs() < 1e-12, "node {i}: {r} vs {want}");
    }
    // The bell handed out by itself is that tube's end, and its slope is its own.
    let (long, bell) = TUBE.bell(l).unwrap();
    assert!((long - 0.25 * l).abs() < 1e-15);
    for x in [0.0, 0.3 * long, long] {
        assert!((bell(x).0 - radius(0.75 * l + x, l)).abs() < 1e-14);
        let d = 1e-6;
        let slope = (bell(x + d).0 - bell(x - d).0) / (2.0 * d);
        assert!((bell(x).1 - slope).abs() < 1e-7);
    }
    for shape in [Shape::Cylinder, Shape::Cone] {
        assert!(RealTube { shape, ..TUBE }.bell(l).is_none());
    }
}

/// Partial `m` (Hz) of the lossless shape, `p = 0` at the mouth. In the bell `psi = r p` has the
/// wavenumber `q`, `q^2 = k^2 - rate^2`, and starts with no slope of its own, so
/// `cos(k neck) cos(q bell) = (k/q) sin(k neck) sin(q bell)`.
fn exact(l: f64, m: usize) -> f64 {
    let (neck, bell) = (0.75 * l, 0.25 * l);
    let rate = 3f64.acosh() / bell;
    let miss = |k: f64| {
        let q2 = k * k - rate * rate;
        let q = q2.abs().sqrt();
        let (c, s) = if q2 < 0.0 {
            ((q * bell).cosh(), (q * bell).sinh() / q)
        } else {
            ((q * bell).cos(), (q * bell).sin() / q)
        };
        (k * neck).cos() * c - k * (k * neck).sin() * s
    };
    let step = 0.1003 / l;
    let mut k = 0.0;
    let mut seen = 0;
    loop {
        if (miss(k) > 0.0) != (miss(k + step) > 0.0) {
            seen += 1;
            if seen == m {
                break;
            }
        }
        k += step;
    }
    let (mut lo, mut hi) = (k, k + step);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if (miss(lo) > 0.0) == (miss(mid) > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo * 371.0 / (2.0 * PI)
}

#[test]
fn the_bells_partials_are_the_closed_forms_and_close_in_at_second_order() {
    let l = 0.83;
    let fine = RealTube { n: 320, ..TUBE };
    let mut ratios = Vec::new();
    for m in 1..=6 {
        let want = exact(l, m);
        let off = |t: &RealTube| 1200.0 * (t.ideal_partial(l, m).unwrap() / want).log2();
        let (a, b) = (off(&TUBE), off(&fine));
        println!("partial {m}: {want:.2} Hz, {a:+.4} then {b:+.4} cents");
        assert!(a.abs() < 0.2 && (3.5..4.5).contains(&(a / b)));
        ratios.push(want / exact(l, 1));
        let far = TUBE.ideal_partial(3.0 * l, m).unwrap();
        assert!((3.0 * far / TUBE.ideal_partial(l, m).unwrap() - 1.0).abs() < 1e-10);
    }
    println!("{ratios:.3?}");
    // The low ones still a clarinet's, the high ones crowding where the bell lets them in.
    assert!((ratios[1] - 2.975).abs() < 1e-3 && (ratios[2] - 4.862).abs() < 1e-3);
    assert!(ratios[5] - ratios[4] < 1.75);
}

#[test]
fn the_bells_walls_pull_and_ring_as_kirchhoffs_do() {
    let l = 0.61;
    let tube = RealTube {
        end: End::Open,
        ..TUBE
    };
    let gas = Air {
        rho0: 0.9,
        c0: 371.0,
        mu: GAS.mu,
        prandtl: GAS.prandtl,
        gamma: GAS.gamma,
    };
    for m in [1, 3, 5] {
        let (f, t60) = tube_resonance(&tube.at(l).unwrap(), m).unwrap();
        let (g, u) = horn::lossy(&|x| radius(x, l), l, &gas, f, 1600);
        let cents = 1200.0 * (f / g).log2();
        println!(
            "partial {m}: {cents:+.3} cents, ring time {:+.2e}",
            t60 / u - 1.0
        );
        assert!(cents.abs() < 0.2 && (t60 / u - 1.0).abs() < 2e-3);
        assert!(1200.0 * (g / exact(l, m)).log2() < -5.0);
    }
}

#[test]
fn the_bells_books_close() {
    let p = TUBE.at(0.61).unwrap();
    let mut b = Bore::new(p);
    let start: Vec<f64> = (0..=160)
        .map(|i| (-((i as f64 - 50.0) / 9.0).powi(2)).exp())
        .collect();
    b.set_state(&start, &[0.0; 160]);
    // The start-up half step has already lost a little to the walls.
    let e0 = b.energy() + b.wall_loss();
    let mut worst = 0.0f64;
    for _ in 0..6000 {
        b.step(None);
        worst = worst.max(((b.energy() + b.wall_loss()) / e0 - 1.0).abs());
    }
    println!("{worst:.1e}, {:.3} radiated", b.radiated_energy() / e0);
    assert!(worst < 1e-10 && b.radiated_energy() > 0.02 * e0);
}

#[test]
fn the_tuned_bell_sounds_its_pitch() {
    for (end, f0) in [(End::Unflanged, 233.0), (End::Open, 91.0)] {
        let tube = RealTube { end, ..TUBE };
        let l = tube.length_for(f0).unwrap();
        let (f, _) = tube_resonance(&tube.at(l).unwrap(), 1).unwrap();
        assert!((f / f0 - 1.0).abs() < 1e-11, "{f} for {f0}");
        // Longer than the cylinder: the low notes turn back inside the bell.
        assert!(l > 1.05 * 371.0 / (4.0 * f0));
        assert!(exact(l, 1) > 1.001 * f0);
    }
}
