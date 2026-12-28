//! The narrow-tube theory against things it was not built from (`docs/dev/wind-loss-plan.md`).

use physsynth_analysis::bessel::jn_zeros;
use physsynth_analysis::tube::{boundary_layer, cx, propagation, resonance, Air, Cx};
use std::f64::consts::PI;

const ONE: Cx = cx(1.0, 0.0);

/// `sum 4/(j^2 + jx)` over `J_m`'s zeros, the part past the last by the midpoint integral
/// `(4/pi) int dy/(y^2 + jx)`, expanded for `y^2 >> x`.
fn zero_sum(m: u32, x: f64) -> Cx {
    let zeros = jn_zeros(m, 600);
    let head = zeros
        .iter()
        .fold(cx(0.0, 0.0), |acc, j| acc + cx(4.0, 0.0) / cx(j * j, x));
    let y = zeros[599] + 0.5 * PI;
    head + cx(4.0 / (PI * y), -4.0 * x / (3.0 * PI * y.powi(3)))
}

#[test]
fn the_continued_fraction_is_the_sum_over_bessel_zeros() {
    for x in [0.3, 5.0, 90.0, 2.0e3, 3.0e4] {
        let f = boundary_layer(cx(x, 0.0));
        let e0 = (f - zero_sum(0, x)).abs() / f.abs();
        // The viscous kernel: the same F, through 1/(1-F), against J2's zeros.
        let k = ONE / (ONE - f);
        let e2 = (k - (ONE + cx(0.0, -8.0 / x) + zero_sum(2, x))).abs() / k.abs();
        println!("x = {x:e}: J0 {e0:.1e}, J2 {e2:.1e}");
        assert!(e0 < 1e-6 && e2 < 1e-6, "x = {x}: {e0:e}, {e2:e}");
    }
}

#[test]
fn the_wide_tube_limit_is_kirchhoffs() {
    // Gamma - jw/c -> (1+j) sqrt(w nu / 2) (1 + (gamma-1)/sqrt(Pr)) / (a c), relative O(1/sqrt x).
    let air = Air {
        rho0: 1.1,
        c0: 350.0,
        mu: 1.9e-5,
        prandtl: 0.68,
        gamma: 1.33,
    };
    let (a, w) = (0.05, 2.0 * PI * 4000.0);
    let g = propagation(cx(w, 0.0), a, &air);
    let nu = air.mu / air.rho0;
    let want =
        (0.5 * w * nu).sqrt() * (1.0 + (air.gamma - 1.0) / air.prandtl.sqrt()) / (a * air.c0);
    let layer = 1.0 / (w * a * a / nu).sqrt();
    assert!(
        (g.re / want - 1.0).abs() < 3.0 * layer,
        "{} vs {want}",
        g.re
    );
    assert!(((g.im - w / air.c0) / want - 1.0).abs() < 3.0 * layer);
}

#[test]
fn the_narrow_tube_limit_is_poiseuille_flow_and_isothermal_air() {
    // x -> 0: Z -> 8 mu / (pi a^4) and Y -> jw gamma S / (rho0 c0^2), so Gamma^2 has a closed form.
    let air = Air {
        rho0: 1.2,
        c0: 340.0,
        mu: 1.8e-5,
        prandtl: 0.7,
        gamma: 1.4,
    };
    let (a, w) = (2e-5, 2.0 * PI * 50.0);
    let g = propagation(cx(w, 0.0), a, &air);
    let g2 = g * g;
    let want = 8.0 * air.mu / (a * a) * w * air.gamma / (air.rho0 * air.c0 * air.c0);
    assert!(
        (g2.im / want - 1.0).abs() < 1e-2 && g2.re.abs() < 1e-2 * want,
        "{g2:?} vs {want}"
    );
}

#[test]
fn a_resonance_solves_its_own_equation_and_rings_as_its_attenuation_says() {
    let air = Air {
        rho0: 1.2041,
        c0: 343.0,
        mu: 1.81e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };
    for (l, a, m) in [(0.5, 0.008, 1), (2.0, 0.004, 3), (0.1, 0.004, 5)] {
        let kappa = (2 * m - 1) as f64 * PI / (2.0 * l);
        let (f, t60) = resonance(kappa, a, &air);
        let w = cx(2.0 * PI * f, 1000f64.ln() / t60);
        let miss = (propagation(w, a, &air) - cx(0.0, kappa)).abs() / kappa;
        assert!(miss < 1e-12, "{miss:e}");
        // To first order in the loss, the ring time is the attenuation at the real frequency
        // over the wave's speed; the two answers differ at second order.
        let alpha = propagation(cx(2.0 * PI * f, 0.0), a, &air).re;
        let rough = 1000f64.ln() / (alpha * air.c0);
        assert!((t60 / rough - 1.0).abs() < 0.06, "{t60} vs {rough}");
        assert!(f < kappa * air.c0 / (2.0 * PI));
    }
}
