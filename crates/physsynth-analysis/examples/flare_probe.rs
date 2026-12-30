//! Where does one pressure per cross-section stop being true in a bell?
//! (`docs/dev/cone-bore-plan.md` §8)
//!
//! For a cylinder running into a `cosh` bell: each partial of the one-pressure theory, and how far the
//! whole sound field puts it, with the bell's mouth held at `p = 0` and with it running into an endless
//! tube. The real mouth does some of each.
//!
//! `cargo run --release -p physsynth-analysis --example flare_probe`

use physsynth_analysis::flare::{cents_off, Exit};
use std::f64::consts::PI;

const C0: f64 = 343.0;

/// Partial `m`'s wavenumber: `cos(k neck) = (k / q) sin(k neck) tan(q l)`, by scanning for the root.
fn partial(neck: f64, l: f64, rate: f64, m: usize) -> f64 {
    let miss = |k: f64| {
        let q2 = k * k - rate * rate;
        let q = q2.abs().sqrt().max(1e-9);
        let (c, s) = if q2 < 0.0 {
            (1.0, (q * l).tanh() / q)
        } else {
            ((q * l).cos(), (q * l).sin() / q)
        };
        (k * neck).cos() * c - k * (k * neck).sin() * s
    };
    let (mut k, d, mut seen) = (0.0, 0.01, 0);
    loop {
        if (miss(k) > 0.0) != (miss(k + d) > 0.0) {
            seen += 1;
            if seen == m {
                let (mut lo, mut hi) = (k, k + d);
                for _ in 0..50 {
                    let mid = 0.5 * (lo + hi);
                    if (miss(lo) > 0.0) != (miss(mid) > 0.0) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return lo;
            }
        }
        k += d;
    }
}

fn main() {
    for (ratio, share) in [
        (3.0f64, 0.15),
        (3.0, 0.25),
        (4.0, 0.1),
        (4.0, 0.2),
        (4.0, 0.3),
        (5.0, 0.2),
    ] {
        println!(
            "\nopens {ratio} times over the last {share} of the tube: cents, mouth open / endless"
        );
        for (width, l) in [
            (0.016, 0.3),
            (0.016, 0.6),
            (0.016, 1.2),
            (0.008, 0.6),
            (0.02, 0.6),
        ] {
            let (a, bell) = (0.5 * width, share * l);
            let rate = ratio.acosh() / bell;
            let radius = |x: f64| (a * (rate * x).cosh(), a * rate * (rate * x).sinh());
            print!("  {:2.0} mm, {l} m:", 1e3 * width);
            for m in [1, 2, 3, 4, 5, 6, 8, 12] {
                let k = partial(l - bell, bell, rate, m);
                let off = |e| cents_off(&radius, bell, l - bell, k, e);
                let hz = k * C0 / (2.0 * PI);
                print!(
                    "  {hz:.0} Hz {:.1}/{:.1}",
                    off(Exit::Open),
                    off(Exit::Endless)
                );
            }
            println!();
        }
    }
}
