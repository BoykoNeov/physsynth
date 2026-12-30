//! How far a bore with tone holes is from the theory of one (`docs/dev/tone-hole-plan.md`):
//! `cargo run --release -p physsynth-core --example tone_hole_probe`.
//!
//! For six holes over the lower half of a 16 mm tube, 0, 1 or 6 of them open, the first eight peaks of
//! the input impedance on two grids, in cents from `physsynth_analysis::tone_hole`.

use physsynth_analysis::tone_hole::{self as ruler, Hole};
use physsynth_analysis::tube::{cx, Air};
use physsynth_core::bore::{End, Params};
use physsynth_core::tone_hole::ToneHole;
use physsynth_core::wall_loss::AIR;
use physsynth_core::wind_tuning::input_impedance;
use std::fmt::Write;

const L: f64 = 0.6;
const A: f64 = 8e-3;
const RHO0: f64 = 1.2041;
const C0: f64 = 343.0;

fn report(b: f64, t: f64, open: usize) -> String {
    let air = Air {
        rho0: RHO0,
        c0: C0,
        mu: AIR.mu,
        prandtl: AIR.prandtl,
        gamma: AIR.gamma,
    };
    let at = [0.33, 0.37, 0.41, 0.45, 0.49, 0.53];
    let hole = |i: usize| (at[i], i + open >= at.len());
    let holes: Vec<Hole> = (0..at.len())
        .map(|i| Hole {
            x: hole(i).0,
            radius: b,
            height: t,
            open: hole(i).1,
        })
        .collect();
    let list: Vec<ToneHole> = (0..at.len())
        .map(|i| ToneHole {
            x: hole(i).0,
            radius: b,
            height: t,
            open: hole(i).1,
        })
        .collect();
    let z = |w: f64| ruler::input_impedance(w, L, A, &holes, &air);
    let want = ruler::peaks(z, 40.0, 10.0, 8);
    let mut out = format!("b {:.1} t {:2.0} mm, {open} open:", b * 1e3, t * 1e3);
    for f in &want {
        write!(out, " {f:7.1}").unwrap();
    }
    out += " Hz\n";
    for n in [128usize, 256] {
        let ends = Some((End::Closed, End::Unflanged));
        let p = Params::new(L, C0 * n as f64 / L, n, A, ends, 0.0, 0.0, RHO0, C0).unwrap();
        let p = p.with_walls(AIR).unwrap().with_tone_holes(&list).unwrap();
        let z = |w: f64| {
            let v = input_impedance(&p, w / (2.0 * std::f64::consts::PI)).unwrap();
            cx(v.re, v.im)
        };
        write!(out, "    N {n}, cents:    ").unwrap();
        for (g, w) in ruler::peaks(z, 40.0, 10.0, 8).iter().zip(&want) {
            write!(out, " {:+7.2}", 1200.0 * (g / w).log2()).unwrap();
        }
        out += "\n";
    }
    out
}

fn main() {
    let sizes = [(2.5e-3, 4e-3), (4e-3, 4e-3), (5.5e-3, 4e-3), (4e-3, 10e-3)];
    let jobs: Vec<_> = (sizes.iter())
        .map(|&(b, t)| {
            std::thread::spawn(move || [0, 1, 6].map(|open| report(b, t, open)).concat())
        })
        .collect();
    for job in jobs {
        print!("{}", job.join().unwrap());
    }
}
