//! Tone holes on a cone (`docs/dev/tone-hole-plan.md` §10):
//! `cargo run --release -p physsynth-core --example cone_holes_probe`.
//!
//! First the bore against `physsynth_analysis::tone_hole`: the first peaks of the input impedance of the
//! reed page's cone, its six holes placed for a scale, in cents. Then what the page's reed plays on it: at
//! each breath, for each step of the scale, how far the played note is from the tube's own (cents), `-` if
//! it is silent and `*` if it has jumped to another partial.

use physsynth_analysis::tone_hole::{self as ruler, Hole};
use physsynth_analysis::tube::{cx, Air};
use physsynth_core::bore::{Bore, End};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::wall_loss::AIR;
use physsynth_core::wind_tuning::{
    input_impedance, read_played_note, tube_resonance, Heard, RealTube, Shape,
};
use std::f64::consts::PI;
use std::fmt::Write;

const RHO0: f64 = 1.2041;
const C0: f64 = 343.0;

fn cone(mm: f64, l: f64, n: usize) -> Result<RealTube, String> {
    let bare = RealTube {
        shape: Shape::Cone,
        radius: 5e-4 * mm,
        n,
        end: End::Unflanged,
        rho0: RHO0,
        c0: C0,
        air: AIR,
        holes: None,
    };
    bare.with_scale(l, &[0.0; 7]).map_err(|e| e.to_string())
}

fn lifted(tube: &RealTube, count: usize) -> RealTube {
    tube.fingered(&std::array::from_fn(|i| i + count >= 6))
}

fn peaks(mm: f64, l: f64) -> String {
    let air = Air {
        rho0: RHO0,
        c0: C0,
        mu: AIR.mu,
        prandtl: AIR.prandtl,
        gamma: AIR.gamma,
    };
    let mut out = String::new();
    let tube = match cone(mm, l, 128) {
        Ok(t) => t,
        Err(e) => return format!("{mm} mm, {l} m: {e}\n"),
    };
    for count in [0, 1, 3, 6] {
        let tube = lifted(&tube, count);
        let holes = tube.holes.unwrap().map(|h| Hole {
            x: h.x,
            radius: h.radius,
            height: h.height,
            open: h.open,
        });
        let z =
            |w: f64| ruler::tapered_impedance(w, l, &|x| tube.radius_at(l, x), &holes, &air, 200);
        let want = ruler::peaks(z, 40.0, 20.0, 4);
        write!(out, "{mm} mm, {l} m, {count} open:").unwrap();
        want.iter().for_each(|f| write!(out, " {f:7.1}").unwrap());
        for n in [128, 256] {
            let p = RealTube { n, ..tube }.at(l).unwrap();
            let z = |w: f64| {
                let v = input_impedance(&p, w / (2.0 * PI)).unwrap();
                cx(v.re, v.im)
            };
            write!(out, "  | N {n}:").unwrap();
            for (g, w) in ruler::peaks(z, 40.0, 20.0, 4).iter().zip(&want) {
                write!(out, " {:+6.2}", 1200.0 * (g / w).log2()).unwrap();
            }
        }
        out += "\n";
    }
    out
}

fn blown(mm: f64, l: f64) -> String {
    let tube = match cone(mm, l, 128) {
        Ok(t) => t,
        Err(e) => return format!("{mm} mm, {l} m: {e}\n"),
    };
    let mut out = String::new();
    for breath in [0.4, 0.51, 0.6, 0.7] {
        write!(out, "{mm} mm, {l} m, breath {breath}:").unwrap();
        for count in 0..=6 {
            let p = lifted(&tube, count).at(l).unwrap();
            let (own, _) = tube_resonance(&p, 1).unwrap();
            // The reed page's own reed.
            let r =
                reed::Params::new(&p, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, 4e-4, 1e-10, 60).unwrap();
            let closing = r.p_closing;
            let steps = (0.4 * p.fs) as usize;
            let fs = p.fs;
            let mut s = ReedBore::new(r, Bore::new(p), breath * closing);
            let heard: Vec<f64> = (0..steps)
                .map(|_| {
                    s.step().unwrap();
                    s.mouthpiece_pressure()
                })
                .collect();
            match read_played_note(&heard, fs, closing, 0.4, 0.02, own) {
                Heard::Note { f, .. } => {
                    let c = 1200.0 * (f / own).log2();
                    let mark = if c.abs() > 600.0 { "*" } else { " " };
                    write!(out, " {c:+6.0}{mark}").unwrap();
                }
                _ => out += "      - ",
            }
        }
        out += "\n";
    }
    out
}

fn main() {
    let tubes = [
        (8.0, 0.3),
        (12.0, 0.3),
        (16.0, 0.3),
        (8.0, 0.6),
        (12.0, 0.6),
        (16.0, 0.6),
        (20.0, 0.6),
        (12.0, 1.2),
        (16.0, 1.2),
        (20.0, 1.2),
    ];
    for ask in [peaks as fn(f64, f64) -> String, blown] {
        std::thread::scope(|s| {
            let jobs = tubes.map(|(mm, l)| s.spawn(move || ask(mm, l)));
            jobs.into_iter()
                .for_each(|j| print!("{}", j.join().unwrap()));
        });
    }
}
