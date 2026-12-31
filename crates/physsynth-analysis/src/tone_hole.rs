//! What a tone hole does to a tube — the ruler for the bore's holes (`docs/dev/tone-hole-plan.md`).
//!
//! A hole of radius `b` drilled through a wall of thickness `t` into a tube of radius `a` is, to a wave
//! much longer than it is wide, a T: half a series impedance, a shunt, the other half (Keefe 1982).
//! With `d = b/a`, `Zc = rho0 c0 / pi a^2` and `Zh = rho0 c0 / pi b^2`,
//!
//! ```text
//! Za = j k t_a Zc                  the main flow finds more room: t_a < 0
//! Zs = j Zh k t_i + Z_chimney      the flow turning in, then the chimney t + t_m, shut or radiating
//! ```
//!
//! The lengths are Lefebvre and Scavone's fits to finite elements (JASA 131, 3153, 2012) and
//! Dalmont, Nederveen and Joly's to measurement (JSV 244, 505, 2001), as printed in arXiv
//! 2409.04853, eqs. B4 to B10. `t_m`, the volume between a flat disc and the round tube, is integrated
//! here (its eqs. 8 to 10). The wall losses are Kirchhoff's, in the chimney too, and both openings
//! Levine and Schwinger's.
//!
//! Not in it: sound passing from one hole to the next through the air outside, and a hole's own
//! nonlinearity when blown hard. Time dependence is `exp(+j omega t)`; the frequency is real.

use crate::open_end;
use crate::tube::{cx, propagation, wall_factors, Air, Cx};
use std::f64::consts::PI;

/// One hole.
#[derive(Debug, Clone, Copy)]
pub struct Hole {
    /// Its middle, from the closed end (m).
    pub x: f64,
    /// Its radius (m).
    pub radius: f64,
    /// The wall it is drilled through (m).
    pub height: f64,
    /// No finger on it.
    pub open: bool,
}

/// The series length `t_a` (m), negative.
pub fn series_length(a: f64, h: &Hole) -> f64 {
    let (b, d) = (h.radius, h.radius / a);
    let shape = if h.open {
        -0.35 + 0.06 * (2.7 * h.height / b).tanh()
    } else {
        -0.12 - 0.17 * (2.4 * h.height / b).tanh()
    };
    shape * b * d * d
}

/// The inner length `t_i` (m) at `ka = omega a / c0`.
pub fn inner_length(a: f64, h: &Hole, ka: f64) -> f64 {
    let d = h.radius / a;
    let still = [0.822, -0.095, -1.566, 2.138, -1.640, 0.502]
        .iter()
        .rev()
        .fold(0.0, |s, c| s * d + c);
    let rise = ka * (0.17 + ka * (0.92 + ka * (0.16 - 0.29 * ka)));
    still * h.radius * (1.0 + (1.0 - 4.56 * d + 6.55 * d * d) * rise)
}

/// How far a cylinder of radius `r` falls away under a disc of radius `b` laid on it, on average.
fn sagitta(r: f64, b: f64) -> f64 {
    let n = 400;
    // y = b sin(u): the disc's own edge is smooth in u.
    let term = |i: usize| {
        let u = PI * ((i as f64 + 0.5) / n as f64 - 0.5);
        let y = b * u.sin();
        u.cos().powi(2) * (y * y / (r + (r * r - y * y).sqrt()))
    };
    2.0 / n as f64 * (0..n).map(term).sum::<f64>()
}

/// The matching length `t_m` (m): what the chimney gains at the bore, less what it lacks outside.
pub fn matching_length(a: f64, h: &Hole) -> f64 {
    sagitta(a, h.radius) - sagitta(a + h.height, h.radius)
}

/// The radiation length `t_r` (m) of an opening in the side of a cylinder.
pub fn radiation_length(a: f64, h: &Hole) -> f64 {
    let b = h.radius;
    0.8216 * b - 0.47 * b * (b / (a + h.height)).powf(0.8)
}

/// `(Zc, Gamma)` of a tube of radius `a`.
fn line(omega: f64, a: f64, air: &Air) -> (Cx, Cx) {
    let w = cx(omega, 0.0);
    let (series, shunt) = wall_factors(w, a, air);
    let z0 = air.rho0 * air.c0 / (PI * a * a);
    ((series / shunt).sqrt() * z0, propagation(w, a, air))
}

/// `z` seen through a length `l` of tube; `None` is a shut end.
fn through(z: Option<Cx>, (zc, gamma): (Cx, Cx), l: f64) -> Cx {
    let back = (gamma * (-2.0 * l)).exp();
    let one = cx(1.0, 0.0);
    let r = z.map_or(one, |z| (z - zc) / (z + zc)) * back;
    zc * (one + r) / (one - r)
}

/// The hole's shunt impedance (Pa s/m^3).
pub fn shunt(omega: f64, a: f64, h: &Hole, air: &Air) -> Cx {
    let (k, b) = (omega / air.c0, h.radius);
    let zh = air.rho0 * air.c0 / (PI * b * b);
    let outside = h.open.then(|| {
        // A plain pipe's end, with the flange's own length in place of the pipe's.
        let still = 0.612_701_035_9 * b;
        (open_end::impedance(k * b) + cx(0.0, k * (radiation_length(a, h) - still))) * zh
    });
    // The walls rub on the chimney itself; `t_m` is added to the shut volume and the moving air alike.
    let chimney = h.height + matching_length(a, h);
    cx(0.0, k * inner_length(a, h, k * a) * zh) + through(outside, line(omega, b, air), chimney)
}

/// The impedance (Pa s/m^3) at the left end of a cylinder of radius `a` and length `l`, open at the
/// other, with `holes` in order along it.
pub fn input_impedance(omega: f64, l: f64, a: f64, holes: &[Hole], air: &Air) -> Cx {
    let k = omega / air.c0;
    let z0 = air.rho0 * air.c0 / (PI * a * a);
    let one = cx(1.0, 0.0);
    let mut z = open_end::impedance(k * a) * z0;
    let mut at = l;
    for h in holes.iter().rev() {
        z = through(Some(z), line(omega, a, air), at - h.x);
        let half = cx(0.0, 0.5 * k * series_length(a, h) * z0);
        z = one / (one / shunt(omega, a, h, air) + one / (z + half)) + half;
        at = h.x;
    }
    through(Some(z), line(omega, a, air), at)
}

/// As [`input_impedance`], for a tube whose radius at `x` is `radius(x)`: Kirchhoff's equations `p' = -Z U`,
/// `U' = -Y p`, integrated from the open end back to the closed one (Runge-Kutta, `steps` over the length),
/// with each hole the T it is in a cylinder as wide as the tube there.
pub fn tapered_impedance(
    omega: f64,
    l: f64,
    radius: &dyn Fn(f64) -> f64,
    holes: &[Hole],
    air: &Air,
    steps: usize,
) -> Cx {
    let (k, w) = (omega / air.c0, cx(omega, 0.0));
    let z_of = |a: f64| air.rho0 * air.c0 / (PI * a * a);
    // How fast `z = p / U` changes towards the closed end.
    let slope = |x: f64, z: Cx| {
        let a = radius(x);
        let (series, shunt) = wall_factors(w, a, air);
        cx(0.0, k * z_of(a)) * series - cx(0.0, k / z_of(a)) * shunt * z * z
    };
    // The same for `y = 1 / z`, taken where the pressure is the larger: one of the two is always small.
    let slope_y = |x: f64, y: Cx| {
        let a = radius(x);
        let (series, shunt) = wall_factors(w, a, air);
        cx(0.0, k / z_of(a)) * shunt - cx(0.0, k * z_of(a)) * series * y * y
    };
    let one = cx(1.0, 0.0);
    let back = |mut z: Cx, from: f64, to: f64| {
        let count = ((from - to) / l * steps as f64).ceil().max(1.0);
        let h = (from - to) / count;
        for i in 0..count as usize {
            let x = from - i as f64 * h;
            let runge = |f: &dyn Fn(f64, Cx) -> Cx, v: Cx| {
                let k1 = f(x, v);
                let k2 = f(x - 0.5 * h, v + k1 * (0.5 * h));
                let k3 = f(x - 0.5 * h, v + k2 * (0.5 * h));
                let k4 = f(x - h, v + k3 * h);
                v + (k1 + (k2 + k3) * 2.0 + k4) * (h / 6.0)
            };
            z = if z.abs() > z_of(radius(x)) {
                one / runge(&slope_y, one / z)
            } else {
                runge(&slope, z)
            };
        }
        z
    };
    let mut z = open_end::impedance(k * radius(l)) * z_of(radius(l));
    let mut at = l;
    for h in holes.iter().rev() {
        let a = radius(h.x);
        z = back(z, at, h.x);
        let half = cx(0.0, 0.5 * k * series_length(a, h) * z_of(a));
        z = one / (one / shunt(omega, a, h, air) + one / (z + half)) + half;
        at = h.x;
    }
    back(z, at, 0.0)
}

/// The first `count` peaks of `|z|` from `lo` upward, in Hz, scanned every `step` and closed in on.
pub fn peaks(z: impl Fn(f64) -> Cx, lo: f64, step: f64, count: usize) -> Vec<f64> {
    let size = |f: f64| z(2.0 * PI * f).abs();
    let mut found = Vec::new();
    let (mut f, mut before, mut here) = (lo + step, size(lo), size(lo + step));
    while found.len() < count && f < 1e5 {
        let next = size(f + step);
        if here > before && here >= next {
            let (mut l, mut r) = (f - step, f + step);
            while r - l > 1e-7 * f {
                let (p, q) = (l + (r - l) / 3.0, r - (r - l) / 3.0);
                if size(p) < size(q) {
                    l = p;
                } else {
                    r = q;
                }
            }
            found.push(0.5 * (l + r));
        }
        (before, here, f) = (here, next, f + step);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const AIR: Air = Air {
        rho0: 1.2041,
        c0: 343.0,
        mu: 1.81e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };

    fn hole(x: f64, radius: f64, height: f64, open: bool) -> Hole {
        Hole {
            x,
            radius,
            height,
            open,
        }
    }

    #[test]
    fn a_deep_hole_does_not_know_whether_it_is_shut() {
        let (o, c) = (hole(0.0, 3e-3, 0.03, true), hole(0.0, 3e-3, 0.03, false));
        let (o, c) = (series_length(8e-3, &o), series_length(8e-3, &c));
        assert!((o / c - 1.0).abs() < 1e-4 && o < 0.0, "{o} {c}");
    }

    #[test]
    fn a_small_hole_in_a_wide_tube_is_a_hole_in_a_wall() {
        // Inside, a flanged pipe's 0.82 b; and the matching volume goes.
        let h = hole(0.0, 1e-5, 4e-3, true);
        assert!((inner_length(1e-2, &h, 0.0) / 1e-5 - 0.822).abs() < 1e-3);
        assert!((radiation_length(1e-2, &h) / 1e-5 - 0.8216).abs() < 5e-3);
        assert!(matching_length(1e-2, &h) < 1e-3 * 1e-5);
    }

    #[test]
    fn the_matching_volume_is_nederveens() {
        // Eq. B9, a fit: b d / 8 (1 + 0.207 d^3), and what is lacking outside likewise.
        for (a, b, t) in [
            (8e-3, 2e-3, 4e-3),
            (8e-3, 5.5e-3, 3e-3),
            (7e-3, 4.4e-3, 9e-3),
        ] {
            let fit = |r: f64| b * b / (8.0 * r) * (1.0 + 0.207 * (b / r).powi(3));
            let got = matching_length(a, &hole(0.0, b, t, true));
            assert!((got / (fit(a) - fit(a + t)) - 1.0).abs() < 0.02, "{got}");
        }
    }

    #[test]
    fn a_tube_marched_is_the_tube_multiplied() {
        // A cylinder both ways; its walls and holes with it.
        let holes = [hole(0.31, 4e-3, 4e-3, true), hole(0.45, 3e-3, 6e-3, false)];
        for w in [900.0, 2.3e3, 9.1e3, 2.2e4] {
            let want = input_impedance(w, 0.6, 8e-3, &holes, &AIR);
            let got = tapered_impedance(w, 0.6, &|_| 8e-3, &holes, &AIR, 2000);
            assert!(((got - want) / want).abs() < 1e-6, "{w}: {got:?} {want:?}");
        }
    }

    #[test]
    fn a_cone_marched_is_the_spherical_waves() {
        // Walls next to nothing, so `p = psi / r` with `psi` a plain sine, and the open end's own load.
        let thin = Air { mu: 1e-9, ..AIR };
        let (l, from, to) = (0.6, 6e-3, 21e-3);
        let m = (to - from) / l;
        for w in [700.0, 1900.0, 5200.0, 9400.0] {
            let k = w / AIR.c0;
            let z_of = |a: f64| AIR.rho0 * AIR.c0 / (PI * a * a);
            let load = open_end::impedance(k * to) * z_of(to);
            // From the mouth: psi = r p, psi' = r' p + r p', and p' = -j k Z0 U.
            let (psi, slope) = (load * to, load * m - cx(0.0, k * z_of(to) * to));
            let (s, c) = (k * l).sin_cos();
            let (psi0, slope0) = (psi * c - slope * (s / k), psi * (k * s) + slope * c);
            let p = psi0 * (1.0 / from);
            let u = (slope0 - p * m) * (1.0 / from) * cx(0.0, 1.0 / (k * z_of(from)));
            let got = tapered_impedance(w, l, &|x| from + m * x, &[], &thin, 400);
            let miss = ((got - p / u) / (p / u)).abs();
            println!("{w}: {miss:.1e}");
            assert!(miss < 5e-3, "{w}: {miss}");
        }
    }

    #[test]
    fn a_wide_open_hole_cuts_the_tube_and_a_shut_one_only_flattens_it() {
        let f = |holes: &[Hole]| {
            let z = |w: f64| input_impedance(w, 0.6, 8e-3, holes, &AIR);
            peaks(z, 40.0, 5.0, 1)[0]
        };
        let plain = f(&[]);
        let shut = f(&[hole(0.4, 4e-3, 4e-3, false)]);
        let open = f(&[hole(0.4, 4e-3, 4e-3, true)]);
        // Kept open and shrunk to nothing it is not there.
        let pin = f(&[hole(0.4, 1e-6, 4e-3, true)]);
        assert!((pin / plain - 1.0).abs() < 1e-6);
        assert!(shut < plain && shut > 0.99 * plain, "{shut} {plain}");
        // Between the tube cut at the hole and the whole one, nearer the cut.
        let cut = plain * 0.6049 / 0.4049;
        assert!(open < cut && open > 0.5 * (cut + plain), "{open} {cut}");
    }
}
