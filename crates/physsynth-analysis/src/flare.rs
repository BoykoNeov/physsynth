//! The whole sound field in a flaring tube, not one pressure per cross-section — the ruler for where
//! the bore's one-pressure theory stops being true (`docs/dev/cone-bore-plan.md` §8).
//!
//! In a rigid lossless tube of radius `r(x)` the pressure is expanded over each disc in the modes of a
//! cylinder that wide, `psi_n = J0(g_n s / r) / (sqrt(pi) r J0(g_n))`, `g_n` the zeros of `J1` and
//! `g_0 = 0`. With `P_n` the pressure's coefficients and `W_n` those of `-dp/dx`, the wave equation and
//! the wall's `dp/ds = r' dp/dx` are exactly
//!
//! ```text
//! P' = -W + (r'/r) G P,          W' = (k^2 - (g/r)^2) P - (r'/r) G^T W,
//! G_nn = 1,   G_mn = 2 g_n^2 / (g_n^2 - g_m^2)
//! ```
//!
//! (V. Pagneux, N. Amir and J. Kergomard, "A study of wave propagation in varying cross-section
//! waveguides by modal decomposition", J. Acoust. Soc. Am. 100 (1996) 2034, written with one flow
//! scale; derived again here.) One mode is Webster's equation. The ratio `Z` in `P = Z W` is carried
//! from the open end inward, where evanescent modes fade instead of growing.

use crate::bessel::jn_zeros;
use crate::complex::{cx, Cx};
use std::f64::consts::{LN_2, PI};

/// What the tube runs into at its wide end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// `p = 0` over the whole disc: everything comes back.
    Open,
    /// A cylinder as wide that never ends: nothing does.
    Endless,
}

type Matrix = Vec<Vec<Cx>>;

/// `G`, and the `g_n` it is made of.
struct Modes {
    g: Vec<f64>,
    couple: Vec<Vec<f64>>,
}

impl Modes {
    fn new(n: usize) -> Modes {
        let mut g = vec![0.0];
        g.extend(jn_zeros(1, n - 1));
        let couple = |i: usize, j: usize| {
            if i == j {
                1.0
            } else {
                2.0 * g[j] * g[j] / (g[j] * g[j] - g[i] * g[i])
            }
        };
        let couple = (0..n)
            .map(|i| (0..n).map(|j| couple(i, j)).collect())
            .collect();
        Modes { g, couple }
    }
}

/// `[P; W]` coefficients' slope, for as many columns as `p` has. `p[n][column]`.
fn slope(p: &Matrix, w: &Matrix, (r, dr): (f64, f64), k: f64, modes: &Modes) -> (Matrix, Matrix) {
    let g = &modes.g;
    let n = g.len();
    let a = dr / r;
    let columns = p[0].len();
    let mut dp = vec![vec![cx(0.0, 0.0); columns]; n];
    let mut dw = dp.clone();
    for i in 0..n {
        for j in 0..n {
            let (go, back) = (a * modes.couple[i][j], a * modes.couple[j][i]);
            for c in 0..columns {
                dp[i][c] = dp[i][c] + p[j][c] * go;
                dw[i][c] = dw[i][c] - w[j][c] * back;
            }
        }
        let along = k * k - (g[i] / r) * (g[i] / r);
        for c in 0..columns {
            dp[i][c] = dp[i][c] - w[i][c];
            dw[i][c] = dw[i][c] + p[i][c] * along;
        }
    }
    (dp, dw)
}

/// One Runge-Kutta step of length `h` (negative to go inward) from `x`.
fn step(
    radius: &dyn Fn(f64) -> (f64, f64),
    (x, h): (f64, f64),
    (p, w): (&Matrix, &Matrix),
    k: f64,
    g: &Modes,
) -> (Matrix, Matrix) {
    let add = |m: &Matrix, d: &Matrix, t: f64| -> Matrix {
        m.iter()
            .zip(d)
            .map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| a + b * t).collect())
            .collect()
    };
    let (mid, end) = (radius(x + 0.5 * h), radius(x + h));
    let k1 = slope(p, w, radius(x), k, g);
    let k2 = slope(&add(p, &k1.0, 0.5 * h), &add(w, &k1.1, 0.5 * h), mid, k, g);
    let k3 = slope(&add(p, &k2.0, 0.5 * h), &add(w, &k2.1, 0.5 * h), mid, k, g);
    let k4 = slope(&add(p, &k3.0, h), &add(w, &k3.1, h), end, k, g);
    let (mut p, mut w) = (p.clone(), w.clone());
    for (d, share) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
        p = add(&p, &d.0, share * h / 6.0);
        w = add(&w, &d.1, share * h / 6.0);
    }
    (p, w)
}

/// `a^-1 b`, by elimination.
fn solve(mut a: Matrix, mut b: Matrix) -> Matrix {
    let n = a.len();
    for i in 0..n {
        let best = (i..n)
            .max_by(|&u, &v| a[u][i].abs().total_cmp(&a[v][i].abs()))
            .expect("a square matrix");
        a.swap(i, best);
        b.swap(i, best);
        let (pivot, right) = (a[i].clone(), b[i].clone());
        for j in 0..n {
            if j != i {
                let f = a[j][i] / pivot[i];
                for (v, &u) in a[j].iter_mut().zip(&pivot).skip(i) {
                    *v = *v - f * u;
                }
                for (v, &u) in b[j].iter_mut().zip(&right) {
                    *v = *v - f * u;
                }
            }
        }
    }
    for i in 0..n {
        for v in &mut b[i] {
            *v = *v / a[i][i];
        }
    }
    b
}

/// The impedance `p / (rho0 c0 v)` a plane wave meets where a long cylinder runs into the flare at
/// `x = 0`, the flare ending at `l` in `exit`; `radius` gives `(r, r')`, `k = omega / c0`.
///
/// `modes = 1` is the one-pressure theory. The cylinder's own higher modes are let die away in it, so
/// `k r(0)` must be under 3.83.
///
/// # Panics
/// Without a mode or a step, or past that limit.
pub fn impedance(
    radius: &dyn Fn(f64) -> (f64, f64),
    l: f64,
    k: f64,
    exit: Exit,
    modes: usize,
    steps: usize,
) -> Cx {
    let set = Modes::new(modes);
    let g = &set.g;
    assert!(steps > 0 && k * radius(0.0).0 < 3.8317);
    let zero = cx(0.0, 0.0);
    let diagonal = |f: &dyn Fn(usize) -> Cx| -> Matrix {
        (0..modes)
            .map(|i| {
                (0..modes)
                    .map(|j| if i == j { f(i) } else { zero })
                    .collect()
            })
            .collect()
    };
    let wide = radius(l).0;
    // `W = j k_n P` in an endless cylinder; an evanescent mode's `j k_n` is real.
    let onward = |r: f64, n: usize| {
        let along = k * k - (g[n] / r) * (g[n] / r);
        if along > 0.0 {
            cx(0.0, along.sqrt())
        } else {
            cx((-along).sqrt(), 0.0)
        }
    };
    let mut z = match exit {
        Exit::Open => diagonal(&|_| zero),
        Exit::Endless => diagonal(&|n| cx(1.0, 0.0) / onward(wide, n)),
    };
    let one = diagonal(&|_| cx(1.0, 0.0));
    let h = l / steps as f64;
    let turned = |m: &Matrix| -> Matrix {
        (0..modes)
            .map(|i| m.iter().map(|row| row[i]).collect())
            .collect()
    };
    for i in (0..steps).rev() {
        let (p, w) = step(radius, ((i + 1) as f64 * h, -h), (&z, &one), k, &set);
        // Z = P W^-1, and Z is symmetric.
        z = solve(turned(&w), turned(&p));
    }
    // One unit of plane flow, and higher modes that only leave: `W_n = -kappa_n P_n`.
    let throat = radius(0.0).0;
    let mut a = one;
    for (i, row) in a.iter_mut().enumerate() {
        for m in 1..modes {
            row[m] = row[m] + z[i][m] * onward(throat, m);
        }
    }
    let p = solve(a, z.iter().map(|row| vec![row[0]]).collect());
    p[0][0] * cx(0.0, k)
}

/// The angle (rad, within half a turn) by which what lies past `x = 0` puts off the end of a plain tube:
/// with `p / (rho0 c0 v) = z` there, a tube of length `L` closed at the far side rings where
/// `k L + angle = (m - 1/2) pi`. A lossy end's angle is that of what it sends back.
pub fn delay(z: Cx) -> f64 {
    let one = cx(1.0, 0.0);
    let back = (one - z) / (one + z);
    -0.5 * back.im.atan2(back.re)
}

/// How far (cents) a resonance at `k` moves when the whole field is let into the flare the one-pressure
/// theory solved it with: negative is flat. The tube is a cylinder of length `neck`, closed at its far
/// side, running into the flare `radius` of length `l`.
///
/// Leaving modes out costs one over their number, so this is what four and eight point to.
pub fn cents_off(radius: &dyn Fn(f64) -> (f64, f64), l: f64, neck: f64, k: f64, exit: Exit) -> f64 {
    let steps = ((7.0 * l / radius(0.0).0) as usize).max(40);
    let at = |modes: usize, k: f64| delay(impedance(radius, l, k, exit, modes, steps));
    // An angle's change, within half a turn.
    let near = |d: f64| d - PI * (d / PI).round();
    let plain = at(1, k);
    let (four, eight) = (near(at(4, k) - plain), near(at(8, k) - plain));
    let shift = eight + near(eight - four);
    // `neck k + angle(k)` stays put: k moves by the shift over its slope.
    let e = 1e-3;
    let slope = neck * k + near(at(1, k * (1.0 + e)) - at(1, k * (1.0 - e))) / (2.0 * e);
    -1200.0 / LN_2 * shift / slope
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bessel::jn;

    /// `sin(k R)/R` from a cone's tip is an exact wave in the cone, whatever its angle, and is flat
    /// across no disc. Its own projections' slopes, against the equations: what is left is the modes
    /// left out, whose share falls as one over their number.
    #[test]
    fn a_spherical_wave_in_a_wide_cone_solves_the_equations() {
        let (tan, k, x) = (0.6, 40.0, 0.05);
        let modes = 64;
        let g = Modes::new(modes).g;
        let project = |x: f64| -> Vec<(f64, f64)> {
            let (r, n) = (tan * x, 8000);
            g.iter()
                .map(|&g| {
                    let (mut p, mut w) = (0.0, 0.0);
                    for i in 0..n {
                        let s = (i as f64 + 0.5) / n as f64;
                        let psi = jn(0, g * s) / jn(0, g) * 2.0 * PI.sqrt() * r * s / n as f64;
                        let far = x.hypot(s * r);
                        let here = (k * far).sin() / far;
                        p += here * psi;
                        w -= (k * (k * far).cos() - here) / far * x / far * psi;
                    }
                    (p, w)
                })
                .collect()
        };
        let d = 1e-4;
        let (now, before, after) = (project(x), project(x - d), project(x + d));
        let column = |f: &dyn Fn(&(f64, f64)) -> f64, n: usize| -> Matrix {
            now[..n].iter().map(|v| vec![cx(f(v), 0.0)]).collect()
        };
        let left = |n: usize, row: usize| {
            let (p, w) = (column(&|v| v.0, n), column(&|v| v.1, n));
            let (dp, dw) = slope(&p, &w, (tan * x, tan), k, &Modes::new(n));
            let (up, down) = (after[row], before[row]);
            let want = ((up.0 - down.0) / (2.0 * d), (up.1 - down.1) / (2.0 * d));
            let scale = (now[0].1.abs(), now[0].1.abs() / x);
            (
                (dp[row][0].re - want.0).abs() / scale.0,
                (dw[row][0].re - want.1).abs() / scale.1,
            )
        };
        for row in 0..3 {
            let (few, many) = (left(8, row), left(modes, row));
            println!(
                "row {row}: {:.1e} {:.1e} -> {:.1e} {:.1e}",
                few.0, few.1, many.0, many.1
            );
            assert!(few.0 > 1e-2 && many.0 < 0.15 * few.0);
            assert!(many.1 < 1e-5);
        }
    }

    const NECK: f64 = 0.011;
    fn bell(x: f64) -> (f64, f64) {
        let m = 11.0;
        (NECK * (m * x).cosh(), NECK * m * (m * x).sinh())
    }

    /// One mode is Webster's equation, whose flare `cosh m x` has a closed form.
    #[test]
    fn one_mode_is_the_one_pressure_theory() {
        for (k, l) in [(6.0f64, 0.13), (31.0, 0.17)] {
            // psi = r p = sin q(l - x), and p' = psi'/r at the throat, where r' = 0.
            let q2 = k * k - 121.0;
            let q = q2.abs().sqrt();
            let slope = if q2 < 0.0 {
                (q * l).tanh()
            } else {
                (q * l).tan()
            } / q;
            let z = impedance(&bell, l, k, Exit::Open, 1, 300);
            assert!(
                z.re.abs() < 1e-12 && (z.im / (k * slope) - 1.0).abs() < 1e-7,
                "{z:?}"
            );
        }
    }

    /// Whatever the field does inside, an open end sends everything back, and an endless one never more
    /// than arrived; a straight tube is felt by neither, and one put before the bell only takes its time.
    #[test]
    fn the_whole_field_keeps_its_books_and_knows_a_straight_tube() {
        let size = |z: Cx| (z - cx(1.0, 0.0)).abs() / (z + cx(1.0, 0.0)).abs();
        for k in [8.0, 55.0, 140.0] {
            let open = impedance(&bell, 0.15, k, Exit::Open, 6, 400);
            assert!((size(open) - 1.0).abs() < 1e-9);
            assert!(size(impedance(&bell, 0.15, k, Exit::Endless, 6, 400)) < 1.0);
            let straight = |_: f64| (NECK, 0.0);
            let z = impedance(&straight, 0.15, k, Exit::Endless, 6, 400);
            assert!((z - cx(1.0, 0.0)).abs() < 1e-9);
            assert!(cents_off(&straight, 0.15, 0.4, k, Exit::Open).abs() < 1e-6);
            // Long enough for the higher modes the throat lets out to die.
            let before = 0.03;
            let later = |x: f64| {
                if x < before {
                    (NECK, 0.0)
                } else {
                    bell(x - before)
                }
            };
            let far = impedance(&later, before + 0.15, k, Exit::Open, 6, 480);
            let turned = near_turn(delay(far) - delay(open) - k * before);
            assert!(turned.abs() < 1e-5, "{k}: {turned:e}");
        }
    }

    /// A flare that starts with a corner stirs the higher modes right at the throat, and they leak back
    /// into the tube: the same answer whether the tube is spelled out or taken as endless.
    #[test]
    fn a_corner_at_the_throat_leaks_into_the_tube() {
        let (l, k, before) = (0.05, 60.0, 0.03);
        let cone = |x: f64| (NECK + 0.7 * x, 0.7);
        let later = |x: f64| {
            if x < before {
                (NECK, 0.0)
            } else {
                cone(x - before)
            }
        };
        let here = delay(impedance(&cone, l, k, Exit::Open, 6, 500));
        let far = delay(impedance(&later, l + before, k, Exit::Open, 6, 800));
        let turned = near_turn(far - here - k * before);
        println!("{turned:e}");
        assert!(turned.abs() < 5e-4);
    }

    fn near_turn(d: f64) -> f64 {
        d - PI * (d / PI).round()
    }

    /// The shift against the resonances themselves, solved for with many modes.
    #[test]
    fn the_cents_are_the_resonances_own() {
        let (l, neck) = (0.15, 0.4);
        let solve = |modes: usize, from: f64| {
            let miss = |k: f64| {
                let z = impedance(&bell, l, k, Exit::Open, modes, 700);
                (neck * k).cos() - z.im * (neck * k).sin()
            };
            let (mut a, mut b) = (from, from * 0.999);
            let mut fa = miss(a);
            for _ in 0..12 {
                let fb = miss(b);
                if fb == fa {
                    break;
                }
                (a, b, fa) = (b, b - fb * (b - a) / (fb - fa), fb);
            }
            b
        };
        for guess in [3.2, 14.7, 27.0] {
            let plain = solve(1, guess);
            let (ten, twenty) = (solve(10, plain), solve(20, plain));
            let want = 1200.0 * ((2.0 * twenty - ten) / plain).log2();
            let got = cents_off(&bell, l, neck, plain, Exit::Open);
            println!("k {plain:.3}: {got:.3} cents, solved {want:.3}");
            assert!(want < -1.0 && (got - want).abs() < 0.03 * want.abs());
        }
    }
}
