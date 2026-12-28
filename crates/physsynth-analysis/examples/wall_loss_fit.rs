//! Fits the bore's wall-loss branch tables (`docs/dev/wind-loss-plan.md` §3).
//!
//! ```text
//! cargo run --release -p physsynth-analysis --example wall_loss_fit [-- <branches>]
//! ```
//!
//! The two boundary-layer kernels are, exactly, infinite sums of positive relaxations,
//!
//! ```text
//! viscous:  1/(1-F(x)) - 1 - 8/(jx) = sum_n 4/(j_{2,n}^2 + jx)
//! thermal:  F(x)                    = sum_n 4/(j_{0,n}^2 + jx)
//! ```
//!
//! and this replaces each by `B` terms `w_i/(s_i + jx)`, fitted by Levenberg-Marquardt on the
//! *logarithms* of `w` and `s`, so no iterate can leave the passive cone. `x = omega a^2/nu` is
//! dimensionless, so one table serves every tube. Without an argument it prints the error against
//! the branch count; with one, that table at full precision.

use physsynth_analysis::bessel::jn_zeros;
use physsynth_analysis::tube::{boundary_layer, cx, propagation, resonance, Air, Cx};

const X_LO: f64 = 0.1;
const X_HI: f64 = 1e7;
const PER_DECADE: usize = 40;

fn viscous(x: f64) -> Cx {
    let one = cx(1.0, 0.0);
    one / (one - boundary_layer(cx(x, 0.0))) - one - cx(0.0, -8.0 / x)
}

fn thermal(x: f64) -> Cx {
    boundary_layer(cx(x, 0.0))
}

fn grid() -> Vec<f64> {
    let n = ((X_HI / X_LO).log10() * PER_DECADE as f64).round() as usize;
    (0..=n)
        .map(|i| X_LO * 10f64.powf(i as f64 / PER_DECADE as f64))
        .collect()
}

fn sum(t: &[(f64, f64)], x: Cx) -> Cx {
    t.iter().fold(cx(0.0, 0.0), |acc, &(w, s)| {
        acc + cx(w, 0.0) / (cx(s, 0.0) + cx(-x.im, x.re))
    })
}

fn worst(t: &[(f64, f64)], xs: &[f64], f: &[Cx]) -> f64 {
    xs.iter()
        .zip(f)
        .map(|(&x, &y)| (sum(t, cx(x, 0.0)) - y).abs() / y.abs())
        .fold(0.0, f64::max)
}

/// `A x = b` by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let m = a[r][c] / a[c][c];
            let (top, bottom) = a.split_at_mut(r);
            for (x, y) in bottom[0][c..].iter_mut().zip(&top[c][c..]) {
                *x -= m * y;
            }
            b[r] -= m * b[c];
        }
    }
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|j| a[c][j] * b[j]).sum();
        b[c] = (b[c] - s) / a[c][c];
    }
    b
}

/// Relative residuals (re, im per point) and the Jacobian in `(ln w, ln s)`.
fn residual(q: &[f64], xs: &[f64], f: &[Cx], jac: Option<&mut Vec<Vec<f64>>>) -> Vec<f64> {
    let b = q.len() / 2;
    let mut r = Vec::with_capacity(2 * xs.len());
    let mut rows = Vec::new();
    for (&x, &y) in xs.iter().zip(f) {
        let mut acc = -y;
        let mut dr = vec![0.0; 2 * b];
        let mut di = vec![0.0; 2 * b];
        for i in 0..b {
            let (w, s) = (q[i].exp(), q[b + i].exp());
            let d = cx(1.0, 0.0) / cx(s, x);
            let v = d * w;
            acc = acc + v;
            let ds = -(v * d) * s;
            (dr[i], di[i]) = (v.re / y.abs(), v.im / y.abs());
            (dr[b + i], di[b + i]) = (ds.re / y.abs(), ds.im / y.abs());
        }
        r.push(acc.re / y.abs());
        r.push(acc.im / y.abs());
        rows.push(dr);
        rows.push(di);
    }
    if let Some(j) = jac {
        *j = rows;
    }
    r
}

fn fit(b: usize, s_lo: f64, xs: &[f64], f: &[Cx]) -> Vec<(f64, f64)> {
    // Start: the zero sum's tail is (4/pi) integral dy/(y^2+jx); trapezoid in ln y.
    let step = (X_HI / s_lo).ln() / (b as f64 - 1.0);
    let mut q = vec![0.0; 2 * b];
    for i in 0..b {
        let ls = s_lo.ln() + step * i as f64;
        q[b + i] = ls;
        q[i] = (4.0 / std::f64::consts::PI * 0.5 * step).ln() + 0.5 * ls;
    }
    let norm = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut lam = 1e-3;
    let mut jac = Vec::new();
    let mut r = residual(&q, xs, f, Some(&mut jac));
    for _ in 0..400 {
        let p = 2 * b;
        let mut a = vec![vec![0.0; p]; p];
        let mut g = vec![0.0; p];
        for (row, &ri) in jac.iter().zip(&r) {
            for i in 0..p {
                g[i] -= row[i] * ri;
                for j in 0..p {
                    a[i][j] += row[i] * row[j];
                }
            }
        }
        for (i, row) in a.iter_mut().enumerate() {
            row[i] *= 1.0 + lam;
        }
        let d = solve(a, g);
        let trial: Vec<f64> = q.iter().zip(&d).map(|(x, y)| x + y).collect();
        let mut jt = Vec::new();
        let rt = residual(&trial, xs, f, Some(&mut jt));
        if norm(&rt) < norm(&r) {
            let gain = 1.0 - norm(&rt) / norm(&r);
            (q, r, jac) = (trial, rt, jt);
            lam = (lam * 0.2).max(1e-15);
            if gain < 1e-10 {
                break;
            }
        } else {
            lam *= 8.0;
            if lam > 1e12 {
                break;
            }
        }
    }
    let mut t: Vec<(f64, f64)> = (0..b).map(|i| (q[i].exp(), q[b + i].exp())).collect();
    t.sort_by(|a, b| a.1.total_cmp(&b.1));
    t
}

fn main() {
    let xs = grid();
    let fv: Vec<Cx> = xs.iter().map(|&x| viscous(x)).collect();
    let ft: Vec<Cx> = xs.iter().map(|&x| thermal(x)).collect();

    if let Some(b) = std::env::args().nth(1).and_then(|a| a.parse().ok()) {
        for (name, lo, f) in [("VISCOUS", 26.0, &fv), ("THERMAL", 5.8, &ft)] {
            let t = fit(b, lo, &xs, f);
            println!("// worst relative error {:.2e}", worst(&t, &xs, f));
            println!("pub const {name}: [(f64, f64); {b}] = [");
            for (w, s) in t {
                println!("    ({w:?}, {s:?}),");
            }
            println!("];");
        }
        return;
    }

    println!("the zero sums cut at B terms, and B fitted terms: worst relative error, x in [{X_LO}, {X_HI:e}]");
    let (z2, z0) = (jn_zeros(2, 512), jn_zeros(0, 512));
    let cut =
        |z: &[f64], b: usize| -> Vec<(f64, f64)> { z[..b].iter().map(|j| (4.0, j * j)).collect() };
    println!(
        "{:>4} {:>12} {:>12} {:>12} {:>12}",
        "B", "cut visc", "cut therm", "fit visc", "fit therm"
    );
    for b in [4, 6, 8, 10, 12, 14, 16] {
        println!(
            "{b:>4} {:>12.2e} {:>12.2e} {:>12.2e} {:>12.2e}",
            worst(&cut(&z2, b), &xs, &fv),
            worst(&cut(&z0, b), &xs, &ft),
            worst(&fit(b, 26.0, &xs, &fv), &xs, &fv),
            worst(&fit(b, 5.8, &xs, &ft), &xs, &ft),
        );
    }
    println!(
        " 512 {:>12.2e} {:>12.2e}",
        worst(&cut(&z2, 512), &xs, &fv),
        worst(&cut(&z0, 512), &xs, &ft)
    );

    let air = Air {
        rho0: 1.2041,
        c0: 343.0,
        mu: 1.81e-5,
        prandtl: 0.71,
        gamma: 1.4,
    };
    println!("\nexact theory, closed-open tube, ideal open end: pitch shift (cents) and T60 (s) by partial");
    for (l, a) in [(0.5, 0.008), (0.584, 0.0075), (2.0, 0.008), (0.1, 0.004)] {
        print!("L {l:<6} a {:>4} mm:", a * 1e3);
        for m in [1, 2, 3, 5, 10] {
            let k = (2 * m - 1) as f64 * std::f64::consts::FRAC_PI_2 / l;
            let (f, t60) = resonance(k, a, &air);
            let f0 = k * air.c0 / (2.0 * std::f64::consts::PI);
            print!(
                "  {:>6.1} Hz {:+.1} c {:.3} s",
                f0,
                1200.0 * (f / f0).log2(),
                t60
            );
        }
        println!();
    }
    let g = propagation(cx(2.0 * std::f64::consts::PI * 1000.0, 0.0), 0.0075, &air);
    println!(
        "attenuation at 1 kHz, a = 7.5 mm: {:.4} Np/m (textbook 3e-5 sqrt(f)/a = {:.4})",
        g.re,
        3e-5 * 1000f64.sqrt() / 0.0075
    );
}
