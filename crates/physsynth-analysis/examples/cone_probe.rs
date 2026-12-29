//! How should a tapered bore be discretised? (`docs/dev/cone-bore-plan.md` §3)
//!
//! The scheme is fixed (pressure nodes, flow segments, leapfrog); what is free is which area a
//! segment and a node take. For each spelling this prints how far the scheme's partials sit from the
//! exact ones at `lambda = 1`, and the largest Courant number that is stable.
//!
//! `cargo run --release -p physsynth-analysis --example cone_probe`

use physsynth_analysis::horn;
use std::f64::consts::PI;

const C0: f64 = 343.0;

#[derive(Clone, Copy, Debug)]
enum Seg {
    Midpoint,
    MeanArea,
    Geometric,
}
#[derive(Clone, Copy, Debug)]
enum Node {
    /// `h S_l`, halved at an end: what the cylinder's constructor would do.
    Area,
    /// `h/4 (S_- + 2 S_l + S_+)`, an end keeping its own half.
    Cell,
}

/// Diagonal and squared off-diagonal of the symmetrised closed-open operator, times `h^2`.
fn operator(
    r: &dyn Fn(f64) -> f64,
    l: f64,
    n: usize,
    seg: Seg,
    node: Node,
) -> (Vec<f64>, Vec<f64>) {
    let at = |i: f64| r(i * l / n as f64);
    let s: Vec<f64> = (0..n)
        .map(|j| {
            let (a, b) = (at(j as f64), at(j as f64 + 1.0));
            match seg {
                Seg::Midpoint => at(j as f64 + 0.5).powi(2),
                Seg::MeanArea => 0.5 * (a * a + b * b),
                Seg::Geometric => a * b,
            }
        })
        .collect();
    let left = |i: usize| if i == 0 { 0.0 } else { s[i - 1] };
    let v: Vec<f64> = (0..n)
        .map(|i| {
            let half = if i == 0 { 0.5 } else { 1.0 };
            let own = at(i as f64).powi(2);
            match node {
                Node::Area => half * own,
                Node::Cell => 0.25 * (left(i) + 2.0 * half * own + s[i]),
            }
        })
        .collect();
    let d = (0..n).map(|i| (left(i) + s[i]) / v[i]).collect();
    let e2 = (1..n)
        .map(|i| s[i - 1] * s[i - 1] / (v[i - 1] * v[i]))
        .collect();
    (d, e2)
}

/// Eigenvalue `m` (from 1), by counting signs.
fn eigenvalue(d: &[f64], e2: &[f64], m: usize) -> f64 {
    let below = |x: f64| {
        let (mut q, mut count) = (1.0, 0);
        for i in 0..d.len() {
            q = d[i] - x - if i == 0 { 0.0 } else { e2[i - 1] / q };
            if q == 0.0 {
                q = 1e-300;
            }
            count += usize::from(q < 0.0);
        }
        count
    };
    let (mut lo, mut hi) = (0.0, 64.0);
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if below(mid) >= m {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

type Shape = (
    &'static str,
    Box<dyn Fn(f64) -> f64>,
    Box<dyn Fn(usize) -> f64>,
);

fn main() {
    let (l, r0, slope, m): (f64, f64, f64, f64) = (0.6, 0.006, 0.03, 3.0);
    let shapes: Vec<Shape> = vec![
        (
            "cone, 6 to 24 mm",
            Box::new(move |x| r0 + slope * x),
            Box::new(move |n| horn::cone(l, r0, r0 + slope * l, C0, n)),
        ),
        (
            "cone, 1 to 19 mm (near a point)",
            Box::new(move |x| 0.001 + slope * x),
            Box::new(move |n| horn::cone(l, 0.001, 0.001 + slope * l, C0, n)),
        ),
        (
            "exponential, 6 to 36 mm",
            Box::new(move |x| r0 * (m * x).exp()),
            Box::new(move |n| horn::exponential(l, m, C0, n)),
        ),
        (
            "catenoidal, 6 to 19 mm",
            Box::new(move |x| r0 * (m * x).cosh()),
            Box::new(move |n| horn::catenoidal(l, m, C0, n)),
        ),
    ];
    for (name, r, exact) in &shapes {
        let f: Vec<f64> = (1..=6).map(exact).collect();
        println!("\n{name}: exact {f:.1?} Hz");
        let ratios: Vec<f64> = f.iter().map(|x| x / f[0]).collect();
        println!("  over the first: {ratios:.3?}");
        for n in [32, 64, 128] {
            for (seg, node) in [
                (Seg::Midpoint, Node::Area),
                (Seg::MeanArea, Node::Area),
                (Seg::Geometric, Node::Area),
                (Seg::Midpoint, Node::Cell),
                (Seg::Geometric, Node::Cell),
            ] {
                let (d, e2) = operator(r.as_ref(), l, n, seg, node);
                let k = l / n as f64 / C0;
                let cents: Vec<f64> = [1, 2, 3, 6, 12]
                    .iter()
                    .map(|&i| {
                        let got = (0.5 * eigenvalue(&d, &e2, i).sqrt()).min(1.0).asin() / (PI * k);
                        1200.0 * (got / exact(i)).log2()
                    })
                    .collect();
                let ceiling = 2.0 / eigenvalue(&d, &e2, n).sqrt();
                println!(
                    "  N {n:3} {:9} {:4}  cents at 1,2,3,6,12 {cents:7.3?}  stable to {ceiling:.6}",
                    format!("{seg:?}"),
                    format!("{node:?}")
                );
            }
        }
    }
}
