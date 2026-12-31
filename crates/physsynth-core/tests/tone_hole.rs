//! Tone holes (`docs/dev/tone-hole-plan.md`): against the theory of them, their books closed, and a reed
//! that finds the note the fingers ask for.
//!
//! The ruler is `physsynth_analysis::tone_hole`: transfer matrices with Kirchhoff's walls and Levine and
//! Schwinger's openings, which never see the core's circuits or its grid.

use physsynth_analysis::tone_hole::{self as ruler, Hole};
use physsynth_analysis::tube::{self, cx, Cx};
use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::tone_hole::{HoleError, Lengths, ToneHole};
use physsynth_core::wall_loss::{WallAir, AIR};
use physsynth_core::wind_tuning::{
    input_impedance, read_played_note, reed_reach, tube_resonance, Heard, RealTube, RealTubeError,
    Shape,
};
use std::f64::consts::PI;

/// A gas unlike air in every number.
const GAS: WallAir = WallAir {
    mu: 3.1e-5,
    prandtl: 0.52,
    gamma: 1.66,
};
const REAL: (End, End) = (End::Closed, End::Unflanged);

#[derive(Clone)]
struct Rig {
    l: f64,
    lam: f64,
    radii: Vec<f64>,
    ends: (End, End),
    rho0: f64,
    c0: f64,
    walls: Option<WallAir>,
    holes: Vec<ToneHole>,
}

fn hole(x: f64, radius: f64, height: f64, open: bool) -> ToneHole {
    ToneHole {
        x,
        radius,
        height,
        open,
    }
}

impl Rig {
    fn new(l: f64, n: usize, radius: impl Fn(f64) -> f64, holes: &[ToneHole]) -> Rig {
        Rig {
            l,
            lam: 1.0,
            radii: (0..=n).map(|i| radius(l * i as f64 / n as f64)).collect(),
            ends: REAL,
            rho0: 1.2041,
            c0: 343.0,
            walls: Some(AIR),
            holes: holes.to_vec(),
        }
    }

    fn params(&self) -> Params {
        let n = self.radii.len() - 1;
        let fs = self.c0 * n as f64 / (self.lam * self.l);
        let ends = Some(self.ends);
        let p = Params::tapered(self.l, fs, &self.radii, ends, 0.0, 3e5, self.rho0, self.c0);
        let p = p.unwrap().with_tone_holes(&self.holes).unwrap();
        match self.walls {
            Some(air) => p.with_walls(air).unwrap(),
            None => p,
        }
    }

    /// The holes and the gas, as the ruler takes them.
    fn for_ruler(&self) -> (Vec<Hole>, tube::Air) {
        let walls = self.walls.unwrap();
        let air = tube::Air {
            rho0: self.rho0,
            c0: self.c0,
            mu: walls.mu,
            prandtl: walls.prandtl,
            gamma: walls.gamma,
        };
        let holes = (self.holes.iter())
            .map(|h| Hole {
                x: h.x,
                radius: h.radius,
                height: h.height,
                open: h.open,
            })
            .collect();
        (holes, air)
    }

    /// The ruler's impedance of the same tube at `f` Hz.
    fn theory(&self, f: f64) -> Cx {
        let (holes, air) = self.for_ruler();
        ruler::input_impedance(2.0 * PI * f, self.l, self.radii[0], &holes, &air)
    }
}

/// The peak of `size` nearest `f`, and its height.
fn peak(size: impl Fn(f64) -> f64, f: f64) -> (f64, f64) {
    let (mut lo, mut hi) = (0.97 * f, 1.03 * f);
    while hi - lo > 1e-7 * f {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if size(a) < size(b) {
            lo = a;
        } else {
            hi = b;
        }
    }
    (0.5 * (lo + hi), size(0.5 * (lo + hi)))
}

fn six(b: f64, t: f64, open: usize) -> Vec<ToneHole> {
    (0..6)
        .map(|i| hole(0.331 + 0.0397 * i as f64, b, t, i + open >= 6))
        .collect()
}

fn started(p: Params) -> Bore {
    let bump = |x: f64| (-((x / p.l - 0.3) / 0.06).powi(2) / 2.0).exp();
    let p0: Vec<f64> = p.grid().into_iter().map(bump).collect();
    let u0 = vec![0.0; p.n];
    let mut b = Bore::new(p);
    b.set_state(&p0, &u0);
    b
}

#[test]
fn the_lengths_are_the_published_ones() {
    for a in [6.3e-3, 9e-3] {
        for d in [0.15, 0.4, 0.66, 0.9] {
            for t in [1.7e-3, 9e-3] {
                for open in [true, false] {
                    let (mine, theirs) = (
                        hole(0.0, d * a, t, open),
                        Hole {
                            x: 0.0,
                            radius: d * a,
                            height: t,
                            open,
                        },
                    );
                    let got = Lengths::new(a, &mine);
                    let near =
                        |x: f64, y: f64, tol: f64| assert!((x / y - 1.0).abs() < tol, "{x} {y}");
                    near(got.series, -ruler::series_length(a, &theirs), 1e-12);
                    near(got.inner, ruler::inner_length(a, &theirs, 0.0), 1e-12);
                    near(got.radiation, ruler::radiation_length(a, &theirs), 1e-12);
                    // Nederveen's fit against the integral it is a fit to.
                    near(got.matching, ruler::matching_length(a, &theirs), 0.05);
                }
            }
        }
    }
}

/// Where the peaks are and how high: the masses, the springs and what each opening and wall takes.
#[test]
fn the_impedance_peaks_are_the_theorys() {
    let mut rigs = Vec::new();
    for open in [0, 1, 4, 6] {
        rigs.push(Rig::new(0.6, 256, |_| 8e-3, &six(4e-3, 4e-3, open)));
    }
    rigs.push(Rig::new(0.6, 256, |_| 8e-3, &six(2.1e-3, 9e-3, 3)));
    // So wide and through so thin a wall that the air turning in gives some back.
    // Only its first peak: the growth of the inner length, left out, is largest for so wide a hole.
    let wide = rigs.len();
    let thin = [hole(0.45, 7.5e-3, 1.2e-3, true)];
    rigs.push(Rig::new(0.6, 256, |_| 8e-3, &thin));
    // Another gas, tube, wall and place, and holes of different sizes.
    let odd = [
        hole(0.2013, 2.7e-3, 6e-3, true),
        hole(0.2618, 4.4e-3, 3e-3, false),
        hole(0.3107, 3.3e-3, 7.7e-3, true),
    ];
    let mut other = Rig::new(0.43, 200, |_| 6.1e-3, &odd);
    (other.rho0, other.c0, other.walls) = (0.71, 402.0, Some(GAS));
    rigs.push(other);
    for (i, rig) in rigs.iter().enumerate() {
        let p = rig.params();
        let scheme = |f: f64| input_impedance(&p, f).unwrap().abs();
        for m in 1..=if i == wide { 1 } else { 3 } {
            let (f, _) = tube_resonance(&p, m).unwrap();
            let (got, high) = peak(scheme, f);
            let (want, top) = peak(|f| rig.theory(f).abs(), f);
            let cents = 1200.0 * (got / want).log2();
            println!(
                "rig {i} peak {m}: {want:.2} Hz {cents:+.3} c, height {:.4}",
                high / top
            );
            // The third is where the inner length's growth, left out, begins to show.
            assert!(cents.abs() < if m < 3 { 0.25 } else { 0.55 }, "{cents}");
            assert!((high / top - 1.0).abs() < 0.007, "{}", high / top);
        }
    }
}

/// On a grid seven millimetres coarse, a hole may lie anywhere between two nodes.
#[test]
fn a_hole_may_lie_between_two_nodes() {
    for i in 0..5 {
        let x = 0.392 + 0.0068 * i as f64 / 4.0;
        let rig = Rig::new(0.6, 88, |_| 8e-3, &[hole(x, 4e-3, 4e-3, true)]);
        let p = rig.params();
        for m in [1, 3] {
            let (f, _) = tube_resonance(&p, m).unwrap();
            let (got, _) = peak(|f| input_impedance(&p, f).unwrap().abs(), f);
            let (want, _) = peak(|f| rig.theory(f).abs(), f);
            let cents = 1200.0 * (got / want).log2();
            println!("x {x:.4} peak {m}: {cents:+.3} c");
            assert!(cents.abs() < 0.25, "{x}: {cents}");
        }
    }
}

/// The steps themselves do what the solver for them says: a kick at the closed end, transformed.
#[test]
fn a_kick_is_answered_as_the_impedance_says() {
    let holes = [
        hole(0.113, 2.2e-3, 5e-3, false),
        hole(0.171, 2.9e-3, 3e-3, true),
        hole(0.207, 1.7e-3, 8e-3, true),
    ];
    let mut rig = Rig::new(0.31, 24, |x| 0.0041 + 0.004 * x, &holes);
    (rig.lam, rig.rho0, rig.c0, rig.walls) = (0.93, 0.71, 402.0, Some(GAS));
    let p = rig.params();
    let mut b = Bore::new(p.clone());
    b.step(Some(&mut |p_next: &mut [f64]| p_next[0] += 1.0));
    let tones = [310.0, 900.0, 2600.0, 7100.0];
    let mut sums = [cx(0.0, 0.0); 4];
    for n in 0..60_000 {
        for (sum, f) in sums.iter_mut().zip(tones) {
            *sum = *sum + cx(0.0, -2.0 * PI * f * p.k * n as f64).exp() * b.p()[0];
        }
        b.step(None);
    }
    let kick = p.c[0] * p.walls.as_ref().unwrap().node_gain(0) / p.k;
    for (sum, f) in sums.into_iter().zip(tones) {
        let z = input_impedance(&p, f).unwrap();
        let mean = (cx(1.0, 0.0) + cx(0.0, -2.0 * PI * f * p.k).exp()) * 0.5;
        let want = cx(z.re, z.im) * kick / mean;
        let miss = (sum - want).abs() / want.abs();
        println!("{f}: {miss:.1e}");
        assert!(miss < 1e-9, "{f}: {miss:e}");
    }
}

#[test]
fn the_books_close_with_holes_open_shut_and_both() {
    type Shape = (&'static str, fn(f64) -> f64);
    let shapes: [Shape; 2] = [("cylinder", |_| 7e-3), ("cone", |x| 4e-3 + 0.015 * x)];
    for (name, radius) in shapes {
        for ends in [
            REAL,
            (End::Closed, End::Open),
            (End::Radiating, End::Closed),
        ] {
            for walls in [None, Some(GAS)] {
                for (lam, open) in [(1.0, 6), (1.0, 0), (0.7, 3)] {
                    let mut rig = Rig::new(0.6, 97, radius, &six(3.4e-3, 5e-3, open));
                    (rig.ends, rig.walls, rig.lam) = (ends, walls, lam);
                    (rig.rho0, rig.c0) = (0.71, 402.0);
                    let mut b = started(rig.params());
                    let book = |b: &Bore| b.energy() + b.wall_loss();
                    let e0 = book(&b);
                    let mut worst: f64 = 0.0;
                    for _ in 0..4000 {
                        b.step(None);
                        worst = worst.max((book(&b) / e0 - 1.0).abs());
                    }
                    assert!(worst < 1e-10, "{name} {ends:?} {lam} {open}: {worst:e}");
                    if open > 0 && ends.1 == End::Open {
                        // The open end sheds nothing, so this came out of the holes.
                        assert!(b.radiated_energy() > 1e-2 * e0);
                    }
                }
            }
        }
    }
}

/// `lambda = 1`, the widest holes, no walls: nothing may grow, the grid's last frequency least of all.
#[test]
fn nothing_grows_at_the_edge() {
    for n in [40, 150, 600] {
        let mut rig = Rig::new(0.6, n, |_| 8e-3, &[]);
        rig.walls = None;
        rig.holes = (0..6)
            .map(|i| hole(0.331 + 0.0397 * i as f64, 7.9e-3, 1.5e-3, i % 2 == 0))
            .collect();
        let mut b = Bore::new(rig.params());
        let p0: Vec<f64> = (0..=n).map(|i| [1.0, -1.0, 0.3][i % 3]).collect();
        b.set_state(&p0, &vec![0.0; n]);
        let mut last = b.acoustic_energy();
        let e0 = last;
        for _ in 0..20_000 {
            b.step(None);
            let e = b.acoustic_energy();
            assert!(e <= last + 1e-13 * e0, "N {n}: {last} to {e}");
            last = e;
        }
        assert!(b.p().iter().all(|p| p.abs() < 10.0));
    }
}

/// What goes in comes out: the read-out for a listener counts the holes, and all of them.
#[test]
fn the_air_blown_in_leaves_by_the_holes() {
    let mut rig = Rig::new(0.4, 60, |_| 7e-3, &[]);
    rig.holes = vec![
        hole(0.12, 3e-3, 4e-3, true),
        hole(0.2, 2e-3, 4e-3, false),
        hole(0.31, 3.5e-3, 4e-3, true),
    ];
    for ends in [(End::Closed, End::Closed), REAL] {
        rig.ends = ends;
        let p = rig.params();
        let mut b = Bore::new(p.clone());
        b.step(Some(&mut |p_next: &mut [f64]| p_next[0] += 1.0));
        let put = p.c[0] * p.walls.as_ref().unwrap().node_gain(0);
        let mut gone = b.u_out() * p.k;
        for _ in 0..40_000 {
            b.step(None);
            gone += b.u_out() * p.k;
        }
        assert!((gone / put - 1.0).abs() < 1e-6, "{ends:?}: {}", gone / put);
    }
}

#[test]
fn a_tube_with_holes_read_backwards_is_the_same_tube() {
    let holes = [hole(0.13, 3e-3, 4e-3, true), hole(0.329, 2e-3, 7e-3, false)];
    let mut rig = Rig::new(0.5, 47, |x| 5e-3 + 0.01 * x, &holes);
    rig.ends = (End::Unflanged, End::Radiating);
    let mut back = rig.clone();
    back.radii.reverse();
    back.ends = (End::Radiating, End::Unflanged);
    back.holes.reverse();
    back.holes.iter_mut().for_each(|h| h.x = rig.l - h.x);
    let (mut a, mut b) = (started(rig.params()), Bore::new(back.params()));
    let p0: Vec<f64> = a.p().iter().rev().copied().collect();
    b.set_state(&p0, &[0.0; 47]);
    for _ in 0..80 {
        a.step(None);
        b.step(None);
    }
    for (x, y) in a.p().iter().zip(b.p().iter().rev()) {
        assert!((x - y).abs() < 1e-12, "{x} {y}");
    }
    assert!(a.acoustic_energy() > 1e-3 * a.radiated_energy());
}

#[test]
fn a_fresh_start_forgets_and_the_order_of_building_does_not_matter() {
    let rig = Rig::new(0.6, 50, |_| 8e-3, &six(4e-3, 4e-3, 3));
    let bare = Rig {
        holes: vec![],
        ..rig.clone()
    };
    let mut first = started(rig.params());
    let mut other = started(bare.params().with_tone_holes(&rig.holes).unwrap());
    let run = |b: &mut Bore| {
        for _ in 0..300 {
            b.step(None);
        }
        b.p().to_vec()
    };
    let once = run(&mut first);
    assert_eq!(once, run(&mut other));
    // Again, over what the first run left behind.
    let start = started(rig.params());
    first.set_state(start.p(), &[0.0; 50]);
    assert_eq!(once, run(&mut first));
    // No holes is no change, bit for bit; and holes are one.
    let plain = run(&mut started(bare.params()));
    let none = run(&mut started(rig.params().with_tone_holes(&[]).unwrap()));
    assert_eq!(plain, none);
    assert_ne!(plain, once);
}

#[test]
fn holes_that_cannot_be_are_refused() {
    let p = Rig::new(0.6, 50, |_| 8e-3, &[]).params();
    let why = |list: &[ToneHole]| p.clone().with_tone_holes(list).unwrap_err();
    let good = hole(0.3, 4e-3, 4e-3, true);
    assert_eq!(
        why(&[hole(0.3, 0.0, 4e-3, true)]),
        HoleError::NonPositive(0)
    );
    assert_eq!(
        why(&[hole(0.3, 4e-3, f64::NAN, true)]),
        HoleError::NonPositive(0)
    );
    assert_eq!(
        why(&[good, hole(0.4, 8.1e-3, 4e-3, true)]),
        HoleError::TooWide(1)
    );
    for x in [0.0155, 0.5845, 0.7, -0.1, f64::NAN] {
        assert_eq!(why(&[hole(x, 4e-3, 4e-3, true)]), HoleError::OffTheTube(0));
    }
    assert_eq!(
        why(&[good, hole(0.3079, 4e-3, 4e-3, true)]),
        HoleError::Overlaps(1)
    );
    assert_eq!(
        why(&[good, hole(0.2, 4e-3, 4e-3, true)]),
        HoleError::Overlaps(1)
    );
    let thin = hole(0.3, 7.9e-3, 1e-5, true);
    assert_eq!(why(&[thin]), HoleError::TooThin(0));
    assert!(why(&[thin]).to_string().contains("tone hole 0"));
}

/// The fingers play a scale: each note the reed finds is a little flat of the tube's own.
#[test]
fn a_reed_plays_the_note_the_fingers_ask_for() {
    let mut last = 0.0;
    for open in [0, 2, 4, 6] {
        let p = Rig::new(0.6, 128, |_| 8e-3, &six(4e-3, 4e-3, open)).params();
        let (tube, _) = tube_resonance(&p, 1).unwrap();
        let r = reed::Params::new(&p, 2300.0, 3.5, 0.06, 1.3e-4, 0.013, 4.4e-4, 1e-10, 60).unwrap();
        let (closing, blow) = (r.p_closing, 0.5 * r.p_closing);
        let mut s = ReedBore::new(r, Bore::new(p.clone()), blow);
        let e0 = s.energy() + s.bore().wall_loss();
        let steps = (0.5 / p.k) as usize;
        let (mut heard, mut worst) = (Vec::new(), 0.0f64);
        for _ in 0..steps {
            s.step().unwrap();
            heard.push(s.bore().p()[0]);
            worst = worst.max(s.balance_error(e0).abs());
        }
        let note = read_played_note(&heard, p.fs, closing, 0.4, 0.02, tube);
        let Heard::Note { f: played, .. } = note else {
            panic!("{open} open: {note:?}");
        };
        let cents = 1200.0 * (played / tube).log2();
        println!(
            "{open} open: tube {tube:.1}, played {played:.1} Hz ({cents:+.0} c), {worst:.1e} J"
        );
        assert!((-110.0..0.0).contains(&cents), "{open} open: {cents}");
        assert!(played > 1.05 * last);
        last = played;
        assert!(worst < 1e-10 * (s.energy() + s.bore().wall_loss()).abs().max(1e-3));
    }
}

/// Lifting one finger after another plays a major scale, and a length the tube is made to act longer by
/// moves each hole as that length would.
#[test]
fn the_holes_are_placed_for_a_scale() {
    let bare = RealTube {
        shape: Shape::Cylinder,
        radius: 6.5e-3,
        n: 96,
        end: End::Unflanged,
        rho0: 0.9,
        c0: 361.0,
        air: GAS,
        holes: None,
    };
    let steps = [0.0, 200.0, 400.0, 500.0, 700.0, 900.0, 1100.0];
    let l = 0.47;
    for reach in [[0.0; 7], [9e-3, 11e-3, 8e-3, 12e-3, 10e-3, 7e-3, 13e-3]] {
        let tube = bare.with_scale(l, &reach).unwrap();
        let holes = tube.holes.unwrap();
        assert!(holes
            .iter()
            .all(|h| !h.open && h.radius == 3.25e-3 && h.height == 3.25e-3));
        assert!(holes.windows(2).all(|h| h[1].x > h[0].x));
        let acts = |lifted: usize| {
            let p = tube
                .fingered(&std::array::from_fn(|i| i + lifted >= 6))
                .at(l)
                .unwrap();
            // Counted, so that a fingering that opened nothing would show.
            let open = p
                .tone_holes
                .as_ref()
                .unwrap()
                .list()
                .iter()
                .filter(|h| h.open)
                .count();
            assert_eq!(open, lifted);
            361.0 / (4.0 * tube_resonance(&p, 1).unwrap().0) + reach[lifted]
        };
        let lowest = acts(0);
        for (lifted, up) in steps.iter().enumerate() {
            let cents = 1200.0 * (lowest / acts(lifted)).log2();
            assert!((cents - up).abs() < 0.03, "{lifted} lifted: {cents}");
        }
    }
    // What the reach stands for.
    let reach = reed_reach(200.0, 195.0, 361.0);
    assert!((361.0 / (4.0 * (361.0 / 800.0 + reach)) - 195.0).abs() < 1e-10);
    // A tube with no room for them.
    let short = bare.with_scale(0.06, &[0.0; 7]);
    assert!(
        matches!(short, Err(RealTubeError::Holes(_) | RealTubeError::NoScale)),
        "{short:?}"
    );
}

/// On a cone each hole is the T it would be in a cylinder as wide as the tube there: against Kirchhoff's
/// equations marched along the cone.
#[test]
fn on_a_cone_the_impedance_peaks_are_the_theorys() {
    let wide = |x: f64, open| hole(x, 0.45 * (5e-3 + 0.021 * x), 3.5e-3, open);
    let at = [0.21, 0.27, 0.34, 0.42, 0.5];
    let mut rigs = Vec::new();
    for open in [0, 1, 3, 5] {
        let holes: Vec<_> = (0..5).map(|i| wide(at[i], i + open >= 5)).collect();
        rigs.push(Rig::new(0.6, 200, |x| 5e-3 + 0.021 * x, &holes));
    }
    // Narrowing, in another gas, and a crossed fingering.
    let odd = [
        hole(0.1513, 3.1e-3, 6e-3, true),
        hole(0.2018, 2.4e-3, 3e-3, false),
        hole(0.2907, 3.3e-3, 7.7e-3, true),
    ];
    let mut other = Rig::new(0.43, 200, |x| 9.1e-3 - 0.009 * x, &odd);
    (other.rho0, other.c0, other.walls) = (0.71, 402.0, Some(GAS));
    rigs.push(other);
    for (i, rig) in rigs.iter().enumerate() {
        let p = rig.params();
        let (from, to) = (rig.radii[0], rig.radii[200]);
        let radius = |x: f64| from + (to - from) * x / rig.l;
        let (holes, air) = rig.for_ruler();
        let theory = |f: f64| {
            ruler::tapered_impedance(2.0 * PI * f, rig.l, &radius, &holes, &air, 200).abs()
        };
        // The inner length's growth with frequency, left out, begins to show in the second peak, and with every
        // hole open is 3.5 cents of it.
        for m in 1..=if i == 3 { 1 } else { 2 } {
            let (f, _) = tube_resonance(&p, m).unwrap();
            let (got, high) = peak(|f| input_impedance(&p, f).unwrap().abs(), f);
            let (want, top) = peak(theory, f);
            let cents = 1200.0 * (got / want).log2();
            println!(
                "rig {i} peak {m}: {want:.2} Hz {cents:+.3} c, height {:.4}",
                high / top
            );
            assert!(cents.abs() < if m == 1 { 0.3 } else { 1.2 }, "{cents}");
            assert!((high / top - 1.0).abs() < 0.01, "{}", high / top);
        }
    }
}

/// The holes of a cone are as wide for the tube where they are as a cylinder's, and make the same scale.
#[test]
fn a_cones_holes_are_placed_for_a_scale() {
    let bare = RealTube {
        shape: Shape::Cone,
        radius: 5e-3,
        n: 96,
        end: End::Unflanged,
        rho0: 0.9,
        c0: 361.0,
        air: GAS,
        holes: None,
    };
    let steps = [0.0, 200.0, 400.0, 500.0, 700.0, 900.0, 1100.0];
    let l = 0.61;
    // Behind a straight mouthpiece 2/17 of the length, 3.5 times as wide at the end.
    let radius = |x: f64| 5e-3 * (1.0 + 2.5 * ((x / l - 2.0 / 17.0) / (15.0 / 17.0)).max(0.0));
    for x in [0.0, 0.05, 0.1, 0.33, 0.61] {
        assert!((bare.radius_at(l, x) / radius(x) - 1.0).abs() < 1e-12);
    }
    for reach in [[0.0; 7], [9e-3, 11e-3, 8e-3, 12e-3, 10e-3, 7e-3, 13e-3]] {
        let tube = bare.with_scale(l, &reach).unwrap();
        for h in tube.holes.unwrap() {
            assert!(!h.open && h.height == 2.5e-3);
            assert!((h.radius / (0.5 * radius(h.x)) - 1.0).abs() < 1e-12);
        }
        let acts = |lifted: usize| {
            let p = tube.fingered(&std::array::from_fn(|i| i + lifted >= 6));
            let (f, _) = tube_resonance(&p.at(l).unwrap(), 1).unwrap();
            361.0 / (4.0 * f) + reach[lifted]
        };
        for (lifted, up) in steps.iter().enumerate() {
            let cents = 1200.0 * (acts(0) / acts(lifted)).log2();
            assert!((cents - up).abs() < 0.03, "{lifted} lifted: {cents}");
        }
    }
}
