//! The reed on its lay (`docs/dev/tone-hole-plan.md` §13): a reed that never shuts does not know it is there, to the bit; a
//! blow on it comes back as Hunt and Crossley's closed form says; held on it the reed rests where the springs balance;
//! and it is booked.

use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::lay::Lay;
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::tone_hole::{Finger, ToneHole};
use physsynth_core::tongue::Tongue;
use physsynth_core::wall_loss::{WallAir, AIR};
use std::f64::consts::PI;

const H0: f64 = 4e-4;

fn tube(n: usize, l: f64, walls: Option<WallAir>, end: End) -> Params {
    let radii = vec![8e-3; n + 1];
    let fs = 343.0 * n as f64 / l;
    let ends = Some((End::Closed, end));
    let p = Params::tapered(l, fs, &radii, ends, 0.0, 0.0, 1.2041, 343.0).unwrap();
    match walls {
        Some(air) => p.with_walls(air).unwrap(),
        None => p,
    }
}

const HARD: Lay = Lay {
    stiffness: 1e5,
    exponent: 1.0,
    loss: 0.3,
};
/// One that stiffens, as hard as [`HARD`] a hundredth of a millimetre in.
const CURLED: Lay = Lay {
    stiffness: 1e5 * 316.227_766_016_837_94,
    exponent: 1.5,
    loss: 0.0,
};

/// The page's reed on a tube, `gamma` of its closing pressure in the mouth.
fn blown(bore: Params, gamma: f64, lay: Option<Lay>, tongue: Option<Tongue>) -> ReedBore {
    let mut p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let pm = gamma * p.p_closing;
    if let Some(l) = lay {
        p = p.with_lay(l).unwrap();
    }
    if let Some(t) = tongue {
        p = p.with_tongue(t).unwrap();
    }
    ReedBore::new(p, Bore::new(bore), pm)
}

#[test]
fn a_reed_that_never_shuts_does_not_know_it() {
    for walls in [None, Some(AIR)] {
        let run = |gamma: f64, lay: Option<Lay>| {
            let mut rb = blown(tube(64, 0.5, walls, End::Unflanged), gamma, lay, None);
            let (mut sound, mut least) = (Vec::new(), f64::INFINITY);
            for _ in 0..16_000 {
                rb.step().unwrap();
                sound.push(rb.mouthpiece_pressure().to_bits());
                least = least.min(rb.params().h0 + rb.state().y);
            }
            (sound, least, rb.energy().to_bits(), rb.state().clone())
        };
        let (without, with) = (run(0.4, None), run(0.4, Some(HARD)));
        assert!(with.1 > 0.0, "{}", with.1);
        assert!(without.0 == with.0 && without.2 == with.2);
        assert_eq!((with.3.lay.force, with.3.lay.loss), (0.0, 0.0));
        // It is playing, and blown harder it shuts and the lay is heard.
        assert!(f64::from_bits(with.0[15_999]).abs() > 1.0);
        let (without, with) = (run(0.6, None), run(0.6, Some(HARD)));
        assert!(without.1 < -1e-5 && with.1 < 0.0, "{}", without.1);
        assert!(without.0 != with.0);
        // It keeps the reed from going where it went.
        println!(
            "past shut: {:.2e} without, {:.2e} with",
            -without.1, -with.1
        );
        assert!(with.1 > 0.3 * without.1, "{} {}", without.1, with.1);
    }
}

#[test]
fn the_books_close_while_it_beats() {
    let fingers = Finger {
        rim: 3e-3,
        lift: 1e-2,
    };
    let tongue = Tongue {
        stiffness: 3000.0,
        resistance: 0.3,
        away: 1e-3,
    };
    let soft = Lay {
        stiffness: 3e3,
        exponent: 1.0,
        loss: 2.0,
    };
    let stone = Lay {
        stiffness: 1e9,
        exponent: 1.0,
        loss: 0.0,
    };
    for (walls, end) in [(None, End::Open), (Some(AIR), End::Unflanged)] {
        let hole = ToneHole {
            x: 0.33,
            radius: 3e-3,
            height: 4e-3,
            open: true,
        };
        let bore = tube(64, 0.5, walls, end);
        let bore = bore.with_tone_holes(&[hole]).unwrap();
        let bore = bore.with_fingers(fingers).unwrap();
        for lay in [HARD, CURLED, soft, stone] {
            for gamma in [0.7, 1.15] {
                let mut rb = blown(bore.clone(), gamma, Some(lay), Some(tongue));
                let e0 = rb.energy();
                let (mut worst, mut blows, mut was): (f64, usize, bool) = (0.0, 0, false);
                let (mut held, mut heat) = (0.0f64, 0.0);
                for n in 0..12_000 {
                    let t = n as f64;
                    rb.move_fingers(&[fingers.lift * (0.5 + 0.6 * (t / 700.0).cos())]);
                    rb.move_tongue(match n / 4000 {
                        0 => 1e-3,
                        1 => 2e-4 + 9e-4 * (t / 300.0).cos(),
                        _ => [-9e-4, 1e-3][n / 170 % 2],
                    });
                    rb.step().unwrap();
                    worst = worst.max(rb.balance_error(e0).abs());
                    let s = rb.state();
                    held = held.max(s.lay_energy(rb.params()));
                    assert!(s.lay.force >= 0.0 && s.lay.loss >= heat);
                    heat = s.lay.loss;
                    blows += usize::from(s.lay.force > 0.0 && !was);
                    was = s.lay.force > 0.0;
                }
                let turned = rb.state().mouth_work;
                println!(
                    "{:.0e} {gamma}: books {:.1e} of {turned:.1e}; {blows} blows, {held:.1e} held, {heat:.1e} heat",
                    lay.stiffness,
                    worst / turned
                );
                assert!(worst < 1e-10 * turned, "{worst} {turned}");
                assert!(blows > 20 && held > 1e4 * worst);
                assert!((heat > 1e4 * worst) == (lay.loss > 0.0));
            }
        }
    }
}

/// A reed with next to no spring or damping of its own and no air to move, `mass` heavy (kg).
fn loose(lay: Lay, n: usize) -> (ReedBore, f64) {
    let (mu, sr) = (0.07, 1e-11);
    let bore = tube(n, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, 0.01, 1e3, mu, sr, 1e-9, H0, 1e-10, 60).unwrap();
    let p = p.with_lay(lay).unwrap();
    (ReedBore::new(p, Bore::new(bore), 0.0), mu * sr)
}

/// Throws it at the lay at `speed`: how deep it goes, and how fast it comes back.
fn throw(lay: Lay, n: usize, speed: f64) -> (f64, f64) {
    let (mut rb, _) = loose(lay, n);
    let k = rb.params().k;
    let from = -H0 + 3.3 * speed * k;
    (rb.state_mut().y_prev, rb.state_mut().y) = (from + speed * k, from);
    let mut deepest = 0.0f64;
    for i in 0.. {
        rb.step().unwrap();
        let (y, was) = (rb.state().y, rb.state().y_prev);
        deepest = deepest.max(-(H0 + y));
        if y > -H0 && was > -H0 && y > was {
            assert!(i > 20, "{i}");
            return (deepest, (y - was) / k);
        }
        assert!(i < 100_000);
    }
    unreachable!()
}

/// Hunt and Crossley's blow on a free mass: the speeds in and out tie as `h(-v) = h(u)` with
/// `h(x) = x/c - ln(1 + c x)/c^2` (x the speed inward), whatever the stiffness, the exponent and the mass.
/// Without loss it comes back as fast as it went, from the depth where the spring holds all it had.
#[test]
fn a_blow_comes_back_as_the_closed_form_says() {
    let mass = 0.07 * 1e-11;
    for exponent in [1.0, 1.5, 2.3] {
        for c in [0.0, 0.4, 3.0] {
            let speed = 0.5;
            // Deep as this, so that the blow is long against a step.
            let depth = 6e-5f64;
            let stiffness =
                0.5 * mass * speed * speed * (exponent + 1.0) / depth.powf(exponent + 1.0);
            let lay = Lay {
                stiffness,
                exponent,
                loss: c,
            };
            let (deep, back) = throw(lay, 400, speed);
            // dv/de along the way in and out of `v dv / (1 + c v) = -K e^a de / m`.
            let h = |x: f64| x / c - (c * x).ln_1p() / (c * c);
            let want = if c == 0.0 {
                speed
            } else {
                let (mut lo, mut hi) = (0.0, speed.min(0.999_999 / c));
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if h(-mid) < h(speed) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            let reach = if c == 0.0 {
                depth
            } else {
                // All the speed gone at the deepest: K e^(a+1) / (a+1) = m h(speed).
                ((exponent + 1.0) * mass * h(speed) / stiffness).powf(1.0 / (exponent + 1.0))
            };
            println!("a {exponent} c {c}: back {back:.6} {want:.6}, deep {deep:.4e} {reach:.4e}");
            assert!((back / want - 1.0).abs() < if c == 0.0 { 1e-6 } else { 1e-3 });
            assert!((deep / reach - 1.0).abs() < 2e-3, "{deep} {reach}");
        }
    }
}

/// Blown past shut, and pressed by the tongue besides: at rest the springs carry the breath between them.
#[test]
fn held_shut_it_rests_where_the_springs_balance() {
    let tongue = Tongue {
        stiffness: 3000.0,
        resistance: 0.3,
        away: 1e-3,
    };
    for lay in [HARD, CURLED] {
        for pressed in [None, Some(-7e-4)] {
            let bore = tube(64, 0.5, Some(AIR), End::Unflanged);
            let mut rb = blown(bore, 1.4, Some(lay), Some(tongue));
            if let Some(at) = pressed {
                rb.hold_tongue(at);
            }
            for _ in 0..40_000 {
                rb.step().unwrap();
            }
            let (p, s) = (rb.params(), rb.state());
            let past = -(H0 + s.y);
            assert!(past > 0.0 && s.jet_flow == 0.0);
            let push = pressed.map_or(0.0, |at| tongue.stiffness * (s.y - at));
            let spring = p.mu * p.sr * (2.0 * PI * 2500.0).powi(2) * -s.y;
            let want = s.p_mouth * p.sr + push - spring;
            let lays = lay.stiffness * past.powf(lay.exponent);
            println!("{past:.3e} past shut: {lays:.6} N, {want:.6} N");
            assert!((lays / want - 1.0).abs() < 1e-3, "{lays} {want}");
            assert!((s.lay.force / lays - 1.0).abs() < 1e-3);
        }
    }
}

#[test]
fn numbers_that_are_no_lay_are_refused() {
    let bore = tube(64, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let ok = |l: Lay| p.clone().with_lay(l).is_ok();
    assert!(ok(HARD) && ok(CURLED));
    let lay = |stiffness: f64, exponent: f64, loss: f64| Lay {
        stiffness,
        exponent,
        loss,
    };
    for v in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(!ok(lay(v, 1.0, 0.0)) && !ok(lay(1e5, v, 0.0)) && !ok(lay(1e5, 1.0, v)));
    }
    assert!(!ok(lay(0.0, 1.0, 0.0)) && !ok(lay(1e5, 0.9, 0.0)) && !ok(lay(1e5, 4.1, 0.0)));
}
