//! The tongue on the reed (`docs/dev/tone-hole-plan.md` §12): out of the way it is not there to the bit, on the reed it is a
//! spring and a dashpot by their own closed forms, and what it does is booked. It stops a note; lifting it starts the next.

use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::tone_hole::{Finger, ToneHole};
use physsynth_core::tongue::Tongue;
use physsynth_core::wall_loss::{WallAir, AIR};
use physsynth_core::wind_tuning::{read_played_note, Heard};
use std::f64::consts::PI;

const H0: f64 = 4e-4;

fn tube(n: usize, l: f64, walls: Option<WallAir>, end: End) -> Params {
    let radii = vec![8e-3; n + 1];
    let fs = 343.0 * n as f64 / l;
    let p = Params::tapered(
        l,
        fs,
        &radii,
        Some((End::Closed, end)),
        0.0,
        0.0,
        1.2041,
        343.0,
    );
    match walls {
        Some(air) => p.unwrap().with_walls(air).unwrap(),
        None => p.unwrap(),
    }
}

/// The page's reed on a tube, `gamma` of its closing pressure in the mouth.
fn blown(bore: Params, gamma: f64, tongue: Option<Tongue>) -> ReedBore {
    let p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let pm = gamma * p.p_closing;
    let p = match tongue {
        Some(t) => p.with_tongue(t).unwrap(),
        None => p,
    };
    ReedBore::new(p, Bore::new(bore), pm)
}

const SOFT: Tongue = Tongue {
    stiffness: 3000.0,
    resistance: 0.3,
    away: 1e-3,
};
/// Pressed: far enough to shut the page's reed.
const PRESSED: f64 = -6e-4;

/// The reed's own numbers in [`alone`]: resonance (Hz), Q, mass per area, area.
const REED: (f64, f64, f64, f64) = (310.0, 5.0, 0.07, 1e-9);

/// A reed so narrow that no air moves with it, not blown, and a tongue with `stiff` times its spring and
/// `rub` times its damping. Gives the reed's spring (N/m) and mass (kg) too.
fn alone(stiff: f64, rub: f64) -> (ReedBore, f64, f64) {
    let (f, q, mu, sr) = REED;
    let bore = tube(140, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, f, q, mu, sr, 1e-9, H0, 1e-10, 60).unwrap();
    let (kr, mr) = (mu * sr * (2.0 * PI * f).powi(2), mu * sr);
    let t = Tongue {
        stiffness: stiff * kr,
        resistance: rub * mr * 2.0 * PI * f / q,
        away: 1e-3,
    };
    let p = p.with_tongue(t).unwrap();
    (ReedBore::new(p, Bore::new(bore), 0.0), kr, mr)
}

#[test]
fn a_tongue_out_of_the_way_is_not_there() {
    for walls in [None, Some(AIR)] {
        let bore = tube(64, 0.5, walls, End::Unflanged);
        let mut without = blown(bore.clone(), 0.5, None);
        let mut with = blown(bore.clone(), 0.5, Some(SOFT));
        // One nobody moves waits clear of the reed.
        let mut idle = blown(bore, 0.5, Some(SOFT));
        for n in 0..8000 {
            with.move_tongue(SOFT.away * (1.0 + 0.2 * (n as f64 / 90.0).sin()));
            without.step().unwrap();
            with.step().unwrap();
            idle.step().unwrap();
            assert_eq!(without.bore().p(), with.bore().p());
            assert_eq!(without.bore().p(), idle.bore().p());
        }
        assert_eq!(without.energy().to_bits(), with.energy().to_bits());
        assert!(!with.state().tongue.touching);
        assert_eq!(
            (with.state().tongue.work, with.state().tongue.loss),
            (0.0, 0.0)
        );
        assert!(with.mouthpiece_pressure().abs() > 1.0);
    }
}

/// Pressed gently, hard, fast, and jumping from one place to another between two steps, with fingers moving too.
#[test]
fn the_books_close_while_the_tongue_moves() {
    let fingers = Finger {
        rim: 3e-3,
        lift: 1e-2,
    };
    for walls in [None, Some(AIR)] {
        for end in [End::Unflanged, End::Open] {
            let hole = ToneHole {
                x: 0.33,
                radius: 3e-3,
                height: 4e-3,
                open: true,
            };
            let bore = tube(64, 0.5, walls, end);
            let bore = bore
                .with_tone_holes(&[hole])
                .unwrap()
                .with_fingers(fingers)
                .unwrap();
            for resistance in [0.0, 0.3, 40.0] {
                let mut rb = blown(bore.clone(), 0.55, Some(Tongue { resistance, ..SOFT }));
                rb.hold_tongue(-3e-4);
                let e0 = rb.energy();
                let (mut worst, mut work, mut met): (f64, f64, usize) = (0.0, 0.0, 0);
                let mut was = false;
                for n in 0..12_000 {
                    let t = n as f64;
                    rb.move_fingers(&[fingers.lift * (0.5 + 0.6 * (t / 700.0).cos())]);
                    rb.move_tongue(match n / 3000 {
                        0 => 2e-4 + 8e-4 * (t / 300.0).cos(),
                        1 => -4e-4 * (t / 11.0).sin(),
                        2 => [PRESSED, SOFT.away][n / 170 % 2],
                        _ => PRESSED,
                    });
                    rb.step().unwrap();
                    worst = worst.max(rb.balance_error(e0).abs());
                    work = work.max(rb.state().tongue.work.abs());
                    met += usize::from(rb.state().tongue.touching != was);
                    was = rb.state().tongue.touching;
                }
                let turned = rb.state().mouth_work;
                println!(
                    "books {:.1e} of {turned:.1e}; tongue {work:.1e} J, {met} meetings",
                    worst / turned
                );
                assert!(worst < 1e-10 * turned.min(work), "{worst} {turned} {work}");
                assert!(met > 20 && rb.state().tongue.loss > 0.0);
            }
        }
    }
}

/// Held on it from the start, never let go of, the reed settles where the two springs balance, ringing on both of them and dying by both
/// dampings: the whole way against the closed form.
#[test]
fn on_the_reed_it_is_a_spring_and_a_dashpot() {
    for (stiff, rub) in [(2.5, 0.0), (2.5, 1.7), (0.4, 3.0)] {
        let (mut rb, kr, mr) = alone(stiff, rub);
        let place = -7e-4;
        let end = place * stiff / (1.0 + stiff);
        // Near enough to its end that it does not swing clear of the tongue.
        let from = 0.75 * end;
        (rb.state_mut().y, rb.state_mut().y_prev) = (from, from);
        rb.hold_tongue(place);
        let (f, q, ..) = REED;
        let a = 0.5 * (1.0 + rub) * 2.0 * PI * f / q;
        let w = ((1.0 + stiff) * kr / mr - a * a).sqrt();
        let k = rb.params().k;
        let mut worst = 0.0f64;
        for n in 1..=9000 {
            rb.step().unwrap();
            // At rest between the two places it starts from.
            let t = (n as f64 + 0.5) * k;
            let want =
                end + (from - end) * (-a * t).exp() * ((w * t).cos() + a / w * (w * t).sin());
            worst = worst.max((rb.state().y - want).abs());
        }
        println!("{stiff} {rub}: {:.1e} of {end:.1e}", worst);
        assert!(worst < 1e-3 * (from - end).abs(), "{worst} {end}");
        assert!((rb.state().y / end - 1.0).abs() < 1e-4, "{}", rb.state().y);
        let spring = 0.5 * stiff * kr * (end - place).powi(2);
        assert!((rb.state().tongue.energy() / spring - 1.0).abs() < 1e-4);
    }
}

/// Pushed at a steady speed the reed follows a steady distance behind, set by both dampings.
#[test]
fn a_steady_push_is_followed_at_a_steady_distance() {
    for (stiff, rub) in [(2.5, 0.0), (2.5, 6.0), (0.4, 3.0)] {
        let (mut rb, kr, mr) = alone(stiff, rub);
        let (k, v) = (rb.params().k, -0.02);
        let start = -1e-5;
        rb.hold_tongue(start);
        for n in 1..=20_000 {
            rb.move_tongue(start + v * n as f64 * k);
            rb.step().unwrap();
        }
        let r = mr * 2.0 * PI * REED.0 / REED.1;
        let share = stiff / (1.0 + stiff);
        let behind = -v * (rub * r * (share - 1.0) + r * share) / ((1.0 + stiff) * kr);
        let got = rb.state().y - share * (start + v * 20_000.0 * k);
        println!("{stiff} {rub}: {got:.4e} {behind:.4e}");
        assert!((got / behind - 1.0).abs() < 2e-3, "{got} {behind}");
    }
}

/// Snatched away it does not drag the reed along: the reed goes back on its own spring alone, and the tongue keeps nothing.
#[test]
fn it_pushes_but_does_not_pull() {
    let (mut rb, ..) = alone(2.5, 1.7);
    rb.hold_tongue(-7e-4);
    for _ in 0..20_000 {
        rb.step().unwrap();
    }
    let from = rb.state().y;
    assert!(from < -4e-4);
    let before = rb.state().tongue.energy();
    // Gone from one step to the next.
    rb.hold_tongue(1e-2);
    let (f, q, ..) = REED;
    let a = PI * f / q;
    let w = ((2.0 * PI * f).powi(2) - a * a).sqrt();
    let k = rb.params().k;
    let mut worst = 0.0f64;
    for n in 1..=6000 {
        rb.step().unwrap();
        let t = (n as f64 + 0.5) * k;
        let want = from * (-a * t).exp() * ((w * t).cos() + a / w * (w * t).sin());
        worst = worst.max((rb.state().y - want).abs());
    }
    println!("{worst:.1e} of {from:.1e}");
    assert!(worst < 2e-3 * from.abs());
    assert!(before > 0.0 && rb.state().tongue.energy() == 0.0);

    // Moved off by the player instead, the spring's rest goes to its loss.
    let (mut rb, ..) = alone(2.5, 0.0);
    rb.hold_tongue(-7e-4);
    for _ in 0..20_000 {
        rb.step().unwrap();
    }
    let books = rb.balance_error(0.0);
    rb.move_tongue(1e-2);
    for _ in 0..5 {
        rb.step().unwrap();
    }
    let t = &rb.state().tongue;
    assert!(!t.touching && t.energy() == 0.0 && t.loss > 0.0);
    assert!((rb.balance_error(0.0) - books).abs() < 1e-10 * t.work.abs());
}

/// Where the reed is and how far the tongue has got (0 away, 1 pressed), tongued from `on` to `off`.
fn gesture(t: f64, on: f64, off: f64) -> f64 {
    let ease = |x: f64| 0.5 - 0.5 * (PI * x.clamp(0.0, 1.0)).cos();
    let way = ease((t - on) / 5e-3) - ease((t - off) / 5e-3);
    SOFT.away + (PRESSED - SOFT.away) * way
}

fn level(x: &[f64]) -> f64 {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

#[test]
fn it_stops_the_note_and_lets_it_start_again() {
    let bore = tube(64, 0.5, Some(AIR), End::Unflanged);
    let mut rb = blown(bore, 0.5, Some(SOFT));
    let (k, pc) = (rb.params().k, rb.params().p_closing);
    let (on, off, end) = (0.5, 1.2, 1.8);
    let (mut sound, mut last) = (Vec::new(), 0.0);
    let mut before = f64::INFINITY;
    for n in 1..=(end / k) as usize {
        let t = n as f64 * k;
        rb.move_tongue(gesture(t, on, off));
        rb.step().unwrap();
        // The mean of two steps: the grid's own ripple, at half the sample rate, is not lost to the walls.
        let p = rb.mouthpiece_pressure();
        sound.push(0.5 * (p + last));
        last = p;
        // Settled on the reed, it keeps the breath out, and the air has nothing to live on.
        if t > on + 0.02 && t < off {
            assert_eq!(rb.state().jet_flow, 0.0, "{t}");
            let left = rb.bore().energy() - rb.bore().radiated_energy()
                + rb.state().reed_energy(rb.params());
            // The breath still leans on the reed, which gives that back.
            let left = left + rb.state().tongue.energy() - rb.state().mouth_work;
            assert!(left <= before + 1e-13, "{t}: {left} {before}");
            before = left;
        }
    }
    let part = |a: f64, b: f64| &sound[(a / k) as usize..(b / k) as usize];
    let (loud, quiet, again) = (
        level(part(0.4, 0.5)),
        level(part(1.1, 1.2)),
        level(part(1.7, 1.79)),
    );
    let note = |a: f64, b: f64| match read_played_note(part(a, b), 1.0 / k, pc, 0.4, 0.02, 170.0) {
        Heard::Note { f, .. } => f,
        h => panic!("{h:?}"),
    };
    let (first, second) = (note(0.0, 0.5), note(1.21, 1.79));
    let apart = 1200.0 * (second / first).log2();
    println!(
        "{:.1} dB between, {apart:+.3} cents",
        20.0 * (quiet / loud).log10()
    );
    assert!(loud > 0.1 * pc && quiet < 1e-3 * loud, "{loud} {quiet}");
    assert!((again / loud - 1.0).abs() < 0.01, "{again} {loud}");
    assert!(apart.abs() < 0.2, "{first} {second}");
}

#[test]
fn numbers_that_are_no_tongue_are_refused() {
    let bore = tube(64, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let ok = |t: Tongue| p.clone().with_tongue(t).is_ok();
    assert!(
        ok(SOFT)
            && ok(Tongue {
                resistance: 0.0,
                ..SOFT
            })
    );
    for v in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
        assert!(!ok(Tongue {
            stiffness: v,
            ..SOFT
        }));
        assert!(!ok(Tongue { away: v, ..SOFT }));
        assert!(
            v == 0.0
                || !ok(Tongue {
                    resistance: v,
                    ..SOFT
                })
        );
    }
}
