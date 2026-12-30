//! Fingers that move during a note (`docs/dev/tone-hole-plan.md` §8): still ones are the still holes to the
//! bit, a hovering one leaks and rings as a slit does, and what a moving one does to the air is booked.

use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::tone_hole::{Finger, HoleError, ToneHole};
use physsynth_core::wall_loss::{WallAir, AIR};
use physsynth_core::wind_tuning::{input_impedance, read_played_note, tube_resonance, Heard};
use std::f64::consts::PI;

/// A gas unlike air in every number.
const GAS: WallAir = WallAir {
    mu: 3.1e-5,
    prandtl: 0.52,
    gamma: 1.66,
};
const FINGER: Finger = Finger {
    rim: 2.7e-3,
    lift: 9e-3,
};

fn hole(x: f64, radius: f64, height: f64, open: bool) -> ToneHole {
    ToneHole {
        x,
        radius,
        height,
        open,
    }
}

/// Three holes, the middle one wide in a thin wall, where an open and a shut hole differ most.
fn three(open: [bool; 3]) -> Vec<ToneHole> {
    vec![
        hole(0.221, 3e-3, 4e-3, open[0]),
        hole(0.2703, 6.5e-3, 1.5e-3, open[1]),
        hole(0.331, 3.6e-3, 3e-3, open[2]),
    ]
}

fn tube(holes: &[ToneHole], walls: Option<WallAir>, ends: (End, End)) -> Params {
    let radii: Vec<f64> = (0..=64).map(|i| 7e-3 + 1e-5 * i as f64).collect();
    let fs = 361.0 * 64.0 / (0.94 * 0.42);
    let p = Params::tapered(0.42, fs, &radii, Some(ends), 0.0, 3e5, 0.83, 361.0).unwrap();
    let p = p.with_tone_holes(holes).unwrap();
    match walls {
        Some(air) => p.with_walls(air).unwrap(),
        None => p,
    }
}

const REAL: (End, End) = (End::Closed, End::Unflanged);

fn kick(b: &mut Bore) {
    let n = b.p().len();
    let p0: Vec<f64> = (0..n).map(|i| [0.6, 1.0, -0.4, 0.2][i % 4] + 1.0).collect();
    b.set_state(&p0, &vec![0.0; n - 1]);
}

fn book(b: &Bore) -> f64 {
    b.energy() + b.wall_loss() - b.finger_work()
}

#[test]
fn a_finger_at_rest_is_the_still_hole_to_the_bit() {
    for open in [
        [true; 3],
        [false; 3],
        [true, false, true],
        [false, true, false],
    ] {
        for walls in [None, Some(GAS)] {
            let still = tube(&three(open), walls, REAL);
            let up = |o: bool| if o { FINGER.lift } else { 0.0 };
            // Fingers given, in either order with the walls.
            let given = still.clone().with_fingers(FINGER).unwrap();
            let early = tube(&three(open), None, REAL).with_fingers(FINGER).unwrap();
            let early = match walls {
                Some(air) => early.with_walls(air).unwrap(),
                None => early,
            };
            // And fingers that came from elsewhere, before the run.
            let from = tube(&three(open.map(|o| !o)), walls, REAL);
            let mut came = Bore::new(from.with_fingers(FINGER).unwrap());
            came.move_fingers(&[2e-3, 1e-3, 0.0]);
            came.step(None);
            came.move_fingers(&open.map(up));
            let mut a = Bore::new(still);
            kick(&mut a);
            for mut b in [Bore::new(given), Bore::new(early), came] {
                kick(&mut b);
                let mut a = a.clone();
                for _ in 0..500 {
                    b.move_fingers(&open.map(up));
                    a.step(None);
                    b.step(None);
                    assert_eq!(a.p(), b.p());
                    assert_eq!(a.radiated_energy().to_bits(), b.radiated_energy().to_bits());
                    assert_eq!(
                        a.radiated_pressure().to_bits(),
                        b.radiated_pressure().to_bits()
                    );
                }
                assert_eq!(a.energy().to_bits(), b.energy().to_bits());
                assert_eq!(b.finger_work(), 0.0);
            }
        }
    }
}

/// Fingers thrown about: slow, fast, all at once from one end of their way to the other, and out of phase.
#[test]
fn the_books_close_while_fingers_move() {
    for walls in [None, Some(GAS)] {
        for ends in [REAL, (End::Closed, End::Closed), (End::Closed, End::Open)] {
            let p = tube(&three([true, false, true]), walls, ends);
            let mut b = Bore::new(p.with_fingers(FINGER).unwrap());
            kick(&mut b);
            let e0 = book(&b);
            let (mut worst, mut most): (f64, f64) = (0.0, 0.0);
            for n in 0..6000 {
                let t = n as f64;
                b.move_fingers(&[
                    FINGER.lift * (0.5 + 0.6 * (t / 150.0).cos()),
                    if (n / 40) % 2 == 0 { 0.0 } else { FINGER.lift },
                    FINGER.lift * (0.5 - 0.55 * (t / 17.0).cos()).powi(3),
                ]);
                b.step(None);
                worst = worst.max((book(&b) / e0 - 1.0).abs());
                most = most.max(b.finger_work().abs());
                assert!(b.p().iter().all(|p| p.is_finite()));
            }
            println!("{walls:?} {ends:?}: {worst:.1e}, work {:.1e}", most / e0);
            assert!(worst < 1e-10, "{worst:e}");
            assert!(most > 1e-4 * e0, "the fingers did nothing");
        }
    }
}

/// A finger that stays part of the way down is a passive thing, however near.
#[test]
fn a_hovering_finger_only_takes() {
    for height in [1e-6, 2e-5, 6e-5, 3e-4, 2e-3] {
        let p = tube(&three([true; 3]), Some(GAS), REAL);
        let mut b = Bore::new(p.with_fingers(FINGER).unwrap());
        b.move_fingers(&[height; 3]);
        kick(&mut b);
        let e0 = b.acoustic_energy();
        let mut last = e0;
        for _ in 0..5000 {
            b.step(None);
            let e = b.acoustic_energy();
            assert!(e <= last + 1e-13 * e0, "{height}");
            last = e;
        }
        assert_eq!(b.finger_work(), 0.0);
    }
}

/// The steps with a hovering finger do what the impedance says, which is how its drag and mass reach pitches.
#[test]
fn a_kick_is_answered_as_the_impedance_says() {
    let mut b = {
        let p = tube(&three([true; 3]), Some(GAS), REAL);
        Bore::new(p.with_fingers(FINGER).unwrap())
    };
    b.move_fingers(&[8e-5, 7e-4, 3e-3]);
    let p = b.params().clone();
    let tones = [310.0, 900.0, 2600.0];
    let mut sums = [(0.0, 0.0); 3];
    b.step(Some(&mut |p_next: &mut [f64]| p_next[0] += 1.0));
    for n in 0..60_000 {
        for (sum, f) in sums.iter_mut().zip(tones) {
            let a = 2.0 * PI * f * p.k * n as f64;
            sum.0 += b.p()[0] * a.cos();
            sum.1 -= b.p()[0] * a.sin();
        }
        b.step(None);
    }
    let push = p.c[0] * p.walls.as_ref().unwrap().node_gain(0) / p.k;
    for (sum, f) in sums.into_iter().zip(tones) {
        // The step's mean flow leads the sample by half a step.
        let want = input_impedance(&p, f).unwrap().abs() * push / (PI * f * p.k).cos();
        let miss = sum.0.hypot(sum.1) / want - 1.0;
        assert!(miss.abs() < 1e-8, "{f}: {miss:e}");
    }
}

/// A jar: a short wide tube shut at both ends, with one hole.
fn jar(walls: Option<WallAir>, b: f64, t: f64, finger: Finger) -> (Bore, f64) {
    let (l, a, n) = (0.05, 0.02, 20);
    let shut = Some((End::Closed, End::Closed));
    let radii = vec![a; n + 1];
    let p = Params::tapered(l, 361.0 * n as f64 / l, &radii, shut, 0.0, 3e5, 0.83, 361.0);
    let p = p.unwrap().with_tone_holes(&[hole(0.0251, b, t, true)]);
    let p = match walls {
        Some(air) => p.unwrap().with_walls(air).unwrap(),
        None => p.unwrap(),
    };
    let mut jar = Bore::new(p.with_fingers(finger).unwrap());
    let volume = PI * (a * a * l + b * b * t);
    jar.set_state(&vec![1.0; n + 1], &vec![0.0; n]);
    (jar, volume)
}

/// Air pressed into a jar seeps out under a finger as through a flat ring-shaped slit: viscous flow between
/// plates `g` apart, `dp/dr = 12 mu U / (2 pi r g^3)`.
#[test]
fn a_finger_that_does_not_quite_shut_leaks() {
    for (rim, g, mu) in [(4e-3, 2.5e-5, 3.1e-5), (1.5e-3, 1.8e-5, 1.81e-5)] {
        // A gas pressing does not warm, so the jar's spring is one number.
        let walls = WallAir {
            mu,
            prandtl: 0.7,
            gamma: 1.0 + 1e-9,
        };
        let finger = Finger { rim, lift: 7e-3 };
        let (mut b, volume) = jar(Some(walls), 3e-3, 4e-3, finger);
        b.move_fingers(&[g]);
        let slit = 6.0 * walls.mu / (PI * g.powi(3)) * ((3e-3 + rim) / 3e-3).ln();
        let held = volume / (0.83 * 361.0 * 361.0);
        let steps = |s: f64| (s / b.params().k) as usize;
        let (settle, wait) = (steps(slit * held), steps(0.5 * slit * held));
        let at = |b: &mut Bore, n: usize| {
            (0..n).for_each(|_| b.step(None));
            b.p().iter().sum::<f64>()
        };
        let first = at(&mut b, settle);
        let then = at(&mut b, wait);
        let got = wait as f64 * b.params().k / (first / then).ln();
        println!("g {g:e}: {:.4} s for {:.4}", got, slit * held);
        assert!(
            (got / (slit * held) - 1.0).abs() < 1e-3,
            "{got} {}",
            slit * held
        );
    }
}

fn upward(b: &mut Bore, steps: usize) -> Vec<f64> {
    let mut at = Vec::new();
    let mut last = b.p().iter().sum::<f64>();
    let from = b.n();
    for _ in 0..steps {
        b.step(None);
        let now = b.p().iter().sum::<f64>();
        if last < 0.0 && now >= 0.0 {
            at.push((b.n() - from) as f64 - now / (now - last));
        }
        last = now;
    }
    at
}

fn pitch(b: &mut Bore, steps: usize) -> f64 {
    let at = upward(b, steps);
    (at.len() - 1) as f64 / ((at[at.len() - 1] - at[0]) * b.params().k)
}

/// The jar rings on the mass in the slit: `f = c / 2 pi sqrt(1 / (V M))`, `M` the slit's `ln(1 + w/b) / 2 pi g`.
#[test]
fn a_jar_rings_on_the_air_under_the_finger() {
    let finger = Finger {
        rim: 6e-3,
        lift: 8e-3,
    };
    let ring = |g: f64| {
        let (mut b, volume) = jar(None, 3e-3, 2e-3, finger);
        b.move_fingers(&[g]);
        let f = pitch(&mut b, 60_000);
        // Everything that moves, over the air's density.
        (361.0 / (2.0 * PI * f)).powi(2) / volume
    };
    let still = ring(finger.lift);
    for g in [1e-4, 4e-4] {
        let slit = 3.0f64.ln() / (2.0 * PI) * (1.0 / g - 1.0 / finger.lift);
        let got = ring(g) - still;
        println!("g {g}: {got:.1} for {slit:.1}");
        assert!((got / slit - 1.0).abs() < 0.02, "{g}: {got} {slit}");
    }
}

/// A slowly changed oscillator keeps its energy over its frequency (Ehrenfest). So a finger coming down over a
/// ringing jar draws energy out as the note falls, and gives it back on the way up; nothing else knows that number.
#[test]
fn a_slow_finger_trades_energy_for_pitch() {
    let finger = Finger {
        rim: 6e-3,
        lift: 8e-3,
    };
    let (high, low) = (6e-4, 1e-4);
    let steps = 20_000;
    for (from, to) in [(high, low), (low, high)] {
        let (mut b, _) = jar(None, 3e-3, 2e-3, finger);
        b.move_fingers(&[from]);
        b.set_state(b.p().to_vec().as_slice(), &vec![0.0; b.u().len()]);
        let f0 = pitch(&mut b, 8000);
        let (e0, out0) = (b.acoustic_energy(), b.radiated_energy());
        let mut faded = 0.0;
        for n in 1..=steps {
            let s = 0.5 - 0.5 * (PI * n as f64 / steps as f64).cos();
            b.move_fingers(&[from * (to / from).powf(s)]);
            let had = b.radiated_energy();
            b.step(None);
            faded += (b.radiated_energy() - had) / b.acoustic_energy();
        }
        let (e1, out) = (b.acoustic_energy(), b.radiated_energy() - out0);
        let f1 = pitch(&mut b, 8000);
        let (kept, notes) = (e1 / e0, f1 / f0);
        println!(
            "{f0:.1} to {f1:.1} Hz: energy {kept:.4}, pitch {notes:.4}, shed {:.4}",
            out / e0
        );
        assert!((notes - 1.0).abs() > 0.3);
        assert!((b.finger_work() / (e1 + out - e0) - 1.0).abs() < 1e-6);
        // What the hole sheds on the way fades it besides.
        let got = kept / notes * f64::exp(faded);
        println!("{got:.5}");
        assert!((got - 1.0).abs() < 5e-4, "{got}");
    }
}

/// A slur: the reed goes from one still fingering's note to the other's and back, and the books close.
#[test]
fn a_slur_joins_the_two_notes_the_still_fingerings_play() {
    let l = 0.5;
    let blown = |open: bool| {
        let fs = 343.0 * 96.0 / l;
        let radii = vec![8e-3; 97];
        let p = Params::tapered(l, fs, &radii, Some(REAL), 0.0, 3e5, 1.2041, 343.0).unwrap();
        let last = hole(0.41, 4e-3, 4e-3, open);
        let p = p.with_walls(AIR).unwrap();
        let p = p.with_tone_holes(&[hole(0.33, 4e-3, 4e-3, false), last]);
        let p = p.unwrap().with_fingers(FINGER).unwrap();
        let r = reed::Params::new(&p, 2300.0, 3.5, 0.06, 1.3e-4, 0.013, 4.4e-4, 1e-10, 60);
        let (r, closing) = r.map(|r| (r.clone(), r.p_closing)).unwrap();
        (ReedBore::new(r, Bore::new(p), 0.5 * closing), closing)
    };
    let fs = 343.0 * 96.0 / l;
    let note = |heard: &[f64], closing: f64| match read_played_note(
        heard, fs, closing, 0.5, 0.02, 180.0,
    ) {
        Heard::Note { f, .. } => f,
        other => panic!("{other:?}"),
    };
    let steps = |s: f64| (s * fs) as usize;
    let still = [false, true].map(|open| {
        let (mut s, closing) = blown(open);
        let heard: Vec<f64> = (0..steps(0.6))
            .map(|_| {
                s.step().unwrap();
                s.mouthpiece_pressure()
            })
            .collect();
        note(&heard, closing)
    });
    let (mut s, closing) = blown(false);
    let e0 = s.energy();
    let (mut heard, mut worst) = (Vec::new(), 0.0f64);
    let part = steps(0.4);
    for n in 0..3 * part {
        // Up at 0.4 s and down at 0.8 s, each in 15 ms.
        let way = |from: usize| (n.saturating_sub(from) as f64 / steps(0.015) as f64).min(1.0);
        s.move_fingers(&[0.0, FINGER.lift * (way(part) - way(2 * part))]);
        s.step().unwrap();
        heard.push(s.mouthpiece_pressure());
        worst = worst.max(s.balance_error(e0).abs());
    }
    let notes: Vec<f64> = heard.chunks(part).map(|h| note(h, closing)).collect();
    println!(
        "still {still:?}, slurred {notes:?}, books {worst:.1e} J, {:.1e} J of work",
        s.bore().finger_work()
    );
    for (got, want) in notes.iter().zip([still[0], still[1], still[0]]) {
        assert!((1200.0 * (got / want).log2()).abs() < 0.3, "{got} {want}");
    }
    assert!(still[1] > 1.1 * still[0]);
    assert!(worst < 1e-10 * s.energy().abs().max(1e-3));
    assert!(s.bore().finger_work() != 0.0);
}

#[test]
fn a_finger_that_cannot_be_is_refused() {
    let p = tube(&three([true; 3]), None, REAL);
    for (rim, lift) in [
        (0.0, 1e-2),
        (1e-3, 0.0),
        (-1e-3, 1e-2),
        (f64::NAN, 1e-2),
        (1e-3, f64::INFINITY),
    ] {
        let made = p.clone().with_fingers(Finger { rim, lift });
        assert!(matches!(made, Err(HoleError::Finger)), "{rim} {lift}");
    }
    // Too thin a wall to open is refused before a finger can get there.
    let p = p
        .with_tone_holes(&[hole(0.2, 7.1e-3, 1e-5, false)])
        .unwrap();
    let made = p.with_fingers(FINGER);
    assert!(matches!(made, Err(HoleError::TooThin(0))));
}

#[test]
#[should_panic(expected = "no fingers that move")]
fn a_tube_without_fingers_cannot_move_them() {
    Bore::new(tube(&three([true; 3]), None, REAL)).move_fingers(&[0.0; 3]);
}

/// The air that was moving outside when a finger lands goes on ringing, and its sound is still counted.
#[test]
fn the_air_outside_rings_on_after_a_finger_lands() {
    let finger = Finger {
        rim: 3e-3,
        lift: 8e-3,
    };
    let (mut b, _) = jar(None, 6e-3, 3e-3, finger);
    (0..60).for_each(|_| b.step(None));
    let (had, stored) = (b.radiated_energy(), b.acoustic_energy());
    b.move_fingers(&[0.0]);
    (0..400).for_each(|_| b.step(None));
    let after = b.radiated_energy() - had;
    println!("{:.1e} of {stored:.1e} J", after);
    assert!(after > 1e-6 * stored, "{after:e}");
    // And then it is over: a shut jar keeps what it has.
    let (left, shed) = (b.acoustic_energy(), b.radiated_energy());
    (0..400).for_each(|_| b.step(None));
    assert!(b.radiated_energy() - shed < 1e-3 * after);
    assert!((b.acoustic_energy() / left - 1.0).abs() < 1e-3 * after / stored + 1e-12);
}

/// A finger a hair from down, or from out of the way, is as good as there, and lifting it only raises the note.
#[test]
fn the_note_follows_the_finger_without_a_jump() {
    // One hole, wide in a thin wall, whose shape is not the same open and shut.
    let p = tube(&[hole(0.2703, 6.5e-3, 1.5e-3, true)], None, REAL);
    let mut b = Bore::new(p.with_fingers(FINGER).unwrap());
    let mut note = |height: f64| {
        b.move_fingers(&[height]);
        tube_resonance(b.params(), 1).unwrap().0
    };
    let cents = |a: f64, b: f64| 1200.0 * (a / b).log2().abs();
    let (down, up) = (note(0.0), note(FINGER.lift));
    let near = (cents(note(1e-9), down), cents(note(FINGER.lift - 1e-7), up));
    println!("{down:.2} to {up:.2} Hz, {near:?}");
    assert!(near.0 < 0.01 && near.1 < 0.01, "{near:?}");
    let mut last = down;
    for i in 1..=40 {
        let now = note(1e-7 * (FINGER.lift / 1e-7).powf(i as f64 / 40.0));
        assert!(now > last, "{i}: {now} after {last}");
        last = now;
    }
}
