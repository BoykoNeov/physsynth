//! The reed curling onto its lay (`docs/dev/tone-hole-plan.md` §14): held by a steady breath it opens as the measured curve says;
//! let go it swings as its energy says; one that never reaches the lay does not know of it, to the bit; and it is booked.

use physsynth_core::bore::{Bore, End, Params};
use physsynth_core::curl::Curl;
use physsynth_core::lay::Lay;
use physsynth_core::reed::{self, ReedBore};
use physsynth_core::tone_hole::{Finger, ToneHole};
use physsynth_core::tongue::Tongue;
use physsynth_core::wall_loss::{WallAir, AIR};
use std::f64::consts::PI;

const H0: f64 = 4e-4;
const LAY: Lay = Lay {
    stiffness: 2e9,
    exponent: 2.0,
    loss: 2.0,
};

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

/// The page's reed on a tube, `gamma` of its plain spring's closing pressure in the mouth.
fn blown(bore: Params, gamma: f64, reach: Option<f64>, lay: Option<Lay>) -> ReedBore {
    let mut p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let pm = gamma * p.p_closing;
    if let Some(reach) = reach {
        p = p.with_curl(Curl { reach }).unwrap();
    }
    if let Some(l) = lay {
        p = p.with_lay(l).unwrap();
    }
    ReedBore::new(p, Bore::new(bore), pm)
}

/// A reed of damping `q` with next to no air to move, that rests `h0` open.
fn alone(q: f64, h0: f64, reach: f64, n: usize, gamma: f64) -> ReedBore {
    let bore = tube(n, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, 1700.0, q, 0.05, 1e-11, 1e-9, h0, 1e-10, 60).unwrap();
    let pm = gamma * p.p_closing;
    let p = p.with_curl(Curl { reach }).unwrap();
    ReedBore::new(p, Bore::new(bore), pm)
}

/// Gazengel et al. (2025), equation 4, as printed.
fn measured(x: f64, a: f64) -> f64 {
    if x < 1.0 - a {
        1.0 - x
    } else if x < 1.0 + a {
        (x - 1.0 - a).powi(2) / (4.0 * a)
    } else {
        0.0
    }
}

#[test]
fn held_by_the_breath_it_opens_as_measured() {
    for h0 in [4e-4, 7e-4] {
        for a in [0.15, 0.4, 1.0] {
            for x in [0.1, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.7] {
                let mut rb = alone(0.7, h0, a, 200, x);
                for _ in 0..4000 {
                    rb.step().unwrap();
                }
                let (s, want) = (1.0 + rb.state().y / h0, measured(x, a));
                assert!((s.max(0.0) - want).abs() < 1e-5, "{a} {x}: {s} {want}");
                // Past shut there is only the plain spring and the lay's last push.
                if x > 1.0 + a {
                    assert!((s + x - 1.0 - a).abs() < 1e-5, "{a} {x}: {s}");
                }
            }
        }
    }
}

/// Drawn open and let go, with no loss: it swings in as far as its energy reaches, and is back when the quadrature of `dt = dy/v` says.
#[test]
fn let_go_it_swings_as_its_energy_says() {
    for (a, drawn) in [(0.4, 0.9), (0.4, 1.0), (0.9, 0.6), (0.4, 1.2)] {
        let mut rb = alone(1e9, H0, a, 1600, 0.0);
        rb.state_mut().y = drawn * H0;
        rb.state_mut().y_prev = drawn * H0;
        let k = rb.params().k;
        let (mut deepest, mut ups) = (0.0f64, Vec::new());
        while ups.len() < 4 {
            rb.step().unwrap();
            let (y, was) = (rb.state().y, rb.state().y_prev);
            deepest = deepest.min(y / H0);
            if was < 0.0 && y >= 0.0 {
                ups.push((rb.state().n as f64 - y / (y - was)) * k);
            }
        }
        let period = (ups[3] - ups[0]) / 3.0;
        // Twice the energy over the plain spring's `k H0^2`, by summing the force: 1 - s from the spring, the square from the lay.
        let force = |y: f64| {
            let s: f64 = 1.0 + y;
            -y + if s < a {
                (a.sqrt() - s.max(0.0).sqrt()).powi(2)
            } else {
                0.0
            }
        };
        let n = 600_000;
        let (mut y, dy) = (0.0, 1e-5 / 4.0);
        let (mut left, mut half) = (drawn * drawn, 0.0);
        for _ in 0..n {
            let next = left - 2.0 * dy * force(y - 0.5 * dy);
            if next <= 0.0 {
                // The last of the way is at a steady force.
                half += left.sqrt() / force(y);
                y -= 0.5 * left / force(y);
                break;
            }
            half += 2.0 * dy / (left.sqrt() + next.sqrt());
            (y, left) = (y - dy, next);
        }
        // Half a turn on the plain spring, and the way in and back.
        let want = (PI + 2.0 * half) / (2.0 * PI * 1700.0);
        println!("{a} {drawn}: in to {deepest:.5} {y:.5}, period {period:.6e} {want:.6e}");
        assert!((y / deepest - 1.0).abs() < 1e-3 && (period / want - 1.0).abs() < 1e-3);
        // The lay is felt.
        assert!(deepest > -drawn + 0.005);
    }
}

#[test]
fn a_reed_that_stays_off_the_lay_does_not_know_it() {
    for walls in [None, Some(AIR)] {
        let run = |reach: Option<f64>| {
            let mut rb = blown(tube(64, 0.5, walls, End::Unflanged), 0.4, reach, None);
            let (mut sound, mut least) = (Vec::new(), f64::INFINITY);
            for _ in 0..16_000 {
                rb.step().unwrap();
                sound.push(rb.mouthpiece_pressure().to_bits());
                least = least.min(1.0 + rb.state().y / H0);
            }
            (sound, least, rb.energy().to_bits())
        };
        let without = run(None);
        println!("least open {}", without.1);
        let (near, far) = (run(Some(0.95 * without.1)), run(Some(1.1 * without.1)));
        assert!(without == near);
        assert!(without.0 != far.0);
    }
}

#[test]
fn the_books_close_while_it_curls() {
    let fingers = Finger {
        rim: 3e-3,
        lift: 1e-2,
    };
    let tongue = Tongue {
        stiffness: 3000.0,
        resistance: 0.3,
        away: 1e-3,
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
        for lay in [None, Some(LAY)] {
            for reach in [0.1, 0.4, 1.0] {
                for gamma in [0.6, 1.6] {
                    let rb = blown(bore.clone(), gamma, Some(reach), lay);
                    let p = rb.params().clone().with_tongue(tongue).unwrap();
                    let mut rb = ReedBore::new(p, Bore::new(bore.clone()), rb.state().p_mouth);
                    let e0 = rb.energy();
                    let (mut worst, mut held, mut shut) = (0.0f64, 0.0f64, 0);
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
                        let (p, s) = (rb.params(), rb.state());
                        held = held.max(s.curl_energy(p));
                        shut += usize::from(s.y < -H0);
                        assert!(s.curl_force >= 0.0);
                        assert!(s.curl_force <= (1.0 + 1e-12) * reach * p.p_closing * p.sr);
                    }
                    let turned = rb.state().mouth_work;
                    println!(
                        "{reach} {gamma}: books {:.1e}, {shut} steps shut, {held:.1e} held",
                        worst / turned
                    );
                    assert!(worst < 1e-10 * turned, "{worst} {turned}");
                    assert!(held > 1e4 * worst && shut > 20);
                }
            }
        }
    }
}

/// The lay pushes while the channel is open here, so the solve meets the jet where its slope has no bound: at no pressure drop.
#[test]
fn the_books_close_where_the_breath_turns() {
    std::thread::scope(|scope| {
        for part in 0..4 {
            scope.spawn(move || {
                for i in (part..24).step_by(4) {
                    let gamma = 0.5 + 0.025 * i as f64;
                    let bore = tube(96, 0.55, Some(AIR), End::Unflanged);
                    let mut rb = blown(bore, gamma, Some(0.4), Some(LAY));
                    let (e0, mut worst) = (rb.energy(), 0.0f64);
                    for _ in 0..36_000 {
                        rb.step().unwrap();
                        worst = worst.max(rb.balance_error(e0).abs());
                    }
                    let off = worst / rb.state().mouth_work;
                    println!("{gamma:.3}: books {off:.1e}");
                    assert!(off < 1e-12, "{gamma}: {off}");
                }
            });
        }
    });
}

#[test]
fn a_reach_that_is_none_is_refused() {
    let bore = tube(64, 0.5, None, End::Unflanged);
    let p = reed::Params::new(&bore, 2500.0, 4.0, 0.03, 1.5e-4, 1.5e-2, H0, 1e-10, 60).unwrap();
    let ok = |reach: f64| p.clone().with_curl(Curl { reach }).is_ok();
    assert!(ok(0.4) && ok(1.0));
    for v in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        assert!(!ok(v), "{v}");
    }
}
