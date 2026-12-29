//! The wind pages' musical cont    for row in rows {ols and their real tube, through the payload builder —
//! `docs/dev/wind-loss-plan.md` §8.
//!
//! The tube's losses and its tuning are held by core's `tests/wall_loss.rs` and `tests/open_end.rs`.
//! What is held here is the wiring, judged by what the page PLAYS: its measured partials and ring
//! times, its energy book with the walls in it, and the musical page as the physics page fed the
//! same tube. The reed's search is held by core's `tests/reed_tuning.rs`; here, its page plays the
//! pitch to another ear, and each refusal says what to change.

mod common;

use common::{decode_f32, f, ok, sim};
use serde_json::{json, Value};
use std::f64::consts::PI;

/// The page's speed of sound, written out, not imported.
const C0: f64 = 343.0;

/// A bore request off the page's defaults, with decoys a musical build must not read: at
/// `L = 1.5` the tube sounds 57 Hz, `10^-1` is a bell that would kill the note in two bounces, and
/// no page has a wind ring time any more.
fn bore(overrides: Value) -> Value {
    let mut p = json!({
        "model": "bore", "controls": "musical", "domain": "radiating",
        "N": 100, "L": 1.5, "bell_ratio_exp": -1.0,
        "f0": 200.0, "t60_low": 0.01, "width_mm": 13.0,
        "pickup_position": 0.23, "audio_duration": 0.5, "animation_window": 0.02,
        "playback_speed": 0.02,
    });
    common::merge(&mut p, overrides);
    p
}

/// Numbers within `rel` of each other, everything else equal, recursively; `b64` strings (float32
/// renderings of numbers that may differ in their last bits) are skipped.
fn assert_close(a: &Value, b: &Value, rel: f64, path: &str) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let (kx, ky): (Vec<_>, Vec<_>) = (x.keys().collect(), y.keys().collect());
            assert_eq!(kx, ky, "{path}: keys differ");
            for (k, v) in x {
                if k != "b64" {
                    assert_close(v, &y[k], rel, &format!("{path}.{k}"));
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path}: lengths differ");
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                assert_close(u, v, rel, &format!("{path}[{i}]"));
            }
        }
        (Value::Number(_), Value::Number(_)) => {
            let (u, v) = (f(a), f(b));
            let scale = u.abs().max(v.abs()).max(1e-300);
            // An absolute floor for roundoff-sized read-outs (the energy drift, ~1e-15).
            assert!((u - v).abs() <= rel * scale + 1e-12, "{path}: {u} vs {v}");
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

fn refusal(p: &Value) -> String {
    let payload = sim(p);
    assert_eq!(payload["error"]["kind"], "param", "{payload}");
    payload["error"]["message"].as_str().unwrap().to_owned()
}

// -- the bore ---------------------------------------------------------------------------------

#[test]
fn musical_keys_do_not_touch_the_flat_bore() {
    for domain in ["radiating", "open"] {
        let mut named = bore(json!({"controls": "physical", "domain": domain, "L": 0.7}));
        let a = ok(&named);
        for k in ["controls", "f0", "t60_low", "width_mm"] {
            named.as_object_mut().unwrap().remove(k);
        }
        assert_eq!(a, ok(&named), "{domain}");
        named["losses"] = json!("flat");
        assert_eq!(a, ok(&named), "{domain}");
        assert!(a.get("tuning").is_none() && a["meta"].get("ring").is_none());
    }
}

#[test]
fn the_musical_bore_is_the_physics_bore_with_real_losses() {
    for (domain, f0, mm) in [
        ("radiating", 200.0, 13.0),
        ("radiating", 61.7, 30.0),
        ("open", 440.0, 7.0),
    ] {
        let mut musical = ok(&bore(json!({"domain": domain, "f0": f0, "width_mm": mm})));
        let t = musical.as_object_mut().unwrap().remove("tuning").unwrap();
        let twin = json!({"controls": "physical", "losses": "real", "domain": domain,
            "L": t["L"], "width_mm": mm, "f0": 99.0});
        assert_close(&musical, &ok(&bore(twin)), 1e-9, domain);
        assert!((f(&t["width_mm"]) - mm).abs() < 1e-9);
    }
}

#[test]
fn the_musical_bore_plays_its_pitch_and_stretches_the_rest() {
    // A build that read the decoy L would sound 57 Hz.
    for (f0, n, mm) in [(200.0, 100, 13.0), (97.3, 64, 24.0)] {
        let p = json!({"f0": f0, "N": n, "width_mm": mm, "audio_duration": 1.0});
        let payload = ok(&bore(p));
        let heard = &payload["meta"]["spectrum"]["partials"]["measured"];
        let c = |i: usize| 1200.0 * (f(&heard[i]) / ((2 * i + 1) as f64 * f0)).log2();
        assert!(c(0).abs() < 1.0, "{f0}: {} cents off", c(0));
        assert!((f(&payload["meta"]["f1"]) - f0).abs() < 1e-3);
        // The walls and the end pull the first partial flat the most, so the others sit sharp of
        // its odd multiples.
        assert!(c(1) > 3.0 && c(1) < 30.0, "{}", c(1));
        for i in 0..3 {
            let want = f(&payload["tuning"]["partials"][i]["f"]);
            let miss = 1200.0 * (f(&heard[i]) / want).log2();
            assert!(miss.abs() < 1.5, "partial {}: {miss} cents", i + 1);
        }
    }
}

/// The page reads each partial's ring time off its own render; the width moves it.
#[test]
fn the_width_sets_the_ring_times_the_render_shows() {
    let mut firsts = Vec::new();
    for mm in [6.0, 14.0, 30.0] {
        let payload = ok(&bore(json!({"width_mm": mm, "audio_duration": 1.0})));
        let rows = payload["meta"]["ring"]["partials"].as_array().unwrap();
        assert!(rows.len() >= 5);
        for (i, row) in rows.iter().take(4).enumerate() {
            let (want, got) = (f(&row["t60"]), f(&row["measured_t60"]));
            assert!((got / want - 1.0).abs() < 0.03, "{mm} mm: {got} vs {want}");
            if i < 3 {
                assert_eq!(row["t60"], payload["tuning"]["partials"][i]["t60"]);
            }
        }
        assert!(f(&rows[2]["t60"]) < 0.6 * f(&rows[0]["t60"]));
        firsts.push(f(&rows[0]["measured_t60"]));
    }
    assert!(
        firsts[1] > 1.5 * firsts[0] && firsts[2] > 1.5 * firsts[1],
        "{firsts:?}"
    );
}

#[test]
fn the_energy_book_has_the_walls_in_it() {
    for domain in ["radiating", "open"] {
        let payload = ok(&bore(json!({"domain": domain, "audio_duration": 1.0})));
        let e = &payload["energy"];
        assert_eq!(e["lossless"]["pass"], true, "{}", e["lossless"]);
        let last = |k: &str| f(e["split"][k].as_array().unwrap().last().unwrap());
        let total = f(e["value"].as_array().unwrap().last().unwrap());
        let parts = last("acoustic") + last("radiated") + last("walls");
        assert!((parts / total - 1.0).abs() < 1e-12);
        let share = f(&payload["meta"]["wall_frac"]);
        assert!((last("walls") / total - share).abs() < 1e-5);
        assert!(share > 0.5, "{domain}: {share}");
        assert_eq!(last("radiated") > 0.0, domain == "radiating");
        let end = if domain == "open" {
            "open"
        } else {
            "unflanged"
        };
        assert_eq!(payload["meta"]["ends"][1], end);
        assert_eq!(payload["meta"]["r_ratio"], Value::Null);
    }
}

#[test]
fn a_pitch_outside_the_tube_is_refused_with_a_range_that_plays() {
    for f0 in [40.0, 900.0] {
        let msg = refusal(&bore(json!({"f0": f0, "N": 32})));
        let inside = msg.split(['[', ']']).nth(1).unwrap();
        let ends: Vec<f64> = inside.split(", ").map(|v| v.parse().unwrap()).collect();
        assert!(ends[0] > 40.0 && ends[1] < 857.5, "{msg}");
        for f0 in ends {
            ok(&bore(json!({"f0": f0, "N": 32, "audio_duration": 0.25})));
        }
    }
}

#[test]
fn a_width_or_a_loss_the_page_does_not_have_is_refused() {
    for model in ["bore", "reed"] {
        for mm in [3.9, 41.0, f64::NAN] {
            let msg = refusal(&bore(json!({"model": model, "width_mm": mm.to_string()})));
            assert!(msg.contains("width_mm must be in [4.0, 40.0] mm"), "{msg}");
        }
        let msg = refusal(&bore(json!({"model": model, "losses": "none"})));
        assert!(msg.contains("losses must be 'real' or 'flat'"), "{msg}");
    }
}

#[test]
fn the_budget_refusal_names_the_highest_pitch_that_fits() {
    let msg = refusal(&bore(json!({"f0": 400.0, "N": 256, "audio_duration": 1.5})));
    let key = "the highest pitch that fits is ";
    let named = &msg[msg.find(key).expect(&msg) + key.len()..];
    let highest: f64 = named.trim_end_matches(" Hz.").parse().unwrap();
    assert!((150.0..195.0).contains(&highest), "{msg}");
    ok(&bore(
        json!({"f0": highest, "N": 256, "audio_duration": 1.5}),
    ));
}

// -- the reed ---------------------------------------------------------------------------------

/// The longest render the page allows. The walls' total is 75 million small losses: added one by one
/// it drifted past `1e-10`, once a step to 1.8e-12, compensated to 9e-14.
#[test]
fn the_longest_render_still_closes_its_book() {
    let p = json!({"controls": "physical", "losses": "real", "L": 0.45, "N": 256,
        "width_mm": 16.0, "audio_duration": 1.5});
    let payload = ok(&bore(p));
    let drift = f(&payload["energy"]["lossless"]["drift"]);
    assert!(drift < 6e-13, "{drift:e}");
}

/// A reed request with every reed parameter off the page's defaults, and decoys a musical build
/// must not read: `L = 1.5`, a bell `10^-1` and a ring time.
fn reed(overrides: Value) -> Value {
    let mut p = json!({
        "model": "reed", "controls": "musical", "domain": "radiating",
        "N": 100, "L": 1.5, "bell_ratio_exp": -1.0,
        "f0": 196.0, "t60_low": 0.01, "width_mm": 14.0,
        "gamma": 0.6, "f_reed": 2200.0, "q_reed": 5.0,
        "audio_duration": 0.6, "animation_window": 0.02, "playback_speed": 0.02,
    });
    common::merge(&mut p, overrides);
    p
}

/// The Hann-windowed Fourier peak within 3 % of `f0`: a grid, then a golden section. Not the
/// page's reader, which is an autocorrelation.
fn fourier_peak(x0: &[f64], fs: f64, f0: f64) -> f64 {
    let n = x0.len();
    let m = x0.iter().sum::<f64>() / n as f64;
    let x: Vec<f64> = x0
        .iter()
        .enumerate()
        .map(|(i, v)| (v - m) * (0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect();
    let power = |fr: f64| {
        let w = 2.0 * PI * fr / fs;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate() {
            re += v * (w * i as f64).cos();
            im -= v * (w * i as f64).sin();
        }
        re * re + im * im
    };
    let (lo, hi) = (0.97 * f0, 1.03 * f0);
    let step = (hi - lo) / 60.0;
    let best =
        (0..=60)
            .map(|j| lo + step * j as f64)
            .fold(lo, |b, fr| if power(fr) > power(b) { fr } else { b });
    let (mut a, mut b) = (best - step, best + step);
    let g = 0.5 * (5f64.sqrt() - 1.0);
    for _ in 0..50 {
        let (c, d) = (b - g * (b - a), a + g * (b - a));
        if power(c) > power(d) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

#[test]
fn musical_keys_do_not_touch_the_physical_reed() {
    for domain in ["radiating", "open"] {
        let mut named = reed(json!({"controls": "physical", "domain": domain, "L": 0.6}));
        let a = ok(&named);
        for k in ["controls", "f0", "t60_low", "width_mm"] {
            named.as_object_mut().unwrap().remove(k);
        }
        assert_eq!(a, ok(&named), "{domain}");
        assert!(a.get("tuning").is_none());
    }
}

/// What the page plays, heard by an ear that is not the page's: the rendered audio's last 40 %.
/// A build that read the decoy L would play near 57 Hz.
#[test]
fn the_musical_reed_plays_its_pitch_to_another_ear() {
    for (domain, f0) in [("radiating", 196.0), ("open", 130.81)] {
        let payload = ok(&reed(json!({"domain": domain, "f0": f0})));
        let t = &payload["tuning"];
        assert!((1200.0 * (f(&t["played"]) / f0).log2()).abs() < 0.1, "{t}");
        // The search tuned the rig the page renders: its last run and the render read alike, to
        // the bit.
        assert_eq!(t["render_played"], t["played"], "{t}");
        assert!(f(&t["pull_cents"]) < 0.0, "the reed pulls flat: {t}");
        // Its own note is the real tube's, below the ideal one's.
        assert!(f(&t["tube_note"]) < 0.995 * C0 / (4.0 * f(&t["L"])), "{t}");
        assert_eq!(payload["energy"]["balance"]["measured"]["pass"], true);
        assert!(f(&payload["meta"]["budget"]["wall_frac"]) > 0.0);
        let audio: Vec<f64> = decode_f32(payload["audio"]["b64"].as_str().unwrap())
            .into_iter()
            .map(f64::from)
            .collect();
        let tail = &audio[(0.6 * audio.len() as f64) as usize..];
        let heard = fourier_peak(tail, f(&payload["audio"]["fs"]), f0);
        let c = 1200.0 * (heard / f0).log2();
        assert!(
            c.abs() < 1.0,
            "{domain} {f0}: the audio sounds {heard} Hz ({c:+.3} cents)"
        );
        assert_eq!(payload["meta"]["speaks"], true);
        // The odd-harmonic panel sits on the note played, not on the tube's own c0/4L.
        let marker = f(&payload["meta"]["spectrum"]["markers"][0]);
        assert!(
            (marker - f(&t["played"])).abs() < 1e-3,
            "{marker} vs {}",
            t["played"]
        );
    }
}

#[test]
fn the_musical_reed_is_the_physics_reed_on_the_found_tube() {
    for domain in ["radiating", "open"] {
        let musical = ok(&reed(json!({"domain": domain})));
        let t = musical["tuning"].clone();
        let twin = reed(
            json!({"controls": "physical", "losses": "real", "domain": domain,
            "L": t["L"]}),
        );
        let mut stripped = musical.clone();
        stripped.as_object_mut().unwrap().remove("tuning");
        let mut physics = ok(&twin);
        // The harmonic and beating panels sit on the played note in both, but it is solved for in
        // one and read off the render in the other. `c0/4L` is over 80 cents away from it.
        for p in [&stripped, &physics] {
            let at = f(&p["meta"]["spectrum"]["markers"][0]);
            let c = 1200.0 * (at / f(&t["played"])).log2();
            assert!(
                c.abs() < 10.0,
                "{domain}: the panel sits {c:+.1} cents off the note"
            );
            let named = f(&p["meta"]["f1"]);
            assert!((named - at).abs() < 1e-3, "{domain}: {named} vs {at}");
        }
        for p in [&mut stripped, &mut physics] {
            let meta = p["meta"].as_object_mut().unwrap();
            meta.remove("spectrum");
            meta.remove("beating");
            meta.remove("f1");
        }
        assert_close(&stripped, &physics, 1e-9, domain);
    }
}

#[test]
fn a_reed_refusal_says_what_to_change() {
    let cases = [
        (json!({"gamma": 0.2}), "blow harder"),
        (json!({"f0": 800.0}), "out of this reed's reach"),
        (
            json!({"f0": 45.0, "audio_duration": 0.2, "gamma": 0.51, "f_reed": 2500.0}),
            "too short to read a note this low",
        ),
        (
            json!({"f0": 440.0, "gamma": 0.36, "f_reed": 2500.0, "q_reed": 4.0, "width_mm": 4.0, "N": 32,
                   "audio_duration": 0.4}),
            "does not play the tube's note",
        ),
        (
            json!({"f0": 400.0, "N": 256, "audio_duration": 1.0}),
            // 300000 / (4 * 256 * 1.0) = 292.97
            "must stay below 293.0 Hz",
        ),
        // Under the early ceiling, the found tube is still too short for the budget.
        (
            json!({"f0": 290.0, "N": 256, "audio_duration": 1.0}),
            "this pitch needs runs",
        ),
    ];
    for (over, want) in cases {
        let msg = refusal(&reed(over.clone()));
        assert!(msg.contains(want), "{over}: {msg}");
    }
}

/// A refusal that names a limit names one the page can play: the highest note out of reach
/// names, and the audio length a low note asks for.
#[test]
fn a_named_reed_limit_is_one_the_page_plays() {
    let num_after = |msg: &str, key: &str| -> f64 {
        let rest = &msg[msg.find(key).unwrap_or_else(|| panic!("{msg}")) + key.len()..];
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap();
        rest[..end].parse().unwrap()
    };
    let msg = refusal(&reed(json!({"f0": 800.0})));
    let highest = num_after(&msg, "the highest note it plays is ");
    ok(&reed(json!({"f0": highest - 0.5})));
    let low = json!({"f0": 45.0, "gamma": 0.51, "f_reed": 2500.0});
    let mut short = low.clone();
    short["audio_duration"] = json!(0.2);
    let msg = refusal(&reed(short));
    let enough = num_after(&msg, "at least ");
    let mut long = low;
    long["audio_duration"] = json!(enough);
    ok(&reed(long));
}

/// The grid's buzz near fs/2: warned of when it is in hearing and within 30 dB of the note. Real
/// walls take most of it away (it was 27 dB under a 45 Hz note at N = 32 on the flat tube), so the
/// loud cases are the widest tube blown hard. Cases far from the line: +10 dB at 7.9 kHz, -36 dB in
/// hearing, and +36 dB at 63 kHz.
#[test]
fn an_audible_grid_buzz_is_warned_of() {
    let defaults = json!({"gamma": 0.51, "f_reed": 2500.0, "q_reed": 4.0, "audio_duration": 0.5});
    let case = |over: Value| {
        let mut p = reed(defaults.clone());
        common::merge(&mut p, over);
        ok(&p)["tuning"].clone()
    };
    let loud = case(
        json!({"f0": 120.0, "N": 32, "gamma": 1.0, "f_reed": 3500.0, "q_reed": 8.0,
        "width_mm": 40.0}),
    );
    assert!(
        f(&loud["buzz_db"]) > -20.0 && f(&loud["buzz_hz"]) < 20_000.0,
        "{loud}"
    );
    assert_eq!(loud["warn"], true);
    assert!(
        loud["message"].as_str().unwrap().contains("raise N"),
        "{loud}"
    );
    let quiet = case(json!({"f0": 45.0, "N": 64, "width_mm": 16.0}));
    assert!(
        f(&quiet["buzz_db"]) < -35.0 && f(&quiet["buzz_hz"]) < 20_000.0,
        "{quiet}"
    );
    assert_eq!(quiet["warn"], false, "{quiet}");
    // Loud, but at 63 kHz: the 48 kHz audio's windowed-sinc filter cuts it.
    let above = case(
        json!({"f0": 440.0, "N": 64, "gamma": 0.36, "f_reed": 1500.0,
        "width_mm": 40.0}),
    );
    assert!(
        f(&above["buzz_db"]) > -25.0 && f(&above["buzz_hz"]) > 25_000.0,
        "{above}"
    );
    assert_eq!(above["warn"], false, "{above}");
}

/// A grid too coarse for the reed's own vibration names the N and the f_reed that fix it, on
/// both control sets — and each named value plays.
#[test]
fn a_grid_too_coarse_for_the_reed_names_the_n_that_plays() {
    let physics = json!({"model": "reed", "controls": "physical", "domain": "radiating",
        "N": 32, "L": 1.9, "gamma": 0.51, "f_reed": 2500.0, "q_reed": 4.0,
        "bell_ratio_exp": -2.6, "audio_duration": 0.5, "animation_window": 0.02,
        "playback_speed": 0.02});
    let msg = refusal(&physics);
    assert!(
        msg.contains("raise N to at least 44") && msg.contains("below f_reed = 1838 Hz"),
        "{msg}"
    );
    for over in [json!({"N": 44}), json!({"f_reed": 1838.0})] {
        let mut p = physics.clone();
        common::merge(&mut p, over);
        ok(&p);
    }
    let msg = refusal(&reed(json!({"f0": 45.0, "N": 32})));
    assert!(
        msg.contains("too coarse for the reed's own vibration"),
        "{msg}"
    );
}

// -- the cone (`docs/dev/cone-bore-plan.md` §7) ------------------------------------------------

/// The cone's ideal first three partials times its length, over `c0`: core's `tests/cone.rs` holds
/// them against the closed form of a cylinder running into a cone.
const CONE_NOTES: [f64; 3] = [0.4054, 0.8233, 1.2733];

#[test]
fn a_request_for_a_cylinder_is_the_page_as_it_was() {
    for page in [
        bore(json!({})),
        reed(json!({"controls": "physical", "losses": "real", "L": 0.6})),
    ] {
        let mut named = page.clone();
        named["shape"] = json!("cylinder");
        let payload = ok(&page);
        assert_eq!(payload, ok(&named));
        assert!(payload["meta"].get("shape").is_none());
    }
}

#[test]
fn the_plucked_cone_sounds_its_own_partials_and_says_it_has_a_mouthpiece() {
    let p = json!({"controls": "physical", "losses": "real", "shape": "cone", "L": 0.7,
        "width_mm": 11.0, "audio_duration": 1.0});
    let payload = ok(&bore(p));
    let meta = &payload["meta"];
    let part = &meta["spectrum"]["partials"];
    for (i, note) in CONE_NOTES.iter().enumerate() {
        let ideal = note * C0 / 0.7;
        assert!((f(&part["continuum"][i]) / ideal - 1.0).abs() < 1e-3);
        let heard = f(&part["measured"][i]);
        let off = 1200.0 * (heard / f(&meta["ring"]["partials"][i]["f"])).log2();
        assert!(off.abs() < 1.5, "partial {}: {off} cents", i + 1);
        // The losses pull it flat of the ideal cone, not of a cylinder half as high.
        let flat = f(&meta["ring"]["partials"][i]["cents"]);
        assert!((1200.0 * (heard / ideal).log2() - flat).abs() < 3.0);
        assert!((-90.0..-10.0).contains(&flat), "{flat}");
        let (want, got) = (
            f(&meta["ring"]["partials"][i]["t60"]),
            f(&meta["ring"]["partials"][i]["measured_t60"]),
        );
        assert!((got / want - 1.0).abs() < 0.03, "{got} vs {want}");
    }
    assert_eq!(meta["spectrum"]["odd_even"], Value::Null);
    assert_eq!(meta["dispersion"], Value::Null);
    let shape = &meta["shape"];
    assert!((f(&shape["open_mm"]) - 38.5).abs() < 1e-9);
    let mouthpiece = f(&shape["mouthpiece_mm"]);
    assert!((mouthpiece - 700.0 / 8.5).abs() < 1e-9, "{mouthpiece}");
    assert!(shape["note"]
        .as_str()
        .unwrap()
        .contains("82 mm are a straight mouthpiece"));
    let outline: Vec<f64> = shape["outline"].as_array().unwrap().iter().map(f).collect();
    assert_eq!(
        outline.len(),
        payload["grid"]["x"].as_array().unwrap().len()
    );
    assert!((outline[0] - 1.0 / 3.5).abs() < 1e-4 && outline[outline.len() - 1] == 1.0);
    assert_eq!(payload["energy"]["lossless"]["pass"], true);
}

#[test]
fn the_musical_cone_plays_its_pitch() {
    for (domain, f0) in [("radiating", 200.0), ("open", 311.1)] {
        let p = json!({"shape": "cone", "domain": domain, "f0": f0, "audio_duration": 1.0});
        let payload = ok(&bore(p));
        let heard = f(&payload["meta"]["spectrum"]["partials"]["measured"][0]);
        assert!((1200.0 * (heard / f0).log2()).abs() < 1.0, "{heard}");
        let l = f(&payload["tuning"]["L"]);
        // What the message says the losses shorten it by.
        let short = 1e3 * (CONE_NOTES[0] * C0 / f0 - l);
        let msg = payload["tuning"]["message"].as_str().unwrap();
        let said: f64 = msg[msg.find("tube is ").unwrap() + 8..msg.find(" mm shorter").unwrap()]
            .parse()
            .unwrap();
        assert!((said - short).abs() < 0.3, "{short}: {msg}");
        assert!(short > 1.0);
    }
}

/// The reed's search on a cone, heard by the other ear, and on the harmonics a cylinder lacks.
#[test]
fn the_musical_reed_plays_its_pitch_on_a_cone() {
    let even = |shape: &str| {
        let p = json!({"shape": shape, "f0": 233.08, "gamma": 0.5, "width_mm": 14.0});
        let payload = ok(&reed(p));
        let t = &payload["tuning"];
        assert_eq!(t["render_played"], t["played"], "{t}");
        assert_eq!(payload["energy"]["balance"]["measured"]["pass"], true);
        let audio: Vec<f64> = decode_f32(payload["audio"]["b64"].as_str().unwrap())
            .into_iter()
            .map(f64::from)
            .collect();
        let tail = &audio[(0.6 * audio.len() as f64) as usize..];
        let heard = fourier_peak(tail, f(&payload["audio"]["fs"]), 233.08);
        assert!((1200.0 * (heard / 233.08).log2()).abs() < 1.0, "{heard}");
        if shape == "cone" {
            assert_eq!(payload["meta"]["shape"]["jumped"], false);
            // Every length and note above is the cone's own, not `c0 / 4L`.
            let own = f(&t["tube_note"]) * f(&t["L"]) / C0;
            assert!((0.38..CONE_NOTES[0]).contains(&own), "{own}");
        }
        f(&payload["meta"]["spectrum"]["odd_even"])
    };
    let (cylinder, cone) = (even("cylinder"), even("cone"));
    assert!(cone < 5.0 && cylinder > 5.0 * cone, "{cylinder} vs {cone}");
}

/// Blown hard a cone jumps an octave: the physics page says so and names what it hears, the musical
/// one refuses.
#[test]
fn a_cone_blown_hard_jumps_and_the_page_says_so() {
    let hard = json!({"controls": "physical", "losses": "real", "shape": "cone", "L": 0.6,
        "gamma": 0.8, "f_reed": 2500.0, "q_reed": 4.0, "width_mm": 16.0});
    let payload = ok(&reed(hard.clone()));
    assert_eq!(payload["meta"]["shape"]["jumped"], true);
    let named = f(&payload["meta"]["f1"]) * 0.6 / C0;
    assert!((named / CONE_NOTES[1] - 1.0).abs() < 0.08, "{named}");
    let mut gentle = hard.clone();
    gentle["gamma"] = json!(0.5);
    let payload = ok(&reed(gentle));
    assert_eq!(payload["meta"]["shape"]["jumped"], false);
    let named = f(&payload["meta"]["f1"]) * 0.6 / C0;
    assert!((named / CONE_NOTES[0] - 1.0).abs() < 0.05, "{named}");
    // The pitch check in its own small runs listens at the cone's first partial, not at `c0 / 4L`.
    let sweep = &payload["meta"]["sweep"];
    let own = f(&sweep["f1"]) * 0.6 / C0;
    assert!((own / CONE_NOTES[0] - 1.0).abs() < 1e-3, "{own}");
    for cents in sweep["pitch"]["cents"].as_array().unwrap() {
        assert!(f(cents).abs() < 100.0, "{cents}");
    }
    let mut musical = hard;
    musical["controls"] = json!("musical");
    let msg = refusal(&reed(musical));
    assert!(
        msg.contains("its second register") && msg.contains("blow more gently"),
        "{msg}"
    );
}

#[test]
fn a_cone_the_page_does_not_have_is_refused() {
    for model in ["bore", "reed"] {
        let with = |over: Value| {
            let mut p = bore(json!({"model": model, "shape": "cone", "f0": 233.0}));
            common::merge(&mut p, over);
            refusal(&p)
        };
        let msg = with(json!({"width_mm": 20.5}));
        assert!(msg.contains("[4.0, 20.0] mm for a cone"), "{msg}");
        let msg = with(json!({"controls": "physical"}));
        assert!(msg.contains("a cone needs real losses"), "{msg}");
        let msg = with(json!({"shape": "flute"}));
        assert!(
            msg.contains("shape must be 'cylinder', 'cone' or 'bell'"),
            "{msg}"
        );
    }
    // The step budget is counted on the cone, whose tube is over half as long again.
    let msg = refusal(&reed(
        json!({"shape": "cone", "f0": 700.0, "N": 256, "audio_duration": 1.0}),
    ));
    assert!(
        msg.contains("must stay below 475.") && msg.contains("0.199 m"),
        "{msg}"
    );
    // Between the cylinder's limit (293 Hz here) and the cone's (475 Hz) a cone still plays.
    let p = json!({"shape": "cone", "f0": 330.0, "N": 256, "gamma": 0.5, "audio_duration": 1.0});
    assert!(
        refusal(&reed(json!({"f0": 330.0, "N": 256, "audio_duration": 1.0})))
            .contains("below 293.0 Hz")
    );
    ok(&reed(p));
}

// -- the bell (`docs/dev/cone-bore-plan.md` §8) ------------------------------------------------

/// The bell's ideal first three partials times its length, over `c0`: core's `tests/bell.rs` holds them
/// against a closed form.
const BELL_NOTES: [f64; 3] = [0.2826, 0.8409, 1.3743];

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

#[test]
fn the_plucked_bell_sounds_its_own_partials() {
    let p = json!({"controls": "physical", "losses": "real", "shape": "bell", "L": 0.7,
        "width_mm": 11.0, "audio_duration": 1.0});
    let payload = ok(&bore(p));
    let meta = &payload["meta"];
    for (i, note) in BELL_NOTES.iter().enumerate() {
        let ideal = note * C0 / 0.7;
        assert!((f(&meta["spectrum"]["partials"]["continuum"][i]) / ideal - 1.0).abs() < 1e-3);
        let row = &meta["ring"]["partials"][i];
        let heard = f(&meta["spectrum"]["partials"]["measured"][i]);
        assert!(cents(heard, f(&row["f"])).abs() < 1.5, "{heard}");
        assert!((-90.0..-10.0).contains(&f(&row["cents"])));
    }
    // The upper ones crowd together, and still each ring time is its own.
    let rows = meta["ring"]["partials"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    println!("{rows:?}");
    for row in rows.iter().filter(|r| !r["measured_t60"].is_null()) {
        let (want, got) = (f(&row["t60"]), f(&row["measured_t60"]));
        assert!((got / want - 1.0).abs() < 0.005, "{got} vs {want}");
    }
    assert_eq!(meta["spectrum"]["odd_even"], Value::Null);
    let shape = &meta["shape"];
    assert_eq!(shape["kind"], "bell");
    assert!((f(&shape["open_mm"]) - 33.0).abs() < 1e-9);
    assert!((f(&shape["bell_mm"]) - 175.0).abs() < 1e-9);
    let outline: Vec<f64> = shape["outline"].as_array().unwrap().iter().map(f).collect();
    assert!((outline[75] - 1.0 / 3.0).abs() < 1e-4 && outline[80] > 0.34);
    assert_eq!(outline[outline.len() - 1], 1.0);
    assert_eq!(payload["energy"]["lossless"]["pass"], true);
}

/// The page says how far up it is to be trusted, from the whole sound field at the request's own bell:
/// a slim tube all the way, a wide one part of the way, a short wide one not at all.
#[test]
fn the_bell_says_where_its_theory_stops() {
    let shape = |l: f64, mm: f64| {
        let payload = ok(&bore(
            json!({"controls": "physical", "losses": "real", "shape": "bell",
            "L": l, "width_mm": mm}),
        ));
        payload["meta"]["shape"].clone()
    };
    let off =
        |s: &Value| -> Vec<f64> { s["off_cents"].as_array().unwrap().iter().map(f).collect() };
    let slim = shape(0.8, 8.0);
    assert_eq!(slim["trusted_hz"], slim["checked_hz"]);
    assert_eq!(off(&slim).len(), 16);
    assert!(slim["note"]
        .as_str()
        .unwrap()
        .contains("as far as was checked"));
    // `flare_probe`'s row for this tube: -1.6, -1.9, -2.8, -4.2, -4.8, -6.6 cents at its first six.
    let wide = shape(0.6, 20.0);
    for (got, want) in off(&wide).iter().zip([-1.6, -1.9, -2.8, -4.2, -4.8, -6.6]) {
        assert!((got - want).abs() < 0.1, "{got} vs {want}");
    }
    assert!((f(&wide["trusted_hz"]) - 1327.0).abs() < 1.0);
    let note = wide["note"].as_str().unwrap();
    assert!(
        note.contains("Up to 1327 Hz") && note.contains("within 4.8 cents"),
        "{note}"
    );
    assert!(
        note.contains("above that") && note.contains("from 20 to 60 mm"),
        "{note}"
    );
    let steep = shape(0.2, 20.0);
    assert_eq!(steep["trusted_hz"], Value::Null);
    let note = steep["note"].as_str().unwrap();
    assert!(
        note.contains("opens too fast") && note.contains("even its lowest"),
        "{note}"
    );
}

#[test]
fn the_musical_bell_plays_its_pitch() {
    for (domain, f0) in [("radiating", 200.0), ("open", 311.1)] {
        let p = json!({"shape": "bell", "domain": domain, "f0": f0, "audio_duration": 1.0});
        let payload = ok(&bore(p));
        let heard = f(&payload["meta"]["spectrum"]["partials"]["measured"][0]);
        assert!(cents(heard, f0).abs() < 1.0, "{heard}");
        assert!(f(&payload["tuning"]["L"]) < BELL_NOTES[0] * C0 / f0);
    }
    let payload = ok(&reed(
        json!({"shape": "bell", "f0": 233.08, "gamma": 0.5, "width_mm": 14.0}),
    ));
    let t = &payload["tuning"];
    assert_eq!(t["render_played"], t["played"], "{t}");
    let audio: Vec<f64> = decode_f32(payload["audio"]["b64"].as_str().unwrap())
        .into_iter()
        .map(f64::from)
        .collect();
    let tail = &audio[(0.6 * audio.len() as f64) as usize..];
    let heard = fourier_peak(tail, f(&payload["audio"]["fs"]), 233.08);
    assert!(cents(heard, 233.08).abs() < 1.0, "{heard}");
    let own = f(&t["tube_note"]) * f(&t["L"]) / C0;
    assert!((0.25..BELL_NOTES[0]).contains(&own), "{own}");
    assert_eq!(payload["meta"]["shape"]["jumped"], false);
    assert_eq!(payload["energy"]["balance"]["measured"]["pass"], true);
}

/// The physics page names the note the reed plays, near the bell's own and not a cylinder's.
#[test]
fn a_reed_on_a_bell_is_read_by_ear() {
    let payload = ok(&reed(
        json!({"controls": "physical", "losses": "real", "shape": "bell",
        "L": 0.6, "gamma": 0.51, "f_reed": 2500.0, "q_reed": 4.0, "width_mm": 16.0}),
    ));
    let named = f(&payload["meta"]["f1"]) * 0.6 / C0;
    assert!((0.26..BELL_NOTES[0]).contains(&named), "{named}");
    assert_eq!(payload["meta"]["shape"]["jumped"], false);
}

#[test]
fn a_bell_the_page_does_not_have_is_refused() {
    for model in ["bore", "reed"] {
        let with = |over: Value| {
            let mut p = bore(json!({"model": model, "shape": "bell", "f0": 233.0}));
            common::merge(&mut p, over);
            refusal(&p)
        };
        let msg = with(json!({"width_mm": 21.0}));
        assert!(
            msg.contains("[4.0, 20.0] mm for a tube with a bell"),
            "{msg}"
        );
        let msg = with(json!({"controls": "physical", "losses": "flat"}));
        assert!(
            msg.contains("a bell with a shape needs real losses"),
            "{msg}"
        );
    }
}

/// A soft reed on a short bell pulls its note some 900 cents flat of the tube's own, where a search
/// beside the tube's own finds something else. Held to the other ear.
#[test]
fn a_note_pulled_far_off_a_bell_is_still_the_one_named() {
    let payload = ok(&reed(
        json!({"controls": "physical", "losses": "real", "shape": "bell",
        "L": 0.25, "gamma": 0.5, "f_reed": 1200.0, "q_reed": 4.0, "width_mm": 12.0}),
    ));
    let named = f(&payload["meta"]["f1"]);
    let audio: Vec<f64> = decode_f32(payload["audio"]["b64"].as_str().unwrap())
        .into_iter()
        .map(f64::from)
        .collect();
    let tail = &audio[(0.6 * audio.len() as f64) as usize..];
    let heard = fourier_peak(tail, f(&payload["audio"]["fs"]), named);
    println!("{named} heard {heard}");
    assert!(cents(named, heard).abs() < 3.0, "{named} vs {heard}");
}
