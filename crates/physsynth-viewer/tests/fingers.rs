//! The reed page's tone holes (`docs/dev/tone-hole-plan.md` §6): the fingers only open and shut them, and
//! lifting them in turn plays a major scale.

mod common;

use common::{f, sim};
use serde_json::{json, Value};

fn reed(overrides: Value) -> Value {
    let mut p = json!({
        "model": "reed", "controls": "musical", "domain": "radiating",
        "N": 80, "f0": 196.0, "width_mm": 15.0,
        "gamma": 0.55, "f_reed": 2300.0, "q_reed": 5.0,
        "audio_duration": 0.5, "animation_window": 0.02, "playback_speed": 0.02,
    });
    common::merge(&mut p, overrides);
    p
}

fn lifted(n: usize) -> String {
    (0..6).map(|i| if i + n >= 6 { 'o' } else { 'x' }).collect()
}

fn refusal(p: &Value) -> String {
    let payload = sim(p);
    assert_eq!(payload["error"]["kind"], "param", "{payload}");
    payload["error"]["message"].as_str().unwrap().to_owned()
}

const STEPS: [f64; 7] = [0.0, 200.0, 400.0, 500.0, 700.0, 900.0, 1100.0];

#[test]
fn lifting_the_fingers_plays_a_scale_on_one_instrument() {
    let first = sim(&reed(json!({"fingers": lifted(0)})));
    let made = &first["meta"]["holes"];
    let mut own = 0.0;
    for (n, step) in STEPS.iter().enumerate() {
        let out = sim(&reed(json!({"fingers": lifted(n)})));
        let holes = &out["meta"]["holes"];
        // The same tube with the same holes.
        assert_eq!(out["tuning"]["L"], first["tuning"]["L"]);
        assert_eq!(holes["x"], made["x"]);
        assert_eq!(holes["scale_played"], made["scale_played"]);
        assert_eq!(holes["fingers"], lifted(n));
        assert_eq!(holes["scale_step"], n);
        // What the render sounds is what the hole was placed by, to the bit; and on the scale.
        let played = f(&holes["played"]);
        assert_eq!(holes["played"], holes["scale_played"][n], "{n}");
        assert_eq!(out["meta"]["f1"], json!((played * 1e3).round() / 1e3));
        let cents = 1200.0 * (played / 196.0).log2() - step;
        println!("{n}: {played:.2} Hz, {cents:+.2} c");
        assert!(cents.abs() < 1.2, "{n}: {cents}");
        assert!((f(&holes["off_cents"]) - cents).abs() < 0.2);
        // The reed pulls it flat of the tube's own.
        assert!(f(&holes["own"]) > played && f(&holes["own"]) > own);
        own = f(&holes["own"]);
        assert_eq!(out["energy"]["verdict"], first["energy"]["verdict"]);
        assert!(out["tuning"]["render_played"].is_null() == (n > 0));
    }
}

#[test]
fn an_instrument_remembered_is_the_one_asked_for() {
    let ask = |more: Value| {
        let mut p = reed(json!({"fingers": "xxxxxo", "audio_duration": 0.3, "N": 48}));
        common::merge(&mut p, more);
        sim(&p)["meta"]["holes"].clone()
    };
    let plain = ask(json!({}));
    for change in [
        json!({"f0": 185.0}),
        json!({"width_mm": 17.0}),
        json!({"gamma": 0.6}),
        json!({"f_reed": 2500.0}),
        json!({"q_reed": 3.0}),
        json!({"N": 56}),
        json!({"domain": "open"}),
        json!({"audio_duration": 0.35}),
    ] {
        assert_ne!(
            ask(change.clone())["scale_played"],
            plain["scale_played"],
            "{change}"
        );
        assert_eq!(ask(json!({})), plain, "after {change}");
    }
}

#[test]
fn the_physics_controls_take_the_length_and_any_fingering() {
    let ask = |fingers: &str| {
        let p = json!({"controls": "physical", "losses": "real", "L": 0.52, "fingers": fingers});
        sim(&reed(p))
    };
    let down = ask("xxxxxx");
    assert!(down.get("tuning").is_none());
    let low = f(&down["meta"]["holes"]["own"]);
    for (n, step) in STEPS.iter().enumerate().skip(1).step_by(2) {
        let own = f(&ask(&lifted(n))["meta"]["holes"]["own"]);
        assert!((1200.0 * (own / low).log2() - step).abs() < 0.05);
    }
    // A cross-fingering: a shut hole below the open one lowers its note, by less than a step.
    let (open, crossed) = (ask("xxxxoo"), ask("xxxxox"));
    let (a, b) = (&open["meta"]["holes"], &crossed["meta"]["holes"]);
    assert!(b["scale_step"].is_null() && b["off_cents"].is_null());
    let drop = 1200.0 * (f(&a["own"]) / f(&b["own"])).log2();
    assert!((5.0..200.0).contains(&drop), "{drop}");
    assert!(b["note"].as_str().unwrap().contains("cross-fingering"));
    assert_eq!(a["x"], b["x"]);
}

#[test]
fn no_fingers_is_the_page_as_it_was() {
    let plain = sim(&reed(json!({"audio_duration": 0.3})));
    assert!(plain["meta"].get("holes").is_none());
    assert_eq!(
        plain,
        sim(&reed(json!({"audio_duration": 0.3, "fingers": null})))
    );
}

#[test]
fn a_fingering_the_page_does_not_have_is_refused() {
    for bad in [
        json!("xxxxx"),
        json!("xxxxxxx"),
        json!("xxxxxO"),
        json!(""),
        json!(5),
    ] {
        let why = refusal(&reed(json!({"fingers": bad})));
        assert!(
            why.contains("six letters") || why.contains("6 letters"),
            "{why}"
        );
    }
    for shape in ["cone", "bell"] {
        let why = refusal(&reed(json!({"fingers": "xxxxxx", "shape": shape})));
        assert!(why.contains("cylinder"), "{why}");
    }
    let flat = json!({"fingers": "xxxxxx", "controls": "physical"});
    assert!(refusal(&reed(flat)).contains("real losses"));
    let bore =
        json!({"model": "bore", "fingers": "xxxxxx", "controls": "physical", "losses": "real"});
    assert!(refusal(&reed(bore)).contains("reed's page"));
    // Too narrow for the scale: said, not drawn.
    let thin = reed(json!({"fingers": "xxxxxx", "width_mm": 4.0, "f0": 150.0}));
    assert!(refusal(&thin).contains("m tube"));
    // Too wide for its length: two holes a semitone apart would overlap.
    let wide = reed(json!({"fingers": "xxxxxx", "width_mm": 40.0}));
    let why = refusal(&wide);
    assert!(why.contains("narrower") && why.contains("40.0 mm"), "{why}");
}

/// Blown too gently to speak, the page names the note this fingering would have, not the bare tube's.
#[test]
fn a_silent_reed_is_named_by_its_fingering() {
    let p = json!({"controls": "physical", "losses": "real", "L": 0.52, "gamma": 0.2,
                   "fingers": "xxoooo", "audio_duration": 0.2});
    let out = sim(&reed(p));
    let holes = &out["meta"]["holes"];
    assert!(holes["played"].is_null() && holes["off_cents"].is_null());
    assert!(holes["note"].as_str().unwrap().contains("does not speak"));
    let own = f(&holes["own"]);
    assert!(
        (f(&out["meta"]["f1"]) - own).abs() < 1e-3,
        "{} vs {own}",
        out["meta"]["f1"]
    );
    let pitch = &out["meta"]["sweep"]["pitch"]["cents"];
    println!("{own} {pitch}");
    // The reed pulls a note flat by tens of cents; the bare tube is seven semitones away.
    assert!((0..2).all(|i| f(&pitch[i]).abs() < 200.0), "{pitch}");
}
