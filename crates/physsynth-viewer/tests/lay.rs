//! The mouthpiece's lay on the reed page (`docs/dev/tone-hole-plan.md` §13).

mod common;

use common::{f, sim};
use serde_json::{json, Value};

fn reed(overrides: Value) -> Value {
    let mut p = json!({
        "model": "reed", "controls": "physical", "losses": "real", "domain": "radiating",
        "L": 0.45, "N": 80, "width_mm": 15.0, "gamma": 0.85, "f_reed": 2300.0, "q_reed": 5.0,
        "audio_duration": 0.6, "animation_window": 0.03, "playback_speed": 0.02,
    });
    common::merge(&mut p, overrides);
    p
}

fn run(overrides: Value) -> Value {
    let out = sim(&reed(overrides));
    assert!(out["error"].is_null(), "{}", out["error"]);
    out
}

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

#[test]
fn a_reed_blown_hard_beats_on_it() {
    let (without, with) = (run(json!({})), run(json!({"lay": "wood"})));
    assert_eq!(without, run(json!({"lay": "none"})));
    assert!(without["meta"].get("lay").is_none());
    assert!(without["meta"]["budget"].get("lay_frac").is_none());

    let lay = &with["meta"]["lay"];
    let (past, push) = (f(&lay["past_shut_um"]), f(&lay["push_N"]));
    println!("{past} um past shut, {push} N");
    assert!(2.0 < past && past < 40.0, "{past}");
    assert!(push > 0.1);
    // Its heat is in the books, which close with it and would not without it.
    let book = &with["energy"]["balance"]["measured"];
    let heat = f(&with["meta"]["budget"]["lay_frac"]);
    println!("heat {heat}, residual {}", book["residual"]);
    assert!(heat > 1e-3 && f(&book["residual"]) < 1e-10);
    let channels = &with["energy"]["balance"]["channels"];
    assert!(
        channels.get("lay").is_some()
            && without["energy"]["balance"]["channels"]
                .get("lay")
                .is_none()
    );
    // Stopped sooner the reed is back sooner, and the note is a little higher.
    let up = cents(f(&with["meta"]["f1"]), f(&without["meta"]["f1"]));
    println!("{up:+.1} cents");
    assert!(4.0 < up && up < 40.0, "{up}");
}

#[test]
fn a_reed_that_stays_open_does_not_hear_it() {
    let mut runs = ["none", "wood"].map(|lay| run(json!({"lay": lay, "gamma": 0.4})));
    assert_eq!(f(&runs[1]["meta"]["lay"]["push_N"]), 0.0);
    assert_eq!(runs[0]["audio"], runs[1]["audio"]);
    // The sweep below it blows harder, and does.
    let sweep = |v: &mut Value| v["meta"]["sweep"].take();
    let (a, b) = runs.split_at_mut(1);
    assert_ne!(sweep(&mut a[0]), sweep(&mut b[0]));
}

/// The pitch asked for is the pitch played on the lay too: the search plays the render's own reed.
#[test]
fn the_tube_is_tuned_for_the_reed_on_its_lay() {
    let tuned =
        |lay: &str| run(json!({"controls": "musical", "f0": 196.0, "lay": lay}))["tuning"].clone();
    let (without, with) = (tuned("none"), tuned("wood"));
    for t in [&without, &with] {
        assert!(cents(f(&t["render_played"]), 196.0).abs() < 0.2, "{t}");
        assert_eq!(t["render_played"], t["played"]);
    }
    assert!(f(&with["L"]) > 1.002 * f(&without["L"]));
}

/// With holes too, whose instrument is remembered: asked for with the lay and without, they are two.
#[test]
fn a_tongued_reed_is_pressed_onto_it() {
    let play = |lay: &str| {
        run(
            json!({"controls": "musical", "f0": 196.0, "gamma": 0.7, "fingers": "xxxxxx", "play": "melody",
                       "melody": "do do -", "audio_duration": 1.2, "lay": lay}),
        )
    };
    let (without, with) = (play("none"), play("wood"));
    assert_ne!(without["tuning"]["L"], with["tuning"]["L"]);
    for out in [&without, &with] {
        assert!(f(&out["energy"]["balance"]["measured"]["residual"]) < 1e-10);
        for note in out["meta"]["holes"]["notes"].as_array().unwrap() {
            assert!(cents(f(&note["played"]), 196.0).abs() < 1.0, "{note}");
        }
    }
    // What is said of the last note is not of the tongue's push after it.
    let push = f(&with["meta"]["lay"]["push_N"]);
    let alone = run(json!({"controls": "musical", "f0": 196.0, "gamma": 0.7, "lay": "wood"}));
    let held = f(&alone["meta"]["lay"]["push_N"]);
    println!("push {push}, held {held}");
    assert!((push / held - 1.0).abs() < 0.1);
}

#[test]
fn a_lay_of_nothing_known_is_refused() {
    let out = sim(&reed(json!({"lay": "glass"})));
    assert_eq!(out["error"]["kind"], "param");
    assert!(out["error"]["message"].as_str().unwrap().contains("glass"));
}

/// The page opens every select on its first option; a request that names no lay is still the old one.
#[test]
fn the_page_opens_on_the_real_lay() {
    let html = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../web/static/index.html"
    ))
    .expect("the front-end's index.html");
    let select = html.split("id=\"reed-lay\">").nth(1).expect("the select");
    let first = select.split("value=\"").nth(1).unwrap();
    assert_eq!(first.split('"').next(), Some("wood"));
}
