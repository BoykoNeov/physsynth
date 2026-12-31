//! Fingers that move during a note on the reed page (`docs/dev/tone-hole-plan.md` §9).

mod common;

use common::{decode_f32, f, sim};
use serde_json::{json, Value};

fn reed(overrides: Value) -> Value {
    let mut p = json!({
        "model": "reed", "controls": "musical", "domain": "radiating",
        "N": 80, "f0": 196.0, "width_mm": 15.0,
        "gamma": 0.55, "f_reed": 2300.0, "q_reed": 5.0, "fingers": "xxxxxx",
        "audio_duration": 0.8, "animation_window": 0.03, "playback_speed": 0.02,
    });
    common::merge(&mut p, overrides);
    p
}

fn refusal(p: &Value) -> String {
    let payload = sim(p);
    assert_eq!(payload["error"]["kind"], "param", "{payload}");
    payload["error"]["message"].as_str().unwrap().to_owned()
}

fn letters(out: &Value) -> Vec<String> {
    let notes = out["meta"]["holes"]["notes"].as_array().unwrap();
    let text = |n: &Value| n["fingers"].as_str().unwrap().to_owned();
    notes.iter().map(text).collect()
}

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

/// The frequency nearest `f0` in a slice of the page's own sound: a Hann-windowed Fourier peak, not the
/// page's reader.
fn ear(x: &[f32], fs: f64, f0: f64) -> f64 {
    let n = x.len();
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let size = |hz: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
            let a = std::f64::consts::TAU * hz * i as f64 / fs;
            re += (v as f64 - mean) * w * a.cos();
            im += (v as f64 - mean) * w * a.sin();
        }
        re.hypot(im)
    };
    let best = |around: f64, wide: f64| {
        let at = |i: i32| around * 2f64.powf(wide * i as f64 / 24_000.0);
        (-20..=20)
            .map(at)
            .max_by(|&a, &b| size(a).total_cmp(&size(b)))
            .unwrap()
    };
    best(best(best(f0, 80.0), 8.0), 0.8)
}

#[test]
fn a_slur_sounds_one_held_note_and_then_the_other() {
    let out = sim(&reed(json!({"play": "slur", "finger_ms": 12.0})));
    let holes = &out["meta"]["holes"];
    assert_eq!(letters(&out), ["xxxxxx", "xxxxxo"]);
    let sound = decode_f32(out["audio"]["b64"].as_str().unwrap());
    let fs = f(&out["audio"]["fs"]);
    for (i, up) in [(0, 0.0), (1, 200.0)] {
        let note = &holes["notes"][i];
        let from = f(&note["at"]);
        assert_eq!(from, 0.4 * i as f64);
        let (played, still) = (f(&note["played"]), f(&note["still"]));
        assert!(cents(played, still).abs() < 1.0, "{played} {still}");
        assert!((cents(played, 196.0) - up).abs() < 2.0, "{played}");
        let slice = &sound[((from + 0.15) * fs) as usize..((from + 0.38) * fs) as usize];
        let heard = ear(slice, fs, played);
        println!("{i}: {played:.2}, held {still:.2}, by Fourier {heard:.2}");
        assert!(cents(heard, played).abs() < 3.0, "{heard} {played}");
    }
    // What is said of the note is said of the one it ends on.
    assert_eq!(holes["fingers"], "xxxxxo");
    assert_eq!(holes["played"], holes["notes"][1]["played"]);
    assert!((f(&out["meta"]["f1"]) - f(&holes["played"])).abs() < 1e-3);
    assert_eq!(out["meta"]["spectrum"]["applies"], true);
    assert!(out["tuning"]["render_played"].is_null());
    // The books close, and only with the fingers' share.
    let balance = &out["energy"]["balance"];
    assert_eq!(balance["measured"]["pass"], true, "{balance}");
    assert!(balance["channels"]["fingers"].is_array());
    assert!(f(&out["meta"]["budget"]["fingers_frac"]) != 0.0);
}

#[test]
fn the_picture_shows_the_finger_go() {
    let out = sim(&reed(json!({"play": "slur", "finger_ms": 15.0})));
    let holes = &out["meta"]["holes"];
    let heights: Vec<f64> = holes["heights"].as_array().unwrap().iter().map(f).collect();
    let times: Vec<f64> = out["frame_times"]
        .as_array()
        .unwrap()
        .iter()
        .map(f)
        .collect();
    assert_eq!(heights.len(), 6 * times.len());
    let last: Vec<f64> = heights.iter().skip(5).step_by(6).copied().collect();
    assert_eq!((last[0], last[last.len() - 1]), (0.0, 1.0));
    assert!(last.windows(2).all(|w| w[1] >= w[0]));
    assert!(heights
        .iter()
        .enumerate()
        .all(|(i, &h)| i % 6 == 5 || h == 0.0));
    // It leaves at 0.4 s and is there 15 ms later; halfway in between, halfway up.
    for (&t, &h) in times.iter().zip(&last) {
        let way = ((t - 0.4) / 0.015).clamp(0.0, 1.0);
        let want = 0.5 - 0.5 * (std::f64::consts::PI * way).cos();
        assert!((h - want).abs() < 1e-3, "{t}: {h} {want}");
    }
    assert!(times[0] < 0.4 && times[times.len() - 1] > 0.415);
    assert!(times[times.len() - 1] - times[0] <= 0.03 + 1e-9);
}

#[test]
fn a_scale_goes_up_from_where_it_starts_and_down_from_the_top() {
    let scale = |fingers: &str| {
        let p = json!({"play": "scale", "fingers": fingers, "controls": "physical", "losses": "real",
                       "L": 0.45, "audio_duration": 1.4, "N": 48});
        sim(&reed(p))
    };
    let out = scale("xxxxxx");
    let all = [
        "xxxxxx", "xxxxxo", "xxxxoo", "xxxooo", "xxoooo", "xooooo", "oooooo",
    ];
    assert_eq!(letters(&out), all);
    let notes: Vec<f64> = (out["meta"]["holes"]["notes"].as_array().unwrap().iter())
        .map(|n| f(&n["played"]))
        .collect();
    println!("{notes:?}");
    assert!(notes.windows(2).all(|n| n[1] > 1.04 * n[0]));
    // Each is the note of the same fingers held.
    for i in [0, 3, 6] {
        let held = json!({"fingers": all[i], "controls": "physical", "losses": "real",
                          "L": 0.45, "audio_duration": 0.5, "N": 48});
        let held = f(&sim(&reed(held))["meta"]["holes"]["played"]);
        println!("{}: {:.2}, held {held:.2}", all[i], notes[i]);
        assert!(cents(notes[i], held).abs() < 3.0, "{} {held}", notes[i]);
    }
    assert_eq!(letters(&scale("xxxooo")), all[3..]);
    assert_eq!(letters(&scale("oxxooo")), ["oxxooo", "oxoooo", "oooooo"]);
    let down: Vec<&str> = all.iter().rev().copied().collect();
    assert_eq!(letters(&scale("oooooo")), down);
    // The spectrum is the last note's alone: nothing of the one before it.
    let spectrum = &out["meta"]["spectrum"];
    let list =
        |key: &str| -> Vec<f64> { spectrum[key].as_array().unwrap().iter().map(f).collect() };
    let (freq, mag) = (list("freq"), list("mag"));
    let loudest = |hz: f64| {
        let near = freq
            .iter()
            .zip(&mag)
            .filter(|(f, _)| (*f / hz - 1.0).abs() < 0.03);
        near.map(|(_, &m)| m).fold(0.0, f64::max)
    };
    let left = loudest(notes[5]) / loudest(notes[6]);
    println!("la against ti: {left:.3}");
    assert!(left < 0.2, "{left}");
    // Every one of these books has fingers in it.
    assert_eq!(out["energy"]["balance"]["measured"]["pass"], true);
}

#[test]
fn a_trill_goes_back_and_forth() {
    let p = json!({"play": "trill", "trill_rate": 12.0, "finger_ms": 9.0, "fingers": "xxxxoo", "N": 64});
    let out = sim(&reed(p));
    let holes = &out["meta"]["holes"];
    let notes = letters(&out);
    assert_eq!(notes.len(), 10);
    for (i, n) in notes.iter().enumerate() {
        assert_eq!(n, if i % 2 == 0 { "xxxxoo" } else { "xxxooo" });
        assert!((f(&holes["notes"][i]["at"]) - 0.08 * i as f64).abs() < 1e-12);
    }
    assert!((f(&holes["travel_ms"]) - 9.0).abs() < 1e-9);
    // With a given length nothing was played before; the notes are named all the same, as the same fingers held.
    let given = json!({"controls": "physical", "losses": "real", "L": 0.45, "N": 64,
                       "fingers": "xxxxoo"});
    let mut p = reed(given);
    let held = f(&sim(&p)["meta"]["holes"]["played"]);
    common::merge(
        &mut p,
        json!({"play": "trill", "trill_rate": 14.0, "audio_duration": 0.5}),
    );
    let still = f(&sim(&p)["meta"]["holes"]["notes"][2]["still"]);
    assert!(cents(still, held).abs() < 0.5, "{still} {held}");
    // Too short to analyse one alone; the pitch shown is the held fingering's.
    assert_eq!(out["meta"]["spectrum"]["applies"], false);
    assert_eq!(out["meta"]["speaks"], true);
    assert_eq!(out["energy"]["balance"]["measured"]["pass"], true);
}

#[test]
fn holding_is_the_page_as_it_was() {
    let short = json!({"audio_duration": 0.3, "fingers": "xxxooo", "N": 48});
    let plain = sim(&reed(short.clone()));
    let mut held = reed(short);
    common::merge(
        &mut held,
        json!({"play": "hold", "finger_ms": 40.0, "trill_rate": 5.0}),
    );
    assert_eq!(plain, sim(&held));
    assert!(plain["meta"]["holes"].get("notes").is_none());
}

#[test]
fn a_movement_the_page_does_not_have_is_refused() {
    let why = |more: Value| refusal(&reed(more));
    assert!(why(json!({"play": "gliss"})).contains("slur"));
    assert!(why(json!({"play": 3})).contains("slur"));
    assert!(why(json!({"play": "slur", "fingers": null})).contains("no tone holes"));
    for ms in [4.0, 101.0] {
        assert!(why(json!({"play": "slur", "finger_ms": ms})).contains("finger_ms"));
    }
    for rate in [1.0, 21.0] {
        assert!(why(json!({"play": "trill", "trill_rate": rate})).contains("trill_rate"));
    }
    let hurried = json!({"play": "trill", "trill_rate": 15.0, "finger_ms": 80.0});
    assert!(why(hurried).contains("trill slower"));
    // Only moving fingers may take their time.
    assert!(why(json!({"audio_duration": 1.2})).contains("(0, 1"));
    assert!(why(json!({"audio_duration": 3.1, "play": "slur"})).contains("(0, 3"));
}

/// Every note where its beats put it, and, by Fourier on the page's own sound, at its own pitch.
#[test]
fn a_melody_plays_its_notes_for_their_lengths() {
    // `fingers` is where none of it starts; the two mi are one note of 1.5 beats; 7 beats in 2.8 s.
    let p = json!({"play": "melody", "fingers": "xxoooo", "audio_duration": 2.8, "finger_ms": 14.0,
                   "melody": " do sol:2  mi mi:0.5 xxxoxx:1.5 do:1 "});
    let out = sim(&reed(p));
    let holes = &out["meta"]["holes"];
    assert_eq!(
        letters(&out),
        ["xxxxxx", "xxoooo", "xxxxoo", "xxxoxx", "xxxxxx"]
    );
    let sound = decode_f32(out["audio"]["b64"].as_str().unwrap());
    let fs = f(&out["audio"]["fs"]);
    let ends = [0.4, 1.2, 1.8, 2.4, 2.8];
    let mut start = 0.0;
    // do, sol and mi of a scale on 196 Hz; the cross-fingering lies between re and fa.
    let scale = [Some(0.0), Some(700.0), Some(400.0), None, Some(0.0)];
    for (i, (end, up)) in ends.into_iter().zip(scale).enumerate() {
        let note = &holes["notes"][i];
        assert!((f(&note["at"]) - start).abs() < 1e-12, "{i}: {note}");
        let played = f(&note["played"]);
        let slice = &sound[((start + 0.12) * fs) as usize..((end - 0.01) * fs) as usize];
        let heard = ear(slice, fs, played);
        println!("{i}: {played:.2}, by Fourier {heard:.2}");
        assert!(cents(heard, played).abs() < 3.0, "{heard} {played}");
        let above = cents(played, 196.0);
        match up {
            Some(up) => assert!((above - up).abs() < 3.0, "{i}: {above}"),
            None => assert!(above > 200.0 && above < 500.0, "{above}"),
        }
        start = end;
    }
    assert_eq!(holes["play"], "melody");
    assert_eq!(out["meta"]["spectrum"]["applies"], true);
    assert_eq!(out["energy"]["balance"]["measured"]["pass"], true);
}

/// It may last eight seconds, on a budget of its own.
#[test]
fn a_melody_may_last_longer_than_a_scale() {
    let p = json!({"play": "melody", "melody": "do re", "audio_duration": 8.0, "N": 128});
    let out = sim(&reed(p));
    assert!(out["error"].is_null(), "{}", out["error"]);
    assert_eq!(f(&out["meta"]["holes"]["notes"][1]["at"]), 4.0);
    let long = json!({"play": "melody", "melody": "do re", "audio_duration": 8.1});
    assert!(refusal(&reed(long)).contains("(0, 8"));
}

#[test]
fn a_melody_that_cannot_be_read_is_refused() {
    let why = |melody: Value| refusal(&reed(json!({"play": "melody", "melody": melody})));
    for word in [
        "ut", "Do", "xxxxx", "xxxxxxx", "xxxxxé", "xxxxxa", "mi:", "mi:0", "mi:-1", "mi:nan",
        "mi:inf", "mi:65", "mi:1:2", ":2",
    ] {
        let text = why(json!(format!("do {word} re")));
        assert!(text.contains("like mi:2") && text.contains(word), "{text}");
    }
    for none in [
        json!(null),
        json!(3),
        json!(""),
        json!("do"),
        json!("do do:2"),
    ] {
        assert!(why(none).contains("two different notes"));
    }
    assert!(why(json!("do re ".repeat(33))).contains("at most 64"));
    // 21 beats in 0.8 s: the shortest note has 19 ms, though the average has 267.
    assert!(why(json!("do:10 re:0.5 do:10.5")).contains("19 ms for the shortest"));
}
