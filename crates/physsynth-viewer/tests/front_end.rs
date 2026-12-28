//! Agreements between the front-end (`web/static/`) and the headless browser check
//! (`examples/verify_headless.rs`) that no payload test can see.
//!
//! Both populations are DERIVED from the files rather than written down here: a literal third copy
//! would be one more thing to drift.

use physsynth_viewer::MODELS;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn read(rel: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Every `"…"` literal between `start` and the next `end` in `text`.
fn quoted_after(text: &str, start: &str, end: &str) -> Vec<String> {
    let i = text
        .find(start)
        .unwrap_or_else(|| panic!("`{start}` moved; this guard derives its population from it"));
    let body = &text[i + start.len()..];
    let body = &body[..body.find(end).unwrap()];
    body.split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

/// The panel emits a decision word and the headless check grades it. The vocabulary lives in two
/// files, so renaming a branch in one would leave the other grading a word that is never emitted —
/// a check that passes because it is looking at nothing.
#[test]
fn the_canvas_mark_vocabulary_is_the_same_word_in_both_files() {
    let app = read("../../web/static/app.js");
    let harness = read("examples/verify_headless.rs");

    let emitted: BTreeSet<String> = app
        .split("markHorizon(\"")
        .skip(1)
        .filter_map(|s| s.split_once('"').map(|(w, _)| w.to_owned()))
        .filter(|w| w.bytes().all(|b| b.is_ascii_lowercase() || b == b'-'))
        .collect();
    assert_eq!(
        emitted.len(),
        5,
        "one per branch; a lost branch is a silent hole: {emitted:?}"
    );
    let graded: BTreeSet<String> =
        quoted_after(&harness, "const HORIZON_MARK_REASONS: &[&str] =", "];")
            .into_iter()
            .collect();
    assert_eq!(graded, emitted);

    // The two arms the panel actually PAINTS, as opposed to reporting in text.
    assert!(emitted.contains("drawn") && emitted.contains("zero-modes"));
    assert!(app.contains(r#"reason === "drawn" || reason === "zero-modes""#));
}

/// The check loads every scene the viewer serves at least once, so a model added to the viewer
/// cannot go unrendered in a real browser.
#[test]
fn the_headless_check_renders_every_model() {
    let harness = read("examples/verify_headless.rs");
    let cases = quoted_after(&harness, "const CASES: &[(&str, &str)] = &[", "\n];");
    let rendered: BTreeSet<String> = cases
        .iter()
        .filter_map(|q| q.strip_prefix("model="))
        .map(|q| q.split('&').next().unwrap().to_owned())
        .collect();
    let served: BTreeSet<String> = MODELS.iter().map(|(m, _)| (*m).to_owned()).collect();
    assert_eq!(rendered, served);
}

/// Every `data-param="…"` in the markup.
fn slider_params(html: &str) -> BTreeSet<String> {
    html.split("data-param=\"")
        .skip(1)
        .map(|s| s.split_once('"').expect("a closed attribute").0.to_owned())
        .collect()
}

/// The keys of a flat `const NAME = { key: "…", … };` table in the script.
fn table_keys(app: &str, name: &str) -> BTreeSet<String> {
    let start = app.find(&format!("const {name} = {{")).expect(name);
    let body = &app[start..start + app[start..].find("\n};").expect("a closed table")];
    body.split(": \"")
        .map(|s| {
            s.rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .next()
                .unwrap()
                .to_owned()
        })
        .filter(|k| !k.is_empty())
        .collect()
}

/// 21 sliders used to show their request key ("dt_below") because nothing said they had no name.
#[test]
fn every_slider_has_a_name_and_every_name_a_slider() {
    let params = slider_params(&read("../../web/static/index.html"));
    let app = read("../../web/static/app.js");
    assert!(params.len() > 80, "{}", params.len());
    let labels = table_keys(&app, "LABELS");
    assert_eq!(
        params.difference(&labels).collect::<Vec<_>>(),
        Vec::<&String>::new()
    );
    let plain = table_keys(&app, "PLAY_LABELS");
    assert!(plain.len() > 40);
    assert_eq!(
        plain.difference(&labels).collect::<Vec<_>>(),
        Vec::<&String>::new()
    );
}

/// The walls menu of the drum in a room had no listener: choosing "rigid" changed nothing on the
/// page. A select belongs to the shared listener list, or is one of the two with their own.
#[test]
fn every_select_on_the_panel_has_a_listener() {
    let html = read("../../web/static/index.html");
    let app = read("../../web/static/app.js");
    let list = app
        .split_once("for (const sel of [")
        .and_then(|(_, r)| r.split_once("]) {"))
        .expect("the shared listener list")
        .0;
    let ids: Vec<&str> = html
        .split("<select id=\"")
        .skip(1)
        .map(|s| s.split_once('"').unwrap().0)
        .collect();
    assert!(ids.len() > 10, "{ids:?}");
    for id in ids {
        let own = matches!(id, "model" | "domain");
        let shared = list.contains(&format!("$(\"{id}\")"))
            || (id == "controls" && list.contains("controlsSel"));
        assert!(own || shared, "{id} is not listened to");
    }
}

/// The sound list opens an instrument by deep link; a renamed model would open the default page.
#[test]
fn every_listed_sound_names_an_instrument_the_viewer_serves() {
    let studio = read("../../web/static/studio.js");
    let served: BTreeSet<&str> = MODELS.iter().map(|(m, _)| *m).collect();
    let html = read("../../web/static/index.html");
    let app = read("../../web/static/app.js");
    let params = slider_params(&html);
    let sounds: Vec<&str> = studio
        .split("\"model=")
        .skip(1)
        .map(|s| s.split_once('"').unwrap().0)
        .collect();
    assert!(sounds.len() >= 15, "{sounds:?}");
    for q in sounds {
        let mut parts = q.split('&');
        assert!(served.contains(parts.next().unwrap()), "{q}");
        for part in parts {
            let key = part.split('=').next().unwrap();
            let is_select =
                matches!(key, "domain" | "controls") || app.contains(&format!("[\"{key}\", \""));
            assert!(is_select || params.contains(key), "{q}: {key}");
        }
    }
}

/// UTF-8 read as Latin-1 and saved again: the browser check printed "â" for a dash.
#[test]
fn no_file_of_the_viewer_carries_mangled_punctuation() {
    for file in [
        "examples/verify_headless.rs",
        "../../web/static/app.js",
        "../../web/static/studio.js",
        "../../web/static/index.html",
        "../../web/static/style.css",
    ] {
        let text = read(file);
        for bad in ["\u{e2}\u{80}", "\u{c2}\u{a7}", "\u{fffd}"] {
            assert!(!text.contains(bad), "{file} contains {bad:?}");
        }
    }
}
