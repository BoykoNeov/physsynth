//! Real losses on the wind pages (`docs/dev/wind-loss-plan.md` §8): what the bore and the reed
//! share — whether a request asks for them, the tube's width, and the tube they build.
//!
//! The musical controls always run on a real tube: a pitch and a width, from which every partial's
//! ring time follows. The physics controls choose with `losses` (`"real"` or `"flat"`), and a
//! request that does not say is flat, which is what the pages always were.
//!
//! A real tube is a cylinder or, with `shape: "cone"`, a cone behind its mouthpiece
//! (`docs/dev/cone-bore-plan.md` §7) or, with `shape: "bell"`, a cylinder ending in one (§8), whose
//! read-out says how far its one-pressure theory is to be trusted. A flat one is always a cylinder.

use physsynth_analysis::flare::{cents_off, Exit};
use physsynth_core::bore::End;
use physsynth_core::fmt::py_float;
use physsynth_core::wall_loss::AIR;
use physsynth_core::wind_tuning::{tube_resonance, RealTube, Shape};
use serde_json::{json, Value};

use crate::bore::is_musical;
use crate::py::{finite_list, num, repr_str};
use crate::reed::{C0_AIR, RHO0_AIR};
use crate::{fnum, Refusal};

/// The tube's inner width (mm): the pages' old fixed bore is the default.
pub const WIDTH_MM_DEFAULT: f64 = 16.0;
/// Narrowest: a recorder's foot, or a straw.
pub const WIDTH_MM_MIN: f64 = 4.0;
/// Widest: past it the tube carries more than the plane wave within hearing (10 kHz).
pub const WIDTH_MM_MAX: f64 = 40.0;
/// Widest a cone starts out: at its open end it is then 70 mm, and carries more than the plane wave
/// from 6 kHz.
pub const CONE_WIDTH_MM_MAX: f64 = 20.0;
/// Widest a tube with a bell is: the bell then opens to 60 mm.
pub const BELL_WIDTH_MM_MAX: f64 = 20.0;
/// How far (cents) from the whole sound field's a bell's partial may be and still be trusted: where the
/// musical controls warn, too.
pub const TRUST_CENTS: f64 = 5.0;
/// How many partials a bell is checked at.
const TRUST_PARTIALS: usize = 16;
/// Shortest tube (m).
pub const L_MIN: f64 = 0.1;
/// Longest tube (m).
pub const L_MAX: f64 = 2.0;

/// Whether the request runs on a real tube.
pub fn wants_real(p: &Value) -> Result<bool, Refusal> {
    let losses = p.get("losses").and_then(Value::as_str).unwrap_or("flat");
    match losses {
        "real" => Ok(true),
        "flat" => Ok(is_musical(p)),
        other => Err(Refusal::Param(format!(
            "losses must be 'real' or 'flat', got {}.",
            repr_str(other)
        ))),
    }
}

/// The shape a request asks for: `shape`, a cylinder when it does not say.
fn shape(p: &Value) -> Result<Shape, Refusal> {
    match p.get("shape").and_then(Value::as_str).unwrap_or("cylinder") {
        "cylinder" => Ok(Shape::Cylinder),
        "cone" => Ok(Shape::Cone),
        "bell" => Ok(Shape::Bell),
        other => Err(Refusal::Param(format!(
            "shape must be 'cylinder', 'cone' or 'bell', got {}.",
            repr_str(other)
        ))),
    }
}

/// The real tube a request describes, or `None` for the flat one. `radiating` is the far end that
/// lets sound out; the other keeps the walls and an ideal `p = 0`.
pub fn real_tube(p: &Value, radiating: bool, n: usize) -> Result<Option<RealTube>, Refusal> {
    let shape = shape(p)?;
    if !wants_real(p)? {
        return match shape {
            Shape::Cylinder => Ok(None),
            Shape::Cone => Err(Refusal::Param(
                "a cone needs real losses: the simple bell is a cylinder's.".into(),
            )),
            Shape::Bell => Err(Refusal::Param(
                "a bell with a shape needs real losses: the simple one is a resistance.".into(),
            )),
        };
    }
    let (widest, whose) = match shape {
        Shape::Cylinder => (WIDTH_MM_MAX, ""),
        Shape::Cone => (CONE_WIDTH_MM_MAX, " for a cone"),
        Shape::Bell => (BELL_WIDTH_MM_MAX, " for a tube with a bell"),
    };
    let mm = fnum(p, "width_mm", WIDTH_MM_DEFAULT)?;
    if !(WIDTH_MM_MIN..=widest).contains(&mm) {
        return Err(Refusal::Param(format!(
            "width_mm must be in [{}, {}] mm{whose}, got {}.",
            py_float(WIDTH_MM_MIN),
            py_float(widest),
            py_float(mm)
        )));
    }
    Ok(Some(RealTube {
        shape,
        radius: 0.5e-3 * mm,
        n,
        end: if radiating { End::Unflanged } else { End::Open },
        rho0: RHO0_AIR,
        c0: C0_AIR,
        air: AIR,
        holes: None,
    }))
}

/// Partial `m` of a real tube of length `l`: `(Hz, ring time in s)`.
pub fn partial(tube: &RealTube, l: f64, m: usize) -> Result<Option<(f64, f64)>, Refusal> {
    let p = tube.at(l).map_err(|e| Refusal::Param(e.to_string()))?;
    Ok(tube_resonance(&p, m))
}

/// The first `count` partials of a real tube, as the pages show them.
pub fn partials_json(tube: &RealTube, l: f64, count: usize) -> Result<Vec<Value>, Refusal> {
    let mut out = Vec::with_capacity(count);
    for m in 1..=count {
        if let Some((f, t60)) = partial(tube, l, m)? {
            out.push(json!({"f": num(f), "t60": num(t60)}));
        }
    }
    Ok(out)
}

/// The ideal tube's partial `m` (Hz): what the pages call flat or sharp of.
pub fn ideal_partial(tube: &RealTube, l: f64, m: usize) -> Result<f64, Refusal> {
    tube.ideal_partial(l, m)
        .map_err(|e| Refusal::Param(e.to_string()))
}

/// How far (cents, the larger way) each of a bell's first partials is from the whole sound field's, with
/// its frequency, as far up as a plane wave is alone in the tube before the bell. Two mouths are tried,
/// one that sends everything back and one that sends nothing: the real one does some of each.
fn bell_errors(tube: &RealTube, l: f64) -> Result<Vec<(f64, f64)>, Refusal> {
    let Some((length, radius)) = tube.bell(l) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for m in 1..=TRUST_PARTIALS.min(tube.n / 4) {
        let f = ideal_partial(tube, l, m)?;
        let k = 2.0 * std::f64::consts::PI * f / tube.c0;
        if k * tube.radius > 3.0 {
            break;
        }
        let off = [Exit::Open, Exit::Endless]
            .map(|exit| cents_off(&radius, length, l - length, k, exit))
            .into_iter()
            .fold(0.0, |a: f64, b| if b.abs() > a.abs() { b } else { a });
        out.push((f, off));
    }
    Ok(out)
}

/// A bell's read-out: its outline, and up to where its partials are within [`TRUST_CENTS`] of the whole
/// sound field's (plan §8).
fn bell_json(tube: &RealTube, l: f64, outline: &[f64]) -> Result<Value, Refusal> {
    let errors = bell_errors(tube, l)?;
    let good = errors
        .iter()
        .take_while(|(_, off)| off.abs() <= TRUST_CENTS)
        .count();
    let open = 2e3 * tube.open_radius();
    let long = 1e3 * tube.bell(l).map_or(0.0, |b| b.0);
    let trust = if good == 0 {
        format!(
            "This one opens too fast for the page's theory, which takes one pressure across each \
             section: even its lowest note is {:.0} cents off the whole sound field's. A longer or \
             narrower tube comes closer.",
            errors.first().map_or(f64::NAN, |e| e.1.abs())
        )
    } else {
        let worst = errors[..good]
            .iter()
            .fold(0.0, |a: f64, e| a.max(e.1.abs()));
        let up_to = format!(
            "Up to {:.0} Hz its partials are within {worst:.1} cents of the whole sound field's",
            errors[good - 1].0
        );
        if good < errors.len() {
            format!(
                "{up_to}; above that the page's theory, which takes one pressure across each \
                 section, is not to be trusted to 5 cents."
            )
        } else {
            format!("{up_to}, as far as was checked.")
        }
    };
    Ok(json!({
        "kind": "bell",
        "outline": finite_list(outline, Some(5)),
        "open_mm": num(open),
        "bell_mm": num(long),
        "trusted_hz": if good == 0 { Value::Null } else { num(errors[good - 1].0) },
        "checked_hz": errors.last().map_or(Value::Null, |e| num(e.0)),
        "off_cents": errors.iter().map(|e| num(e.1)).collect::<Vec<_>>(),
        "note": format!(
            "The last {long:.0} mm are a bell opening from {:.0} to {open:.0} mm. {trust}",
            2e3 * tube.radius
        ),
    }))
}

/// A shaped tube's read-out: its outline for the picture, and for a cone its mouthpiece and the sentence
/// that says it is there (the human's call, plan §7). `None` for a cylinder.
pub fn shape_json(tube: &RealTube, l: f64) -> Result<Option<Value>, Refusal> {
    if tube.shape == Shape::Cylinder {
        return Ok(None);
    }
    let radii = tube
        .at(l)
        .map_err(|e| Refusal::Param(e.to_string()))?
        .r_node;
    let widest = tube.open_radius();
    let outline: Vec<f64> = radii.iter().map(|r| r / widest).collect();
    if tube.shape == Shape::Bell {
        return bell_json(tube, l, &outline).map(Some);
    }
    let mouthpiece = 1e3 * tube.mouthpiece() * l;
    Ok(Some(json!({
        "kind": "cone",
        "outline": finite_list(&outline, Some(5)),
        "open_mm": num(2e3 * widest),
        "mouthpiece_mm": num(mouthpiece),
        "note": format!(
            "The cone opens from {:.0} to {:.0} mm. Its first {:.0} mm are a straight mouthpiece, \
             which holds the air of the point the cone was cut short of: without it the partials \
             are out of tune with each other.",
            2e3 * tube.radius,
            2e3 * widest,
            mouthpiece
        ),
    })))
}

/// The far end's name in a payload: what the page draws.
pub fn end_name(radiating: bool, real: bool) -> &'static str {
    match (radiating, real) {
        (false, _) => End::Open.name(),
        (true, false) => End::Radiating.name(),
        (true, true) => End::Unflanged.name(),
    }
}
