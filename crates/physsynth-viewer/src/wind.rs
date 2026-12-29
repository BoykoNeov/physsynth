//! Real losses on the wind pages (`docs/dev/wind-loss-plan.md` §8): what the bore and the reed
//! share — whether a request asks for them, the tube's width, and the tube they build.
//!
//! The musical controls always run on a real tube: a pitch and a width, from which every partial's
//! ring time follows. The physics controls choose with `losses` (`"real"` or `"flat"`), and a
//! request that does not say is flat, which is what the pages always were.

use physsynth_core::bore::End;
use physsynth_core::fmt::py_float;
use physsynth_core::wall_loss::AIR;
use physsynth_core::wind_tuning::{tube_resonance, RealTube};
use serde_json::{json, Value};

use crate::bore::is_musical;
use crate::py::{num, repr_str};
use crate::reed::{C0_AIR, RHO0_AIR};
use crate::{fnum, Refusal};

/// The tube's inner width (mm): the pages' old fixed bore is the default.
pub const WIDTH_MM_DEFAULT: f64 = 16.0;
/// Narrowest: a recorder's foot, or a straw.
pub const WIDTH_MM_MIN: f64 = 4.0;
/// Widest: past it the tube carries more than the plane wave within hearing (10 kHz).
pub const WIDTH_MM_MAX: f64 = 40.0;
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

/// The real tube a request describes, or `None` for the flat one. `radiating` is the far end that
/// lets sound out; the other keeps the walls and an ideal `p = 0`.
pub fn real_tube(p: &Value, radiating: bool, n: usize) -> Result<Option<RealTube>, Refusal> {
    if !wants_real(p)? {
        return Ok(None);
    }
    let mm = fnum(p, "width_mm", WIDTH_MM_DEFAULT)?;
    if !(WIDTH_MM_MIN..=WIDTH_MM_MAX).contains(&mm) {
        return Err(Refusal::Param(format!(
            "width_mm must be in [{}, {}] mm, got {}.",
            py_float(WIDTH_MM_MIN),
            py_float(WIDTH_MM_MAX),
            py_float(mm)
        )));
    }
    Ok(Some(RealTube {
        radius: 0.5e-3 * mm,
        n,
        end: if radiating { End::Unflanged } else { End::Open },
        rho0: RHO0_AIR,
        c0: C0_AIR,
        air: AIR,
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

/// The far end's name in a payload: what the page draws.
pub fn end_name(radiating: bool, real: bool) -> &'static str {
    match (radiating, real) {
        (false, _) => End::Open.name(),
        (true, false) => End::Radiating.name(),
        (true, true) => End::Unflanged.name(),
    }
}
