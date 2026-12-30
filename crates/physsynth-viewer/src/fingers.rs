//! Tone holes on the reed page (`docs/dev/tone-hole-plan.md` §6): six of them under the player's fingers.
//!
//! `fingers` is a request's fingering, six letters from the reed down, `x` for a finger on its hole and
//! `o` for one lifted; a request without it has no holes. The fingers only open and shut the holes. Where
//! those are follows from the other controls, so that lifting one finger after another from the open end
//! plays a major scale:
//!
//! * with the musical controls the pitch is the note with every finger down, and the scale is the notes
//!   the reed *plays*: it pulls each flat by its own amount, so each hole is placed by playing it;
//! * with the physics controls the length is given, and the scale is the tube's own notes'.

use std::sync::Mutex;

use physsynth_core::tone_hole::HoleError;
use physsynth_core::wind_tuning::{
    read_played_note, reed_reach, Heard, RealTube, RealTubeError, Shape, HOLES, SCALE,
};
use serde_json::{json, Value};

use crate::py::{finite_list, num, repr_str, round_int};
use crate::reed::{
    mouthpiece_run, musical_tube, FarEnd, Musical, REED_LAMBDA, REED_SETTLE_FRAC, REED_SPEAK_GATE,
};
use crate::{wind, Refusal};

/// A fingering: which holes are open, from the reed down.
pub type Fingers = [bool; HOLES];

/// The holes are placed until every note of the scale is this near (cents)...
pub const SCALE_CENTS: f64 = 1.0;
/// ...or this many times. A narrow tube, which the reed pulls furthest, is still a few cents out then.
const ROUNDS: usize = 4;
/// A note this far (cents) from the scale's is another partial, not this one out of tune.
const LOST_CENTS: f64 = 600.0;

/// The fingering a request asks for.
pub fn parse(p: &Value, tube: Option<&RealTube>) -> Result<Option<Fingers>, Refusal> {
    let Some(asked) = p.get("fingers").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let text = asked.as_str().unwrap_or("");
    let bad = || {
        Refusal::Param(format!(
            "fingers must be {HOLES} letters, x for down and o for lifted, from the reed down, got {}.",
            asked.as_str().map_or_else(|| asked.to_string(), repr_str)
        ))
    };
    if text.chars().count() != HOLES {
        return Err(bad());
    }
    let mut open = [false; HOLES];
    for (hole, c) in open.iter_mut().zip(text.chars()) {
        *hole = match c {
            'x' => false,
            'o' => true,
            _ => return Err(bad()),
        };
    }
    match tube {
        None => Err(Refusal::Param("tone holes need real losses.".into())),
        Some(t) if t.shape != Shape::Cylinder => Err(Refusal::Param(
            "tone holes are for the cylinder: the page does not place them on a cone or a bell."
                .into(),
        )),
        Some(_) => Ok(Some(open)),
    }
}

/// How many fingers are lifted, if they are the lowest ones: the step of the scale, from 0.
fn step(open: &Fingers) -> Option<usize> {
    let lifted = open.iter().filter(|&&o| o).count();
    open[HOLES - lifted..].iter().all(|&o| o).then_some(lifted)
}

/// The fingering of step `n` of the scale.
fn lifted(n: usize) -> Fingers {
    std::array::from_fn(|i| i >= HOLES - n)
}

/// How far step `n` of the scale is above its lowest note (semitones).
fn above(n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        SCALE[n - 1]
    }
}

/// `tube` with its holes placed for length `l`, or why they cannot be.
pub fn place(tube: &RealTube, l: f64, reach: &[f64; HOLES + 1]) -> Result<RealTube, Refusal> {
    tube.with_scale(l, reach).map_err(|e| {
        let (why, fix) = match e {
            RealTubeError::Holes(HoleError::Overlaps(_)) => (
                "two of them, a semitone apart, would run into each other",
                "Make it narrower, so its holes are smaller, or longer or lower",
            ),
            _ => (
                "the reed pulls its notes too far flat",
                "Widen it or make it longer or lower",
            ),
        };
        Refusal::Param(format!(
            "there is no room for a scale of six tone holes on this {l:.3} m tube, {:.1} mm wide: \
             {why}. {fix}.",
            2e3 * tube.radius
        ))
    })
}

/// Everything the musical controls' instrument follows from. [`instrument`] is given nothing else, so
/// what it remembers cannot be out of date.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Asked {
    pub f0: f64,
    /// The tube without its holes.
    pub tube: RealTube,
    /// Breath, the reed's frequency and its Q.
    pub reed: (f64, f64, f64),
    pub audio_dur: f64,
}

/// An instrument whose played notes make the scale.
#[derive(Debug, Clone, Copy)]
pub struct Instrument {
    pub musical: Musical,
    /// Its tube, with every finger down.
    pub tube: RealTube,
    /// What the reed plays at each step of the scale (Hz); `None` where it does not play the tube's note.
    pub scale: [Option<f64>; HOLES + 1],
}

/// The instrument made last. Lifting a finger asks for the same one again, and making it takes seconds.
static LAST: Mutex<Option<(Asked, Instrument)>> = Mutex::new(None);

/// The instrument the musical controls ask for.
pub fn instrument(asked: &Asked) -> Result<Instrument, Refusal> {
    let last = || LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, made)) = last().as_ref().filter(|(a, _)| a == asked) {
        return Ok(*made);
    }
    let made = make(asked)?;
    *last() = Some((*asked, made));
    Ok(made)
}

fn make(asked: &Asked) -> Result<Instrument, Refusal> {
    let n = asked.tube.n;
    let mut reach = [0.0; HOLES + 1];
    let mut start = None;
    for round in 1.. {
        let far_end = FarEnd::Real(asked.tube);
        let musical = musical_tube(
            asked.f0,
            n,
            far_end,
            asked.reed,
            asked.audio_dur,
            Some((&reach, start)),
        )?;
        let l = musical.tuning.l;
        let tube = place(&asked.tube, l, &reach)?;
        // The other steps, side by side: each is a run of its own.
        let play = |step: usize| -> Result<(f64, Option<f64>), Refusal> {
            let tube = tube.fingered(&lifted(step));
            let own = own_note(&tube, l)?;
            // The render's own count, so that it sounds what is heard here.
            let steps = round_int(asked.audio_dur * (tube.c0 / (REED_LAMBDA * (l / n as f64))));
            let (sig, fs, pc) =
                mouthpiece_run(l, n, FarEnd::Real(tube), asked.reed, steps.max(1) as usize)?;
            let heard = read_played_note(&sig, fs, pc, REED_SETTLE_FRAC, REED_SPEAK_GATE, own);
            Ok((own, note(heard)))
        };
        let runs: Vec<_> = std::thread::scope(|s| {
            let runs: Vec<_> = (1..=HOLES).map(|i| s.spawn(move || play(i))).collect();
            runs.into_iter()
                .map(|r| r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut scale = [None; HOLES + 1];
        let played = musical.tuning.played;
        scale[0] = Some(played);
        let lowest = reed_reach(own_note(&tube, l)?, played, tube.c0);
        let mut next = [lowest; HOLES + 1];
        let mut worst = 0.0f64;
        for (i, run) in runs.into_iter().enumerate() {
            let (own, heard) = run?;
            let off = heard.map(|f| 1200.0 * (f / played).log2() - 100.0 * above(i + 1));
            if let (Some(f), Some(off)) = (heard, off.filter(|o| o.abs() < LOST_CENTS)) {
                next[i + 1] = reed_reach(own, f, tube.c0);
                scale[i + 1] = Some(f);
                worst = worst.max(off.abs());
            }
        }
        if worst < SCALE_CENTS || round == ROUNDS {
            return Ok(Instrument {
                musical,
                tube,
                scale,
            });
        }
        (reach, start) = (next, Some(l));
    }
    unreachable!("the last round returns")
}

fn note(heard: Heard) -> Option<f64> {
    match heard {
        Heard::Note { f, .. } => Some(f),
        _ => None,
    }
}

/// The tube's own first partial with its fingering (Hz).
pub fn own_note(tube: &RealTube, l: f64) -> Result<f64, Refusal> {
    wind::partial(tube, l, 1)?.map(|(f, _)| f).ok_or_else(|| {
        Refusal::Param(format!(
            "this {:.1} mm tube has no note of its own with this fingering: widen it.",
            2e3 * tube.radius
        ))
    })
}

/// The holes in a payload: where they are, which are open, and how the note sits on the scale. `played`
/// is what the render sounds, if it speaks.
pub fn holes_json(
    tube: &RealTube,
    l: f64,
    played: Option<f64>,
    made: Option<&Instrument>,
) -> Result<Option<Value>, Refusal> {
    let Some(holes) = &tube.holes else {
        return Ok(None);
    };
    let open: Fingers = holes.map(|h| h.open);
    let own = own_note(tube, l)?;
    let step = step(&open);
    let wanted = step
        .zip(made)
        .map(|(n, made)| made.musical.tuning.played * 2f64.powf(above(n) / 12.0));
    let off = wanted
        .zip(played)
        .map(|(want, f)| 1200.0 * (f / want).log2());
    let or_null = |v: Option<f64>| v.map_or(Value::Null, num);
    let fingering: String = open.iter().map(|&o| if o { 'o' } else { 'x' }).collect();
    let name = ["do", "re", "mi", "fa", "sol", "la", "ti"];
    let mut text = match step {
        Some(0) => "Every finger is down: do, the lowest note.".to_owned(),
        Some(n) => format!(
            "{n} finger{} lifted from the open end: {}.",
            if n == 1 { "" } else { "s" },
            name[n]
        ),
        None => "A cross-fingering: a finger is down below an open hole, which flattens the note."
            .to_owned(),
    };
    text += &match (played, off) {
        (None, _) => " The reed does not speak on it.".to_owned(),
        (Some(f), Some(off)) if off.abs() < LOST_CENTS => {
            format!(" The reed plays {f:.1} Hz, {off:+.1} cents from the scale.")
        }
        (Some(f), _) => format!(
            " The reed plays {f:.1} Hz, {:+.0} cents from the tube's own {own:.1} Hz.",
            1200.0 * (f / own).log2()
        ),
    };
    text += if made.is_some() {
        " The holes are placed so that the notes the reed plays make a major scale, at this breath and \
         on this reed."
    } else {
        " The holes are placed so that the tube's own notes make a major scale; the reed plays each \
         somewhat flat."
    };
    Ok(Some(json!({
        "fingers": fingering,
        "x": finite_list(&holes.map(|h| h.x), Some(6)),
        "at": finite_list(&holes.map(|h| h.x / l), Some(6)),
        "width_mm": num(2e3 * holes[0].radius),
        "wall_mm": num(1e3 * holes[0].height),
        "own": num(own),
        "played": or_null(played),
        "scale_step": step.map_or(Value::Null, |n| json!(n)),
        "scale_played": made.map_or(Value::Null, |m| m.scale.iter().map(|&f| or_null(f)).collect()),
        "off_cents": or_null(off),
        "note": text,
    })))
}
