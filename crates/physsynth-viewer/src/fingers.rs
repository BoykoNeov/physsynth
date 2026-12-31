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
//!
//! `play` moves the fingers during the note (§9 there): `hold`, the page without it; `slur`, to the next note
//! halfway through; `trill`, back and forth with it; `scale`, through every note from there on. `melody` (§11)
//! plays the notes the request's `melody` lists instead, each with its length.

use std::sync::Mutex;

use physsynth_core::tone_hole::{Finger, HoleError};
use physsynth_core::wind_tuning::{
    read_played_note, reed_reach, Heard, RealTube, RealTubeError, Shape, HOLES, SCALE,
};
use serde_json::{json, Value};

use crate::py::{finite_list, num, repr_str, round_int};
use crate::reed::{
    mouthpiece_run, musical_tube, FarEnd, Musical, REED_LAMBDA, REED_SETTLE_FRAC, REED_SPEAK_GATE,
};
use crate::{fnum, wind, Refusal};

/// A fingering: which holes are open, from the reed down.
pub type Fingers = [bool; HOLES];

/// The notes of the scale, from every finger down.
const STEPS: [&str; HOLES + 1] = ["do", "re", "mi", "fa", "sol", "la", "ti"];

/// The holes are placed until every note of the scale is this near (cents)...
pub const SCALE_CENTS: f64 = 1.0;
/// ...or this many times. Most are there in four. On a cone moving a hole can change how far the reed pulls its
/// note by half as much again, so each round leaves up to 0.6 of the miss; a secant step overshoots
/// near a jump.
const ROUNDS: usize = 8;
/// A note this far (cents) from the scale's is another partial, not this one out of tune.
const LOST_CENTS: f64 = 600.0;

/// Six letters, `x` for a finger down and `o` for one lifted, from the reed down.
fn read_letters(text: &str) -> Option<Fingers> {
    if text.len() != HOLES || !text.bytes().all(|c| c == b'x' || c == b'o') {
        return None;
    }
    let mut open = [false; HOLES];
    for (hole, c) in open.iter_mut().zip(text.bytes()) {
        *hole = c == b'o';
    }
    Some(open)
}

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
    let open = read_letters(text).ok_or_else(bad)?;
    match tube {
        None => Err(Refusal::Param("tone holes need real losses.".into())),
        Some(t) if t.shape == Shape::Bell => Err(Refusal::Param(
            "tone holes are for the cylinder and the cone: the page does not place them on a tube with a bell."
                .into(),
        )),
        Some(_) => Ok(Some(open)),
    }
}

/// A fingertip over a hole: how far past its edge it reaches, and how high it is lifted.
pub const FINGER: Finger = Finger {
    rim: 3e-3,
    lift: 1e-2,
};
/// The longest render of a note the fingers move in (s): a held one has all it needs in less.
pub const MOVING_AUDIO_MAX: f64 = 3.0;
/// The longest render of a melody (s).
pub const MELODY_AUDIO_MAX: f64 = 8.0;
/// The most notes a melody has.
const MELODY_NOTES: usize = 64;
/// The longest note of a melody (beats).
const MELODY_BEATS: f64 = 64.0;
/// The runs that place the holes for one need be no longer than this (s).
pub const PLACING_AUDIO: f64 = 0.5;
/// A last note shorter than this (s) is not analysed on its own.
pub const SETTLED: f64 = 0.1;

/// Fingers that move during a note.
#[derive(Debug, Clone)]
pub struct Moves {
    pub notes: Vec<Fingers>,
    /// When the fingers leave for each note (s); the first is there from the start.
    pub at: Vec<f64>,
    /// How long they take (s).
    pub travel: f64,
    play: &'static str,
}

/// The notes of `melody`, and each one's length in beats. A note is `do` to `ti` or a fingering's six letters,
/// with `:` and its beats after it unless they are 1. The same note again is one longer note: in one breath
/// nothing parts the two.
fn melody(p: &Value) -> Result<(Vec<Fingers>, Vec<f64>), Refusal> {
    let text = p.get("melody").and_then(Value::as_str).unwrap_or("");
    let (mut notes, mut beats) = (Vec::new(), Vec::new());
    if text.split_whitespace().count() > MELODY_NOTES {
        return Err(Refusal::Param(format!(
            "a melody has at most {MELODY_NOTES} notes."
        )));
    }
    for word in text.split_whitespace() {
        let (name, length) = word.split_once(':').unwrap_or((word, "1"));
        let open = match STEPS.iter().position(|s| *s == name) {
            Some(n) => Some(lifted(n)),
            None => read_letters(name),
        };
        let length = (length.parse().ok()).filter(|b| *b > 0.0 && *b <= MELODY_BEATS);
        let (Some(open), Some(length)) = (open, length) else {
            return Err(Refusal::Param(format!(
                "a note of the melody is do, re, mi, fa, sol, la, ti or six letters x and o, then : and its \
                 length in beats (over 0, at most {MELODY_BEATS}) if that is not 1, like mi:2; got {}.",
                repr_str(word)
            )));
        };
        if notes.last() == Some(&open) {
            *beats.last_mut().expect("as many as notes") += length;
        } else {
            notes.push(open);
            beats.push(length);
        }
    }
    if notes.len() < 2 {
        return Err(Refusal::Param(
            "a melody needs two different notes at least, like do re mi:2.".into(),
        ));
    }
    Ok((notes, beats))
}

/// The fingering after `open`, going up: the lowest finger that is down is lifted. None above the last.
fn above_it(open: &Fingers) -> Option<Fingers> {
    let mut next = *open;
    *next.iter_mut().rev().find(|o| !**o)? = true;
    Some(next)
}

impl Moves {
    /// What `play` asks for from `first` on, over `secs` seconds; `None` if it holds the note.
    pub fn parse(p: &Value, first: Option<&Fingers>, secs: f64) -> Result<Option<Moves>, Refusal> {
        let play = match p.get("play").filter(|v| !v.is_null()) {
            None => return Ok(None),
            Some(v) => match v.as_str() {
                Some("hold") => return Ok(None),
                Some("slur") => "slur",
                Some("trill") => "trill",
                Some("scale") => "scale",
                Some("melody") => "melody",
                _ => {
                    return Err(Refusal::Param(format!(
                        "play must be hold, slur, trill, scale or melody, got {v}."
                    )))
                }
            },
        };
        let Some(first) = first else {
            return Err(Refusal::Param(
                "there are no fingers to move: this tube has no tone holes.".into(),
            ));
        };
        let within = |name: &str, unset: f64, lo: f64, hi: f64| -> Result<f64, Refusal> {
            let v = fnum(p, name, unset)?;
            if (lo..=hi).contains(&v) {
                return Ok(v);
            }
            Err(Refusal::Param(format!(
                "{name} must be in [{lo}, {hi}], got {v}."
            )))
        };
        let travel = 1e-3 * within("finger_ms", 20.0, 5.0, 100.0)?;
        let rate = within("trill_rate", 8.0, 2.0, 20.0)?;
        // Up through the scale, or with every finger lifted already, down.
        let mut walk = vec![*first];
        while let Some(next) = above_it(&walk[walk.len() - 1]) {
            walk.push(next);
        }
        if walk.len() == 1 {
            walk = (0..=HOLES).rev().map(lifted).collect();
        }
        let mut lengths = None;
        let notes: Vec<Fingers> = match play {
            "scale" => walk,
            "slur" => walk[..2].to_vec(),
            "melody" => {
                let (notes, beats) = melody(p)?;
                lengths = Some(beats);
                notes
            }
            _ => {
                let count = ((secs * rate).round() as usize).max(2);
                (0..count).map(|i| walk[i % 2]).collect()
            }
        };
        let each = secs / notes.len() as f64;
        let (at, shortest) = match &lengths {
            None => ((0..notes.len()).map(|i| i as f64 * each).collect(), each),
            Some(beats) => {
                let beat = secs / beats.iter().sum::<f64>();
                let starts = beats.iter().scan(0.0, |sum, b| {
                    let at = *sum * beat;
                    *sum += b;
                    Some(at)
                });
                let least = beats.iter().copied().fold(f64::INFINITY, f64::min);
                (starts.collect::<Vec<f64>>(), beat * least)
            }
        };
        if travel > shortest {
            return Err(Refusal::Param(format!(
                "{} notes in {secs} s leave {:.0} ms for {}, and a finger takes {:.0} ms to move: \
                 lengthen the audio, or move faster{}.",
                notes.len(),
                1e3 * shortest,
                if lengths.is_some() {
                    "the shortest"
                } else {
                    "each"
                },
                1e3 * travel,
                if play == "trill" {
                    ", or trill slower"
                } else {
                    ""
                }
            )));
        }
        Ok(Some(Moves {
            at,
            notes,
            travel,
            play,
        }))
    }

    /// How high each finger is (m) at `t` seconds. It sets off and arrives gently.
    pub fn heights(&self, t: f64) -> [f64; HOLES] {
        let i = self.at.iter().rposition(|&at| at <= t).unwrap_or(0);
        let (from, to) = (&self.notes[i.saturating_sub(1)], &self.notes[i]);
        let way = ((t - self.at[i]) / self.travel).clamp(0.0, 1.0);
        let way = 0.5 - 0.5 * (std::f64::consts::PI * way).cos();
        std::array::from_fn(|h| match (from[h], to[h]) {
            (false, true) => FINGER.lift * way,
            (true, false) => FINGER.lift * (1.0 - way),
            (_, true) => FINGER.lift,
            (_, false) => 0.0,
        })
    }

    pub fn last(&self) -> &Fingers {
        &self.notes[self.notes.len() - 1]
    }

    /// When the last note stands on its own (s), if it stands long enough to be analysed.
    pub fn settled(&self, secs: f64) -> Option<f64> {
        let from = self.at[self.at.len() - 1] + self.travel;
        (secs - from >= SETTLED).then_some(from)
    }
}

/// One note of a run the fingers moved in.
#[derive(Debug, Clone, Copy)]
pub struct Played {
    pub fingers: Fingers,
    /// When the fingers left for it (s).
    pub at: f64,
    /// What it sounded (Hz), if it was long enough to read by ear.
    pub heard: Option<f64>,
    /// What the reed plays with the fingers still there (Hz), where that is known.
    pub still: Option<f64>,
}

impl Played {
    /// The best that is known of its pitch.
    pub fn pitch(&self) -> Option<f64> {
        self.heard.or(self.still)
    }
}

/// A tube's own first note with its fingering, and what the reed plays on it held for `secs` (Hz), if it does.
fn held(
    tube: &RealTube,
    l: f64,
    reed: (f64, f64, f64),
    secs: f64,
) -> Result<(f64, Option<f64>), Refusal> {
    let own = own_note(tube, l)?;
    // The render's own count, so that it sounds what is heard here.
    let steps = round_int(secs * (tube.c0 / (REED_LAMBDA * (l / tube.n as f64))));
    let steps = steps.max(1) as usize;
    let (sig, fs, pc) = mouthpiece_run(l, tube.n, FarEnd::Real(*tube), reed, steps)?;
    let heard = read_played_note(&sig, fs, pc, REED_SETTLE_FRAC, REED_SPEAK_GATE, own);
    Ok((own, note(heard)))
}

/// Reads every note of a run the fingers moved in. One too short to read, and not of the instrument's scale, is
/// played again with the fingers still.
pub fn listen(
    moves: &Moves,
    tube: &RealTube,
    l: f64,
    made: Option<&Instrument>,
    reed: (f64, f64, f64),
    (pickup, fs, p_closing): (&[f64], f64, f64),
) -> Result<Vec<Played>, Refusal> {
    let sample = |t: f64| ((t * fs).round() as usize).min(pickup.len());
    let one = |i: usize| {
        let end = moves.at.get(i + 1).map_or(pickup.len(), |&t| sample(t));
        let slice = &pickup[sample(moves.at[i] + moves.travel).min(end)..end];
        let open = moves.notes[i];
        let own = own_note(&tube.fingered(&open), l)?;
        let heard = read_played_note(slice, fs, p_closing, REED_SETTLE_FRAC, REED_SPEAK_GATE, own);
        let still = step(&open).zip(made).and_then(|(n, made)| made.scale[n]);
        Ok(Played {
            fingers: open,
            at: moves.at[i],
            heard: note(heard),
            still,
        })
    };
    let mut notes = (0..moves.notes.len())
        .map(one)
        .collect::<Result<Vec<Played>, Refusal>>()?;
    let mut unknown: Vec<Fingers> = Vec::new();
    for n in &notes {
        if n.pitch().is_none() && !unknown.contains(&n.fingers) {
            unknown.push(n.fingers);
        }
    }
    let held: Vec<_> = std::thread::scope(|s| {
        let runs: Vec<_> = (unknown.iter())
            .map(|open| s.spawn(|| held(&tube.fingered(open), l, reed, PLACING_AUDIO)))
            .collect();
        runs.into_iter()
            .map(|r| r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    for (open, run) in unknown.iter().zip(held) {
        let (_, still) = run?;
        for n in notes.iter_mut().filter(|n| n.fingers == *open) {
            n.still = still;
        }
    }
    Ok(notes)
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
        let play = |step| {
            held(
                &tube.fingered(&lifted(step)),
                l,
                asked.reed,
                asked.audio_dur,
            )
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

/// Adds to a payload's holes what the fingers did.
pub fn add_moves(holes: &mut Value, moves: &Moves, notes: &[Played], frame_times: &[f64]) {
    let or_null = |v: Option<f64>| v.map_or(Value::Null, num);
    let heights: Vec<f64> = (frame_times.iter())
        .flat_map(|&t| moves.heights(t).map(|h| h / FINGER.lift))
        .collect();
    let hz = |n: &Played| match n.pitch() {
        Some(f) => format!("{f:.1} Hz"),
        None => "a note too short to read".to_owned(),
    };
    let (first, second, last) = (&notes[0], &notes[1], &notes[notes.len() - 1]);
    let ms = 1e3 * moves.travel;
    let text = match moves.play {
        "slur" => format!(
            "A slur from {} to {} in one breath; the finger takes {ms:.0} ms.",
            hz(first),
            hz(second)
        ),
        "trill" => format!(
            "A trill between {} and {}, {} notes; the finger takes {ms:.0} ms each way.",
            hz(first),
            hz(second),
            notes.len()
        ),
        "melody" => format!(
            "A melody of {} notes in one breath, from {} to {}; each finger takes {ms:.0} ms.",
            notes.len(),
            hz(first),
            hz(last)
        ),
        _ => format!(
            "{} notes in one breath, from {} to {}; each finger takes {ms:.0} ms.",
            notes.len(),
            hz(first),
            hz(last)
        ),
    };
    // Every pitch that could be read, against the same fingering held.
    let worst = (notes.iter())
        .filter_map(|n| Some(1200.0 * (n.heard? / n.still?).log2()))
        .fold(None, |w: Option<f64>, c| {
            Some(if c.abs() > w.unwrap_or(0.0).abs() {
                c
            } else {
                w.unwrap_or(c)
            })
        });
    let text = match worst {
        Some(c) => format!(
            "{text} Held, the same fingerings play within {:.1} cents of these.",
            c.abs()
        ),
        None => text,
    };
    holes["play"] = json!(moves.play);
    holes["travel_ms"] = num(ms);
    holes["heights"] = finite_list(&heights, Some(4));
    holes["notes"] = (notes.iter())
        .map(|n| {
            json!({
                "fingers": letters(&n.fingers), "at": num(n.at),
                "played": or_null(n.heard), "still": or_null(n.still),
            })
        })
        .collect();
    holes["note"] = json!(text);
}

fn letters(open: &Fingers) -> String {
    open.iter().map(|&o| if o { 'o' } else { 'x' }).collect()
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
    let mut text = match step {
        Some(0) => "Every finger is down: do, the lowest note.".to_owned(),
        Some(n) => format!(
            "{n} finger{} lifted from the open end: {}.",
            if n == 1 { "" } else { "s" },
            STEPS[n]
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
    // A note the reed does not play cannot say where its hole goes: that one is placed as if it were pulled
    // as far as the lowest.
    let lost: Vec<&str> = (made.iter())
        .flat_map(|m| STEPS.iter().zip(&m.scale))
        .filter(|(_, played)| played.is_none())
        .map(|(name, _)| *name)
        .collect();
    if !lost.is_empty() {
        text += &format!(
            " At this breath it does not play the low note of {}.",
            lost.join(", ")
        );
    }
    Ok(Some(json!({
        "fingers": letters(&open),
        "x": finite_list(&holes.map(|h| h.x), Some(6)),
        "at": finite_list(&holes.map(|h| h.x / l), Some(6)),
        "widths_mm": finite_list(&holes.map(|h| 2e3 * h.radius), Some(6)),
        "wall_mm": num(1e3 * holes[0].height),
        "own": num(own),
        "played": or_null(played),
        "scale_step": step.map_or(Value::Null, |n| json!(n)),
        "scale_played": made.map_or(Value::Null, |m| m.scale.iter().map(|&f| or_null(f)).collect()),
        "off_cents": or_null(off),
        "note": text,
    })))
}
