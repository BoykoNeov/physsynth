"use strict";
/* Web viewer front-end (architecture B). Talks to the local Rust backend: POST /simulate -> the
 * core recomputes offline -> we animate the string (slow-mo, decoupled from audio per catch #2),
 * play the sound at its true rate (48 kHz, catch #1), and draw the energy + partials diagnostics
 * gated by loss (catch #4). Vanilla JS + Canvas2D, no framework. */

// ── element handles ─────────────────────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const modelSel = $("model");
const domainSel = $("domain");
const controlsSel = $("controls");
const renderBtn = $("render");
const autoRender = $("autorender");
const statusEl = $("status");
const stringCv = $("string");
const energyCv = $("energy");
const partialsCv = $("partials");
const partialsTitle = $("partials-title");
const partialsSub = $("partials-sub");
const scrub = $("scrub");
const speedInput = $("speed");
const speedVal = $("speed-val");
const animToggle = $("anim-toggle");
const playAudioBtn = $("play-audio");
const loopAudio = $("loop-audio");
const canvasMsg = $("canvas-msg");

// The drawing code works in the size each canvas has in index.html; the bitmap behind it is that
// times the screen's pixel ratio, so a line is sharp on a high-density display.
for (const cv of [stringCv, energyCv, partialsCv]) {
  const ratio = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  cv.logicalWidth = cv.width;
  cv.logicalHeight = cv.height;
  cv.width = Math.round(cv.width * ratio);
  cv.height = Math.round(cv.height * ratio);
  cv.getContext("2d").scale(cv.width / cv.logicalWidth, cv.height / cv.logicalHeight);
}

const LABELS = {
  T: "tension T", rho: "density ρ", L: "length L", N: "grid N", lambda: "Courant λ",
  kappa: "stiffness κ", theta: "θ (time-avg)", sigma: "loss σ", sigma0: "loss σ₀ (flat)",
  sigma1: "loss σ₁ (HF)", pluck_position: "pluck pos", pickup_position: "pickup pos",
  audio_duration: "audio length", animation_window: "anim window",
  radius: "radius a", Lx: "width Lx", Ly: "height Ly",
  pluck_x: "strike x", pluck_y: "strike y", pluck_width: "strike width",
  pickup_x: "pickup x", pickup_y: "pickup y",
  mu: "plate Courant μ", fs: "sample rate fs", nu: "Poisson ν",
  waist: "waist depth", asym: "bout asymmetry",
  E: "Young's E", e: "thickness e", w_over_e: "strike w/e",
  amplitude: "amplitude A", EA: "axial EA",
  lam_long: "longitudinal λ", dt_over_t0: "tension ΔT/T₀", tongue_position: "tongue δ/(εA²)",
  mass: "mallet mass M", stiffness: "felt stiffness K", alpha: "felt exponent α",
  strike_velocity: "strike speed v₀", hysteresis: "felt loss λ_h",
  K: "bridge K", detune: "detune (semis)",
  clearance: "rail clearance", rail_frac: "rail span", rail_stiffness: "rail K",
  bell_ratio_exp: "bell log₁₀(R/Z₀)", width_mm: "tube width",
  bridge_stiffness: "bridge K", sigma_body: "body loss σ_b", distance: "listen dist r",
  n_plate: "plate grid N", sigma_plate: "plate loss σ_p",
  // Deliberately NEUTRAL for radiation_R: radbody's R is the compact-source resistance at one
  // frequency and airload's is the saturated plane-wave value, so any qualifier in a shared label
  // would be wrong for one of them. The per-model hint carries the meaning instead.
  radiation_R: "radiation R", air_corner: "air corner f_c", radiation_weight: "radiation a",
  f0: "pitch f₀", inharmonicity: "inharmonicity B", t60_low: "ring time, f₀",
  t60_high: "ring time, high", f_ref: "“high” means", sample_rate: "sample rate",
  thickness_mm: "thickness", custom_E_gpa: "Young's modulus E", custom_nu: "Poisson ν",
  custom_density: "density ρ", diameter_mm: "diameter",
  tension: "tension", custom_rho: "areal density",
  mode_number: "driven mode m", dt_below: "ΔT/T₀, stable run",
  width_frac: "bridge width", depth: "bridge depth", thread_position: "thread position",
  room_size: "room size", air_h: "air grid h", air_cfl: "air Courant", wall_zeta: "wall impedance ζ",
  mic_position: "mic position", slice_position: "slice position", plate_N: "plate grid N",
  finger_ms: "finger travel", tongue_ms: "tongue on the reed", trill_rate: "trill notes",
  gamma: "blowing pressure γ", f_reed: "reed frequency", q_reed: "reed Q",
  bow_position: "bow position", v_bow: "bow speed", force: "bow force",
  sharpness: "friction sharpness",
};

// The same controls in a player's words, for the Play view. A name missing here keeps its LABELS
// one; the technical name is the row's tooltip either way.
const PLAY_LABELS = {
  f0: "Pitch", inharmonicity: "Inharmonicity", t60_low: "Ring time", t60_high: "Ring time, highs",
  T: "String tension", rho: "Weight (density)", L: "Length", kappa: "Stiffness",
  sigma: "Damping", sigma0: "Damping", sigma1: "Damping, highs",
  pluck_position: "Pluck position", pickup_position: "Pickup position",
  audio_duration: "Sound length", amplitude: "Pluck strength", EA: "String stretch (EA)",
  diameter_mm: "String diameter", thickness_mm: "Thickness", w_over_e: "Strike strength",
  radius: "Drum radius", Lx: "Width", Ly: "Height",
  pluck_x: "Strike, left–right", pluck_y: "Strike, up–down", pluck_width: "Strike width",
  pickup_x: "Pickup, left–right", pickup_y: "Pickup, up–down",
  waist: "Waist", asym: "Upper / lower bout",
  mass: "Mallet weight", stiffness: "Felt hardness", alpha: "Felt curve",
  strike_velocity: "Strike speed", hysteresis: "Felt loss",
  K: "Bridge coupling", detune: "Detune", bridge_stiffness: "Bridge stiffness",
  sigma_body: "Body damping", sigma_plate: "Plate damping", distance: "Listening distance",
  clearance: "Fret clearance", rail_frac: "Fretboard length", rail_stiffness: "Fret hardness",
  bell_ratio_exp: "Bell size", width_mm: "Tube width", gamma: "Blowing pressure", f_reed: "Reed frequency",
  finger_ms: "Finger travel time", tongue_ms: "Tongue on the reed", trill_rate: "Trill speed",
  q_reed: "Reed resonance", wall_zeta: "Wall hardness", mic_position: "Mic position",
  sharpness: "Rosin (friction sharpness)", tension: "Head tension",
};

// Per-model slider re-ranging (min/max/step/fixed/val) applied on model switch. The backend mirrors
// these caps. Two params carry DIFFERENT physical meaning per model and must be re-ranged + reset:
// κ (string stiffness ~1 vs plate bending speed ~20) and ρ (areal kg/m² for string/membrane/plate
// vs volumetric kg/m³ for the von Kármán plate). _default restores the string family's values so a
// switch back off plate/vk resets them. A spec's `val` is (re)applied on every model switch; params
// with no `val` in the spec persist and are only clamped into range.
const MODEL_RANGES = {
  // Amplitude IS this model's independent variable (the shift scales as A²), so it leads the panel.
  // The string path's inherited 1e-3 would render a 0.8-cent near-null; 0.02 gives ~270 cents. The
  // caps are cost- and honesty-driven: every step runs a tension root-find (~2x a 2D membrane step),
  // and dT/T0 is bounded server-side to keep the mode below its parametric-breakup threshold.
  tension: { N: { max: 256, val: 128 }, kappa: { val: 1.0 }, audio_duration: { max: 3, val: 1 },
             amplitude: { val: 0.02 }, sigma0: { val: 0 }, sigma1: { val: 0 } },
  // The parametric regime crosses the very threshold the Duffing regime must stay under, so its
  // dT/T0 range is the whirl's turned inside out: up to 14, not 2.2. dt_over_t0 is SHARED with the
  // geometric whirl by name because it is the same physical coordinate — the driven mode's tension
  // excess — and the whirl's ceiling exists precisely BECAUSE of the instability shown here. It is
  // fully specified in both places and reset in _default, or a 3.0 set here would leak into the
  // whirl and trip its 2.2 guard on the next render (the leak family, batches 2/3/7/8/12).
  // kappa = 2 and EA = 100 kN are the grid the thresholds were measured on (m=3 edge at dT/T0 ~ 2);
  // EA's min is lifted off 0 because EA = 0 is model #3 exactly — no tension modulation, no pump.
  // N caps at 200: two claim runs plus a sweep, every step a tension root-find (~250 µs).
  "tension:parametric": {
    N: { min: 32, max: 200, val: 128 }, kappa: { val: 2.0 }, EA: { min: 5, val: 100 },
    dt_over_t0: { min: 0.1, max: 14, step: 0.1, fixed: 2, val: 3.0 },
    dt_below: { min: 0.1, max: 14, step: 0.1, fixed: 2, val: 1.5 },
    mode_number: { min: 1, max: 8, step: 1, fixed: 0, val: 3 },
    sigma0: { val: 0 }, sigma1: { val: 0 }, pickup_position: { val: 0.1 },
  },
  // Loss is ON by default here — the OPPOSITE of the tension string above, and load-bearing:
  // sigma0 > 0 lets the note settle to a steady Helmholtz limit cycle instead of growing without
  // bound, and sigma1 > 0 damps the high partials so the corner stays clean (one slip per period)
  // rather than raucous (~18). sigma1's string-path max of 0.01 is far too small for the 0.05 the
  // bow wants, so it is re-ranged. kappa = 0 (a flexible string, f1 = c/2L) isolates the bow
  // physics; lambda = 0.9 keeps a hair of headroom below the Nyquist mode for the coupled solve.
  bow: { N: { max: 256, val: 100 }, lambda: { max: 1.0, val: 0.9 }, kappa: { val: 0.0 },
         sigma0: { val: 0.5 }, sigma1: { max: 0.2, step: 0.005, fixed: 3, val: 0.05 },
         pickup_position: { val: 0.33 }, audio_duration: { max: 3, val: 2 },
         // Musical controls only (string mapping plan §9): the 60,000-step budget holds the 2 s
         // default run at 22.05 kHz, not at 44.1. _default puts it back off this page.
         sample_rate: { val: 22050 } },
  membrane: { N: { max: 100, val: 80 }, lambda: { max: 0.7, val: 0.6 },
              T: { unit: "N/m" }, rho: { unit: "kg/m²" },
              audio_duration: { max: 2, val: 1.5 } },
  // Mallet → drum (model #7): the membrane heatmap path, but the head starts at REST and a lumped
  // mass strikes it. N is capped at 80 (each step also runs a contact root-find) and defaults to
  // 60 for a quick render; loss is OFF by default so the out-of-box verdict is CONSERVATION (drift
  // < 1e-10), the mallet's money test. The felt defaults (K = 5e4, M = 0.02, α = 2.3, v₀ = 3) are
  // the core's canonical rig, where the strike is well-resolved (~48 steps/contact) and the
  // "inefficient point-mass exciter" story reads cleanly: restitution ≈ 1, the head keeps ~0.05 %.
  mallet: { N: { max: 80, val: 60 }, lambda: { max: 0.7, val: 0.5 }, sigma: { val: 0 },
            T: { unit: "N/m" }, rho: { unit: "kg/m²" },
            audio_duration: { max: 2, val: 1 },
            mass: { val: 0.02 }, stiffness: { val: 50000 }, alpha: { val: 2.3 },
            strike_velocity: { val: 3.0 }, hysteresis: { val: 0 } },
  // N = 48 with mu = 2 is the default for BOTH rectangles, and the free plate is why: at the old
  // N = 60, mu = 1 its lossless 1 s render drifted 1.3e-10 and opened red against its own 1e-10 bar
  // (the Python backend did the same before it was retired). Measured on the 1 s default render,
  // 2026-09-28:
  //   supported  N60 mu1 1.35e-11 (76 s)   N48 mu2 1.60e-11 (13 s)
  //   free       N60 mu1 1.32e-10 (86 s)   N48 mu2 1.49e-11 (15 s)
  // It is NOT a `plate:free` entry: supported <-> free must keep the user's sliders (see
  // regimeSwitchRerangs), and a regime key would reset them on every switch. The bar is untouched;
  // a user who drags back to N = 60, mu = 1 on the free plate will see it fail, honestly.
  plate: { N: { max: 80, val: 48 }, mu: { val: 2.0 },
           kappa: { min: 2, max: 80, step: 0.5, fixed: 1, val: 20 },
           rho: { min: 0.001, max: 0.02, step: 0.0005, fixed: 4, val: 0.005, unit: "kg/m²" },
           Lx: { val: 1.0 }, Ly: { val: 1.0 }, audio_duration: { max: 2, val: 1 } },
  // The guitar outline (#5g). Geometry leads: a guitar top is 0.37 x 0.48 m, and the aspect is not
  // decoration — the waist crossing MOVES with it (waist* = 0.18 at Ly/Lx = 1.08, 0.57 at 1.68), so
  // shipping the plate's 1 x 1 square would put the claim somewhere else and quietly.
  // N = 40 with mu = 2 is where a 1 s render fits the work budget (the guitar fills ~54 % of its
  // bounding box, so it is about half a rectangle's cost at the same N).
  // THE STRIKE IS NOT THE RECTANGLE'S, and this is the batch's second trap: past the crossing the
  // fundamental is ODD under the plate's mirror, and a strike on the centre line has EXACTLY zero
  // overlap with every odd mode. The plate's own default pluck_x = 0.4 is one slider step from 0.5
  // and already strikes the fundamental 12x weaker than the second partial. pluck_y matters as much
  // and in the OPPOSITE direction (a strike at the waist shows the bender and hides the twist, one
  // in a bout does the reverse), so 0.25 / 0.35 is a measured compromise, not a preference — and
  // the claim panel reports the overlap rather than hiding the conflict.
  "plate:guitar": {
    Lx: { min: 0.15, max: 0.8, step: 0.01, fixed: 2, val: 0.37 },
    Ly: { min: 0.2, max: 1.0, step: 0.01, fixed: 2, val: 0.48 },
    N: { min: 16, max: 80, val: 40 }, mu: { val: 2.0 },
    waist: { val: 0.42 }, asym: { val: 0.30 },
    pluck_x: { val: 0.25 }, pluck_y: { val: 0.35 },
    audio_duration: { max: 2, val: 1 },
  },
  // f0 is the musical controls' SETTLED pitch here, 100 Hz by the human's call (vk mapping plan
  // §8.8); _default puts the shared slider back at index.html's 110 off this page.
  vk: { N: { min: 8, max: 32, val: 20 },
        rho: { min: 2000, max: 12000, step: 100, fixed: 0, val: 7800, unit: "kg/m³" },
        Lx: { val: 0.3 }, Ly: { val: 0.3 }, audio_duration: { max: 1, val: 0.5 },
        f0: { val: 100 } },
  // The slowest model in the viewer, and irreducibly so: fs is forced ~22x a normal string's by the
  // longitudinal wave (lam_long <= 1) and every step is a 3-field vector Newton solve, so N is capped
  // at 32 and defaults to 16 — the grid the whirl rig uses, where the tongue is refinement-invariant.
  // kappa = 0 (the soft plane; the whirl regime forces it anyway) and loss is OFF: this model's
  // claim is that it CONSERVES straight through a 60x parametric blow-up, which needs sigma = 0.
  // amplitude is capped well below model #9's mode-1 breakup (dT/T0 ~ 4.4 at A = 0.06 here).
  geometric: { N: { min: 8, max: 32, val: 16 }, kappa: { val: 0.0 },
               EA: { min: 5, val: 100 },
               amplitude: { min: 0.0005, max: 0.02, step: 0.0005, fixed: 4, val: 0.004 },
               sigma0: { val: 0 }, sigma1: { val: 0 }, pickup_position: { val: 0.25 } },
  // Sympathetic / coupled strings (J = 2). A closed undriven system, lossless this batch, so it
  // rides the ordinary conservation-drift panel; the CLAIM is the bridge trace in the second panel.
  // K is the shared bridge stiffness (the core's exact dense guard rejects an over-stiff one). N ~
  // 100 matches the diagnose rig; audio is the plucked string's pickup over the slosh.
  sympathetic: { N: { min: 16, max: 160, val: 100 }, lambda: { max: 0.99, val: 0.9 },
                 f0: { val: 98 }, t60_low: { min: 0.05, max: 20, step: 0.05, fixed: 2, val: 3 },
                 K: { val: 8000 }, detune: { val: 0 },
                 pluck_position: { val: 0.3 }, pickup_position: { val: 0.1 },
                 audio_duration: { max: 3, val: 2 } },
  // Transfer regime: a SOFTER bridge is frequency-selective (the resonant transfer is the point), so
  // K resets to 1500 and the detune slider appears (gated OUT of `normal`, where the bit-exact
  // w_b == 0 needs two identical strings).
  "sympathetic:transfer": { K: { val: 1500 }, detune: { val: 0 } },
  // Weinreich two-stage decay: a LOSSY bridge (the body-loss slider, weinreich-only) + a FINE detune.
  // A piano unison is mistuned by a few cents, not semitones, so detune is re-ranged to 0..0.4 semis
  // in 0.01-semi (~1-cent) steps — distinct from transfer's 0..12 semitones. K resets to 6000.
  "sympathetic:weinreich": {
    K: { val: 6000 }, sigma_body: { val: 20 },
    detune: { min: 0, max: 0.4, step: 0.01, fixed: 2, val: 0 },
  },
  // Jawari / buzzing bridge (model #8 curved). Loss is ON by default and load-bearing: "SUSTAINED
  // brightness" is meaningless on a lossless string, where every mode sustains by definition — the
  // signal only exists because sigma0 would darken a clean string while the bridge keeps re-injecting
  // highs. sigma0 also GATES the verdict (0 -> conservation drift through the wrap, > 0 -> passivity
  // + the 2·sigma0 oracle, which survives here because the barrier is elastic and dissipates nothing).
  // amplitude defaults to the test suite's 8 mm, which puts downswing/depth at 3.8 — comfortably
  // above the ~1.5 floor below which the string only grazes the crest. lambda = 0.4 (not the string
  // path's 1.0) gives the coupled contact solve headroom; N = 100 puts ~15 nodes under the bridge,
  // enough to resolve the travelling wrap and well under the dense-solve BLAS cliff.
  jawari: { N: { min: 32, max: 128, val: 100 }, lambda: { min: 0.2, max: 0.9, val: 0.4 },
            amplitude: { min: 0.001, max: 0.04, step: 0.001, fixed: 3, val: 0.008 },
            sigma0: { val: 0.5 }, sigma1: { val: 0 },
            // step MUST be re-ranged with the val: index.html ships step = 0.1 for the long runs of
            // every other model, and a range input SNAPS an off-grid value to its step. Without this
            // the shipped default silently became 0.2 — the browser could not express the 0.24 the
            // tests pin, so the tested config and the rendered one had drifted apart (elevation
            // 3.44x tested vs 2.75x rendered, a hair over the 2.5x gate).
            pickup_position: { val: 0.5 },
            audio_duration: { min: 0.1, max: 1.5, step: 0.01, fixed: 2, val: 0.24 } },
  // Juari / tanpura cotton thread (model #8, a single-node POINT contact). Shares the jawari's
  // loss-ON reason (the buzz is meaningless without decay) and its contact-solve lambda = 0.4 / N.
  // thread_position is the STAR control and defaults to ~0.10 L, the measured sweet spot near the
  // nut. pickup is a GENERIC 0.83 L, not 0.5: at the midpoint the even partials sit on the pickup's
  // own node and never reach it, which flattens the tuning curve. audio_duration re-ranges its step
  // to 0.01 (the jawari's lesson — step 0.1 would snap the tested 0.24 to 0.2) and caps at 0.6 s;
  // the tuning-curve sweep runs at a CANONICAL fixed 0.24 s regardless, so lengthening the sound
  // does not make the map more expensive.
  juari: { N: { min: 32, max: 128, val: 100 }, lambda: { min: 0.2, max: 0.9, val: 0.4 },
           amplitude: { min: 0.001, max: 0.04, step: 0.001, fixed: 3, val: 0.008 },
           sigma0: { val: 0.5 }, sigma1: { val: 0 },
           thread_position: { min: 0.02, max: 0.9, step: 0.01, fixed: 2, val: 0.1 },
           pickup_position: { val: 0.83 },
           audio_duration: { min: 0.2, max: 0.6, step: 0.01, fixed: 2, val: 0.24 } },
  // The fret / flat rail — model #8's other configuration, and the jawari's opposite regime. Shares
  // the jawari's reasons for loss-ON (a lossless string sustains everything, so "the rail brightens
  // it" would be meaningless) and for lambda = 0.4 (headroom for the coupled contact solve), but its
  // OWN caps: N ≤ 100 and audio ≤ 0.6 s are cost, not physics — this is the most expensive model in
  // the viewer per second of audio (~13 s of wall clock per second of sound at N = 100), and the
  // dense |C|x|C| solve is NOT the reason (halving the rail buys only ~20 %); the string step and
  // the rank-m correction dominate. amplitude caps at 2 cm and defaults to the 5 mm the probe and
  // the suite both use, which puts the peak swing over the rail at 5.33 mm against a 2 mm
  // clearance — the 37.5 % ratio that lets this be the first contact model needing NO zoom pane.
  // The rail's own three (clearance / rail_frac / rail_stiffness) live only in index.html, like the
  // jawari's three: no other model reads those names, so there is nothing to re-range and nothing
  // to leak — their steps are set once, on-grid, where they are declared.
  fret: { N: { min: 32, max: 100, val: 100 }, lambda: { min: 0.2, max: 0.9, val: 0.4 },
          amplitude: { max: 0.02, val: 0.005 },
          sigma0: { val: 0.5 },
          // 0.05 L, the measured knee: 78 % of the best available brightness elevation at 2.3x the
          // level of the 0.02 L node. The signature is strongest nearest the termination and the
          // level rises the other way, so this is the trade, not a default inherited by accident.
          pickup_position: { val: 0.05 },
          audio_duration: { min: 0.1, max: 0.6, step: 0.01, fixed: 2, val: 0.4 } },
  // Acoustic bore + bell (the wind leg). The first model here with NO loss slider at all: the
  // bell's radiation is the only loss, and it is BOOKED into Bore.energy(), which is what lets a
  // radiating tube keep the conservation verdict. λ is absent for a different reason — at λ = 1,
  // fs = c₀N/(λL), so steps scale as 1/λ and the budget dies at λ = 0.878 before the reflection
  // run, while the payoff (0.07–0.67 cents) is inaudible. The λ claim is served instead by an
  // eigenvalue panel that needs no time-stepping. N buys the SAMPLE RATE, not just the grid, so
  // cost per second of audio goes as N²; 256/1.5 s is the worst passing render at ~3 s.
  // audio_duration's min is 0.25 because that is where the odd/even gate is measured (the ratio is
  // set by the FFT window, not by physics). animation_window is re-ranged HARD — the shared 0.3 max
  // is a cost hole: at N = 256 even 0.3 s is 52k animation steps on top of the render.
  // Its musical pitch spans the tube's 0.1–2 m at c₀ = 343 (c₀/4L), D3 by default (a B♭ clarinet's
  // lowest note). There is no ring time to set: on a real tube the width decides every partial's
  // (wind loss plan §8, the human's call).
  bore: { N: { min: 32, max: 256, val: 128 }, L: { val: 0.5 },
          f0: { min: 43, max: 857, step: 0.01, fixed: 2, val: 146.83 },
          width_mm: { val: 16 },
          pickup_position: { val: 0.1 },
          bell_ratio_exp: { min: -4, max: 1.4, step: 0.1, fixed: 1, val: -3.5 },
          audio_duration: { min: 0.25, max: 1.5, step: 0.05, fixed: 2, val: 0.5 },
          animation_window: { min: 0.005, max: 0.1, step: 0.005, fixed: 3, val: 0.03 } },
  // The dynamic reed on that same tube. Inherits the bore's N / L / window ranges for the bore's
  // reasons, and adds the reed's own three. The bell default is RAISED from the bore's -3.5 to
  // -2.6: at a near-lossless bell the note speaks so easily that the threshold sits below the
  // slider's interesting range, and the point of this model is to show the onset. audio_duration
  // caps at 1.0 (not the bore's 1.5) because the reed needs no ring-down — it settles in ~0.04 s
  // and the window we want is the settled TAIL.
  // Musical (wind mapping plan §6): the reed plays flat of its tube, so its pitch tops out below
  // the bore's (a refusal names this reed's reach); D3 as on the bore, the agent's call.
  reed: { N: { min: 32, max: 256, val: 128 }, L: { val: 0.5 },
          f0: { min: 43, max: 800, step: 0.01, fixed: 2, val: 146.83 },
          width_mm: { val: 16 },
          gamma: { min: 0.05, max: 1.0, step: 0.01, fixed: 2, val: 0.51 },
          f_reed: { min: 1000, max: 3500, step: 50, fixed: 0, val: 2500, unit: "Hz" },
          q_reed: { min: 1, max: 12, step: 0.5, fixed: 1, val: 4 },
          bell_ratio_exp: { min: -4, max: 1.4, step: 0.1, fixed: 1, val: -2.6 },
          audio_duration: { min: 0.2, max: 1.0, step: 0.05, fixed: 2, val: 0.5 },
          animation_window: { min: 0.005, max: 0.1, step: 0.005, fixed: 3, val: 0.03 } },
  // String → modal body + radiation (batch 12): the first coupled-resonator + far-field model. A
  // fixed/free string terminated on a lumped modal body through a linear bridge SPRING. λ < 1 is
  // HARD-required (the string Nyquist mode is marginal at λ = 1 and the spring pushes it unstable),
  // so lambda is capped at 0.99 with 0.9 the default. bridge_stiffness is the STAR control and is
  // re-ranged HARD from the jawari's contact scale: the exact dense stability guard trips at
  // ~21.5k N/m on this rig (the string alone already sits at 3.24 of the 4.0 limit at K = 0), so the
  // slider is [0, 19k] with margin and an over-stiff spring surfaces as a clean construction error.
  // sigma_body defaults 0 — the σ = 0 conservation headline is the first view (raise it for the
  // passive, multi-rate coupled decay). audio_duration caps at 3 s (BODY_AUDIO_MAX). Because
  // gatherParams ships every slider, bridge_stiffness must reset to the jawari range one level up in
  // _default, or a body → jawari switch would render a 100× soft jawari bridge with nothing on
  // screen to say so (the recurring leak; the reverse — jawari's 2e6 into the body's 21.5k guard —
  // is caught by this model's override below).
  // The musical controls (string mapping plan §17, the agent's calls): 98 Hz, because the shared
  // 110 Hz sits on the body's first mode, a wolf; the ring time from the solver's 0.05 s floor.
  body: { N: { min: 16, max: 160, val: 100 },
          f0: { val: 98 }, t60_low: { min: 0.05, max: 20, step: 0.05, fixed: 2, val: 3 },
          lambda: { min: 0.5, max: 0.99, step: 0.01, fixed: 2, val: 0.9 },
          bridge_stiffness: { min: 0, max: 19000, step: 500, fixed: 0, val: 8000, unit: "N/m" },
          sigma_body: { val: 0 },
          distance: { min: 0.5, max: 4.0, step: 0.1, fixed: 1, val: 1.0 },
          pluck_position: { val: 0.3 },
          audio_duration: { min: 0.2, max: 3.0, step: 0.1, fixed: 1, val: 2.0 } },
  // String -> DISTRIBUTED plate body (batch 13): batch 12's lumped body swapped for a grid Plate, so
  // the third stage finally has a PICTURE (the soundboard/cymbal ringing on the heatmap). ONE model
  // key with a supported/free boundary domain (ranging is domain-conditional; the standalone plate
  // does the same). Measured (platebody-viewer-probe): the exact Sherman-Morrison guard ceiling
  // K_c ~ 13,968 N/m is the SAME for both boundaries (the string end-node term dominates) and SHRINKS
  // with n_plate, so bridge_stiffness is ONE range [0, 12000] (default 3000, the core's own default,
  // a big visible slosh well under K_c) and a high-N x high-K corner trips the exact guard -> clean
  // error. lambda < 1 HARD-required (as the body). n_plate is the plate grid (8..24, default 16 =
  // 17x17, reads the low Chladni pattern, renders in budget). sigma_plate gates the verdict (0 ->
  // conservation drift, > 0 -> passivity, no 2σ oracle -- the off-modal coupled decay is multi-rate).
  // Every re-ranged param (bridge_stiffness, n_plate, sigma_plate, distance) resets in _default.
  platebody: { N: { min: 16, max: 160, val: 100 },
               // Musical (plan §18): 55 Hz plays clean on both edges of the default plate, and
               // renders fastest (the agent's call); 98 Hz, the other coupled pages', is a wolf here.
               f0: { val: 55 }, t60_low: { min: 0.05, max: 20, step: 0.05, fixed: 2, val: 3 },
               lambda: { min: 0.5, max: 0.99, step: 0.01, fixed: 2, val: 0.9 },
               bridge_stiffness: { min: 0, max: 12000, step: 250, fixed: 0, val: 3000, unit: "N/m" },
               n_plate: { min: 8, max: 24, step: 1, fixed: 0, val: 16 },
              // The guitar outline's two knobs. index.html's home IS the guitar regime's range, so
              // _default only needs a base + val for the leak family — gatherParams ships every
              // slider, so without a reset a guitar → rectangle switch would carry a stale waist
              // into a payload that ignores it, and back in stale on the next visit.
              waist: { min: 0, max: 0.88, step: 0.005, fixed: 3, val: 0.42 },
              asym: { min: 0, max: 0.8, step: 0.01, fixed: 2, val: 0.30 },
               sigma_plate: { val: 0 },
               distance: { min: 0.5, max: 4.0, step: 0.1, fixed: 1, val: 1.0 },
               pluck_position: { val: 0.3 },
               audio_duration: { min: 0.2, max: 3.0, step: 0.1, fixed: 1, val: 2.0 } },
  // String -> a RADIATION-LOADED body (batch 15): batch 12's rig with the body wrapped in a
  // RadiatedBody, so the air pushes BACK and the energy it takes is BOOKED. radiation_R is the star
  // control, linear [0, 300] step 1 — the panel's log-axis sweep carries the decades a linear slider
  // cannot, and the three positions that matter are all reachable: 0 (decouples the air, and the
  // render is then bit-identical to `body`), the 2-10 basin (fastest drain), and 133 = the free-space
  // monopole R_a at the first body mode (110 Hz), which is the shipped default. bridge_stiffness and
  // the rest inherit the body's ranges verbatim, since it IS the body's rig; radiation_R resets in
  // _default like every re-ranged param (gatherParams ships every slider, hidden ones included).
  radbody: { N: { min: 16, max: 160, val: 100 },
             f0: { val: 98 }, t60_low: { min: 0.05, max: 20, step: 0.05, fixed: 2, val: 3 },
             lambda: { min: 0.5, max: 0.99, step: 0.01, fixed: 2, val: 0.9 },
             bridge_stiffness: { min: 0, max: 19000, step: 500, fixed: 0, val: 8000, unit: "N/m" },
             radiation_R: { min: 0, max: 300, step: 1, fixed: 0, val: 133, unit: "Pa·s/m³" },
             sigma_body: { val: 0 },
             distance: { min: 0.5, max: 4.0, step: 0.1, fixed: 1, val: 1.0 },
             pluck_position: { val: 0.3 },
             audio_duration: { min: 0.2, max: 3.0, step: 0.1, fixed: 1, val: 2.0 } },
  // Batch 17. Same rig as radbody above, so everything but the air is copied verbatim — and
  // radiation_R is deliberately RE-RANGED 44×, because its meaning changed with the load class:
  // radbody's R is the COMPACT-source resistance at one frequency, this one is the SATURATED
  // plane-wave rho0*c0/S. Both models accept the param, which makes this the leak family's worst
  // case; _default restores radbody's [0, 300] on the way out and MODEL_RANGES.radbody re-asserts
  // it on the way in. The default 13146.4 is the 5 cm sphere, whose corner (1091.8 Hz) sits above
  // all four body modes — which is the whole reason Re Z_a still climbs across them. Reaching
  // batch 15 exactly is a dial-able setting: air_corner 0 + radiation_R 133 + radiation_weight 1.
  airload: { N: { min: 16, max: 160, val: 100 },
             lambda: { min: 0.5, max: 0.99, step: 0.01, fixed: 2, val: 0.9 },
             bridge_stiffness: { min: 0, max: 19000, step: 500, fixed: 0, val: 8000, unit: "N/m" },
             radiation_R: { min: 0, max: 20000, step: 0.1, fixed: 1, val: 13146.4,
                            unit: "Pa·s/m³" },
             air_corner: { min: 0, max: 3000, step: 0.1, fixed: 1, val: 1091.8, unit: "Hz" },
             radiation_weight: { min: 0.005, max: 1.0, step: 0.005, fixed: 3, val: 0.05 },
             sigma_body: { val: 0 },
             distance: { min: 0.5, max: 4.0, step: 0.1, fixed: 1, val: 1.0 },
             pluck_position: { val: 0.3 },
             audio_duration: { min: 0.2, max: 3.0, step: 0.1, fixed: 1, val: 2.0 } },
  // The room. N's ceiling is not a preference: fs is the ROOM's (fs = c0/(lambda_air h)), so the
  // string's lambda = cN/(L fs) is DERIVED, and past ~110 at the default h it crosses 1 and the
  // backend refuses. audio_duration is short for a measured reason — the room costs ~14 s of
  // wall-clock per simulated second, so the shipped 0.6 s is already an ~8.6 s render.
  airbox: { N: { min: 16, max: 140, val: 100 },
            bridge_stiffness: { min: 0, max: 19000, step: 500, fixed: 0, val: 8000, unit: "N/m" },
            sigma_body: { val: 0 },
            pluck_position: { val: 0.3 },
            audio_duration: { min: 0.1, max: 2.0, step: 0.05, fixed: 2, val: 0.6 } },
  // Every range here is a MEASURED limit, not a taste, and two of them are stability limits.
  // air_h [9, 12.5] mm: the room sets the sample rate and the plate's Picard iteration needs
  // it — at h = 14 mm the iteration stops converging and at h >= 17 mm it is an immediate NaN,
  // so the shipped `airbox` default of 30 mm cannot host this plate at any room size.
  // w_over_e caps at 3.0 against vk's own 6.0: 3.2 still runs (at 109 of 120 sweeps) and 3.4
  // is DEAD. It is a cliff, not a slope, which is why the cap is well under the last value
  // that worked. audio_duration is a 120 ms BURST rather than a note — the same gate.
  vkroom: { room_size: { min: 0.25, max: 0.6, step: 0.01, fixed: 2, val: 0.35, unit: "m cube" },
            air_h: { min: 0.009, max: 0.0125, step: 0.0001, fixed: 4, val: 0.0114, unit: "m" },
            wall_zeta: { min: 0.5, max: 50, step: 0.5, fixed: 1, val: 4.0 },
            plate_N: { min: 8, max: 16, step: 1, fixed: 0, val: 16 },
            mic_position: { min: 0.15, max: 1.0, step: 0.01, fixed: 2, val: 0.75 },
            w_over_e: { min: 0.05, max: 3.0, step: 0.05, fixed: 2, val: 3.0, unit: "×e" },
            audio_duration: { min: 0.02, max: 0.3, step: 0.01, fixed: 2, val: 0.12 } },
  // The drum in a room (membrane mapping plan §13): the server's own ranges. N's floor of 12 is
  // measured — below it the grid splits the (2,1) pair too far to be read as one mode — and the
  // 0.35 s default is the shortest run whose spectrum resolves the grid's split pairs (~3 Hz).
  // The default renders in ~5 s.
  drumroom: { T: { min: 200, max: 10000, step: 10, fixed: 0, val: 3000, unit: "N/m" },
              rho: { min: 0.05, max: 1.0, step: 0.01, fixed: 2, val: 0.26, unit: "kg/m²" },
              radius: { min: 0.05, max: 0.3, step: 0.01, fixed: 2, val: 0.12, unit: "m" },
              N: { min: 12, max: 40, val: 24 },
              sigma: { val: 0 },
              room_size: { min: 0.3, max: 0.8, step: 0.01, fixed: 2, val: 0.48, unit: "m cube" },
              air_h: { min: 0.010, max: 0.025, step: 0.0005, fixed: 4, val: 0.0165, unit: "m" },
              mic_position: { min: 0.15, max: 1.0, step: 0.01, fixed: 2, val: 0.75 },
              audio_duration: { min: 0.05, max: 1.0, step: 0.05, fixed: 2, val: 0.35 } },
  // Regime-level ranges, keyed "model:domain" and merged AFTER the model spec (see
  // applyModelRanges). The phantom regime is the first customer and needs both: κ = 8 is its
  // microscope (the geometric model defaults κ = 0, which is a HARMONIC string — every phantom
  // would coincide with a partial exactly and the panel would render its own opposite), and N = 32
  // is the test rig's grid, which the viewer copies so it inherits the suite's validation.
  // The same "every param a regime re-ranges must reset one level up" discipline as _default:
  // MODEL_RANGES.geometric already resets κ → 0 and N → 16, so switching regime away restores them.
  "geometric:phantom": { kappa: { val: 8.0 }, N: { val: 32 }, amplitude: { val: 0.0015 } },
  // `amplitude` is shown only for the tension string, but gatherParams sends every slider — so it
  // must reset to the linear string path's historical 1e-3 on switch, or those models would silently
  // re-render at the tension default (a pure scale for a linear model, but not bit-for-bit).
  // Every param a model above re-ranges must be reset here to its index.html default, or it leaks
  // into the next model on switch (gatherParams sends every slider, hidden ones included). sigma0/
  // sigma1/pickup_position joined `amplitude` when the bow arrived: the bow needs sigma1 = 0.05,
  // which is 25x the damped string's default AND outside its own slider max of 0.01, so without
  // the reset a bow → damped switch would silently render a wildly over-damped string on a stale
  // range. (This also fixes the same leak tension's sigma0 = 0 already had.)
  // amplitude and EA are re-ranged by BOTH nonlinear string models, so both reset here.
  // The jawari re-ranges the LOWER bound of lambda (0.2 — the contact solve wants headroom) and of
  // audio_duration (0.1 s — its runs are short and expensive), and applyModelRanges only rewrites a
  // bound the spec actually names. So both mins are reset here to index.html's values; without them
  // a jawari → anything switch leaves the next model able to select a lambda or duration its own
  // path never intended. The `val`-only leak, one field over. audio_duration also resets step and
  // fixed, because the jawari has to narrow BOTH (see its spec) and a stale 0.01 step would leave
  // every other model's multi-second slider crawling in hundredths.
  _default: { N: { min: 16, max: 512 }, lambda: { min: 0.5, max: 2.0, val: 1.0 },
              // vkroom re-ranges these four; index.html's homes are the airbox's and the vk
              // plate's. Without the reset, a vkroom → vk switch would leave w_over_e capped
              // at 3.0 (vk's own ceiling is 6.0) and a vkroom → airbox switch would leave the
              // room at a 0.35 m cube on a 9 mm grid — legal for neither.
              w_over_e: { min: 0.1, max: 6, step: 0.1, fixed: 1, val: 2.0, unit: "×e" },
              // The drum in a room re-ranges T and the radius (index.html's homes are the strings'
              // and the drum's); without these a drumroom → membrane switch would leave a 0.12 m
              // drum on a 0.3 m ceiling and the strings on a 3000 N tension.
              T: { min: 20, max: 800, step: 1, fixed: 0, val: 200, unit: "N" },
              radius: { min: 0.2, max: 1.0, step: 0.05, fixed: 2, val: 0.5, unit: "m" },
              room_size: { min: 0.5, max: 2.5, step: 0.05, fixed: 2, val: 1.0,
                           unit: "× (1.2·0.9·0.8 m)" },
              air_h: { min: 0.02, max: 0.10, step: 0.005, fixed: 3, val: 0.03, unit: "m" },
              wall_zeta: { min: 0.1, max: 50, step: 0.1, fixed: 1, val: 3.0 },
              plate_N: { min: 8, max: 16, step: 1, fixed: 0, val: 16 },
              // The gong's musical page sets the shared pitch to 100 Hz, the bore re-ranges it to
              // its tube's 0.1–2 m; index.html's home.
              f0: { min: 27.5, max: 1000, step: 0.01, fixed: 2, val: 110 },
              // The coupled pages re-range the ring time to the solver's 0.05 s floor; index.html's home.
              t60_low: { min: 0.1, max: 20, step: 0.1, fixed: 1, val: 3 },
              // The bow's musical page sets the shared sample rate to 22.05 kHz; the home is 44.1.
              sample_rate: { val: 44100 },
              kappa: { min: 0, max: 8, step: 0.05, fixed: 2, val: 1.0 },
              // A string's density is per length; the sheets (membrane, plate) name theirs per area.
              rho: { min: 0.001, max: 0.02, step: 0.0005, fixed: 4, val: 0.005, unit: "kg/m" },
              amplitude: { min: 0.001, max: 0.06, step: 0.001, fixed: 3, val: 0.001 },
              EA: { min: 0, val: 100 },
              sigma0: { min: 0, max: 20, step: 0.1, val: 1.0 },
              sigma1: { min: 0, max: 0.01, step: 0.0001, fixed: 4, val: 0.002 },
              pickup_position: { val: 0.1 },
              // Shared by the geometric whirl and the tension string's parametric regime, which
              // re-range it to 2.2 and 14 respectively. These are index.html's (the whirl's) values,
              // so a parametric → whirl switch cannot leave a 3.0 sitting above the whirl's guard.
              dt_over_t0: { min: 0.1, max: 2.2, step: 0.05, fixed: 2, val: 1.5 },
              K: { min: 500, max: 10000, step: 100, fixed: 0, val: 8000 },
              detune: { min: 0, max: 12, step: 0.1, fixed: 1, val: 0 },
              sigma_body: { min: 0, max: 80, step: 1, fixed: 0, val: 0, unit: "s⁻¹" },
              // bridge_stiffness is SHARED between the jawari (contact bridge, ~2e6 N/mᵅ) and the
              // body (linear spring, ~8k N/m) with wildly different ranges. Its index.html home is
              // the jawari's, so _default restores the jawari range/val whenever a body → jawari (or
              // body → anything) switch leaves the slider on the body's [0, 19k]; MODEL_RANGES.body
              // re-overrides on the way in. distance is body-only (nothing else reads it) but is
              // reset here too so its slider display returns to 1 m on switch-away. The leak family:
              // every param a model re-ranges resets one level up, or gatherParams ships it stale.
              bridge_stiffness: { min: 200000, max: 8000000, step: 100000, fixed: 0, val: 2000000,
                                  unit: "N/mᵅ" },
              distance: { min: 0.5, max: 4.0, step: 0.1, fixed: 1, val: 1.0 },
              // platebody's two new params (batch 13): n_plate (the plate grid) and sigma_plate (the
              // plate loss). Their index.html home IS platebody's range, so _default just needs a
              // sane base + val for the leak family — gatherParams ships every slider, so without a
              // reset a platebody -> other switch would carry a stale plate grid/loss into a model
              // that ignores them (harmless there) OR back in (re-overridden by MODEL_RANGES.platebody).
              n_plate: { min: 8, max: 24, step: 1, fixed: 0, val: 16 },
              // The guitar outline's two knobs. index.html's home IS the guitar regime's range, so
              // _default only needs a base + val for the leak family — gatherParams ships every
              // slider, so without a reset a guitar → rectangle switch would carry a stale waist
              // into a payload that ignores it, and back in stale on the next visit.
              waist: { min: 0, max: 0.88, step: 0.005, fixed: 3, val: 0.42 },
              asym: { min: 0, max: 0.8, step: 0.01, fixed: 2, val: 0.30 },
              sigma_plate: { min: 0, max: 80, step: 1, fixed: 0, val: 0, unit: "s⁻¹" },
              // radbody's radiation resistance (batch 15). Its index.html home IS radbody's range,
              // so this is the leak-family reset: no other model reads radiation_R, but the slider
              // is still shipped by gatherParams, and a stale value would come back on re-entry
              // rather than the measured default.
              radiation_R: { min: 0, max: 300, step: 1, fixed: 0, val: 133, unit: "Pa·s/m³" },
              // airload's two (batch 17). Their index.html home IS airload's range, so like
              // n_plate/sigma_plate these only need a sane base + val here — but they DO need one,
              // because gatherParams ships every slider including hidden ones, and a stale corner
              // or weight coming back on re-entry would silently replace the measured default.
              air_corner: { min: 0, max: 3000, step: 0.1, fixed: 1, val: 1091.8, unit: "Hz" },
              radiation_weight: { min: 0.005, max: 1.0, step: 0.005, fixed: 3, val: 0.05 },
              audio_duration: { min: 0.2, max: 6, step: 0.1, fixed: 1, val: 2 },
              // L and animation_window joined when the bore arrived: it is the first model to
              // re-range EITHER (L → 0.5 m, and the animation window down to a 0.1 s max because
              // its own budget cannot cover the shared 0.3). Without these resets a bore → string
              // switch would leave a 0.5 m string on a window slider that could no longer reach
              // 0.06 s. Same `val`-only leak the jawari's mins had, two fields over.
              L: { min: 0.25, max: 2.0, step: 0.05, val: 1.0 },
              // The reed's three, and the bell exponent it re-ranges — the leak family's fifth
              // member. gatherParams sends every slider including hidden ones, so a reed → bore
              // switch would otherwise ship the reed's raised bell default (-2.6) as the bore's,
              // quietly rendering a different tube with nothing on screen to say so.
              gamma: { min: 0.05, max: 1.0, step: 0.01, fixed: 2, val: 0.51 },
              f_reed: { min: 1000, max: 3500, step: 50, fixed: 0, val: 2500, unit: "Hz" },
              q_reed: { min: 1, max: 12, step: 0.5, fixed: 1, val: 4 },
              bell_ratio_exp: { min: -4, max: 1.4, step: 0.1, fixed: 1, val: -3.5 },
              animation_window: { min: 0.01, max: 0.3, step: 0.005, fixed: 3, val: 0.06 } },
};

// Secondary select repurposed per model: geometry (membrane), boundary (plate / von Kármán) or
// REGIME (the geometric string — three claims, one string, cheapest first).
const DOMAIN_MODELS = ["membrane", "mallet", "plate", "vk", "geometric", "sympathetic", "bore",
                       "reed", "platebody", "tension", "airbox", "vkroom", "drumroom", "damped"];
const DOMAIN_OPTS = {
  // The damped string's select carries the CONTROL SET, not a physical regime. Physics leads so a
  // returning user finds the sliders they had; "musical" maps pitch and ring times onto T, κ, σ₀,
  // σ₁ server-side (parameter-mapping plan §6) and hides those four.
  damped: [["physical", "Physics — T, κ, σ₀, σ₁"],
           ["musical", "Musical — pitch, inharmonicity, ring times"]],
  membrane: [["circle", "Circle (drumhead)"], ["rectangle", "Rectangle"]],
  mallet: [["circle", "Circle (drumhead)"], ["rectangle", "Rectangle"]],
  // The plate's select gains a third value that carries a SHAPE where the other two carry a
  // boundary, and that reads as a mixed axis until you notice the three options are exactly the
  // three plates that exist: a simply-supported guitar is refused by the core with a reason
  // (B = L @ L makes its spectrum the membrane's squared), so "guitar" can only mean "guitar, free".
  // The membrane's select is a shape too — this is that precedent, not a new convention.
  plate: [["supported", "Simply-supported (#5)"], ["free", "Free edge — Chladni (#5b)"],
          ["guitar", "Guitar outline — free (#5g)"]],
  // The plate-as-body boundary: the free cymbal LEADS (the batch's headline — the biggest slosh and
  // the curved-Chladni ring you watch), the supported soundboard is the canonical guitar-body case.
  platebody: [["free", "Free cymbal — Chladni (#5b)"], ["supported", "Soundboard (#5)"]],
  vk: [["supported", "Supported gong (#6)"], ["free", "Free-edge cymbal (#6)"]],
  // vkroom's select carries the TIER, not the boundary, and that is a measured decision. The
  // claim is a COMPARISON between a plate flush in a wall and one hung in mid-air, so the tier
  // is the axis that has to be dialable. The boundary is pinned to free (the honest cymbal):
  // the supported gong RUNS at this rig but resolves only 6 of 225 modes, on which the
  // separation collapses to 3.8x baffled and runs BACKWARDS suspended (0.3x) — a six-mode band
  // is noise, so it is refused rather than shipped under this batch's headline.
  vkroom: [["suspended", "Hung cymbal — radiates BOTH faces (#6)"],
           ["baffled", "Gong flush in a wall — baffled (#6)"]],
  // The drum in a room's select is its MOUNTING too (membrane mapping plan §13). Baffled leads: it
  // is the smaller shift of the two (~3.9 semitones flat hung, ~2.7 set in a wall, measured).
  drumroom: [["baffled", "Set in a wall — baffled (one face radiates)"],
             ["suspended", "Hung in mid-air — both faces radiate"]],
  // The tension string's two regimes are two sides of ONE threshold. Duffing leads: it is the
  // measurable, oracle-backed claim, and it is only honest BELOW the tongue — which is exactly what
  // `parametric` crosses. The server-side dT/T0 ceiling that refuses the Duffing panel is not
  // relaxed; this regime is where it points.
  tension: [["duffing", "Duffing shift — below the tongue"],
            ["parametric", "Parametric breakup — across it"]],
  geometric: [["rotating", "Rotating wave — exact circle"],
              ["planar", "Planar — max|w| = 0 exactly"],
              ["whirl", "Whirling — the Mathieu tongue"],
              ["phantom", "Phantom partials — the bridge force"]],
  sympathetic: [["normal", "Normal modes — the bridge oracle"],
                ["transfer", "Sympathetic transfer"],
                ["weinreich", "Weinreich two-stage decay"]],
  // The bore's secondary select is the far END of the tube, and it is what drawBore switches on.
  // Radiating is the default: a σ = 0 closed-open tube with no bell rings forever at constant
  // amplitude, a sustained buzz that never decays (loss-default-ON, the bow's and jawari's rule).
  // The ideal open end is kept as the lossless contrast — a perfect mirror, nothing radiates.
  reed: [["radiating", "Open to the room — sound leaves"],
         ["open", "Ideal open end (lossless)"]],
  bore: [["radiating", "Open to the room — sound leaves"],
         ["open", "Ideal open end (r = −1)"]],
  // The room's walls. Rigid leads because it is the conservative case and this batch's headline is
  // a conservation claim. "open" is NOT the lossy one it looks like: Z = 0 is pressure-release, it
  // reflects with inversion and dissipates exactly nothing (measured 0.0), so it sits on the same
  // 1e-10 bar as rigid. Only "absorbing" takes energy, and only it exposes ζ.
  airbox: [["rigid", "Rigid walls (Z = ∞) — conservative"],
           ["absorbing", "Absorbing walls (ζ) — the only lossy one"],
           ["open", "Pressure-release (Z = 0) — reflects, loses nothing"]],
};
const DOMAIN_LABELS = { membrane: "Domain", mallet: "Drum shape", geometric: "Regime",
                        sympathetic: "Regime", bore: "Far end", reed: "Far end",
                        platebody: "Body edge", tension: "Regime", airbox: "Walls",
                        damped: "Controls",
                        // not "Boundary": the boundary is PINNED to free here and
                        // the select carries the mounting instead.
                        vkroom: "Mounting", drumroom: "Mounting" };

// A second secondary select, for a model whose `domain` select already carries something else:
// the plate's CONTROL SET (plate mapping plan §7) — its domain means supported / free / guitar.
// frozen.rs's coverage guard reads this table as well as DOMAIN_OPTS, so a control set cannot ship
// without a test that covers it.
const CONTROL_OPTS = {
  plate: [["physical", "Physics — κ, ρ, μ, σ"],
          ["musical", "Musical — material, pitch or thickness, ring times"]],
  // The drum's domain select already means circle / rectangle (membrane mapping plan §6); the
  // mallet page builds its drum the same way.
  membrane: [["physical", "Physics — T, ρ, λ, σ"],
             ["musical", "Musical — head, pitch or tension, ring times"]],
  mallet: [["physical", "Physics — T, ρ, λ, σ"],
           ["musical", "Musical — head, pitch or tension, ring times"]],
  // In the room the ROOM sets the sample rate, so λ is a read-out in both sets.
  drumroom: [["physical", "Physics — T, ρ, σ"],
             ["musical", "Musical — head, pitch or tension, ring times (met in vacuo)"]],
  // The gong's domain select already means supported gong / free cymbal (vk mapping plan §6). Its
  // musical set takes a metal and the SETTLED pitch: a harder strike starts above it.
  vk: [["physical", "Physics — E, e, ν, ρ, σ"],
       ["musical", "Musical — metal, settled pitch or thickness, ring times"]],
  // The bow's string and the tension string (string mapping plan §7): `controls`, not `domain`,
  // because the tension string's domain is its regime. The tension string's pitch is the SETTLED
  // note, and its musical set is for the Duffing regime only (the parametric one is lossless).
  bow: [["physical", "Physics — T, κ, σ₀, σ₁"],
        ["musical", "Musical — pitch, inharmonicity, ring times"]],
  tension: [["physical", "Physics — T, κ, EA, σ₀, σ₁"],
            ["musical", "Musical — string gauge, settled pitch, ring times (Duffing)"]],
  // The ideal string keeps λ = 1 and the sample rate follows the pitch (string mapping plan §8.2);
  // the barrier pages' flexible string takes the sample-rate slider (plan §13). One ring time each.
  ideal: [["physical", "Physics — T, ρ, λ, σ"],
          ["musical", "Musical — pitch, ring time (λ = 1, fs follows the pitch)"]],
  // The stiff string has one loss: its ring time is the fundamental's, and the anchor's is read
  // out (plan §14).
  stiff: [["physical", "Physics — T, κ, σ"],
          ["musical", "Musical — pitch, inharmonicity, one ring time"]],
  jawari: [["physical", "Physics — T, ρ, λ, σ₀"], ["musical", "Musical — pitch, ring time"]],
  juari: [["physical", "Physics — T, ρ, λ, σ₀"], ["musical", "Musical — pitch, ring time"]],
  fret: [["physical", "Physics — T, ρ, λ, σ₀"], ["musical", "Musical — pitch, ring time"]],
  // The strings on a bridge (plan §16–§17): the pitch is the note the COUPLED instrument plays.
  body: [["physical", "Physics — T, ρ, λ"], ["musical", "Musical — the played pitch, ring time"]],
  radbody: [["physical", "Physics — T, ρ, λ"],
            ["musical", "Musical — the played pitch, ring time"]],
  sympathetic: [["physical", "Physics — T, ρ, λ"],
                ["musical", "Musical — the played pitch, ring time"]],
  platebody: [["physical", "Physics — T, ρ, λ"],
              ["musical", "Musical — the played pitch, ring time"]],
  // The wind pages (wind loss plan §8): a pitch and a width on a tube with real losses. On the
  // reed's the pitch is the note the reed PLAYS — the tube is searched until it lands there.
  bore: [["physical", "Physics — L, losses"],
         ["musical", "Musical — pitch, tube width"]],
  reed: [["physical", "Physics — L, losses"],
         ["musical", "Musical — the played pitch, tube width"]],
};

// The strings whose musical controls are a pitch and ONE ring time (string mapping plan §13).
const ONE_RING_MODELS = ["ideal", "jawari", "juari", "fret"];

// The strings on a bridge, whose musical pitch is solved through the coupling (plan §16–§17).
const COUPLED_MODELS = ["body", "radbody", "sympathetic", "platebody"];

// The models whose drum takes the head-and-pitch musical controls (the drum in a room among them).
const DRUM_MODELS = ["membrane", "mallet", "drumroom"];

// The plate material menu's woods (`plate_tuning::PRESETS`'s orthotropic entries), which the gong's
// musical controls hide: the von Kármán plate is isotropic only.
const WOODS = ["sitka spruce", "engelmann spruce", "western redcedar", "sugar maple",
               "douglas-fir"];

// Whether model m's musical controls are on: the damped string carries them on its domain select,
// the plate and the drums on the controls select.
function musicalOn(m) {
  if (m === "damped") return domainSel.value === "musical";
  if (m === "plate" || m === "vk" || m === "bow" || m === "stiff" || ONE_RING_MODELS.includes(m)
      || DRUM_MODELS.includes(m) || COUPLED_MODELS.includes(m) || m === "bore" || m === "reed") {
    return !!controlsSel && controlsSel.value === "musical";
  }
  if (m === "tension") {
    return !!controlsSel && controlsSel.value === "musical" && domainSel.value === "duffing";
  }
  return false;
}

// The tension string's parametric regime takes no musical controls (its losses are zero).
function lossesRefused() {
  return modelSel.value === "tension" && domainSel.value === "parametric";
}

function populateControls(model) {
  const opts = CONTROL_OPTS[model];
  if (!opts || !controlsSel) return;
  const prev = controlsSel.value;
  controlsSel.innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  if (opts.some(([v]) => v === prev)) controlsSel.value = prev;
}

// Whether the wind page's tube has real losses: always with the musical controls (the human's call),
// by the switch with the physics ones.
function realTube() {
  const m = modelSel.value;
  return (m === "bore" || m === "reed")
    && (musicalOn(m) || $("wind-losses").value === "real");
}

// That tube's shape. A cone's or a bell's width is the narrow end's and stops at 20 mm (the server's
// limits): they open to 3.5 and 3 times that. `note` is the ideal first partial, in c₀/L.
const TUBE_SHAPES = {
  cylinder: { ratio: 1, note: 0.25 },
  cone: { ratio: 3.5, note: 0.405 },
  bell: { ratio: 3, note: 0.283 },
};
function tubeShape() {
  return realTube() ? $("wind-shape").value : "cylinder";
}
// The reed's fingers: "" is a tube without holes, else a letter per hole from the reed down, x for a finger
// on it and o for one lifted. The seven that lift from the open end up are a major scale, and lead the list.
const FINGERS = 6;
const fingerDots = (f) => [...f].map((c) => (c === "x" ? "●" : "○")).join("");
function buildFingers() {
  const names = ["do — every finger down", "re", "mi", "fa", "sol", "la", "ti — every finger lifted"];
  const options = [["", "None"]];
  names.forEach((name, n) => options.push(["x".repeat(FINGERS - n) + "o".repeat(n), name]));
  const scale = options.map(([f]) => f);
  for (let bits = 0; bits < 2 ** FINGERS; bits++) {
    const f = bits.toString(2).padStart(FINGERS, "0").replace(/0/g, "x").replace(/1/g, "o");
    if (!scale.includes(f)) options.push([f, `cross-fingering ${fingerDots(f)}`]);
  }
  $("wind-fingers").innerHTML = options.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  for (let i = 0; i < FINGERS; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.addEventListener("click", () => {
      const f = [...$("wind-fingers").value];
      f[i] = f[i] === "x" ? "o" : "x";
      $("wind-fingers").value = f.join("");
      $("wind-fingers").dispatchEvent(new Event("change", { bubbles: true }));
    });
    $("finger-row").append(b);
  }
}
// Tone holes are the reed's, on a cylinder or a cone with real losses.
const canHaveHoles = () => modelSel.value === "reed" && realTube() && tubeShape() !== "bell";
const fingering = () => (canHaveHoles() ? $("wind-fingers").value : "");
const playing = () => (fingering() ? $("wind-play").value : "hold");
function showFingers() {
  $("wind-play-field").hidden = !fingering();
  showParam("finger_ms", playing() !== "hold");
  showParam("trill_rate", playing() === "trill");
  showParam("tongue_ms", playing() === "melody");
  $("wind-melody-field").hidden = playing() !== "melody";
  $("wind-fingers-field").hidden = !canHaveHoles();
  const f = fingering();
  $("finger-row").hidden = !f;
  [...$("finger-row").children].forEach((b, i) => {
    const down = f[i] === "x";
    b.textContent = down ? "●" : "○";
    b.setAttribute("aria-pressed", String(down));
    b.setAttribute("aria-label", `Finger on hole ${i + 1} of ${FINGERS} from the reed`);
    b.title = `Hole ${i + 1} from the reed: ${down ? "lift the finger" : "put the finger down"}`;
  });
}

// The buttons write into the melody. The first writes the fingers of the row above, by their name in the scale if they have one.
function addToMelody(piece) {
  $("wind-melody").value = `${$("wind-melody").value.trim()} ${piece}`.trim();
  $("wind-melody").dispatchEvent(new Event("change", { bubbles: true }));
}
function fingeredNote() {
  const f = fingering(), lifted = [...f].filter((c) => c === "o").length;
  const inScale = f === "x".repeat(FINGERS - lifted) + "o".repeat(lifted);
  return inScale ? ["do", "re", "mi", "fa", "sol", "la", "ti"][lifted] : f;
}
$("wind-melody-add").addEventListener("click", () => addToMelody(fingeredNote()));
$("wind-melody-tongued").addEventListener("click", () => addToMelody(`'${fingeredNote()}`));
$("wind-melody-rest").addEventListener("click", () => addToMelody("-"));
$("wind-melody").addEventListener("change", () => scheduleAuto());

// Moving fingers may take three seconds over it and a melody eight (the server's limits); a held reed note one.
function limitReedAudio() {
  if (modelSel.value !== "reed") return;
  sliders.audio_duration.max = { hold: "1", melody: "8" }[playing()] || "3";
  setSlider("audio_duration", +sliders.audio_duration.value);
}
function limitTubeWidth() {
  const inp = sliders.width_mm;
  if (!inp) return;
  inp.max = String(tubeShape() !== "cylinder" ? 20 : homeOf.width_mm.max);
  setSlider("width_mm", +inp.value);
}

// Show or hide one slider's row by its parameter name.
function showParam(name, show) {
  const row = document.querySelector(`.slider[data-param="${name}"]`);
  if (row) row.hidden = !show;
}

const sliders = {};      // param -> <input>
const updaters = {};     // param -> fn() that refreshes its value label
const fixedOf = {};      // param -> decimal places for the value label (re-rangeable)
const scaleOf = {};      // param -> multiplier applied in gatherParams (E in GPa, e in mm)
const homeOf = {};       // param -> its index.html spec, what a slider returns to off a page that re-ranged it
const defaultOf = {};    // param -> the value this page opened with (double-click a name to go back)
const unitOf = {};       // param -> value-label unit suffix (re-rangeable: ρ is areal vs volumetric)
let payload = null;
let dims = 1;            // 1 = string polyline, 2 = membrane heatmap, 3 = a 3-D room SLICE SET
let frames = null, nFrames = 0, width = 0, fieldAmp = 1, animDt = 1e-3;
let gridNx = 0, gridNy = 0, maskData = null, gridMeta = null, heatCv = null;
// Geometric string (model #10): three stacked fields per frame + the (u, w) orbit trail.
let isGeom = false, orbitU = null, orbitW = null, orbitPerFrame = 1, uwAmp = 1, vAmp = 1;
// Stacked-strip `drawFields` state (geometric u/w/v AND sympathetic string A/B): the field count,
// per-field vertical scales, display names and a shared colour palette. Set once at load.
let isSymp = false, nFields = 1, fieldAmps = [1], fieldLabels = [];
// Jawari (model #8, curved): the bridge profile under the string + the travelling wrap edge.
let isJawari = false, barrierProfile = null, wrapFrames = null;
let isJuari = false, threadNode = -1, contactFrames = null;
// Fret / flat rail (model #8, straight): the rail profile the string slaps, plus the contact
// RASTER — an x-vs-t image, the first panel primitive in the viewer that is a picture of a field's
// history rather than of a field. `fretRaster` is uint8 grey, row-major, rows = support x.
let isFret = false, fretRasterCv = null, fretActive = null, frameTimes = null;
// The parametric regime of the tension string (batch 16): a single mode disintegrating into its
// Mathieu partners while the energy stays conserved. Keyed off the payload's `regime`, not its
// `model`, because it IS the tension string — same class, different initial condition.
let isParam = false;
// Acoustic bore: a PRESSURE field, not a displacement one — and the two ends are not alike, which
// is the whole physics (see drawBore).
let isBore = false, boreEnv = null, boreRad = null, boreEnds = ["closed", "open"];
// The reed rides drawBore wholesale (it IS a bore with a new mouth end). Its opening needs its
// OWN scale: H0 = 0.4 mm against a 16 mm bore is 2.5 %, so drawn in the tube's units the entire
// headline gesture is sub-pixel — the jawari zoom-pane lesson, second customer.
let isReed = false, reedOpen = null, reedH0 = 4e-4;
// Plate-as-body (batch 13): the DUAL field view. The main frames are the 2D plate heatmap (the
// distributed body you watch ring, dims = 2, the standard heatmap path), and the string rides along
// as a thin 1D strip composited on top — its own frame buffer, at the same frame count/times.
let isPlateBody = false, strFrames = null, strWidth = 0, strX = null, strAmp = 1;
// The gong's room half: its own frames, planes, offsets, scale and CLOCK, kept separate from
// the dims-3 slice state above because vkroom is a dims-2 payload that ALSO carries a room.
let isVKRoom = false, roomFrames = null, roomSliceCvs = null, roomScale = null;
let roomWidth = 0, roomNFrames = 0, roomAnimDt = 0;
// batch 18 — the room. `dims = 3` is a SLICE SET, never a volume: three named orthogonal planes
// per frame, each an ordinary decimated heatmap, concatenated head-to-tail in `slicePlanes` order.
// A movable client-side slice would need the whole volume shipped (~10M floats); the slice point
// is a server-side re-render instead, so the plane geometry travels in the payload.
let isAirBox = false, slicePlanes = null, sliceCvs = null, sliceScale = null;
const FIELD_COLORS = ["#4cc2ff", "#ff8f4c", "#9d7bff"];
let audioSamples = null, audioFs = 48000, audioBuf = null, audioCtx = null, audioSrc = null;
let speed = 0.02, animPlaying = true, scrubbing = false, currentFrame = 0, animStart = 0;
let autoTimer = null;

// ── slider construction ─────────────────────────────────────────────────────────────────────
function guessFixed(step) {
  if (step >= 1) return 0;
  if (step >= 0.1) return 1;
  if (step >= 0.01) return 2;
  if (step >= 0.001) return 3;
  return 4;
}

function buildSliders() {
  document.querySelectorAll(".slider").forEach((el) => {
    const d = el.dataset;
    fixedOf[d.param] = d.fixed !== undefined ? +d.fixed : guessFixed(+d.step);
    scaleOf[d.param] = d.scale !== undefined ? +d.scale : 1;
    unitOf[d.param] = d.unit || "";
    homeOf[d.param] = { min: +d.min, max: +d.max, step: +d.step, val: +d.val,
                        fixed: fixedOf[d.param], unit: unitOf[d.param] };
    defaultOf[d.param] = +d.val;
    const label = LABELS[d.param] || d.param;
    el.innerHTML =
      `<div class="row"><label class="name" for="s-${d.param}">${label}</label>` +
      `<button type="button" class="value" id="v-${d.param}" title="Click to type a value"></button></div>` +
      `<input type="range" id="s-${d.param}" min="${d.min}" max="${d.max}" ` +
      `step="${d.step}" value="${d.val}">`;
    const input = el.querySelector("input");
    const valEl = el.querySelector(".value");
    const update = () => {
      const u = unitOf[d.param] ? " " + unitOf[d.param] : "";
      const note = d.param === "f0" ? ` · ${noteName(+input.value)}` : "";
      valEl.textContent = (+input.value).toFixed(fixedOf[d.param]) + u + note;
      input.setAttribute("aria-valuetext", valEl.textContent);
    };
    valEl.addEventListener("click", () => editValue(d.param, valEl));
    el.querySelector(".name").addEventListener("dblclick", () => {
      setSlider(d.param, defaultOf[d.param]);
      onControlChange(d.param);
    });
    input.addEventListener("input", () => { update(); onControlChange(d.param); });
    update();
    sliders[d.param] = input;
    updaters[d.param] = update;
  });
}

// ── pitch names ─────────────────────────────────────────────────────────────────────────────
const NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];

function midiOf(hz) { return 69 + 12 * Math.log2(hz / 440); }
function hzOf(midi) { return 440 * Math.pow(2, (midi - 69) / 12); }

// "A2", or "A2 +14¢" when the pitch is not on the equal-tempered note (A4 = 440 Hz).
function noteName(hz) {
  if (!(hz > 0)) return "—";
  const m = Math.round(midiOf(hz));
  const cents = Math.round(100 * (midiOf(hz) - m));
  const name = NOTE_NAMES[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1);
  return cents === 0 ? name : `${name} ${cents > 0 ? "+" : "−"}${Math.abs(cents)}¢`;
}

// "a2", "C#3", "Bb1" -> Hz; null when it is not a note name.
function parseNote(text) {
  const m = /^([a-g])([#♯b♭]?)(-?\d)$/i.exec(text.trim());
  if (!m) return null;
  const base = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }[m[1].toLowerCase()];
  const acc = m[2] === "" ? 0 : (m[2] === "#" || m[2] === "♯") ? 1 : -1;
  return hzOf(12 * (+m[3] + 1) + base + acc);
}

// Type a slider's value: a number in the slider's own unit, or a note name for the pitch. Anything
// else, or Escape, leaves the slider alone; a number outside the range goes to the nearer end.
function editValue(name, valEl) {
  const row = valEl.parentElement;
  if (row.querySelector("input")) return;
  const box = document.createElement("input");
  box.type = "text";
  box.className = "value-edit";
  box.value = String(+sliders[name].value);
  box.setAttribute("aria-label", `${LABELS[name] || name}: type a value`);
  valEl.hidden = true;
  row.appendChild(box);
  box.focus();
  box.select();
  let open = true;
  const close = (keep) => {
    if (!open) return;                     // removing the box blurs it, which would come back here
    open = false;
    const text = box.value.replace(",", ".");
    const hz = name === "f0" ? parseNote(text) : null;
    const v = hz !== null ? hz : parseFloat(text);
    box.remove();
    valEl.hidden = false;
    if (keep && Number.isFinite(v) && v !== +sliders[name].value) {
      setSlider(name, v);
      onControlChange(name);
    }
  };
  box.addEventListener("keydown", (ev) => {
    ev.stopPropagation();
    if (ev.key === "Enter") close(true);
    else if (ev.key === "Escape") close(false);
  });
  box.addEventListener("blur", () => close(true));
}

function param(name) { return sliders[name] ? +sliders[name].value : undefined; }

function setSlider(name, val) {
  if (!sliders[name]) return;
  sliders[name].value = val;
  if (updaters[name]) updaters[name]();
}

// ── model-dependent visibility, ranges + hints ───────────────────────────────────────────────
// Repopulate the secondary select for the current model (geometry for the membrane, boundary for
// the plate family). Preserves the current value if still valid; sets the label text.
function populateDomain(model) {
  const opts = DOMAIN_OPTS[model];
  if (!opts) return;                       // hidden for string models; leave as-is
  const prev = domainSel.value;
  domainSel.innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  if (opts.some(([v]) => v === prev)) domainSel.value = prev;
  const lbl = $("domain-label");
  if (lbl) lbl.textContent = DOMAIN_LABELS[model] || "Boundary";
}

function updateVisibility() {
  const m = modelSel.value;
  const usesDomain = DOMAIN_MODELS.includes(m);
  const d = usesDomain ? domainSel.value : "";
  document.querySelectorAll("[data-show]").forEach((el) => {
    el.hidden = !el.dataset.show.split(" ").includes(m);
  });
  // data-domain sliders (radius / Lx / Ly) are gated by the secondary select; the multi-value list
  // lets Lx/Ly show for both the membrane rectangle AND either plate boundary. Model gating is by
  // the parent fieldset's data-show, so here we only test the domain membership.
  document.querySelectorAll("[data-domain]").forEach((el) => {
    el.hidden = !usesDomain || !el.dataset.domain.split(" ").includes(d);
  });
  // The inverse gate, for sliders SHARED with a model that has no domains: data-domain would hide
  // them everywhere else (a param whose element is data-domain-gated is hidden whenever the model
  // has no secondary select at all), so "hide only in these regimes" needs its own attribute.
  // Used by κ and amplitude (which the whirl derives rather than reads) and by the animation window
  // (which the phantom regime fixes at 0.10 s of physics).
  //
  // Recomputed from scratch, never read off el.hidden. The first cut early-returned when el.hidden
  // was already true, meaning "model gating hid it, leave it" — but that also LATCHED any element a
  // previous regime had hidden. It only worked because every element using this attribute also had
  // data-show, whose pass above rewrites el.hidden unconditionally each time. The animation window
  // has no data-show (it is shown for almost every model), so once you visited the phantom regime
  // its slider stayed hidden forever — through every other regime, until a reload.
  document.querySelectorAll("[data-hide-domain]").forEach((el) => {
    const modelHides = el.hasAttribute("data-show")
      && !el.dataset.show.split(" ").includes(m);
    const domainHides = el.hasAttribute("data-domain")
      && (!usesDomain || !el.dataset.domain.split(" ").includes(d));
    const regimeHides = usesDomain && el.dataset.hideDomain.split(" ").includes(d);
    el.hidden = modelHides || domainHides || regimeHides;
  });
  // The musical gates, last. data-musical shows a group only when that model's musical controls
  // are on (the damped string's domain, the plate's controls select). data-hide-musical hides a
  // physics slider then — OR-ed onto the passes above for an element they rewrite every time, and
  // recomputed from scratch for one they never touch (the latch the data-hide-domain pass found).
  const musical = musicalOn(m);
  document.querySelectorAll("[data-musical]").forEach((el) => {
    el.hidden = !(musical && el.dataset.musical.split(" ").includes(m));
  });
  document.querySelectorAll("[data-hide-musical]").forEach((el) => {
    const hide = musical && el.dataset.hideMusical.split(" ").includes(m);
    const rewritten = el.hasAttribute("data-show") || el.hasAttribute("data-domain")
      || el.hasAttribute("data-hide-domain");
    el.hidden = hide || (rewritten && el.hidden);
  });
  // The plate's musical group: the input that is NOT set is read out, so its slider hides, and the
  // custom constants show only for "custom". Reset to shown off the plate, so the damped string's
  // shared pitch slider never inherits a plate's thickness mode.
  const plateMusical = (m === "plate" || m === "vk") && musical;
  const byPitch = !plateMusical || $("plate-set-by").value === "pitch";
  showParam("thickness_mm", !byPitch);
  const custom = plateMusical && $("plate-material").value === "custom";
  ["custom_E_gpa", "custom_nu", "custom_density"].forEach((k) => showParam(k, custom));
  // The gong and the cymbal are isotropic (the core refuses a wood): no woods and no grain there.
  const vkMusical = m === "vk" && musical;
  const grainField = $("plate-grain") && $("plate-grain").closest(".field");
  if (grainField) grainField.hidden = vkMusical;
  const matSel = $("plate-material");
  if (matSel) {
    for (const o of matSel.options) o.hidden = o.disabled = vkMusical && WOODS.includes(o.value);
    if (vkMusical && WOODS.includes(matSel.value)) matSel.value = "steel";
  }
  // The drum's, the same way: tension or pitch, and the custom density only for "custom".
  const drumMusical = DRUM_MODELS.includes(m) && musical;
  const byTension = drumMusical && $("drum-set-by").value === "tension";
  showParam("tension", byTension);
  showParam("custom_rho", drumMusical && $("drum-head").value === "custom");
  showParam("f0", byPitch && !byTension);
  // The drum in a room shares the gong's mounting values, and the data-domain pass shows ζ for
  // them regardless of model. Its absorbing walls are fixed at ζ = 1 (the free-field stand-in), so
  // the slider would be a control the server never reads.
  if (m === "drumroom") showParam("wall_zeta", false);
  // The strings on a bridge (plan §17): the ring time only when it is solved, the detune option on
  // the two regimes that detune, the sweep option on the radiating page. Set on every pass, so a
  // ring time switched off here never stays hidden on the next musical page.
  const coupledMusical = COUPLED_MODELS.includes(m) && musical;
  // The wind pages (wind loss plan §8): a real tube takes its width, which sets every ring time; the
  // flat one takes the bell's R/Z₀, when it has a bell.
  const wind = m === "bore" || m === "reed";
  showParam("t60_low", (!coupledMusical || $("coupled-ring").checked) && !wind);
  showParam("width_mm", realTube());
  if (wind) showParam("bell_ratio_exp", !realTube() && domainSel.value === "radiating");
  $("wind-losses-field").hidden = !wind || musical;
  $("wind-shape-field").hidden = !realTube();
  showFingers();
  limitTubeWidth();
  limitReedAudio();
  $("coupled-detune-field").hidden = !(coupledMusical && m === "sympathetic"
                                       && domainSel.value !== "normal");
  $("coupled-sweep-field").hidden = !(coupledMusical && m === "radbody");
  // The parametric regime is lossless, so the musical set (ring times) is refused there and the
  // choice is not offered; gatherParams sends the physics it runs on.
  $("controls-field").hidden = !CONTROL_OPTS[m] || lossesRefused();
}

// Re-range sliders to the current model's caps/defaults (see MODEL_RANGES). Merges _default with the
// model spec (model wins); applies min/max/step/fixed, (re)sets `val` when the spec gives one, and
// always clamps the current value into range. Run on model switch only, so resets are intentional.
// True when some regime of `model` re-ranges sliders, i.e. a "model:domain" key exists. Gating on
// this keeps the secondary select's existing behaviour intact everywhere else: a membrane
// circle→rectangle or a plate supported→free switch must NOT reset the user's sliders, and only
// models that declare regime ranges get re-ranged on a domain change.
function hasRegimeRanges(model) {
  return Object.keys(MODEL_RANGES).some((k) => k.startsWith(model + ":"));
}

// Which regimes were last seen on each model's secondary select, so a domain change can tell
// whether it is ENTERING or LEAVING a regime that declares ranges.
let prevDomain = null;

// Re-range on a domain switch only when the regime being entered OR the one being left declares its
// own ranges. `hasRegimeRanges` alone was enough while every model with regime ranges had them on
// EVERY regime — but the plate does not: #5g's guitar outline needs its own geometry and its own
// strike, while `supported` and `free` share the rectangle's, and the invariant above says a
// supported -> free switch must not reset the user's sliders. Gating on the model would have broken
// exactly that, silently, the moment the guitar option was added.
function regimeSwitchRerangs(model, from, to) {
  return !!(MODEL_RANGES[model + ":" + to] || MODEL_RANGES[model + ":" + from]);
}

// Merge range specs PER PARAM, not per layer. Object.assign is shallow, so a later layer's
// {val: 0.0015} would REPLACE the earlier {min, max, step, fixed, val} outright rather than override
// one field of it — the slider would then keep whatever min/max/step index.html last left on it.
// That is not theoretical: it snapped the phantom regime's amplitude from 0.0015 to 0.002 on a stale
// step="0.001" and quietly rendered the wrong physics. The _default-leak trap, one level down.
function mergeSpecs(...layers) {
  const out = {};
  for (const layer of layers) {
    for (const k in (layer || {})) out[k] = Object.assign({}, out[k], layer[k]);
  }
  return out;
}

// A slider the page being LEFT had re-ranged goes home to its index.html spec first. _default was
// meant to do that by listing every such parameter, and did not list them all: 32 leaked, among
// them the grid (a drum's N = 80 stayed on for the ideal string, whose own default is 128) and the
// strike point. Deriving the list from what was actually applied leaves nothing to forget. A
// slider no page re-ranged still keeps the user's value across a switch, as before.
let rerangedBefore = [];

function applyModelRanges() {
  const regimeKey = domainSel ? modelSel.value + ":" + domainSel.value : "";
  const home = {};
  for (const k of rerangedBefore) home[k] = homeOf[k];
  const own = mergeSpecs(MODEL_RANGES[modelSel.value], MODEL_RANGES[regimeKey]);
  const spec = mergeSpecs(home, MODEL_RANGES._default, own);
  rerangedBefore = Object.keys(own).filter((k) => homeOf[k]);
  for (const pkey in spec) {
    const inp = sliders[pkey];
    if (!inp) continue;
    const s = spec[pkey];
    if (s.min !== undefined) inp.min = String(s.min);
    if (s.max !== undefined) inp.max = String(s.max);
    if (s.step !== undefined) inp.step = String(s.step);
    if (s.fixed !== undefined) fixedOf[pkey] = s.fixed;
    if (s.unit !== undefined) unitOf[pkey] = s.unit;
    if (s.val !== undefined) inp.value = String(s.val);
    const lo = +inp.min, hi = +inp.max;
    if (+inp.value > hi) inp.value = String(hi);
    if (+inp.value < lo) inp.value = String(lo);
    if (updaters[pkey]) updaters[pkey]();
  }
  for (const k in sliders) {
    const val = spec[k] && spec[k].val !== undefined ? spec[k].val : homeOf[k].val;
    defaultOf[k] = Math.min(+sliders[k].max, Math.max(+sliders[k].min, val));
  }
}

// The outline's own numbers, in the sidebar beside the sliders that set them. Two jobs, and the
// first one fires BEFORE a render is paid for (the fret hint's precedent): a strike on the centre
// line cannot excite the odd family at all, and past the crossing the fundamental IS odd — so the
// warning has to be visible while the slider is being dragged, not only in the readout afterwards.
// The second job is the area deficit, which #5g requires be REPORTED and never applied: at a coarse
// grid the plate being simulated is materially smaller than the guitar drawn on screen (−21.6 % at
// N = 16), and a panel that omits it lets an unconverged plate look finished.
function updateGuitarHint() {
  const el = $("guitar-hint");
  if (!el) return;
  const onCentre = Math.abs(param("pluck_x") - 0.5) < 0.04;
  const info = payload && payload.outline === "guitar" && payload.meta
    && payload.meta.outline_info;
  const parts = [];
  if (info) {
    parts.push(`${info.n_live} live nodes of ${info.n_box} in the box `
      + `(${(100 * info.n_live / info.n_box).toFixed(0)} %); mask area is `
      + `${(100 * info.area_deficit).toFixed(1)} % of the true outline — REPORTED, never divided `
      + `out, so a coarse plate cannot look converged. ${info.n_pruned} node`
      + `${info.n_pruned === 1 ? "" : "s"} pruned (deepest ${info.prune_depth_h} h inside the rim; `
      + `the core refuses past 1 h).`);
  }
  parts.push(onCentre
    ? "⚠ strike x is on the centre line: zero overlap with every odd mode, and past the crossing "
      + "the fundamental is odd. Move it off centre before rendering."
    : "waist is quantised — the outline is a staircase, so a drag that changes nothing is the "
      + "physics, not a stuck slider.");
  el.textContent = parts.join(" ");
  el.style.color = onCentre ? "var(--bad)" : "var(--muted)";
}

function updateLambdaHint() {
  const m = modelSel.value;
  const hint = $("lambda-hint");
  if (m === "ideal" && musicalOn(m)) {
    hint.textContent = "λ = 1 here, the scheme's exact setting: the pitch sets the wave speed and "
      + "the sample rate follows it (2·f₀·N). Every partial is in tune when the ring is long.";
    hint.style.color = "var(--muted)";
  } else if ((m === "damped" && domainSel.value === "musical")
      || ((m === "bow" || m === "tension" || m === "stiff" || ONE_RING_MODELS.includes(m))
          && musicalOn(m))) {
    hint.textContent = "λ is a read-out here: the pitch sets the wave speed, and fs is the "
      + "sample-rate slider. Raise N or fs to keep more partials on the target law.";
    hint.style.color = "var(--muted)";
  } else if (m === "plate" && musicalOn(m)) {
    hint.textContent = "μ is a read-out here: the material and the pitch (or thickness) set κ, and "
      + "fs is the sample-rate slider. A low μ is costly; μ above 32 is refused as too coarse.";
    hint.style.color = "var(--muted)";
  } else if (m === "plate") {
    const mu = param("mu");
    hint.textContent = `μ = κ·k/h² = ${mu.toFixed(2)}  (implicit → no CFL; large μ is coarse-but-`
      + `stable, cost rises at LOW μ)`;
    hint.style.color = "var(--muted)";
  } else if (m === "vk" && musicalOn(m)) {
    hint.textContent = `fs = ${Math.round(param("fs"))} Hz. The metal and the settled pitch (or `
      + "thickness) set E, e, ν, ρ and both losses. A setting the solve cannot settle is refused "
      + "— the gong before it runs, the cymbal at its first failed step — with what to change.";
    hint.style.color = "var(--muted)";
  } else if (m === "vk") {
    const fs = param("fs");
    hint.textContent = `fs = ${Math.round(fs)} Hz  (oversample the nonlinearity: higher = truer, `
      + `more cost; κ is derived from E, e, ν, ρ)`;
    hint.style.color = "var(--muted)";
  } else if (m === "drumroom") {
    // The room sets fs, so the head's λ falls out of its wave speed and grid; the physical set can
    // show it live, the musical set only after the server has worked out the tension.
    const fs = 343 * Math.sqrt(3) / (0.9 * param("air_h"));
    const hHead = 2 * param("radius") / param("N");
    if (musicalOn(m)) {
      hint.textContent = `λ is a read-out: the head and the pitch set the wave speed and the ROOM `
        + `sets fs = ${fmt(Math.round(fs))} Hz. A refusal says when the head is too fast for it.`;
      hint.style.color = "var(--muted)";
    } else {
      const lam = Math.sqrt(param("T") / param("rho")) / (fs * hHead);
      hint.textContent = `λ = c·k/h = ${lam.toFixed(3)} at the ROOM's fs = ${fmt(Math.round(fs))} `
        + `Hz  (2D CFL: λ ≤ 1/√2 ≈ 0.71 — refine air_h or coarsen N past it)`;
      hint.style.color = lam > 0.7071 ? "var(--bad)" : "var(--muted)";
    }
  } else if ((m === "membrane" || m === "mallet") && musicalOn(m)) {
    hint.textContent = "λ is a read-out here: the head and the pitch (or tension) set the wave "
      + "speed, and fs is the sample-rate slider. The second loss tightens the 2-D CFL to "
      + "λ² + 4σ₁k/h² ≤ ½; a refusal says so.";
    hint.style.color = "var(--muted)";
  } else if (m === "membrane" || m === "mallet") {
    const lam = param("lambda");
    hint.textContent = `λ = c·k/h = ${lam.toFixed(2)}  (2D CFL: λ ≤ 1/√2 ≈ 0.71; no λ is `
      + `dispersionless)`;
    hint.style.color = lam > 0.708 ? "var(--bad)" : "var(--muted)";
  } else if (m === "geometric") {
    // The inversion that IS this model: λ_long is the knob, λ is whatever falls out. Showing both
    // is the point — the familiar λ reads a reassuring ~0.04 in exactly the regime that works.
    const lamL = param("lam_long"), EA = param("EA") * 1e3, T = param("T"), rho = param("rho");
    const cLong = Math.sqrt(EA / rho), c = Math.sqrt(T / rho);
    const fs = cLong * param("N") / (param("L") * lamL);
    hint.textContent = `λ_long = c_long·k/h = ${lamL.toFixed(2)} → fs = ${fmt(fs)} Hz, λ = `
      + `${(c * param("N") / (param("L") * fs)).toFixed(3)}. c_long/c = ${(cLong / c).toFixed(0)}× — `
      + `that ratio is the whole cost of this model.`;
    hint.style.color = "var(--muted)";
  } else if (m === "bore") {
    // λ is PINNED at 1 here and has no slider, so the hint reports the derived sample rate instead
    // — which is the number that actually bites: fs = c₀N/L, so N buys the sample rate as well as
    // the grid and cost per second of audio goes as N².
    // Musical: the L slider is hidden and the pitch sets the tube, a little under c₀/4f₀.
    const shape = tubeShape(), note = TUBE_SHAPES[shape].note;
    const N = param("N"), L = musicalOn(m) ? note * 343 / param("f0") : param("L");
    hint.textContent = `λ = 1 (pinned, dispersionless) → fs = c₀N/L ${musicalOn(m) ? "≈" : "="} `
      + `${fmt(343 * N / L)} Hz. N `
      + `buys the SAMPLE RATE too, so cost per second of audio ~ N². One transit = L/c₀ = `
      + `${(1e3 * L / 343).toFixed(2)} ms, `
      + { cylinder: "four times shorter than the period of f₁.", cone: "two fifths of the period of f₁.",
          bell: "a little over a quarter of the period of f₁." }[shape];
    hint.style.color = "var(--muted)";
  } else if (m === "reed") {
    // The bore's explicit λ = 1 step with the reed's own leapfrog at the mouth, which needs
    // wr·k < 2: at λ = 1, k = L/(c₀N), so N > wr·L/(2c₀) — the server's refusal, in its words.
    // Musical: the L slider is hidden and the search finds the tube, shorter than c₀/4f₀ (the reed
    // pulls flat), so only the floor on fs is known before the render — no bound painted red.
    const N = param("N"), wr = 2 * Math.PI * param("f_reed");
    if (musicalOn(m)) {
      hint.textContent = `λ = 1 (pinned, explicit) → fs = c₀N/L on the tube the search finds, `
        + (tubeShape() === "cone" ? `longer than a cylinder's c₀/4f₀. The `
           : tubeShape() === "bell" ? `about a cylinder's c₀/4f₀. The `
           : `shorter than c₀/4f₀, so fs > 4·N·f₀ = ${fmt(Math.round(4 * N * param("f0")))} Hz. The `)
        + `reed's own vibration needs wr·k < 2 on every tube tried; a refusal names the N.`;
      hint.style.color = "var(--muted)";
    } else {
      const L = param("L"), wk = wr * L / (343 * N);
      hint.textContent = `λ = 1 (pinned, explicit) → fs = c₀N/L = ${fmt(Math.round(343 * N / L))} `
        + `Hz. The reed's own vibration needs wr·k < 2: wr·k = ${wk.toFixed(3)}`
        + (wk >= 2 ? ` — REFUSED, raise N to at least ${Math.floor(wr * L / 686) + 1}` : "")
        + ".";
      hint.style.color = wk >= 2 ? "var(--bad)" : "var(--muted)";
    }
  } else if (m === "vkroom") {
    // The room sets fs (3-D CFL at 0.9 of 1/√3), as on the drum in a room; the plate has no λ.
    const fs = 343 * Math.sqrt(3) / (0.9 * param("air_h"));
    hint.textContent = `fs = ${fmt(Math.round(fs))} Hz, set by the ROOM (air_h). The plate's `
      + `solve needs it: air_h is capped at 12.5 mm, coarser was measured not to converge.`;
    hint.style.color = "var(--muted)";
  } else if (m === "sympathetic") {
    const lam = param("lambda");
    hint.textContent = `λ = c·k/h = ${lam.toFixed(2)}  (must be < 1: the bridge spring pushes the `
      + `string's Nyquist mode unstable at λ = 1)`;
    hint.style.color = lam >= 1 ? "var(--bad)" : "var(--muted)";
  } else if (m === "airbox") {
    // The room's inversion, and it is the geometric string's trap in a new costume: here fs belongs
    // to the AIR (3-D CFL, lambda_air = c0 k/h <= 1/sqrt(3)) and the STRING's lambda is whatever
    // falls out. Showing both is the point — and so is showing that a COARSER room raises fs, which
    // is the opposite of every other model in this viewer.
    const h = param("air_h"), cfl = param("air_cfl"), N = param("N");
    const lamAir = cfl / Math.SQRT2 / Math.sqrt(1.5);          // cfl / sqrt(3)
    const fs = 343 / (lamAir * h);
    const c = Math.sqrt(param("T") / param("rho"));
    const lam = c * N / (param("L") * fs);
    const bad = !(lam > 0 && lam < 1);
    hint.textContent = `λ_air = ${lamAir.toFixed(3)} (≤ 1/√3 ≈ 0.577) → fs = ${fmt(fs)} Hz, and `
      + `the STRING's λ = ${lam.toFixed(3)} is derived from it${bad ? " — REFUSED, ≥ 1" : ""}. A `
      + `COARSER room forces a HIGHER fs, so cost grows as h⁻⁴, not h⁻³.`;
    hint.style.color = bad ? "var(--bad)" : "var(--muted)";
  } else if (m === "body" || m === "platebody" || m === "radbody" || m === "airload") {
    // Explicit string + body step, coupled by a spring — the sympathetic case: λ < 1 is HARD-required
    // (the string's Nyquist mode is marginal at λ = 1 and the spring tips it over), so the slider is
    // capped at 0.99. Not "no CFL"; the else branch below would wrongly say so.
    const lam = param("lambda");
    hint.textContent = `λ = c·k/h = ${lam.toFixed(2)}  (must be < 1: the bridge spring pushes the `
      + `string's Nyquist mode unstable at λ = 1)`;
    hint.style.color = lam >= 1 ? "var(--bad)" : "var(--muted)";
  } else if (m === "ideal" && param("lambda") > 1.0) {
    hint.textContent = "λ>1 breaks the explicit ideal string's CFL (will error). Stiff/damped allow"
      + " it.";
    hint.style.color = "var(--bad)";
  } else {
    const lam = param("lambda");
    hint.textContent = m === "ideal"
      ? `λ = c·k/h = ${lam.toFixed(2)}  (1.0 = exact, dispersionless)`
      : `λ = ${lam.toFixed(2)}  (implicit scheme — no CFL limit)`;
    hint.style.color = "var(--muted)";
  }
  // von Kármán: on the supported gong the strike is the (1,1) eigenmode (a clean glide), so the
  // strike-position sliders are ignored; the free cymbal takes a positioned crash.
  const vkHint = $("vk-strike-hint");
  if (vkHint) {
    vkHint.textContent = (m === "vk" && domainSel.value === "supported")
      ? "supported gong: struck in its (1,1) mode — strike x/y/width are ignored (pickup still used)"
      : (m === "vk" ? "free cymbal: a positioned crash (multi-mode wash)" : "");
  }
  // Tension string: dT/T0 = EA·A²·p₁²/(4T) is the load-bearing quantity — amplitude alone is a
  // proxy, since EA and T move it just as hard. The server rejects above ~4.45, where the mode
  // parametrically breaks up. Show it live so the ceiling is visible while dragging.
  const tHint = $("tension-hint");
  if (tHint) {
    // Duffing regime only: the parametric regime derives A from dT/T0 (the amplitude slider is
    // hidden there), so this hint would report a stale number from a control nobody can see.
    if (m === "tension" && domainSel.value !== "parametric") {
      const A = param("amplitude"), EA = param("EA") * 1e3, T = param("T"), L = param("L");
      const dt = EA * A * A * Math.pow(Math.PI / L, 2) / (4 * T);
      tHint.textContent = `ΔT/T₀ = ${dt.toFixed(2)}  ·  the mode breaks up above ~4.45 (real, `
        + `energy-conserving physics — but the Duffing shift stops applying there)`;
      tHint.style.color = dt > 4.45 ? "var(--bad)" : "var(--muted)";
    } else {
      tHint.textContent = "";
    }
  }
  // Parametric: the two runs must STRADDLE this mode's threshold, and the threshold moves hard
  // with m — measured edges in ΔT/T₀: m=1 (4, 6], m=2 (3, 4], m=3 (1.75, 2.25], m=4 and m=5 (1, 2].
  // m=1 is the mode that will NOT break up at ordinary amplitude: it has no lower resonance
  // partner. The hint places the edge for the CURRENT m; the sweep then measures it rather than
  // trusting this table, and the table is a guide to slider placement, never a claim.
  const paHint = $("param-hint");
  if (paHint) {
    if (m === "tension" && domainSel.value === "parametric") {
      const mm = param("mode_number");
      const edge = mm <= 1 ? "≈ 5 (no lower partner — the robust one)"
        : mm === 2 ? "≈ 3.5" : mm === 3 ? "≈ 2" : "≈ 1.5";
      const above = param("dt_over_t0"), below = param("dt_below");
      paHint.textContent = "driven mode m = " + mm + " · its measured edge is ΔT/T₀ " + edge
        + " — put the two runs either side of it (now " + below.toFixed(2) + " and "
        + above.toFixed(2) + ")";
      paHint.style.color = below < above ? "var(--muted)" : "var(--warn, var(--muted))";
    } else {
      paHint.textContent = "";
    }
  }
  // Geometric string: EA is the AXIAL stiffness here, and the nonlinearity coefficient is EA − T₀
  // (so EA = T₀ is exactly linear — the regression anchor that reduces u bit-for-bit to model #3).
  // The same slider means the *coefficient itself* on the tension string: mind the swap.
  const gHint = $("geom-hint");
  if (gHint) {
    if (m === "geometric") {
      const EA = param("EA") * 1e3, T = param("T");
      gHint.textContent = `EA is the AXIAL stiffness (model #9's EA is the coefficient — here that `
        + `is EA − T₀ = ${fmt(EA - T)} N). EA = T₀ ⇒ exactly linear. EA/T₀ = `
        + `${(EA / T).toFixed(0)} (real strings: 150–600).`;
      gHint.style.color = "var(--muted)";
    } else {
      gHint.textContent = "";
    }
  }
  // Whirl: the tongue is dimensionless, so the hint speaks in frac and never in κ_w (which is
  // derived, and moves with N). Unstable ⟺ 0 < frac < ½, peak at ¼; the upper edge is SOFT.
  const wHint = $("whirl-hint");
  if (wHint) {
    if (m === "geometric" && domainSel.value === "whirl") {
      const f = param("tongue_position");
      const where = f === 0 ? "degenerate: κ_w = κ_u ⇒ no tongue. A displaced seed just rotates the "
                            + "plane (1.00×); a velocity seed grows SECULARLY, not exponentially."
        : f < 0.5 ? (Math.abs(f - 0.25) < 0.06 ? "at the tongue's peak — fastest growth"
                                               : "inside the tongue — it whirls")
        : "outside the tongue — the growth should die (the upper edge is soft, so it fades)";
      wHint.textContent = `δ/(εA²) = ${f.toFixed(2)} · ${where}`;
      wHint.style.color = f > 0 && f < 0.5 ? "var(--muted)" : "var(--warn, var(--muted))";
    } else {
      wHint.textContent = "";
    }
  }
  // Phantom: κ is a MICROSCOPE, not a thumb on the scale — the r² → v mechanism is completely
  // κ-independent; κ only decides whether the gap a phantom lands in is visible. The defect the
  // panel gates on is f₂−2f₁ ≈ 3B·f₁ MINUS the θ-scheme's own dispersion, which is why the hint
  // speaks in the measured B and warns well above κ=0 (at κ≈2 the two cancel).
  const pHint = $("phantom-hint");
  if (pHint) {
    if (m === "geometric" && domainSel.value === "phantom") {
      const c = Math.sqrt(param("T") / param("rho")), L = param("L"), kap = param("kappa");
      const B = (Math.PI ** 2 * kap * kap) / (c * c * L * L);
      const defect = 3 * B * (c / (2 * L));         // continuum estimate; the run measures the truth
      const fs = Math.sqrt(param("EA") * 1e3 / param("rho")) * param("N") / (L * param("lam_long"));
      const secs = Math.round(0.1 * fs * 2.8e-3);   // ~2.8 ms/step incl. panel telemetry (measured)
      pHint.textContent =
        `B = ${B.toExponential(2)} ⇒ defect ≈ ${defect.toFixed(1)} Hz before dispersion. `
        + (defect < 4 ? "TOO HARMONIC — the phantoms collapse onto the partials; raise κ. " : "")
        + `Two modes plucked, 0.10 s of bridge force measured — about ${secs} s to render.`;
      pHint.style.color = defect < 4 ? "var(--warn, var(--muted))" : "var(--muted)";
    } else {
      pHint.textContent = "";
    }
  }
  // Bow: Schelleng's playable force window is real but has NO closed form in the core — the tests
  // just pick known-good points — so this reports the empirical rule they use rather than inventing
  // an Fmin/Fmax. force ~ 4·v_bow holds the window across bow speeds; force <= 0.4 stays clean out
  // to beta = 0.25. Outside the window the note crushes or goes raucous: real physics, and the
  // stick-slip panel says so rather than failing.
  const bHint = $("bow-hint");
  if (bHint) {
    if (m === "bow") {
      const beta = param("bow_position") / param("L");
      bHint.textContent = `β = ${beta.toFixed(2)} (slip ≈ β of each period)  ·  Schelleng: `
        + `force ≈ 4·v_bow ≈ ${(4 * param("v_bow")).toFixed(2)} N keeps the window across speeds`;
      bHint.style.color = "var(--muted)";
    } else {
      bHint.textContent = "";
    }
  }
  // Loss nudges for the two nonlinear string models. They default OPPOSITE ways, each for a good
  // reason, so each default hides something different and each needs its own nudge. The tension
  // string renders lossless (its shift panel measures a lossless run), which hides the audible
  // glide. The bow renders lossy (σ₀ settles the note to a steady Helmholtz cycle, σ₁ keeps the
  // corner clean), which hides the exact balance closure.
  const lossHint = $("loss-hint");
  if (lossHint) {
    const quiet = param("sigma0") === 0 && param("sigma1") === 0;
    if (m === "tension") {
      lossHint.textContent = quiet
        ? "σ = 0 → steady pitch. Add loss (σ₀ ≈ 1) to hear the tone glide down as the amplitude "
          + "decays."
        : "the tone glides down as it decays — the shift panel measures its own lossless run, so "
          + "it stays put.";
    } else if (m === "bow") {
      lossHint.textContent = quiet
        ? "σ = 0 → every joule the bow puts in stays in the string: the two curves become one. The "
          + "note grows without bound (not musical) — that is the price of exact closure."
        : "σ > 0 → a steady Helmholtz note. Set σ₀ = σ₁ = 0 to watch E−E₀ and the bow work close "
          + "to machine precision.";
    } else if (m === "geometric") {
      lossHint.textContent = quiet
        ? "σ = 0 → the claim: energy conserves to ~1e-12 straight THROUGH a 60× whirl blow-up. "
          + "That is what separates redistribution from a diverging solve."
        : "σ > 0 → the drift verdict becomes a passivity check, and loss competes with the whirl's "
          + "growth: the tongue's threshold moves. Set σ = 0 to see the conservation claim.";
    } else {
      lossHint.textContent = "";
    }
    lossHint.style.color = "var(--muted)";
  }
  // Sympathetic: the coupling story per regime — the bridge oracle vs the tuned transfer.
  const syHint = $("symp-hint");
  if (syHint) {
    if (m === "sympathetic") {
      if (domainSel.value === "transfer") {
        const d = param("detune");
        syHint.textContent = d < 0.05
          ? "unison: pluck A and the tuned neighbour B rings up in sympathy. Detune B and watch the "
            + "transfer fall away."
          : `B is ${d.toFixed(1)} semis flat of A: off its partial the transfer weakens. `
            + `K = ${Math.round(param("K"))} N/m sets how selective the coupling is.`;
      } else if (domainSel.value === "weinreich") {
        const d = param("detune"), sb = param("sigma_body");
        syHint.textContent = sb === 0
          ? "body loss = 0 → no bridge damping, nothing decays (the energy verdict is the drift "
            + "check). Raise it to load the symmetric mode and split the decay in two."
          : d < 0.005
            ? `unison: strike ONE string over a lossy bridge — the symmetric mode dies fast (prompt), `
              + `the antisymmetric mode is bit-exactly bridge-decoupled so it rings on LOSSLESS `
              + `(a dead-flat aftersound: the normal-mode oracle again). Detune → a finite aftersound.`
            : `~${(d * 100).toFixed(0)} cents mistuned: the antisymmetric mode now loads the bridge a `
              + `little, so the aftersound decays slowly (the realistic piano unison) instead of `
              + `flat. Body loss ${Math.round(sb)} s⁻¹ sets the prompt rate.`;
      } else {
        syHint.textContent = "normal modes: A & B plucked in ± antiphase keep the bridge exactly "
          + "still (w_b ≡ 0 bit-exact); in phase, it swings and loads the body. The zero is the "
          + "oracle energy cannot see.";
      }
      syHint.style.color = "var(--muted)";
    } else {
      syHint.textContent = "";
    }
  }
  // Jawari: surface the geometry gate LIVE, BEFORE the render. downswing/depth decides whether the
  // string wraps the curve or merely grazes its crest, and it is the one setting that can turn this
  // model into a different (legitimate, but not jawari) timbre without any error appearing. Showing
  // it as a live dimensionless number beats letting the user discover it in the readout 30 s later.
  const jHint = $("jawari-hint");
  if (jHint) {
    if (m === "jawari") {
      const ratio = (param("amplitude") * Math.PI * param("width_frac")) / param("depth");
      const s0 = param("sigma0");
      jHint.textContent = ratio < 1.5
        ? `downswing/depth ≈ ${ratio.toFixed(2)} — TOO DEEP: the string will only graze the crest `
          + `(a stiff point contact, no travelling wrap, no shimmer). Raise amplitude or lower depth.`
        : `downswing/depth ≈ ${ratio.toFixed(2)} — the swing clears the curve, so the string wraps `
          + `and its departure point travels. `
          + (s0 === 0
            ? `σ₀ = 0: lossless, so the verdict is conservation drift THROUGH the wrap — but nothing `
              + `decays, so "sustained" brightness has no meaning. Raise σ₀ for the shimmer.`
            : `σ₀ = ${s0.toFixed(1)}: a clean string would darken; the bridge re-injects highs.`);
      jHint.style.color = ratio < 1.5 ? "var(--warn, #ffcf5c)" : "var(--muted)";
    } else {
      jHint.textContent = "";
    }
  }
  // Juari: the thread snaps to a grid node, so surface WHICH node live — the tuning resolution IS the
  // node spacing — and where it sits: near the nut is the sweet spot; mid-string is quieter (there
  // the even partials fall on the thread's own node and pass unclipped).
  const juHint = $("juari-hint");
  if (juHint) {
    if (m === "juari") {
      const N = Math.round(param("N"));
      const node = Math.min(Math.max(1, Math.round(param("thread_position") * N)), N - 1);
      const where = node / N <= 0.15
        ? "near the nut — the sweet spot, where the thread clips the richest set of partials"
        : node / N >= 0.4
          ? "toward mid-string — quieter: the even partials sit on the thread's node, unclipped"
          : "mid-way — a moderate buzz";
      juHint.textContent = `thread snaps to grid node ${node} (x ≈ ${(node / N).toFixed(3)} L, `
        + `spacing 1/${N}) — ${where}. The tuning curve is only as fine as this spacing, `
        + `coarsest near the nut.`;
      juHint.style.color = "var(--muted)";
    } else {
      juHint.textContent = "";
    }
  }
  // Fret: the same live-gate idea as the jawari's, guarding a DIFFERENT failure — not a degraded
  // timbre but an erased claim. Peak swing over the rail is A·sin(π·min(rail_frac, ½)) (the rail
  // reaches only part of the mode-1 arch), and it falls as the rail shortens toward the nut: 5.00 /
  // 2.94 / 1.84 mm at rail_frac 0.5 / 0.2 / 0.12 for A = 5 mm. So at the default 2 mm clearance a
  // user dragging rail_frac ALONE reaches a blank raster and an empty claim with nothing on screen
  // to say why — measured duty 0.0 below rail_frac ≈ 0.15. Hence the floor at 0.2, and hence this.
  const fHint = $("fret-hint");
  if (fHint) {
    if (m === "fret") {
      const swing = param("amplitude") * Math.sin(Math.PI * Math.min(param("rail_frac"), 0.5));
      const ratio = swing / param("clearance");
      const s0 = param("sigma0");
      fHint.textContent = ratio <= 1.0
        ? `peak swing over the rail ≈ ${(swing * 1000).toFixed(2)} mm vs a `
          + `${(param("clearance") * 1000).toFixed(1)} mm clearance — OUT OF REACH: nothing will `
          + `touch, and the raster will be blank. A shorter rail needs a proportionally smaller `
          + `clearance.`
        : `swing/clearance ≈ ${ratio.toFixed(2)} — the string reaches the rail and slaps off it. `
          + (s0 === 0
            ? `σ₀ = 0: lossless, so the verdict is conservation drift THROUGH the contact (the `
              + `proof the rail dissipates nothing). Raise σ₀ for the decay triple.`
            : `σ₀ = ${s0.toFixed(1)}: passive, and the decay reads ~7 % fast of 2σ₀ — the rail `
              + `breaks equipartition, it does not leak energy.`);
      fHint.style.color = ratio <= 1.0 ? "var(--warn, #ffcf5c)" : "var(--muted)";
    } else {
      fHint.textContent = "";
    }
  }
  // Reed: gamma is the star control, so the hint says which side of the ~1/3 threshold the
  // current setting is on BEFORE paying for a render — and names the leverage f_reed does and does
  // not have. The threshold quoted is approximate on purpose: it MOVES with the bell (a lossier
  // bell needs a harder blow), which is exactly why the sweep is measured per configuration rather
  // than hardcoded.
  const reedHint = $("reed-hint");
  if (reedHint) {
    if (m !== "reed") {
      reedHint.textContent = "";
    } else {
      const gam = param("gamma"), fr = param("f_reed");
      const pClosing = 0.03 * Math.pow(2 * Math.PI * fr, 2) * 4e-4;
      reedHint.textContent =
        `γ = ${gam.toFixed(2)} → p_mouth = ${Math.round(gam * pClosing)} Pa of `
        + `p_closing ${Math.round(pClosing)} Pa. `
        + (gam < 0.30
          ? "below the ~⅓ threshold: expect the reed NOT to speak (correct physics, labelled)."
          : gam < 0.40
            ? "right at the ~⅓ onset — the interesting place, and where the bell's loss decides it."
            : "well above threshold: the note speaks and the reed beats shut once a period.")
        + (musicalOn(m)
          // Musical (wind mapping plan §6): the reed pulls the note 8 cents to semitones flat,
          // so the page re-solves the tube whenever γ or the reed moves.
          ? " The tube is re-solved for every γ and reed, so the note you hear stays on the pitch."
          : " f_reed sets p_closing (∝ f²) but barely moves the PITCH — the air column does that.");
      reedHint.style.color = gam < 0.30 ? "var(--warn, #ffcf5c)" : "var(--muted)";
    }
  }
  // Bore: R/Z₀ is a log slider, so the hint carries the LINEAR ratio — the number the physics is
  // actually stated in — plus what that ratio means at the two landmarks (a real clarinet bell
  // barely leaks; the matched load absorbs everything and leaves no standing wave at all).
  const boreHint = $("bore-hint");
  if (boreHint) {
    if (m !== "bore" && m !== "reed") {
      boreHint.textContent = "";
    } else if (realTube()) {
      // Radiation and the model's limit are the open end's, and a cone's or a bell's is wider.
      const shape = tubeShape(), a = param("width_mm") / 2000 * TUBE_SHAPES[shape].ratio;
      boreHint.textContent = (shape === "bell"
        ? `The last quarter of the tube is a bell, open to ${(2000 * a).toFixed(0)} mm. Low notes turn back `
          + `inside it and high ones pass out through it. `
        : shape === "cone"
        ? `A cone sounds the even harmonics too, and an octave up when blown hard. The width is its `
          + `narrow end's; it opens to ${(2000 * a).toFixed(0)} mm. Its proportions are set for you, and it `
          + `always starts with a short straight mouthpiece that keeps its partials in tune. `
        : "") + `Real losses: air rubs on the walls and loses heat to them, high notes `
        + `fastest`
        + (domainSel.value === "open"
          ? ". The ideal open end is a perfect mirror, so only the walls take sound."
          : `, and the open end lets high notes out. It also makes the tube act `
            + `${(612.7 * a).toFixed(1)} mm longer.`)
        + ` A wider tube rings longer in its low partials. `
        + (shape === "bell"
          ? "How high the bell is to be trusted is said with each render."
          : `The model holds up to ${(3.83 * 343 / (2 * Math.PI * a) / 1000).toFixed(0)} kHz at this width.`);
      boreHint.style.color = "var(--muted)";
    } else if (domainSel.value === "open") {
      boreHint.textContent = "ideal open end: pressure-release, r = −1. A perfect mirror — nothing "
        + "radiates, so the tube rings forever and the bell panel has nothing to score.";
      boreHint.style.color = "var(--muted)";
    } else {
      const ratio = Math.pow(10, param("bell_ratio_exp"));
      const shed = 0.5 * (1 - Math.pow((ratio - 1) / (ratio + 1), 2));
      boreHint.textContent = `R/Z₀ = ${ratio.toExponential(2)} → one bounce sheds `
        + `${(100 * shed).toFixed(1)} % of the incident energy. A real clarinet bell is ~3e-4 (a `
        + `slow leak, sharp resonances); R = Z₀ is ANECHOIC — the pulse simply vanishes at the `
        + `mouth and no standing wave forms, so the odd-harmonic claim stops applying.`;
      boreHint.style.color = ratio > 0.05 ? "var(--warn, #ffcf5c)" : "var(--muted)";
    }
  }
  // Body: the exact dense stability guard trips at a LOW K on this rig (~21.5k N/m — the string's
  // own Nyquist mode already sits at 3.24 of the 4.0 limit at K = 0, leaving little headroom), and
  // an over-stiff spring surfaces as a construction ERROR, not a degraded render. The slider is
  // capped at 19k with margin, but the hint names how close the current K is and what σ_body decides
  // — the live-gate idea shared with the jawari and fret, guarding a hard failure this time.
  // The room's live readout. Two numbers decide whether a render is even legal, and both are
  // derived rather than dialled: the node count (h⁻³) and the work (h⁻⁴, because a coarser room
  // raises fs). Showing them while you drag is what keeps the h slider from feeling like a
  // cheap "quality" knob — coarsening it does NOT reliably make the render faster.
  const abHint = $("airbox-hint");
  if (abHint) {
    if (m === "airbox") {
      const h = param("air_h"), size = param("room_size"), cfl = param("air_cfl");
      const lamAir = cfl / Math.sqrt(3);
      const fs = 343 / (lamAir * h);
      const NN = [1.2, 0.9, 0.8].map((v) => Math.max(1, Math.round(size * v / h)));
      const nodes = (NN[0] + 1) * (NN[1] + 1) * (NN[2] + 1);
      const steps = Math.round(param("audio_duration") * fs);
      const work = nodes * steps;
      const overNodes = nodes > 400000, overWork = work > 1.2e9;
      abHint.textContent =
        `room ${NN.map((v) => (v * h).toFixed(2)).join(" × ")} m (snapped from `
        + `${[1.2, 0.9, 0.8].map((v) => (size * v).toFixed(2)).join(" × ")}) · grid `
        + `${NN.join("×")} = ${fmt(nodes)} nodes · ${fmt(steps)} steps → ${work.toExponential(2)} `
        + `node-steps ≈ ${(work / 5e7).toFixed(1)} s`
        + (overNodes ? "  — REFUSED: over 400k nodes" : "")
        + (overWork ? "  — REFUSED: over the 1.2e9 work budget" : "");
      abHint.style.color = (overNodes || overWork) ? "var(--bad)" : "var(--muted)";
    } else {
      abHint.textContent = "";
    }
  }
  // The gong's own hint. It shows the two things this model's cost is decided by BEFORE a render
  // is spent: the sample rate (which the ROOM sets, and which the plate's iteration depends on) and
  // the two-term work budget, because neither shipped cap covers this pairing on its own.
  const vrHint = $("vkroom-hint");
  if (vrHint) {
    if (m === "vkroom") {
      const h = param("air_h"), size = param("room_size"), we = param("w_over_e");
      const fs = 343 * Math.sqrt(3) / (0.9 * h);
      const nr = Math.max(1, Math.round(size / h));
      const nodes = (nr + 1) ** 3;
      const steps = Math.round(param("audio_duration") * fs);
      const nl = !nonlinearChk || nonlinearChk.checked;
      const roomWork = nodes * steps * (nl ? 2 : 1);
      const nLive = (param("plate_N") + 1) ** 2;
      const plateWork = nLive * steps * 120;
      const overRoom = roomWork > 8.0e8, overPlate = plateWork > 5.0e8;
      vrHint.textContent =
        `room ${(nr * h).toFixed(3)} m cube (snapped) · ${nr}³ = ${fmt(nodes)} nodes · `
        + `fs = ${fmt(Math.round(fs))} Hz — set by the ROOM, and the plate's iteration needs it · `
        + `${fmt(steps)} steps · w/e ${we.toFixed(2)} (3.4 measured DEAD)`
        + (nl ? " · + a LINEAR twin, the control" : "")
        + (overRoom ? "  — REFUSED: over the room's 8e8 node-step budget" : "")
        + (overPlate ? "  — REFUSED: over the plate's 5e8 solve budget" : "");
      vrHint.style.color = (overRoom || overPlate) ? "var(--bad)" : "var(--muted)";
    } else {
      vrHint.textContent = "";
    }
  }
  // The drum in a room's: the room, its cost and its two refusals before a render is spent. The
  // bare twin of the head costs nothing next to the room.
  const drHint = $("drumroom-hint");
  if (drHint) {
    if (m === "drumroom") {
      const h = param("air_h"), size = param("room_size");
      const fs = 343 * Math.sqrt(3) / (0.9 * h);
      const nr = Math.max(1, Math.round(size / h));
      const nodes = (nr + 1) ** 3;
      const steps = Math.round(param("audio_duration") * fs);
      const work = nodes * steps;
      const overNodes = nodes > 300000, overWork = work > 2.0e9;
      drHint.textContent =
        `room ${(nr * h).toFixed(3)} m cube (snapped) · ${nr}³ = ${fmt(nodes)} nodes · fs = `
        + `${fmt(Math.round(fs))} Hz, set by the ROOM · ${fmt(steps)} steps → `
        + `${work.toExponential(2)} node-steps · + a bare twin of the head, the control`
        + (overNodes ? "  — REFUSED: over 300k nodes" : "")
        + (overWork ? "  — REFUSED: over the 2e9 work budget" : "");
      drHint.style.color = (overNodes || overWork) ? "var(--bad)" : "var(--muted)";
    } else {
      drHint.textContent = "";
    }
  }
  const bdHint = $("body-hint");
  if (bdHint) {
    if (m === "body") {
      const K = param("bridge_stiffness"), sb = param("sigma_body");
      const near = K >= 17000;
      bdHint.textContent =
        `bridge K = ${Math.round(K)} N/m` + (near ? " — near the ~21.5k guard ceiling" : "") + ". "
        + (sb === 0
          ? "σ_body = 0: the verdict is conservation drift THROUGH the coupling — the TOTAL is flat "
            + "while E_string alone sloshes into the body (that contrast is the panel). Raise σ_body "
            + "for the passive, multi-rate coupled decay."
          : `σ_body = ${Math.round(sb)} s⁻¹: the coupled system decays, but off-harmonic modes make `
            + "it multi-rate — passivity, no 2σ oracle.");
      bdHint.style.color = near ? "var(--warn, #ffcf5c)" : "var(--muted)";
    } else if (m === "radbody") {
      // The radiation LOAD's live readout. sigma_rad/omega_1 = a²R/(2 m omega_1) is the dimensionless
      // control the optimum actually tracks; a = 1, m = 0.02 kg and the first body mode 110 Hz are
      // fixed properties of this rig (the same one batch 12 ships), so the ratio is R/27.65 — the
      // payload reports the authoritative value, this is the live version while you drag.
      const R = param("radiation_R"), sb = param("sigma_body");
      const ratio = R / (2 * 0.02 * 2 * Math.PI * 110);
      bdHint.textContent =
        `R = ${Math.round(R)} Pa·s/m³ → σ_rad/ω₁ ≈ ${ratio.toFixed(2)}. `
        + (R === 0
          ? "R = 0 DECOUPLES the air: this render is bit-identical to the read-out-only body — "
            + "batch 12's slosh, nothing radiated."
          : ratio < 0.07
            ? "a light load: the body still rings and stores, the air drains it slowly."
            : ratio < 0.5
              ? "near the basin: this is about as fast as the air can empty the string."
              : "past the match — MORE air is now WORSE (the load chokes the body it drains); "
                + "133 is the free-space monopole R_a at the first body mode.")
        + (sb === 0
          ? " σ_body = 0: the verdict is conservation of the BOOKED total (radiated energy is a "
            + "channel, not a loss)."
          : ` σ_body = ${Math.round(sb)} s⁻¹ dissipates into nowhere → passivity, no 2σ oracle.`);
      bdHint.style.color = "var(--muted)";
    } else if (m === "airload") {
      // The impedance load's live readout. Two coefficients, and what matters is where the CORNER
      // sits relative to the body modes: below it the air is a mass (stores, radiates poorly),
      // above it a resistance. The equivalent radii are the sphere-consistency check the payload
      // reports authoritatively — this is the live version while you drag.
      // rho0 = 1.2041, NOT a rounded 1.2: this hint and the payload both decide the same
      // `consistent` boolean from these radii, and a hint that can disagree with the payload it
      // previews is the batch-13 class of bug. At the default the rounded value alone moves the
      // gap from 0.0003 % to 0.146 %.
      const R = param("radiation_R"), fc = param("air_corner"), w = param("radiation_weight");
      const aR = R > 0 ? Math.sqrt(1.2041 * 343 / (4 * Math.PI * R)) : Infinity;
      const aT = fc > 0 ? 343 / (2 * Math.PI * fc) : Infinity;
      const consistent = R > 0 && fc > 0 && Math.abs(aR - aT) / aT < 0.01;
      bdHint.textContent =
        `R = ${R.toFixed(0)} Pa·s/m³ (saturated), corner = ${fc.toFixed(0)} Hz, a = ${w.toFixed(3)}. `
        + (R === 0
          ? "R = 0 DECOUPLES the air entirely — a bare ModalBody, bit-for-bit, and nothing radiates."
          : fc === 0
            ? "corner = 0 → M_a = ∞: the purely RESISTIVE load. This is batch 15 exactly — one rate "
              + "for every mode and no pitch shift at all. Raise it to give the air its mass back."
            : consistent
              ? `sphere-consistent: a ≈ ${aR.toFixed(3)} m. The four body modes (110–440 Hz) sit `
                + (fc > 440 ? "BELOW the corner, where Re Z climbs as ω² — the shaping regime."
                            : "at or ABOVE the corner, where Re Z has saturated and the load is "
                              + "nearly flat: lower R (a bigger sphere) is where the bending is.")
              : `no sphere realizes this pair — R implies a = ${aR.toFixed(3)} m, the corner implies `
                + `a = ${aT.toFixed(3)} m. Still a legal passive first-order load, just not a sphere.`)
        + (w > 0.3 ? " The radiation weight is high: the body is heavily loaded and may stop ringing"
                   + " altogether (α/ω > 1). It is not a volume control." : "");
      bdHint.style.color = "var(--muted)";
    } else if (m === "platebody") {
      // The plate body's own live guard: the EXACT Sherman-Morrison ceiling K_c ~ 14k is the same for
      // both boundaries AND shrinks as the grid grows, so a high-K × high-grid combo errors cleanly.
      const K = param("bridge_stiffness"), spl = param("sigma_plate"), np = param("n_plate");
      const near = K >= 10000;
      const bnd = domainSel.value === "supported" ? "soundboard" : "cymbal";
      bdHint.textContent =
        `bridge K = ${Math.round(K)} N/m into the ${bnd} (grid ${np}×${np})`
        + (near ? " — near the exact guard ceiling (K_c ~14k, and it SHRINKS as the grid grows)" : "")
        + ". "
        + (spl === 0
          ? "σ_plate = 0: the verdict is conservation drift THROUGH the coupling — the TOTAL is flat "
            + "while E_string sloshes into the plate you watch ring. Raise σ_plate for the passive, "
            + "multi-rate coupled decay."
          : `σ_plate = ${Math.round(spl)} s⁻¹: the coupled system decays, off-modal → multi-rate, `
            + "so passivity, no 2σ oracle.");
      bdHint.style.color = near ? "var(--warn, #ffcf5c)" : "var(--muted)";
    } else {
      bdHint.textContent = "";
    }
  }
  // Mallet: surface the felt-resolution guard LIVE (the ctor's warning never reaches the browser).
  // The rigid-wall estimate π√(M/K)·fs must span several steps or the stiff contact aliases — a
  // NOTE, not an error, since the energy method conserves even under-resolved. Harder felt (↑K, ↓M)
  // shortens the contact and raises the pitch, but also eats the resolution, so the two trade off.
  const mHint = $("mallet-hint");
  if (mHint) {
    if (m === "mallet") {
      const c = Math.sqrt(param("T") / param("rho"));
      const h = domainSel.value === "circle" ? 2 * param("radius") / param("N")
                                             : param("Lx") / param("N");
      const fs = c / (param("lambda") * h);
      const spc = Math.PI * Math.sqrt(param("mass") / param("stiffness")) * fs;
      const under = spc < 8;
      mHint.textContent = under
        ? `~${spc.toFixed(0)} steps/contact (< 8) — the stiff felt aliases; raise λ→lower or soften `
          + `K. Energy still conserves.`
        : `~${spc.toFixed(0)} steps/contact (rigid-wall estimate; the yielding head stretches it ~20×). `
          + `Harder felt (↑K) → shorter, brighter strike.`;
      mHint.style.color = under ? "var(--bad)" : "var(--muted)";
    } else {
      mHint.textContent = "";
    }
  }
}

// Every hint tracks every control. This was a list of the parameters each hint reads, and the list
// was how a hint went stale: the fret's out-of-reach warning said the opposite of the truth until
// its two sliders were added, and a pluck, a strike or a mallet slider was still missing. The hints
// only read sliders and write text, so refreshing all of them costs nothing.
function onControlChange() {
  updateLambdaHint();
  updateGuitarHint();
  scheduleAuto();
}

modelSel.addEventListener("change", () => {
  populateDomain(modelSel.value);
  populateControls(modelSel.value);
  prevDomain = domainSel ? domainSel.value : null;
  applyModelRanges();
  updateVisibility();
  updateLambdaHint();
  scheduleAuto();
});
if (domainSel) domainSel.addEventListener("change", () => {
  if (regimeSwitchRerangs(modelSel.value, prevDomain, domainSel.value)) applyModelRanges();
  prevDomain = domainSel.value;
  updateVisibility();
  updateLambdaHint();
  scheduleAuto();
});
// The control set and the plate's and the drum's selects re-gate the panel and re-render.
for (const sel of [controlsSel, $("wind-losses"), $("wind-shape"), $("wind-fingers"), $("wind-play"), $("reed-lay"), $("plate-material"), $("plate-set-by"), $("plate-grain"),
                   $("drum-head"), $("drum-set-by"), $("drumroom-walls"), $("string-material"),
                   $("coupled-ring"), $("coupled-split"), $("coupled-detune"), $("coupled-sweep")]) {
  if (sel) sel.addEventListener("change", () => {
    updateVisibility();
    updateLambdaHint();
    // A melody has its own notes: the fingers are then only what its button adds.
    if (sel.id === "wind-fingers" && playing() === "melody"
        && renderedParams && renderedParams.play === "melody") return;
    scheduleAuto();
  });
}
const nonlinearChk = $("nonlinear");
if (nonlinearChk) nonlinearChk.addEventListener("change", scheduleAuto);
const seedVelChk = $("seed-velocity");
if (seedVelChk) seedVelChk.addEventListener("change", () => { updateLambdaHint(); scheduleAuto(); });

function scheduleAuto() {
  if (!autoRender.checked) return;
  clearTimeout(autoTimer);
  setStatus("queued…", "busy");
  autoTimer = setTimeout(render, 400);
}

// ── networking ──────────────────────────────────────────────────────────────────────────────
function gatherParams() {
  const p = { model: modelSel.value };
  // Empty for a model without the select, which otherwise still holds the last model's regime.
  p.domain = DOMAIN_MODELS.includes(modelSel.value) ? domainSel.value : "";
  // The room's secondary select IS its wall termination, and the backend's key is `walls` — sent
  // explicitly rather than having the backend sniff `domain`, which carries a stale value from
  // whichever model was selected last.
  if (modelSel.value === "airbox") p.walls = domainSel.value;
  // The drum in a room: its domain select carries the MOUNTING, so the walls have their own.
  if (modelSel.value === "drumroom") p.walls = $("drumroom-walls").value;
  // The plate's control set and its three selects, sent for the plate and the gong only so no other
  // model's request changes. An empty grain means "let the server choose" (along a guitar's
  // length); the gong ignores it.
  if ((modelSel.value === "plate" || modelSel.value === "vk") && controlsSel) {
    p.controls = controlsSel.value;
    p.material = $("plate-material").value;
    p.set_by = $("plate-set-by").value;
    const grain = $("plate-grain").value;
    if (grain) p.grain = grain;
  }
  // The drum's control set and its two selects, likewise for the drums only.
  if (DRUM_MODELS.includes(modelSel.value) && controlsSel) {
    p.controls = controlsSel.value;
    p.head = $("drum-head").value;
    p.set_by = $("drum-set-by").value;
  }
  // The bow's and the tension string's control set, and the tension string's material.
  if ((modelSel.value === "bow" || modelSel.value === "tension" || modelSel.value === "stiff"
       || ONE_RING_MODELS.includes(modelSel.value)) && controlsSel) {
    p.controls = lossesRefused() ? "physical" : controlsSel.value;
    if (modelSel.value === "tension") p.string_material = $("string-material").value;
  }
  // The strings on a bridge: the control set and the four musical options (plan §17).
  if (COUPLED_MODELS.includes(modelSel.value) && controlsSel) {
    p.controls = controlsSel.value;
    p.ring_time = $("coupled-ring").checked;
    p.split = $("coupled-split").value;
    if (modelSel.value === "sympathetic") p.detune_tuning = $("coupled-detune").value;
    if (modelSel.value === "radbody") p.sweep_grid = $("coupled-sweep").value;
  }
  // The wind pages' control set (wind mapping plan §1): their domain select is the far end.
  if ((modelSel.value === "bore" || modelSel.value === "reed") && controlsSel) {
    p.controls = controlsSel.value;
    p.losses = realTube() ? "real" : "flat";
    if (tubeShape() !== "cylinder") p.shape = tubeShape();
    if (fingering()) p.fingers = fingering();
    if (playing() !== "hold") p.play = playing();
    if (playing() === "melody") p.melody = $("wind-melody").value;
  }
  if (modelSel.value === "reed") p.lay = $("reed-lay").value;
  for (const k in sliders) p[k] = +sliders[k].value * (scaleOf[k] || 1);
  if (nonlinearChk) p.nonlinear = nonlinearChk.checked;
  if (seedVelChk) p.seed_velocity = seedVelChk.checked;
  return p;
}

function setStatus(text, cls) {
  statusEl.textContent = text;
  statusEl.className = "status" + (cls ? " " + cls : "");
}

// One render in flight at a time. The server runs a thread per request and a coupled page's tuning
// takes tens of seconds, so a slider drag used to start several at once, and whichever finished
// last was drawn, stale or not (string mapping plan §17). A request made while one is running waits
// and goes when it ends, with the sliders as they are THEN — so only the newest is sent.
let rendering = false;
let renderPending = false;
let busyTimer = null;
let renderedParams = null;    // what the sound on the page was asked for

// A busy status with the seconds counted on it: a render takes from a blink to half a minute, and
// a line that never moves reads as a hang.
function startBusy(text) {
  const t0 = performance.now();
  setStatus(text, "busy");
  document.body.classList.add("busy");
  clearInterval(busyTimer);
  busyTimer = setInterval(() => {
    setStatus(`${text} ${Math.round((performance.now() - t0) / 1000)} s`, "busy");
  }, 1000);
}

function stopBusy() {
  clearInterval(busyTimer);
  document.body.classList.remove("busy");
}

// What a coupled page's tuning costs, timed at the default N = 100 on four cores (the search uses
// every core it finds), for the wait notice.
function tuningNotice() {
  const ring = $("coupled-ring").checked;
  const two = modelSel.value === "sympathetic";
  const plate = modelSel.value === "platebody";
  const est = ring
    ? (two ? "about half a minute" : plate ? "5–30 s" : "a few seconds")
    : (two ? "about 15 s" : "a second or two");
  return `tuning… solving the tension through the bridge${ring ? " and the string's loss" : ""} `
    + `(${est} at N = 100)`;
}

async function render() {
  clearTimeout(autoTimer);
  if (rendering) {
    renderPending = true;
    return;
  }
  rendering = true;
  const m = modelSel.value;
  startBusy(COUPLED_MODELS.includes(m) && musicalOn(m) ? tuningNotice() : "computing…");
  renderBtn.disabled = true;
  const asked = gatherParams();
  try {
    const resp = await fetch("/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(asked),
    });
    const data = await resp.json();
    stopBusy();
    if (data.error) {
      setStatus("error: " + data.error.message, "error");
      showOverlay("⚠ " + data.error.message);
      return;
    }
    renderedParams = asked;
    applyPayload(data);
    const scheme = data.lam_long !== undefined ? `λ_long ${data.lam_long}`
      : data.lambda !== undefined ? `λ ${data.lambda}`
      : data.mu !== undefined ? `μ ${data.mu}`
      : (data.nonlinear === false ? "linear" : "nonlinear");
    // The geometric string ships no audio at all (audio: null) — see its audio_note. Reporting
    // "0 audio samples" would read as a bug; say what it is instead.
    const tail = data.audio ? `${data.audio.n} audio samples` : "viz-only (no audio)";
    setStatus(
      `ok — fs_sim ${fmt(data.fs_sim)} Hz · ${scheme} · ` +
      `${data.frames.n_frames} frames · ${tail}`, "");
  } catch (err) {
    stopBusy();
    setStatus("network error: " + err, "error");
    showOverlay("⚠ The simulator did not answer. Is it still running?");
  } finally {
    renderBtn.disabled = false;
    rendering = false;
    if (renderPending) {
      renderPending = false;
      render();
    }
  }
}

// ── payload handling ────────────────────────────────────────────────────────────────────────
function b64ToFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function b64ToUint8(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

// The musical domain's read-out: what the targets mapped to, and the drift warning (the human's
// "allow and warn", parameter-mapping plan §3). Raw numbers from the server, formatted here.
function showTuning(data) {
  // The shared read-out shows whenever its group does (any musical page), so it is cleared before
  // a page with a read-out of its own takes over — else a previous string's text would linger.
  if ($("tuning-hint")) $("tuning-hint").textContent = "";
  if (data.model === "plate") { showPlateTuning(data); return; }
  if (data.model === "vk") { showVkTuning(data); return; }
  if (DRUM_MODELS.includes(data.model)) { showDrumTuning(data); return; }
  if (COUPLED_MODELS.includes(data.model)) { showCoupledTuning(data); return; }
  const hint = $("tuning-hint");
  if (!hint) return;
  const t = data.tuning;
  if (!t) { hint.textContent = ""; return; }
  const g = (x) => Number(x).toPrecision(4);
  // The wind pages (wind loss plan §8): the tube the pitch asked for, and each partial's ring time.
  if (t.kind === "bore" || t.kind === "reed") {
    const rings = t.partials.slice(0, 4).map((q) => `${Number(q.f).toFixed(1)} Hz ${g(q.t60)} s`);
    const holes = data.meta && data.meta.holes;
    hint.textContent = (holes ? "With every finger down: " : "")
      + `→ L = ${g(t.L)} m, ${g(t.width_mm)} mm wide`
      + `${t.kind === "reed" ? `; found in ${t.runs} runs` : ""}. The tube's partials and how long `
      + `each rings: ${rings.join(", ")}. ${t.warn ? "⚠ " : ""}${t.message}`;
    hint.style.color = t.warn ? "var(--accent-2)" : "var(--muted)";
    return;
  }
  // The ideal and flexible strings (plan §13): a pitch and one ring time on the harmonic law.
  if (t.kind === "ideal" || t.kind === "flexible") {
    const how = t.kind === "ideal"
      ? `fs = ${fmt(t.fs)} Hz follows the pitch so that λ = 1; the pitch and EVERY partial's `
        + `ring time are exact`
      : `λ = ${g(t.lambda)}; the pitch and ring time are exact at f₀`;
    hint.textContent = `→ T = ${g(t.T)} N, σ = ${g(t.sigma0)}. ${how}. `
      + `${t.warn ? "⚠ " : ""}${t.message}`;
    hint.style.color = t.warn ? "var(--accent-2)" : "var(--muted)";
    return;
  }
  // With a gauge (plan §15) the stiffness is the string's own: exact at f₀, and at the anchor
  // only its ring time — its pitch is where the gauge puts it.
  const exact = t.gauge
    ? `Exact at f₀, and partial ${t.anchor} rings exactly as long as asked.`
    : `Exact at f₀ and at partial ${t.anchor} (${g(t.f_anchor)} Hz).`;
  let text = `→ T = ${g(t.T)} N, κ = ${g(t.kappa)}, σ₀ = ${g(t.sigma0)}, `
    + `σ₁ = ${g(t.sigma1)}, λ = ${data.lambda}. ${exact} ${t.warn ? "⚠ " : ""}${t.message}`;
  // The tension string (string mapping plan §5): what the gauge gave, and what the pluck did.
  const gauge = t.gauge;
  if (gauge) {
    const sp = data.meta && data.meta.spectrum;
    const start = sp && sp.shift_cents !== null && sp.shift_cents !== undefined
      ? ` A ${fmt(param("amplitude") * 1000)} mm pluck starts ${sp.shift_cents >= 0 ? "+" : ""}`
        + `${Number(sp.shift_cents).toFixed(1)} cents sharp and settles on f₀.`
      : "";
    text += ` ${gauge.material} ${Number(gauge.diameter_mm).toFixed(2)} mm: ρ = ${g(gauge.rho)} `
      + `kg/m, EA = ${g(gauge.EA / 1000)} kN (E = ${g(gauge.E_gpa)} GPa at `
      + `${g(gauge.stress_mpa)} MPa); its bending stiffness stretches the overtones as B = `
      + `${g(gauge.gauge_inharmonicity)}, and partial ${t.anchor} sounds where that puts it `
      + `(${g(t.f_anchor)} Hz).${start} (${gauge.source})`;
    // Plan §12: a fit used outside its data, or a string past its breaking stress — warned, run.
    for (const w of gauge.warnings || []) text += ` ⚠ ${w}`;
  }
  // The stiff string (plan §14): one loss, so the anchor's ring time is what the scheme leaves it.
  if (t.anchor_t60 !== undefined) {
    text += ` One loss, so partial ${t.anchor} rings ${g(t.anchor_t60)} s — a read-out, not a `
      + `target.`;
  }
  // The bow (plan §9, §11): the bowed pitch against the tuned one; its cause is not established.
  if (t.bow_note) {
    const sp = data.meta && data.meta.spectrum;
    const bowed = sp && sp.pitch_cents !== null && sp.pitch_cents !== undefined
      ? ` Bowed: ${sp.pitch_cents >= 0 ? "+" : ""}${Number(sp.pitch_cents).toFixed(1)} cents.`
      : " Not clean one-slip bowing, so no bowed pitch is read.";
    text += `${bowed} ${t.bow_note}`;
  }
  hint.textContent = text;
  const stressWarn = !!(t.gauge && t.gauge.warnings && t.gauge.warnings.length);
  hint.style.color = t.warn || stressWarn ? "var(--accent-2)" : "var(--muted)";
}

// The strings on a bridge (string mapping plan §16–§17): the tension and string loss the coupled
// tuning solved, the note it put on the pitch, and — in a split band — the louder note beside it.
function showCoupledTuning(data) {
  const hint = $("tuning-hint");
  if (!hint) return;
  const t = data.tuning;
  if (!t) { hint.textContent = ""; return; }
  const g = (x) => Number(x).toPrecision(4);
  const pct = (s) => `${Math.round(100 * s)} %`;
  // A lossless note's ring time is roundoff (1e11 s and more), not a number to show.
  const rings = (n) => (n.t60 === null || n.t60 > 1e5 ? "rings without decay"
    : `rings ${g(n.t60)} s`);
  let text = `→ T = ${g(t.T)} N (the string alone would sound ${g(t.f_cl)} Hz), `
    + `σ = ${g(t.sigma)} s⁻¹, λ = ${data.lambda}. On the bridge it plays ${g(t.note.f)} Hz and `
    + `${rings(t.note)}, ${pct(t.note.share)} of that note's motion on the string`;
  // The plate page's far field is a read-out only: its plate's own loss is the only other one.
  const rest = data.model === "platebody" ? "the plate's loss gives" : "the body and the air give";
  text += t.ring_time ? "." : `; the string is lossless, so the ring time is whatever ${rest}.`;
  if (t.louder) {
    text += ` ⚠ Split band (a wolf note): a louder note at ${g(t.louder.f)} Hz carries `
      + `${pct(t.louder.share)}.`;
  }
  const others = (t.others || []).filter((o) => !t.louder || o.f !== t.louder.f);
  if (others.length) text += ` Other notes nearby: ${others.map((o) => g(o.f)).join(", ")} Hz.`;
  if (t.off_pitch) {
    text += " ⚠ Tuned as a unison and string B detuned afterwards, so the note has moved off "
      + "the pitch.";
  }
  if (t.sweep_grid === "fixed") {
    text += ` The air sweep runs on its own fixed grid (N = ${t.sweep_n}) with a lossless string, `
      + "so its string is slightly off pitch.";
  } else if (t.sweep_grid === "page") {
    text += " The air sweep runs on this page's grid with a lossless string; the air load it "
      + "varies moves the note, so it is in tune only at this page's R.";
  }
  hint.textContent = text;
  hint.style.color = t.louder || t.off_pitch ? "var(--accent-2)" : "var(--muted)";
}

// The plate's musical read-out (plate mapping plan §7): what the material and targets mapped to,
// how exactly the simulated plate meets them, and the ring times of the partials the two targets
// do not pin. Their pitch drift is the horizon strip's job, not repeated here.
function showPlateTuning(data) {
  const hint = $("plate-tuning-hint");
  if (!hint) return;
  const t = data.tuning;
  if (!t) { hint.textContent = ""; return; }
  const g = (x) => Number(x).toPrecision(4);
  const how = t.set_by === "pitch"
    ? `for f₀ = ${g(t.f0_target)} Hz the plate must be ${g(t.thickness_mm)} mm thick`
    : `at ${g(t.thickness_mm)} mm it sounds f₀ = ${g(t.f0)} Hz`;
  const rings = (t.partials || []).map((q) => `${g(q.f)} Hz → ${g(q.t60)} s`).join(", ");
  hint.textContent = `→ ${t.material}${t.grain ? `, grain along ${t.grain}` : ""}: ${how}. `
    + `κ = ${g(t.kappa)} m²/s, ρ_s = ${g(t.rho_s)} kg/m², σ₀ = ${g(t.sigma0)}, `
    + `σ₁ = ${g(t.sigma1)}, μ = ${t.mu}. Anchor ${g(t.anchor_frequency)} Hz. ${t.message} `
    + `Ring times: ${rings}. (${t.source})`;
  hint.style.color = t.crowded ? "var(--accent-2)" : "var(--muted)";
}

// The gong's and the cymbal's musical read-out (vk mapping plan §6): what the metal and the
// targets mapped to — met in the gentle-strike limit — then what the strike did to the note and
// what the run cost. Amber when Newton had to rescue steps: correct, but slow.
function showVkTuning(data) {
  const hint = $("plate-tuning-hint");
  if (!hint) return;
  const t = data.tuning;
  if (!t) { hint.textContent = ""; return; }
  const g = (x) => Number(x).toPrecision(4);
  const how = t.set_by === "pitch"
    ? `for a settled f₀ = ${g(t.f0_target)} Hz it must be ${g(t.thickness_mm)} mm thick`
    : `at ${g(t.thickness_mm)} mm it settles at f₀ = ${g(t.f0)} Hz`;
  const rings = (t.partials || []).map((q) => `${g(q.f)} Hz → ${g(q.t60)} s`).join(", ");
  const strike = data.strike_readout ? ` The strike ${data.strike_readout.message}` : "";
  const cost = data.cost ? ` Cost: ${data.cost.message}` : "";
  hint.textContent = `→ ${t.material}: ${how}. E = ${g(t.E_gpa)} GPa, ν = ${t.nu}, `
    + `ρ = ${g(t.rho)} kg/m³, σ₀ = ${g(t.sigma0)}, σ₁ = ${g(t.sigma1)}. Anchor `
    + `${g(t.anchor_frequency)} Hz. ${t.message}${strike}${cost} Ring times: ${rings}. `
    + `(${t.source})`;
  const rescued = data.cost && data.cost.rescued_steps > 0;
  hint.style.color = rescued || t.crowded ? "var(--accent-2)" : "var(--muted)";
}

// The drum's musical read-out (membrane mapping plan §6): what the head and the targets mapped to
// — the tension, the wave speed, both losses, λ — and the ring times of the partials the two
// targets do not pin.
function showDrumTuning(data) {
  const hint = $("drum-tuning-hint");
  if (!hint) return;
  const t = data.tuning;
  if (!t) { hint.textContent = ""; return; }
  const g = (x) => Number(x).toPrecision(4);
  const how = t.set_by === "pitch"
    ? `for f₀ = ${g(t.f0_target)} Hz the head needs ${g(t.tension)} N/m`
    : `at ${g(t.tension)} N/m it sounds f₀ = ${g(t.f0)} Hz`;
  const rings = (t.partials || []).map((q) => `${g(q.f)} Hz → ${g(q.t60)} s`).join(", ");
  hint.textContent = `→ ${t.head} (${g(t.rho)} kg/m²): ${how}. c = ${g(t.c)} m/s, `
    + `σ₀ = ${g(t.sigma0)}, σ₁ = ${g(t.sigma1)}, λ = ${t.lambda}. Anchor `
    + `${g(t.anchor_frequency)} Hz. ${t.message} Ring times: ${rings}. (${t.source})`;
  // Not amber when crowded, unlike the plate's: the drum is exact either way, and a round head's
  // anchor nearly always has a near-twin from the staircase splitting a pair.
  hint.style.color = "var(--muted)";
}

function applyPayload(data) {
  payload = data;
  showTuning(data);
  dims = (data.frames && data.frames.dims) || 1;
  frames = b64ToFloat32(data.frames.b64);
  nFrames = data.frames.n_frames;
  width = data.frames.width;
  fieldAmp = data.field_amp || 1;
  animDt = data.anim_dt || 1e-3;
  if (dims === 2) {
    gridNx = data.frames.nx; gridNy = data.frames.ny;
    maskData = data.mask ? b64ToUint8(data.mask.b64) : null;
    gridMeta = data.grid;
    heatCv = document.createElement("canvas");   // offscreen field-resolution buffer
    heatCv.width = gridNx; heatCv.height = gridNy;
  }
  isAirBox = dims === 3;
  if (isAirBox) {
    slicePlanes = data.frames.planes || [];
    sliceScale = data.frames.scale || { map: "linear", ref: fieldAmp, amp: fieldAmp };
    // One offscreen buffer per plane (the heatCv precedent), plus each plane's OFFSET into the
    // per-frame block — the planes have different node counts, so the offsets are cumulative and
    // are computed here once rather than re-derived on every animation frame.
    let off = 0;
    sliceCvs = slicePlanes.map((pl) => {
      const cv = document.createElement("canvas");
      cv.width = pl.nu; cv.height = pl.nv;
      const rec = { cv, plane: pl, offset: off };
      off += pl.nu * pl.nv;
      return rec;
    });
  }
  isGeom = data.model === "geometric";
  isSymp = data.model === "sympathetic";
  isJawari = data.model === "jawari";
  isJuari = data.model === "juari";
  isFret = data.model === "fret";
  isParam = data.regime === "parametric";
  // Plate-as-body: the plate heatmap is the main (dims = 2) field, loaded above; the string strip is
  // a SECOND 1D buffer drawn on top by drawPlateBody. Same frame count/times (one simulation).
  // The drum in a room rides the gong's path wholesale: a dims-2 head that ALSO carries a room.
  isVKRoom = data.model === "vkroom" || data.model === "drumroom";
  roomFrames = null; roomSliceCvs = null; roomNFrames = 0;
  if (isVKRoom && data.room_frames) {
    const rf = data.room_frames;
    roomFrames = b64ToFloat32(rf.b64);
    roomWidth = rf.width; roomNFrames = rf.n_frames; roomAnimDt = rf.anim_dt || animDt;
    roomScale = rf.scale || { ref: rf.amp || 1, amp: rf.amp || 1 };
    let off = 0;
    roomSliceCvs = (rf.planes || []).map((pl) => {
      const cv = document.createElement("canvas");
      cv.width = pl.nu; cv.height = pl.nv;
      const rec = { cv, plane: pl, offset: off };
      off += pl.nu * pl.nv;
      return rec;
    });
  }
  isPlateBody = data.model === "platebody";
  if (isPlateBody && data.string) {
    strFrames = b64ToFloat32(data.string.b64);
    strWidth = data.string.width;
    strX = data.string.x || null;
    strAmp = data.string.amp || 1;
  }
  if (isFret) {
    // The rail is scattered back onto GRID coordinates by the backend (NaN off its support), same
    // convention as the jawari's barrier, and shares fieldAmp for the same reason: drawn on its own
    // scale it would stop being the thing the string swings past.
    barrierProfile = data.grid.barrier || null;
    // Built ONCE into an offscreen buffer at field resolution and blitted per frame (the heatCv
    // precedent): the raster is up to 128 x 800 cells and never changes during playback, so
    // rebuilding it every animation frame would burn ~100k pixel writes at 60 Hz for no change.
    fretRasterCv = buildFretRaster(data.meta.contact.raster);
    fretActive = data.meta.contact.trace.active || null;
    // The animation is a WINDOW on the run (0.1 s of 0.4 s by default), while the raster spans the
    // whole run — so the playhead needs real times, not a frame index scaled by nFrames.
    frameTimes = data.frame_times || null;
  }
  // The reed IS a bore for viz purposes — same pressure field, same envelope, same per-end
  // dispatch — so it takes the whole path and only adds a mouth end type and its own pane.
  isBore = data.model === "bore" || data.model === "reed";
  isReed = data.model === "reed";
  if (isBore) {
    // The envelope is a running max|p(x)| over the FULL audio run, not a frame — it is what makes
    // the formed node/antinode structure legible, which no single instantaneous frame can show.
    // It shares fieldAmp with the polyline deliberately: drawn on its own scale it would stop
    // being an envelope OF the trace and become a second, unrelated curve.
    boreEnv = data.grid.envelope || null;
    boreEnds = (data.meta && data.meta.ends) || ["closed", "open"];
    // The mouth glow tracks the RATE energy leaves, not the cumulative total. The payload ships the
    // cumulative fraction (monotone, and the honest quantity for the energy panel), but a glow
    // driven by it would only ever brighten — a steady ramp that says nothing about WHEN sound
    // leaves. Differencing makes it pulse as each wavefront reaches the mouth, which is the thing
    // worth seeing. Normalized to the run's own peak rate so a 3e-4 bell is still visible.
    const rad = data.radiated_frames || [];
    boreRad = new Float32Array(rad.length);
    let peak = 0;
    for (let i = 1; i < rad.length; i++) {
      boreRad[i] = Math.max(0, rad[i] - rad[i - 1]);
      if (boreRad[i] > peak) peak = boreRad[i];
    }
    if (peak > 0) for (let i = 0; i < boreRad.length; i++) boreRad[i] /= peak;
    reedOpen = isReed && data.opening_frames ? Float32Array.from(data.opening_frames) : null;
    reedH0 = (data.meta && data.meta.H0) || 4e-4;
  }
  if (isJawari) {
    // The bridge profile (NaN off its support) and the per-frame wrap edge, which is the marker
    // whose travel IS the second claim. Both are in the same units as the field, so they share
    // fieldAmp — drawing the barrier on its own scale would destroy the one thing the picture is
    // for: how far the string has swung PAST the curve.
    barrierProfile = data.grid.barrier || null;
    wrapFrames = data.wrap_frames || null;
  }
  if (isJuari) {
    // A single-node point contact: the thread is ONE grid node (thread_node), and contact_frames[i]
    // is 1 when the string is caught on it this frame — the marker lights up on the downswing.
    threadNode = data.grid.thread_node;
    contactFrames = data.contact_frames || null;
  }
  if (isGeom) {
    orbitU = b64ToFloat32(data.orbit.u);
    orbitW = b64ToFloat32(data.orbit.w);
    orbitPerFrame = data.orbit.per_frame;
    // Scales are computed ONCE over the whole run, never per frame: a per-frame autoscale would
    // renormalize the whirl's growth away — the picture would look identical at every instant while
    // max|w| climbed 60×. u and w SHARE a scale (both transverse, and their ratio is exactly the
    // claim: equal ⇒ a circle, 1e-4 ⇒ a line); v gets its own, because it is a different physical
    // quantity (longitudinal stretch, orders smaller) and would otherwise be a flat line at 0.
    uwAmp = 0; vAmp = 0;
    for (let f = 0; f < nFrames; f++) {
      for (let i = 0; i < width; i++) {
        const u = Math.abs(frames[(f * 3 + 0) * width + i]);
        const w = Math.abs(frames[(f * 3 + 1) * width + i]);
        const v = Math.abs(frames[(f * 3 + 2) * width + i]);
        if (u > uwAmp) uwAmp = u;
        if (w > uwAmp) uwAmp = w;
        if (v > vAmp) vAmp = v;
      }
    }
    nFields = 3;
    fieldAmps = [uwAmp, uwAmp, vAmp];
    fieldLabels = ["u — transverse", "w — out of plane", "v — longitudinal"];
  } else if (isSymp) {
    // J strings, all the SAME quantity (transverse displacement), so they SHARE one scale computed
    // over the whole run — one string ringing up while the other rings down is the picture, and a
    // per-strip autoscale would flatten it away. Field names/count come from the payload.
    nFields = data.frames.fields.length;
    fieldLabels = data.frames.field_labels || data.frames.fields;
    let amp = 0;
    for (let k = 0; k < frames.length; k++) { const a = Math.abs(frames[k]); if (a > amp) amp = a; }
    fieldAmps = new Array(nFields).fill(amp || 1);
  }
  audioSamples = data.audio ? b64ToFloat32(data.audio.b64) : null;
  audioFs = data.audio ? data.audio.fs : 48000;
  stopAudio();                           // the old sound does not play on over the new picture
  audioBuf = null;                       // rebuilt lazily on first Play
  updateAudioTransport(data);
  currentFrame = 0; animStart = 0;
  scrub.max = Math.max(0, nFrames - 1);
  scrub.value = 0;
  hideOverlay();
  drawEnergy();
  drawDiagnostics();
  drawHorizon();
  updateGuitarHint();
  document.dispatchEvent(new CustomEvent("scene", { detail: data }));
}

// A model with no audio gets no player, and the note says WHY rather than leaving a dead button.
function updateAudioTransport(data) {
  const has = !!data.audio;
  playAudioBtn.hidden = !has;
  const lbl = $("loop-audio-label");
  if (lbl) lbl.hidden = !has;
  const note = $("audio-note");
  if (note) {
    note.hidden = has;
    note.textContent = data.audio_note || "";
  }
}

// ── the resolution horizon read-out ─────────────────────────────────────────────────────────
// "How far up the frequency range can this configuration be trusted?" — the payload's `horizon`
// block, rendered. It is a two-value union and BOTH arms are drawn: a scene with no continuum
// reference (a staircased outline, a nonlinear resonator, a bridge-coupled terminus, the bore)
// ships a reason instead of a number, and printing nothing there would read as "fine" rather than
// as "not measurable". See docs/dev/resolution-horizon-plan.md section 12.
let horizonCents = 5;

function fmtHz(hz) {
  if (hz === null || hz === undefined) return "—";
  if (hz >= 1000) return (hz / 1000).toFixed(2) + " kHz";
  return (hz < 100 ? hz.toFixed(1) : Math.round(hz).toString()) + " Hz";
}

function drawHorizon() {
  const box = $("horizon"), badge = $("horizon-badge"), line = $("horizon-line");
  const detail = $("horizon-detail"), bandsEl = $("horizon-bands");
  const h = payload && payload.horizon;
  if (!box || !h) { if (box) box.hidden = true; if (detail) detail.textContent = ""; return; }
  box.hidden = false;
  bandsEl.hidden = h.kind !== "prefix";

  if (h.kind === "none") {
    badge.className = "badge muted";
    badge.textContent = "not quoted";
    line.innerHTML = "<b>No resolution horizon for this scene.</b>";
    detail.textContent = h.reason;
    return;
  }

  const b = h.bands.find((x) => x.cents === horizonCents) || h.bands[0];
  [...bandsEl.querySelectorAll("button")].forEach((btn) => {
    btn.classList.toggle("on", +btn.dataset.cents === b.cents);
  });
  const flat = (c) => `${Math.abs(c).toFixed(1)}¢ ${c < 0 ? "flat" : "sharp"}`;
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  if (b.saturated) {
    // Nothing in the resolvable spectrum is out of tune, so the GRID is the limit, not the pitch
    // error — the ideal string at λ = 1, where the two errors cancel identically.
    badge.className = "badge good";
    badge.textContent = "whole grid";
    line.innerHTML = `<b>In tune all the way up.</b> Every one of the ${h.n_modes} modes of `
      + `${h.of} is within ${b.cents}¢ of the continuum, to the top of the grid at `
      + `${fmtHz(h.f_max)}. The grid, not the pitch error, is what ends this claim.`;
  } else if (b.modes === 0) {
    // Live, not defensive: the plan's N = 16 plate has its FUNDAMENTAL 9.6 cents flat.
    badge.className = "badge bad";
    badge.textContent = "—";
    line.innerHTML = `<b>Nothing here is in tune to ${b.cents}¢.</b> Even the lowest mode of `
      + `${h.of} — ${b.limited_by} — is ${flat(b.limit_cents)}.`;
  } else {
    badge.className = "badge good";
    badge.textContent = fmtHz(b.hz);
    line.innerHTML = `<b>Trustworthy to ${fmtHz(b.hz)}</b> — ${plural(b.modes, "mode")} of `
      + `${h.of} below that, all within ${b.cents}¢ of the continuum. The next one up, `
      + `${b.limited_by} at ${fmtHz(b.limit_hz)}, is ${flat(b.limit_cents)}.`;
  }

  const lines = [];
  if (h.dims === 2 && b.index > 0) {
    // The index reading, and it is the one that survives being quoted: a horizon in hertz is
    // family-dependent (the axial and diagonal families of one plate are √2 apart at the same
    // cents), a horizon in mode index is not. The corner rule is what licenses reading a BLOCK off
    // a family's prefix, and which corner is worst is a property of the scheme. Suppressed at
    // index 0, where "every mode with m, n <= 0" is a sentence about the empty set and the
    // headline has already said it.
    //
    // The tied names come from the per-family rows and never from splitting `family`: the names
    // contain commas of their own ("axial (m, 1)"), and splitting one printed "axial (m and 1)".
    const names = b.families.filter((f) => f.index === b.index).map((f) => f.name);
    const joined = names.length < 2 ? b.family
      : names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
    const corner = b.family_tied
      ? `no single worst corner at this index — ${joined} end together`
      : `worst corner: ${b.family}`;
    lines.push(`in mode index: every mode with m, n ≤ ${b.index} is inside ${b.cents}¢ `
      + `(${corner}). A ceiling in hertz is family-dependent; a mode index is not.`);
  }
  lines.push(`${h.scheme} · ${h.n_modes} modes on the grid · spectrum reaches `
    + `${fmtHz(h.f_max)} · Nyquist ${fmtHz(h.nyquist)}`);
  if (!b.monotone) {
    lines.push("⚠ the error is not monotone along the limiting family, so this count is a "
      + "conservative leading prefix — not the highest mode that happens to be in tune.");
  }
  detail.textContent = lines.join("\n");
}

// ── the horizon, drawn ON the panel ─────────────────────────────────────────────────────────
// The strip above says "trustworthy to 2 kHz"; these helpers say the same thing in the place the
// partials are already drawn. One rule governs all of it: **where the mark goes comes from
// `payload.horizon`, how far the panel reaches comes from the display array, and the two are
// never mixed.** That is section 12.5's trap run backwards — there, a horizon read off a 12-long
// display list was a fact about the list rather than about the scheme; here, a mark clamped to the
// right-hand edge of a panel the horizon sits beyond would be the same lie drawn instead of
// computed. So a horizon outside the panel draws NOTHING and says so in the readout: absence plus
// a sentence is the correct output, not a degraded one.
//
// The gate is `kind === "prefix"`, never a list of model names. The payload's union arm already
// knows which scenes have a number — including ones this file has never enumerated — and a scene
// that refuses gets no mark at all rather than a mark at zero.
function horizonBand() {
  const h = payload && payload.horizon;
  if (!h || h.kind !== "prefix") return null;
  return h.bands.find((x) => x.cents === horizonCents) || h.bands[0];
}

// The page's own record of what a panel decided — the move `applyUrlSliders` already makes with
// `window.__urlParamNotes`, and for the same reason it was needed there: a mark that silently
// disagrees with the strip looks exactly like one that agrees with it, and batch 19 shipped a deep
// link that dropped every parameter for a whole batch because nothing failed when it did. The
// headless harness reads this and cross-checks it against the strip; the pixels are not asserted,
// the DECISION is. `reason` is one of:
//   refused    — this scene has no number (the union's other arm), so nothing is drawn;
//   whole-grid — nothing in the resolvable spectrum is out of tune, so no region is beyond it;
//   off-panel  — the horizon is past the last mode this panel draws (see the rule above);
//   zero-modes — nothing is in tune, so the WHOLE panel is beyond the horizon;
//   drawn      — a cut inside the panel, with the region past it shaded.
function markHorizon(reason, at, units) {
  window.__horizonMark = {
    drawn: reason === "drawn" || reason === "zero-modes",
    reason: reason,
    at: at === undefined ? null : at,
    units: units || null,
  };
}

// Shade the part of a panel that lies beyond the horizon, with a rule at the boundary. Shading
// rather than a bare rule because the claim is about a REGION: a line says "something happens
// here", the wash says "everything to the right of this is unwarranted", which is the sentence the
// strip is already making. Red (--bad) is the one colour not already spoken for in this panel's
// vocabulary — grey dashed is the continuum oracle, blue the discrete eigenmodes, yellow a detected
// peak, green the FFT — so the mark cannot be misread as a mode of any kind.
function shadeBeyondHorizon(g, xcut, xRight, top, bottom, label) {
  g.save();
  g.fillStyle = "rgba(255,107,107,.09)";
  g.fillRect(xcut, top, Math.max(0, xRight - xcut), bottom - top);
  g.strokeStyle = "rgba(255,107,107,.55)"; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(xcut, top); g.lineTo(xcut, bottom); g.stroke();
  if (label) {
    g.fillStyle = "rgba(255,107,107,.85)";
    g.font = "10px ui-monospace, monospace";
    // The label belongs to the shaded REGION, so when the region is too narrow to hold it the
    // label slides left to stay on the canvas rather than being clipped off the right edge.
    const w = g.measureText(label).width;
    g.fillText(label, Math.max(2, Math.min(xcut + 5, xRight - w - 2)), top + 11);
  }
  g.restore();
}

// The hertz reading, on a frequency axis. Shared by the two 2-D spectrum panels — the membrane/
// plate mode spectrum and the von Karman panel, which draws the SAME plate when its nonlinearity
// is switched off (and refuses when it is on; the union arm decides that, not this function).
// Returns the sentence for the readout, "" when there is nothing to say.
//
// This axis is in hertz, so the mark is a FREQUENCY and never a mode count. Section 12.3 warns
// that the hertz ceiling does not license "the first N modes" — the membrane's two readings differ
// by a factor of four — and printing a count here would make exactly that overstatement. The count
// belongs to the index axis, which is the 1-D panel's.
function drawHorizonOnFreqAxis(g, fx, fmax, x0, xRight, top, bottom) {
  const hb = horizonBand();
  if (!hb) { markHorizon("refused"); return ""; }
  if (hb.saturated) {
    markHorizon("whole-grid", hb.hz, "hz");
    return `horizon: in tune to the top of the grid (${fmtHz(hb.hz)}) at ${hb.cents}¢`;
  }
  if (hb.modes === 0) {
    markHorizon("zero-modes", 0, "hz");
    shadeBeyondHorizon(g, x0, xRight, top, bottom, `nothing inside ${hb.cents}¢`);
    return `horizon: none at ${hb.cents}¢ — even ${hb.limited_by} is out of tune`;
  }
  if (hb.hz == null || hb.hz > fmax) {
    markHorizon("off-panel", hb.hz, "hz");
    return `horizon: ${fmtHz(hb.hz)} at ${hb.cents}¢ — above this panel, which reaches `
      + `${fmtHz(fmax)}`;
  }
  markHorizon("drawn", hb.hz, "hz");
  shadeBeyondHorizon(g, fx(hb.hz), xRight, top, bottom, `beyond ${fmtHz(hb.hz)}`);
  return `horizon: in tune to ${fmtHz(hb.hz)} at ${hb.cents}¢ — shaded beyond`;
}

// ── string animation ────────────────────────────────────────────────────────────────────────
function drawString(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight, midY = H / 2, margin = 22;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, midY); g.lineTo(W, midY); g.stroke();
  if (!frames || nFrames === 0) return;

  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const sx = (W - 2 * margin) / (width - 1);
  const sy = (H / 2 - margin) / amp * 0.92;
  const base = idx * width;

  // pickup marker — suppressed for the body models (their audio is the far-field radiated pressure
  // and the backend probes the terminus at x = L, so there is no movable pickup to mark).
  if (payload && payload.model !== "body" && payload.model !== "radbody"
      && payload.model !== "airload") {
    const px = margin + Math.round(param("pickup_position") * (width - 1)) * sx;
    g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]); g.lineWidth = 1;
    g.beginPath(); g.moveTo(px, 8); g.lineTo(px, H - 8); g.stroke(); g.setLineDash([]);
  }

  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2.5; g.lineJoin = "round";
  g.beginPath();
  for (let i = 0; i < width; i++) {
    const x = margin + i * sx;
    const y = midY - frames[base + i] * sy;
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  // endpoints
  g.fillStyle = "#8b98a8";
  g.beginPath(); g.arc(margin, midY, 3.5, 0, 7); g.fill();
  g.beginPath(); g.arc(W - margin, midY, 3.5, 0, 7); g.fill();
}

// ── jawari: the string over its bridge, plus a zoom on the wrap ──────────────────────────────
// Two views because one cannot carry both halves. The bridge spans ~15 % of the string and its
// curve drops ~1 mm against an 8 mm swing, so in the full view it is a few pixels of detail near
// the termination — you can see THAT the string is held off the rest line but not that it is lying
// along a curve. The zoom (right) is the money picture: the string conforming to the parabola over
// a span that grows and shrinks, with the departure point sliding. Same trap as the phantom
// batch's two spectra, one level over.
function drawJawariViz(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const fullW = Math.round(W * 0.58);
  drawJawariPane(g, idx, 0, 0, fullW, H, false);
  drawJawariPane(g, idx, fullW, 0, W - fullW, H, true);
}

// One pane. `zoom` restricts the x-range to the bridge span (plus a margin) and rescales y to the
// bridge depth, so the curve fills the box instead of hugging the axis.
function drawJawariPane(g, idx, x0, y0, w, h, zoom) {
  const sp = payload && payload.meta && payload.meta.spectrum;
  const xs = (payload && payload.grid && payload.grid.x) || [];
  if (!frames || nFrames === 0 || !xs.length) return;
  const span = (payload.meta && payload.meta.bridge_span) || 0.15;
  const Lx = xs[xs.length - 1] || 1;
  const margin = 20;

  // Node window. Zoomed: the bridge plus half again, so the string is seen ARRIVING at the curve.
  const iMax = zoom ? Math.min(width - 1, Math.ceil((span * 1.6 / Lx) * (width - 1))) : width - 1;
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  // Zoomed, the vertical scale follows the BRIDGE depth, not the pluck amplitude: at the full
  // scale a 1 mm curve under an 8 mm swing is ~4 px of the box and the wrap is invisible.
  let vAmpLocal = amp;
  if (zoom && sp && sp.depth) vAmpLocal = Math.max(sp.depth * 3.0, amp * 0.22);
  const midY = y0 + h * (zoom ? 0.42 : 0.5);
  const sx = (w - 2 * margin) / iMax;
  const sy = (Math.min(midY - y0, y0 + h - midY) - margin) / vAmpLocal * 0.92;
  const px = (i) => x0 + margin + i * sx;
  const py = (v) => midY - v * sy;

  g.save();
  g.beginPath(); g.rect(x0, y0, w, h); g.clip();

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x0, midY); g.lineTo(x0 + w, midY); g.stroke();

  // The bridge itself: a filled body below the curve reads as a solid the string rests ON, where a
  // bare line reads as just another trace.
  if (barrierProfile) {
    const pts = [];
    for (let i = 0; i <= iMax; i++) {
      const b = barrierProfile[i];
      if (b !== null && b !== undefined && isFinite(b)) pts.push([px(i), py(b)]);
    }
    if (pts.length > 1) {
      g.beginPath();
      g.moveTo(pts[0][0], pts[0][1]);
      for (const [X, Y] of pts) g.lineTo(X, Y);
      g.lineTo(pts[pts.length - 1][0], y0 + h);
      g.lineTo(pts[0][0], y0 + h);
      g.closePath();
      g.fillStyle = "rgba(198,142,86,.20)"; g.fill();
      g.strokeStyle = "#c68e56"; g.lineWidth = 2;
      g.beginPath();
      g.moveTo(pts[0][0], pts[0][1]);
      for (const [X, Y] of pts) g.lineTo(X, Y);
      g.stroke();
    }
  }

  // The string.
  g.strokeStyle = "#4cc2ff"; g.lineWidth = zoom ? 2.5 : 2; g.lineJoin = "round";
  g.beginPath();
  const base = idx * width;
  for (let i = 0; i <= iMax; i++) {
    const Y = py(frames[base + i]);
    if (i === 0) g.moveTo(px(i), Y); else g.lineTo(px(i), Y);
  }
  g.stroke();

  // The departure point — the furthest-in-contact node. -1 means the string is clear of the bridge
  // this frame, and drawing nothing then is deliberate: the marker's absence is the intermittency.
  const we = wrapFrames && idx < wrapFrames.length ? wrapFrames[idx] : -1;
  if (we >= 0 && we <= iMax) {
    const bx = px(we), by = py(barrierProfile ? barrierProfile[we] : 0);
    g.fillStyle = "#ff6b6b";
    g.beginPath(); g.arc(bx, by, zoom ? 5 : 3.5, 0, 7); g.fill();
    if (zoom) {
      g.strokeStyle = "rgba(255,107,107,.45)"; g.lineWidth = 1; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(bx, y0 + 6); g.lineTo(bx, y0 + h - 6); g.stroke(); g.setLineDash([]);
    }
  }

  if (!zoom) {
    const pk = margin + Math.round(param("pickup_position") * (width - 1)) * sx;
    g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]); g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0 + pk, y0 + 8); g.lineTo(x0 + pk, y0 + h - 8); g.stroke();
    g.setLineDash([]);
    g.fillStyle = "#8b98a8";
    g.beginPath(); g.arc(px(0), midY, 3.5, 0, 7); g.fill();
    g.beginPath(); g.arc(px(iMax), midY, 3.5, 0, 7); g.fill();
  }

  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText(zoom ? `zoom — the bridge (0 … ${(span * 1.6).toFixed(2)} m)`
                  : "the whole string", x0 + margin, y0 + 14);
  if (zoom && we >= 0) {
    g.fillStyle = "#ff6b6b";
    g.fillText(`departure node ${we}`, x0 + margin, y0 + 28);
  }
  g.restore();
}

// ── juari: the string over its single-node cotton thread ─────────────────────────────────────
// A POINT contact, so unlike the jawari (a curved wrap that needs a zoom pane) one full-width pane
// carries it: the whole string swinging, the thread a peg at one grid node on the rest line. The
// peg lights up on the downswing, the frames it is CAUGHT (contact_frames) — that catch is what
// clips the partials with an antinode there. The map/mechanism live in the diagnostics panel; this
// pane is just "watch the thread grab the string".
function drawJuariViz(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight, margin = 26;
  g.clearRect(0, 0, W, H);
  const xs = (payload && payload.grid && payload.grid.x) || [];
  if (!frames || nFrames === 0 || !xs.length) return;

  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const midY = H * 0.5;
  const sx = (W - 2 * margin) / (width - 1);
  const sy = (Math.min(midY, H - midY) - margin) / amp * 0.92;
  const px = (i) => margin + i * sx;
  const py = (v) => midY - v * sy;

  // rest line
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, midY); g.lineTo(W, midY); g.stroke();

  // the string
  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2; g.lineJoin = "round";
  g.beginPath();
  const base = idx * width;
  for (let i = 0; i < width; i++) {
    const Y = py(frames[base + i]);
    if (i === 0) g.moveTo(px(i), Y); else g.lineTo(px(i), Y);
  }
  g.stroke();

  // the thread: a peg standing on the rest line at its grid node. It brightens the frames the
  // string is caught on it (contact_frames), which is the whole point — the catch clips the highs.
  const caught = contactFrames && idx < contactFrames.length ? contactFrames[idx] : 0;
  if (threadNode >= 0 && threadNode < width) {
    const tx = px(threadNode);
    g.strokeStyle = caught ? "#ff6b6b" : "#c68e56"; g.lineWidth = caught ? 3 : 2;
    g.beginPath(); g.moveTo(tx, midY); g.lineTo(tx, midY + (caught ? 16 : 12)); g.stroke();
    g.fillStyle = caught ? "#ff6b6b" : "#c68e56";
    g.beginPath(); g.arc(tx, midY, caught ? 5 : 3.5, 0, 7); g.fill();
    if (caught) {
      g.strokeStyle = "rgba(255,107,107,.4)"; g.lineWidth = 1; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(tx, 8); g.lineTo(tx, H - 8); g.stroke(); g.setLineDash([]);
    }
  }

  // pickup line + terminations
  const pk = px(Math.round(param("pickup_position") * (width - 1)));
  g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(pk, 8); g.lineTo(pk, H - 8); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#8b98a8";
  g.beginPath(); g.arc(px(0), midY, 3.5, 0, 7); g.fill();
  g.beginPath(); g.arc(px(width - 1), midY, 3.5, 0, 7); g.fill();

  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText("the string over its cotton thread", margin, 16);
  g.fillStyle = caught ? "#ff6b6b" : "#c68e56";
  g.fillText(`thread node ${threadNode}${caught ? " — caught" : ""}`, margin, 30);
}

// ── fret / flat rail: the string on its rail, and the contact raster ─────────────────────────
// The jawari's inverse in physics AND in layout. The jawari's claim is a travelling wrap on a
// SUSTAINED contact, so it spends both its panes on geometry, one of them zoomed. The fret's claim
// is INTERMITTENCY — slap and release — which no single frame can carry and no zoom would help:
// what it needs is the whole history at once. So the money panel is the RASTER (right, 58 %), an
// x-vs-t map of where and when the string touched, and the animation takes the smaller pane.
//
// The animation is deliberately TO SCALE, sharing one `sy` for the string AND the rail: at the
// default the 2 mm clearance is 37.5 % of the 5.33 mm peak swing — ~75 px here — so the gap, the
// rail and the string all read at one honest scale. This is the first contact model in the viewer
// that needs no zoom pane; "contact models need a zoom pane" was a fact about the jawari's and the
// reed's amplitude ratios, not a fact about contact.
function drawFretViz(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const animW = Math.round(W * 0.42);
  drawFretString(g, idx, 0, 0, animW, H);
  drawFretRaster(g, idx, animW, 0, W - animW, H);
}

// The uint8 grey (row-major, rows = support x, cols = time) as an offscreen image. 0 is drawn
// TRANSPARENT rather than black so "no contact" is the panel background — the ink then reads as
// the signal itself. The backend guarantees any genuine touch maps to >= 1, so nothing a binary
// mask would show is lost to rounding, and the grey is a strict refinement of that mask.
function buildFretRaster(r) {
  if (!r || !r.n_rows || !r.n_cols) return null;
  const px = b64ToUint8(r.b64);
  const cv = document.createElement("canvas");
  cv.width = r.n_cols; cv.height = r.n_rows;
  const img = cv.getContext("2d").createImageData(r.n_cols, r.n_rows);
  for (let i = 0; i < r.n_rows * r.n_cols; i++) {
    const v = px[i], o = i * 4;
    if (!v) { img.data[o + 3] = 0; continue; }
    const t = v / 255;
    img.data[o] = 255;
    img.data[o + 1] = Math.round(130 + 110 * t);
    img.data[o + 2] = Math.round(55 + 95 * t);
    img.data[o + 3] = 255;
  }
  cv.getContext("2d").putImageData(img, 0, 0);
  return cv;
}

function drawFretString(g, idx, x0, y0, w, h) {
  if (!frames || nFrames === 0) return;
  const m = payload.meta, margin = 20, midY = y0 + h * 0.5;
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const sx = (w - 2 * margin) / (width - 1);
  const sy = (h / 2 - margin) / amp * 0.92;
  const px = (i) => x0 + margin + i * sx;
  const py = (v) => midY - v * sy;

  g.save();
  g.beginPath(); g.rect(x0, y0, w, h); g.clip();
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x0, midY); g.lineTo(x0 + w, midY); g.stroke();

  // The rail as a filled solid, not a stroke: a bare line reads as one more trace, and the whole
  // point is that the string cannot pass through it. A rect is exact here because the rail is FLAT
  // by construction (that is the model — the jawari is the curved configuration), so unlike
  // drawJawariPane there is no profile to trace point by point.
  let railY = null, iRail = -1;
  if (barrierProfile) {
    const pts = [];
    for (let i = 0; i < width; i++) {
      const b = barrierProfile[i];
      if (b !== null && b !== undefined && isFinite(b)) { pts.push(i); railY = py(b); }
    }
    if (pts.length > 1) {
      iRail = pts[pts.length - 1];
      // A SLAB, not a fill to the floor of the pane: at this scale the rail sits ~59 px below the
      // rest line, so filling to the bottom paints a third of the panel brown and the eye reads the
      // rail's thickness — which is not a physical quantity — as the loudest thing on screen.
      g.fillStyle = "rgba(198,142,86,.22)";
      g.fillRect(px(pts[0]), railY, px(iRail) - px(pts[0]), 14);
      g.strokeStyle = "#c68e56"; g.lineWidth = 2.5;
      g.beginPath(); g.moveTo(px(pts[0]), railY); g.lineTo(px(iRail), railY); g.stroke();
    }
  }

  // The string, with the nodes currently IN CONTACT picked out. Contact is u <= b node-by-node —
  // the same test the solver's active set uses — so this is a rendering of the shipped field, not
  // a statistic re-derived from the picture. It is drawn and never counted on screen: every count
  // this panel quotes comes from the payload, at full rate.
  const base = idx * width;
  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2.5; g.lineJoin = "round";
  g.beginPath();
  for (let i = 0; i < width; i++) {
    const X = px(i), Y = py(frames[base + i]);
    if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
  }
  g.stroke();
  if (barrierProfile) {
    g.fillStyle = "#ff6b6b";
    for (let i = 0; i < width; i++) {
      const b = barrierProfile[i];
      if (b === null || b === undefined || !isFinite(b)) continue;
      if (frames[base + i] <= b) { g.beginPath(); g.arc(px(i), py(b), 2.2, 0, 7); g.fill(); }
    }
  }

  // The clearance, drawn as the dimension it is. This is the to-scale claim made checkable by eye:
  // the gap on screen really is the gap, in the same units as the swing above it.
  if (railY !== null) {
    const dx = x0 + margin + Math.round((width - 1) * 0.62) * sx;
    g.strokeStyle = "rgba(198,142,86,.75)"; g.lineWidth = 1; g.setLineDash([2, 2]);
    g.beginPath(); g.moveTo(dx, midY); g.lineTo(dx, railY); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#c68e56"; g.font = "10px ui-monospace, monospace";
    g.fillText(`${(m.clearance * 1000).toFixed(1)} mm`, dx + 4, (midY + railY) / 2 + 3);
  }

  const pk = px(Math.round(param("pickup_position") * (width - 1)));
  g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(pk, y0 + 8); g.lineTo(pk, y0 + h - 8); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#8b98a8";
  g.beginPath(); g.arc(px(0), midY, 3.5, 0, 7); g.fill();
  g.beginPath(); g.arc(px(width - 1), midY, 3.5, 0, 7); g.fill();

  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText("the string on its rail — to scale, no zoom", x0 + margin, y0 + 14);
  g.font = "10px ui-monospace, monospace";
  g.fillText(`rail spans 0 … ${m.rail_span} m  (${m.rail_frac}·L)`, x0 + margin, y0 + h - 8);
  if (frameTimes && idx < frameTimes.length) {
    g.fillStyle = "#ffcf5c";
    g.fillText(`t = ${(frameTimes[idx] * 1000).toFixed(2)} ms`, x0 + w - 96, y0 + 14);
  }
  g.restore();
}

// The money panel. Its x-extent is the rail's SUPPORT (x0..x1), which is narrower than the
// animation above whenever rail_frac < 1 — so it carries its own labelled axes rather than being
// forced into pixel alignment with the animation. Self-describing beats coincidentally aligned.
function drawFretRaster(g, idx, x0, y0, w, h) {
  const ct = payload && payload.meta && payload.meta.contact;
  if (!ct) return;
  const r = ct.raster;
  const padL = 46, padR = 14, top = 24, rasterH = 118, gap = 10, traceH = 44;
  const xA = x0 + padL, plotW = w - padL - padR;
  const yA = y0 + top, yB = yA + rasterH;
  const tA = yB + gap, tB = tA + traceH;
  const t0 = r.t0, t1 = r.t1 || 1;
  const tx = (t) => xA + ((t - t0) / (t1 - t0)) * plotW;

  g.save();
  g.beginPath(); g.rect(x0, y0, w, h); g.clip();
  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText("contact raster — where and when the string touches", xA, y0 + 14);

  g.fillStyle = "rgba(20,26,34,.6)"; g.fillRect(xA, yA, plotW, rasterH);
  if (fretRasterCv) {
    g.imageSmoothingEnabled = false;
    g.drawImage(fretRasterCv, xA, yA, plotW, rasterH);
    g.imageSmoothingEnabled = true;
  }
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(xA, yA, plotW, rasterH);
  g.font = "9px ui-monospace, monospace"; g.fillStyle = "#8b98a8";
  g.fillText(`x=${r.x0}`, x0 + 4, yA + 8);
  g.fillText(`x=${r.x1}`, x0 + 4, yB - 2);
  g.fillText(`${r.t0.toFixed(3)} s`, xA, tB + 12);
  g.fillText(`${r.t1.toFixed(3)} s`, xA + plotW - 40, tB + 12);

  // The animated window against the whole run: the animation covers 0.06 s of a 0.4 s raster by
  // default, so without this the playhead appears to stall in the left seventh for no visible
  // reason. Drawn as a BAND over both plots rather than a bracket above them — it names a slice of
  // time, so it should be shown as one, and a bracket line collided with the panel title anyway.
  if (frameTimes && frameTimes.length > 1) {
    const a = tx(frameTimes[0]), b = tx(frameTimes[frameTimes.length - 1]);
    g.fillStyle = "rgba(76,194,255,.10)"; g.fillRect(a, yA, b - a, tB - yA);
    g.strokeStyle = "rgba(76,194,255,.45)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(b, yA); g.lineTo(b, tB); g.stroke();
    g.fillStyle = "rgba(76,194,255,.75)"; g.fillText("animated", a + 3, yA + 9);
  }

  // |C|_active, on the FULL support and column-MAX reduced so it lines up under the raster.
  // Binning x is free for the picture and fatal for this number (69 collapses to 23 at 33 bins),
  // which is why the trace is computed on the support the solver actually used.
  g.strokeStyle = "#2a3340"; g.strokeRect(xA, tA, plotW, traceH);
  const sup = ct.support || 1;
  if (fretActive && fretActive.length) {
    const n = fretActive.length;
    g.fillStyle = "rgba(76,194,255,.35)"; g.strokeStyle = "#4cc2ff"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(xA, tB);
    for (let i = 0; i < n; i++) {
      const v = fretActive[i] == null ? 0 : fretActive[i];
      g.lineTo(xA + (i / (n - 1 || 1)) * plotW, tB - (v / sup) * traceH);
    }
    g.lineTo(xA + plotW, tB); g.closePath(); g.fill();
  }
  const yMax = tB - (ct.active_max / sup) * traceH;
  g.strokeStyle = "rgba(255,107,107,.6)"; g.setLineDash([3, 3]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(xA, yMax); g.lineTo(xA + plotW, yMax); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#8b98a8";
  g.fillText(`|𝒞| 0…${sup}`, x0 + 4, tA + 8);
  g.fillStyle = "#ff6b6b"; g.fillText(`max ${ct.active_max}`, xA + 4, yMax - 3);

  // The playhead ties the two panes together — the only thing that does, since their x axes mean
  // different things (string position vs time).
  if (frameTimes && idx < frameTimes.length) {
    const X = tx(frameTimes[idx]);
    g.strokeStyle = "rgba(255,207,92,.8)"; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(X, yA); g.lineTo(X, tB); g.stroke();
  }

  drawFretClaim(g, ct, x0 + 6, tB + 28, w - 14);
  g.restore();
}

// Say the claim out loud. A raster that looks busy is NOT the claim being shown — and every scalar
// here is quoted from the payload, computed at full rate on the full support. The image is an
// OR-reduction and therefore a dilation in time: its column-collapsed duty reads 28.8 % against a
// true 15.5 %, so reading any of these numbers off the pixels would be wrong by ~2x.
function drawFretClaim(g, ct, x, y, w) {
  const lines = [];
  if (ct.out_of_reach) {
    lines.push(["#ffcf5c", "OUT OF REACH — the string never meets the rail (duty 0, no episodes)."]);
    lines.push(["#8b98a8", "Peak swing over the rail falls as the rail shortens toward the nut, so "
      + "a short rail needs a proportionally smaller clearance. Lower `rail clearance`, lengthen "
      + "`rail span`, or raise the amplitude. This is a correct render of a legitimate "
      + "configuration, not a failure."]);
  } else {
    const ok = ct.intermittent;
    lines.push([ok ? "#5ad17a" : "#ffcf5c",
      (ok ? "INTERMITTENT ✓  " : "contact, but outside the intermittent band —  ")
      + `duty ${(ct.duty * 100).toFixed(2)} % · ${ct.episodes_per_period} episodes/period `
      + `(${ct.episodes} over ${ct.n_periods} periods)`]);
    lines.push(["#8b98a8", `it slaps and springs off — gates: ≥ ${ct.episodes_min} episodes/period `
      + `and duty ≤ ${(ct.duty_max * 100).toFixed(0)} %. `
      + (ct.pinned ? "PINNED: the string is not releasing." : "Never pinned — a lossless one-sided "
        + "spring always pushes back, so the string cannot come to rest on the rail.")]);
    lines.push(["#4cc2ff", `vector Newton: |𝒞| reaches ${ct.active_max} of ${ct.support} support `
      + `nodes at once (mean ${ct.active_mean_touching} while touching) — this is what makes the `
      + `solve a vector one rather than the mallet's scalar.`]);
    lines.push(["#8b98a8", `Newton iters/step: max ${ct.iters_max}, mean ${ct.iters_mean}. That `
      + `cheapness IS the λ_min(J) ≥ 1 result showing up as a measurement: a unique root, global `
      + `convergence, no branch-picking.`]);
  }
  lines.push(["#6d7885", `raster ${ct.raster.n_rows}×${ct.raster.n_cols} at `
    + `${ct.raster.cols_per_period} columns/period, grey = contact force (max `
    + `${ct.raster.force_max} N). The image is an OR-reduction and so a DILATION in time — duty and `
    + `episodes above are computed at full rate, never read off these pixels.`]);
  lines.forEach(([colour, text], i) => {
    g.fillStyle = colour;
    // The headline reads at 10px; the supporting lines at 9px, which is what makes five blocks fit
    // under the two plots without stealing height from the raster.
    g.font = `${i === 0 ? 10 : 9}px ui-monospace, monospace`;
    // + lh, not + 3: wrapText returns the BASELINE of its last line, so advancing by a bare gap
    // laid every block on top of the one before it.
    y = wrapText(g, text, x, y, w, 11) + 11 + 3;
  });
}

// Canvas has no text wrapping and these readouts carry numbers of varying width, so hand-wrapping
// would break the moment a slider moved. Returns the y of the last baseline drawn.
function wrapText(g, text, x, y, w, lh) {
  let line = "";
  for (const word of text.split(" ")) {
    const next = line ? line + " " + word : word;
    if (g.measureText(next).width > w && line) { g.fillText(line, x, y); y += lh; line = word; }
    else line = next;
  }
  if (line) g.fillText(line, x, y);
  return y;
}

// ── acoustic bore: pressure down the tube, and two ends that are NOT alike ────────────────────
// Its own path rather than drawString, and the forcing reason is CORRECTNESS, not precedent.
// drawString pins BOTH endpoints to the rest line. The bore's closed end is a pressure ANTINODE
// (p free and large); only the open end is a node (p = 0). That asymmetry IS the odd-harmonic
// claim, so drawString would not merely look wrong — it would draw the batch's own physics
// backwards. The polyline/margin/scale arithmetic they share is ~8 lines; duplicating it is far
// clearer than parameterizing drawString with five flags.
const END_WORDS = { unflanged: "real open end" };

function drawBore(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  // The reed rides its tube HIGHER and slimmer than the bare bore, to clear the reed pane
  // along the bottom. Without this the pane and its label land on top of the lower tube wall.
  const midY = isReed ? H * 0.40 : H / 2;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0) return;

  const amp = fieldAmp > 0 ? fieldAmp : 1;
  // Margins are ASYMMETRIC, per end. The bell's flare and its glow are drawn OUTWARD past the
  // mouth, so an end that radiates needs room beyond the tube or the one element that shows energy
  // leaving is clipped by the canvas. Walls likewise sit well inside the panel: pressure is scaled
  // to fill the bore, not the whole canvas.
  const room = (kind) => (kind === "radiating" || kind === "unflanged" ? 76 : kind === "reed" ? 46 : 34);
  const mL = room(boreEnds[0]), mR = room(boreEnds[1]);
  const wall = Math.round(H * (isReed ? 0.26 : 0.32));
  const sx = (W - mL - mR) / (width - 1);
  const sy = (wall * 0.92) / amp;
  const px = (i) => mL + i * sx;
  const py = (p) => midY - p * sy;
  const base = idx * width;
  const xL = px(0), xR = px(width - 1);
  // A cone or a bell is drawn with its own outline; the pressure keeps one scale along it, so the narrow end's
  // larger swing is seen spilling past the walls there.
  const shape = payload && payload.meta && payload.meta.shape;
  const half = (i) => (shape ? wall * shape.outline[i] : wall);

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, midY); g.lineTo(W, midY); g.stroke();
  g.strokeStyle = "#55647a"; g.lineWidth = 2.5;
  for (const s of [-1, 1]) {
    g.beginPath();
    if (shape) for (let i = 0; i < width; i++) g.lineTo(px(i), midY + s * half(i));
    else { g.moveTo(xL, midY + s * wall); g.lineTo(xR, midY + s * wall); }
    g.stroke();
  }

  // Tone holes: gaps in the upper wall, their length to scale but never too small to see, each with a
  // finger on it or not.
  const holes = payload && payload.meta && payload.meta.holes;
  if (holes) {
    const metre = (xR - xL) * holes.at[0] / holes.x[0];
    // Fingers that move are drawn as high as they are in this frame.
    const up = holes.heights && holes.heights.slice(6 * idx, 6 * idx + 6);
    holes.at.forEach((at, i) => {
      const x = xL + at * (xR - xL), y = midY - half(Math.round(at * (width - 1)));
      const r = Math.max(4, 0.5 * holes.widths_mm[i] / 1000 * metre);
      g.strokeStyle = "#0e1116"; g.lineWidth = 5;
      g.beginPath(); g.moveTo(x - r, y); g.lineTo(x + r, y); g.stroke();
      const lift = up && up.length ? up[i] : holes.fingers[i] === "x" ? 0 : 1;
      g.beginPath(); g.ellipse(x, y - 4 - (up ? 14 * lift : 0), r + 1, 4, 0, 0, 7);
      if (lift < 1) { g.fillStyle = "#e0b050"; g.fill(); }
      else { g.strokeStyle = "#8b98a8"; g.lineWidth = 1; g.stroke(); }
    });
  }

  // The envelope: max|p(x)| over the WHOLE run, drawn as a static band. This is the only thing on
  // screen that shows the FORMED standing wave — its nodes and antinodes are a property of the
  // run, not of any instant, so no single frame can carry them. Honest caveat, printed below: at
  // the anechoic R = Z₀ there IS no standing wave and the band correctly degrades to the trace of
  // the pulse's single pass.
  if (boreEnv) {
    g.fillStyle = "rgba(76,194,255,.07)";
    g.beginPath();
    for (let i = 0; i < boreEnv.length; i++) g.lineTo(px(i), py(boreEnv[i]));
    for (let i = boreEnv.length - 1; i >= 0; i--) g.lineTo(px(i), py(-boreEnv[i]));
    g.closePath(); g.fill();
    // Outlined as well as filled, and dashed: a bare fill at this alpha is indistinguishable from
    // the tube's interior, so the envelope stops reading as a measured curve and starts reading as
    // decoration — which is the opposite of its job.
    g.strokeStyle = "rgba(76,194,255,.35)"; g.lineWidth = 1; g.setLineDash([5, 4]);
    for (const s of [-1, 1]) {
      g.beginPath();
      for (let i = 0; i < boreEnv.length; i++) g.lineTo(px(i), py(s * boreEnv[i]));
      g.stroke();
    }
    g.setLineDash([]);
  }

  // pickup marker
  if (payload) {
    const pk = px(Math.round(param("pickup_position") * (width - 1)));
    g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]); g.lineWidth = 1;
    g.beginPath(); g.moveTo(pk, midY - wall); g.lineTo(pk, midY + wall); g.stroke();
    g.setLineDash([]);
  }

  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2.5; g.lineJoin = "round";
  g.beginPath();
  for (let i = 0; i < width; i++) {
    const x = px(i), y = py(frames[base + i]);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  const glow = boreRad && idx < boreRad.length ? boreRad[idx] : 0;
  drawBoreEnd(g, boreEnds[0], xL, midY, half(0), -1, glow);
  drawBoreEnd(g, boreEnds[1], xR, midY, wall, +1, glow);

  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText(`p(x) — pressure along the tube (${boreEnds[0]} → ${END_WORDS[boreEnds[1]] || boreEnds[1]})`, mL, 14);
  if (isReed) {
    // The travelling pressure STEP is this batch's best picture and it is easy to miss, so the
    // panel names it. It is the acoustic dual of the bow's Helmholtz corner: a near-square kink
    // marching mouth → bell and reflecting, which is exactly what makes the mouthpiece a square
    // wave. (And it is why the animation is paced on the TRANSIT, not on f1.)
    const gapPct = Math.round(reedGap() * 140);
    g.fillStyle = gapPct <= 0 ? "#ff6b6b" : "#8b98a8";
    g.fillText(gapPct <= 0 ? "reed BEATING SHUT — the once-per-period slam"
                           : `reed open ${gapPct}% of H₀ — watch the pressure STEP travel`,
               mL, 28);
  }
  g.fillText(shape ? "dashed: max|p| over the run. The line is pressure, not air inside the outline"
    : isReed ? "dashed: max|p| over the run — FLAT-TOPPED, because a square wave superposes "
                    + "many harmonics and fills in every node but the boundary's"
                    : "dashed: max|p| over the whole run — the standing wave", mL, H - 8);
  if (isReed && reedOpen && reedOpen.length > 1) drawReedPane(g, W, H, mL);
}

// THE REED PANE. Its own view and its own y-scale, because H0 = 0.4 mm against a 16 mm bore is
// 2.5 % — drawn in the tube's units the entire headline gesture is sub-pixel (the jawari zoom-pane
// lesson, second customer). Shows the opening over the animated window with every closure episode
// shaded, so "the reed beats shut once a period" is something you SEE rather than a number in the
// readout. The duty is printed because it needs no event definition at all; the debounced
// per-period count sits beside it (a raw crossing count reads ~1.94 for one slam, because the reed
// chatters at closure).
function drawReedPane(g, W, H, mL) {
  const bt = (payload.meta && payload.meta.beating) || {};
  const n = reedOpen.length;
  const paneW = Math.min(300, Math.round(W * 0.30));
  const paneH = 52;
  const x0 = mL, y0 = H - paneH - 22;
  let peak = reedH0;
  for (let i = 0; i < n; i++) if (reedOpen[i] > peak) peak = reedOpen[i];

  g.save();
  g.fillStyle = "rgba(20,26,34,.72)";
  g.fillRect(x0, y0, paneW, paneH);
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.strokeRect(x0, y0, paneW, paneH);

  const px = (i) => x0 + (i / (n - 1)) * paneW;
  const py = (v) => y0 + paneH - 4 - (v / peak) * (paneH - 12);

  // shade the closure episodes — H+ = 0, the reed against the lay
  g.fillStyle = "rgba(255,107,107,.22)";
  let i = 0;
  while (i < n) {
    if (reedOpen[i] <= 0) {
      const st = i;
      while (i < n && reedOpen[i] <= 0) i++;
      g.fillRect(px(st), y0 + 1, Math.max(1, px(i - 1) - px(st)), paneH - 2);
    } else i++;
  }
  // The tongue: a band along the bottom, as strong as the tongue is far on its way to the reed.
  const tongue = payload.meta.holes && payload.meta.holes.tongue;
  if (tongue) {
    for (let k = 0; k < n; k++) {
      if (!(tongue[k] > 0)) continue;
      g.fillStyle = `rgba(240,150,190,${(0.9 * tongue[k]).toFixed(2)})`;
      g.fillRect(px(k), y0 + paneH - 5, Math.max(1, paneW / (n - 1)), 4);
    }
  }
  // H0, the rest opening
  g.strokeStyle = "rgba(139,152,168,.45)"; g.setLineDash([2, 3]);
  g.beginPath(); g.moveTo(x0, py(reedH0)); g.lineTo(x0 + paneW, py(reedH0)); g.stroke();
  g.setLineDash([]);
  // the opening trace
  g.strokeStyle = "#ffcf5c"; g.lineWidth = 1.5; g.beginPath();
  for (let k = 0; k < n; k++) {
    const x = px(k), y = py(Math.max(0, reedOpen[k]));
    if (k === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();
  // the playhead — this pane and the tube above it are the SAME frame
  const cf = Math.min(n - 1, Math.max(0, currentFrame));
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(px(cf), y0 + 1); g.lineTo(px(cf), y0 + paneH - 1); g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText(`reed opening H⁺ (0 … ${(1e3 * peak).toFixed(2)} mm)  ·  shut `
             + `${bt.duty != null ? (100 * bt.duty).toFixed(0) : "?"}% of the time, `
             + `${bt.per_period != null ? bt.per_period.toFixed(2) : "?"}× per period`,
             x0, y0 - 4);
  if (tongue) {
    g.fillStyle = "#f096be";
    g.fillText("← tongue on the reed", x0 + paneW + 6, y0 + paneH);
  }
  g.restore();
}

// The reed opening at the current frame, normalized to H0 so the flap has a scale that means
// something across reed geometries. Clamped: the reed BEATS SHUT (H+ = 0) once a period when blown
// hard, and can swing past H0 the other way.
function reedGap() {
  if (!reedOpen || currentFrame >= reedOpen.length) return 1;
  return Math.max(0, Math.min(1.4, reedOpen[currentFrame] / (reedH0 || 4e-4))) / 1.4;
}

// One end of the tube. Switching on the END TYPE, never hardcoding it, is what makes this the viz
// batch 10 reuses: the reed IS a bore with a new end type at the mouth, so "reed" becomes another
// case here rather than a rewrite. `dir` is +1 for the end that faces right (outward = +x).
function drawBoreEnd(g, kind, x, midY, wall, dir, glow) {
  if (kind === "closed") {
    // A rigid wall: U = 0, so pressure is FREE and largest here. Drawn as a solid hatched block —
    // you cannot pass — and deliberately not as a pinned node.
    g.fillStyle = "#2a3340";
    g.fillRect(x - (dir > 0 ? 0 : 9), midY - wall, 9, 2 * wall);
    g.strokeStyle = "#4a5768"; g.lineWidth = 1;
    for (let y = midY - wall; y < midY + wall; y += 6) {
      g.beginPath(); g.moveTo(x - (dir > 0 ? 0 : 9), y + 6); g.lineTo(x + (dir > 0 ? 9 : 0), y);
      g.stroke();
    }
    return;
  }
  if (kind === "reed") {
    // The mouth. Like "closed" it is a pressure ANTINODE — the reed rides that end's live
    // half-cell DOF and the bore's own boundary really is "closed" — so it must NOT be drawn as a
    // node. What it adds is the moving flap. The gap is drawn on the PANE's own scale (see
    // drawReedPane): to scale it is 2.5 % of the bore diameter and invisible.
    const openFrac = reedGap();
    const lip = wall * 0.55;
    const gap = lip * (0.12 + 0.88 * openFrac);      // never fully closed on screen: 0 must read
    g.fillStyle = "#2a3340";                          // as "shut", not as "the flap vanished"
    g.fillRect(x - (dir > 0 ? 0 : 7), midY - wall, 7, 2 * wall);
    // the flap itself, hinged at the top of the mouthpiece and swinging onto the lay
    g.strokeStyle = openFrac <= 0 ? "#ff6b6b" : "#ffcf5c";
    g.lineWidth = 3;
    g.beginPath();
    g.moveTo(x - (dir > 0 ? 0 : 7), midY - lip);
    g.lineTo(x + (dir > 0 ? 18 : -18), midY - gap);
    g.stroke();
    g.strokeStyle = "rgba(139,152,168,.5)"; g.lineWidth = 1; g.setLineDash([2, 3]);
    g.beginPath();
    g.moveTo(x - (dir > 0 ? 0 : 7), midY + lip);
    g.lineTo(x + (dir > 0 ? 18 : -18), midY + lip);
    g.stroke();
    g.setLineDash([]);
    return;
  }
  if (kind === "open") {
    // Pressure-release: p = 0 exactly. The tube simply stops and a dashed vertical marks the node.
    g.strokeStyle = "rgba(139,152,168,.7)"; g.lineWidth = 1.5; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x, midY - wall); g.lineTo(x, midY + wall); g.stroke();
    g.setLineDash([]);
    return;
  }
  // A radiating end: a bell's flared mouth, or a real open pipe's plain edge, plus an outward glow whose brightness tracks the BOOKED
  // radiated power — the field-side dual of the energy panel's radiated curve, so energy leaving
  // is SEEN leaving. At the matched R = Z₀ the pulse reaches the mouth and simply vanishes: the
  // anechoic null, visible.
  const flare = kind === "unflanged" ? 0 : 16 * dir;
  g.strokeStyle = "#7fd4a0"; g.lineWidth = 2.5;
  if (kind === "unflanged") {
    g.lineWidth = 4;
    for (const s of [-1, 1]) {
      g.beginPath(); g.moveTo(x - 7 * dir, midY + s * wall); g.lineTo(x, midY + s * wall); g.stroke();
    }
  }
  for (const s of flare ? [-1, 1] : []) {
    g.beginPath();
    g.moveTo(x, midY + s * wall);
    g.quadraticCurveTo(x + flare * 0.6, midY + s * wall, x + flare, midY + s * (wall + 12));
    g.stroke();
  }
  const a = Math.min(1, Math.max(0, glow));
  if (a > 0.01) {
    const cx = x + flare, R = wall * 1.15;
    const gr = g.createRadialGradient(cx, midY, 2, cx, midY, R);
    gr.addColorStop(0, `rgba(127,212,160,${(0.45 * a).toFixed(3)})`);
    gr.addColorStop(1, "rgba(127,212,160,0)");
    g.save();
    // Clipped to the OUTWARD side of the mouth: a full disc would bleed back down the tube and
    // read as pressure inside it, which is exactly what the glow is not.
    g.beginPath();
    g.rect(dir > 0 ? cx : cx - R, midY - R, R, 2 * R);
    g.clip();
    g.fillStyle = gr;
    g.beginPath(); g.arc(cx, midY, R, 0, 7); g.fill();
    g.restore();
  }
}

function tick(ts) {
  if (frames && nFrames > 0) {
    if (animPlaying && !scrubbing) {
      if (animStart === 0) animStart = ts - (currentFrame * animDt / speed) * 1000;
      const physElapsed = ((ts - animStart) / 1000) * speed;
      currentFrame = Math.floor(physElapsed / animDt) % nFrames;
      scrub.value = currentFrame;
    }
    (isAirBox ? drawSlices : isVKRoom ? drawVKRoomField
      : isPlateBody ? drawPlateBody : dims === 2 ? drawHeatmap
      : isGeom ? drawGeometric
      : isSymp ? drawSympatheticViz : isJawari ? drawJawariViz : isJuari ? drawJuariViz
        : isFret ? drawFretViz : isParam ? drawParametricViz
        : isBore ? drawBore : drawString)(currentFrame);
  }
  requestAnimationFrame(tick);
}

// ── geometrically-exact string: the orbit + the three fields ─────────────────────────────────
// The plot model #9 structurally cannot draw. It has ONE polarization, so its only orbit is a point
// on a line; here the cross-section traces a real curve — a line (planar), a circle (the rotating
// wave) or a slowly-opening sliver (whirling). Left panel: the (u, w) orbit at the probe node, on
// EQUAL axes. Right: u(x), w(x), v(x) down the string.
function drawGeometric(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const orbW = Math.min(H, Math.round(W * 0.42));
  drawOrbit(g, idx, 0, 0, orbW, H);
  drawFields(g, idx, orbW, 0, W - orbW, H);
}

function drawOrbit(g, idx, x0, y0, w, h) {
  const cx = x0 + w / 2, cy = y0 + h / 2, margin = 26;
  const R = Math.min(w, h) / 2 - margin;
  // EQUAL axes, always. Scaling w up to fill the box would manufacture a circle out of a whirl's
  // 1e-4 sliver — the orbit's whole job is to show the true aspect, and the envelope panel carries
  // the growth story instead.
  const s = R / (uwAmp > 0 ? uwAmp : 1);

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.stroke();
  g.beginPath(); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
  g.fillText("u", cx + R + 4, cy + 4);
  g.fillText("w", cx - 4, cy - R - 6);

  if (!orbitU || orbitU.length === 0) return;
  const upto = Math.max(2, Math.min(orbitU.length, Math.round((idx + 1) * orbitPerFrame)));
  // The trail ACCUMULATES as the animation plays: the curve draws itself, which is what makes a
  // circle read as a circle (a single moving dot reads as noise).
  g.strokeStyle = "rgba(76,194,255,.55)"; g.lineWidth = 1.4; g.lineJoin = "round";
  g.beginPath();
  for (let i = 0; i < upto; i++) {
    const px = cx + orbitU[i] * s, py = cy - orbitW[i] * s;
    if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
  }
  g.stroke();
  g.fillStyle = "#ffcf5c";
  g.beginPath(); g.arc(cx + orbitU[upto - 1] * s, cy - orbitW[upto - 1] * s, 3.5, 0, 7); g.fill();

  const sp = payload && payload.meta ? payload.meta.spectrum : null;
  g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
  g.fillText(`orbit at x = ${payload.meta.probe_x} m · equal axes`, x0 + 10, y0 + h - 10);
  if (sp && sp.kind === "whirl") {
    g.fillText(`max|w|/max|u| = ${sp.w_over_u.toExponential(1)}`, x0 + 10, y0 + h - 24);
  }
}

// Stacked strips, one per field. Generalized from the geometric string's fixed u/w/v to nFields:
// geometric ships 3 (u/w share a scale, v its own — see fieldAmps at load); sympathetic ships J = 2
// strings all sharing one scale (they are the same physical quantity, and one string ringing up
// while the other rings down is the whole picture, so a per-strip autoscale would hide it). Names,
// colours and per-field amps are module state set once in applyPayload, so the stride and layout
// are the only per-frame work here.
function drawFields(g, idx, x0, y0, w, h) {
  const stripH = h / nFields, margin = 20;
  for (let f = 0; f < nFields; f++) {
    const midY = y0 + stripH * f + stripH / 2;
    const amp = fieldAmps[f];
    const sy = (stripH / 2 - 12) / (amp > 0 ? amp : 1);
    const sx = (w - 2 * margin) / (width - 1);
    g.strokeStyle = "#2a3340"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0 + margin, midY); g.lineTo(x0 + w - margin, midY); g.stroke();

    g.strokeStyle = FIELD_COLORS[f % FIELD_COLORS.length]; g.lineWidth = 2; g.lineJoin = "round";
    g.beginPath();
    for (let i = 0; i < width; i++) {
      const px = x0 + margin + i * sx;
      const py = midY - frames[(idx * nFields + f) * width + i] * sy;
      if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
    }
    g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
    // Each strip prints its OWN scale (the geometric strips do not all share one).
    g.fillText(`${fieldLabels[f]}  ±${amp.toExponential(1)} m`, x0 + margin, y0 + stripH * f + 13);
  }
}

// ── sympathetic / coupled strings: the J string fields, stacked ──────────────────────────────
// No orbit (unlike the geometric string): the shared bridge displacement w_b goes in the second
// panel, not a cross-section trail, so the strings get the full canvas width. In the normal-mode
// animation the two strips are exact mirror images (string B = −string A over a dead bridge); in
// transfer, string A rings down as string B rings up.
function drawSympatheticViz(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0) return;
  drawFields(g, idx, 0, 0, W, H);
}

// ── membrane heatmap ─────────────────────────────────────────────────────────────────────────
// Diverging colormap centred at 0: cool (cyan/blue) for displacement < 0, warm (orange/red) for
// > 0, near-black at rest. t is signed displacement / field_amp, clamped to [-1, 1].
function divColor(t) {
  const a = Math.min(1, Math.abs(t));
  if (t >= 0) return [20 + a * 235, 24 + a * 96, 30 + a * 6];     // dark → orange/red
  return [20 + a * 24, 24 + a * 162, 30 + a * 225];               // dark → cyan/blue
}

// ── the room: three orthogonal SLICES of a 3-D field (batch 18) ───────────────────────────────
// The first field in this viewer with a shape in three dimensions. Three panes, one per plane, all
// on the SAME colour scale so a wavefront that leaves one plane and enters another reads as one
// event rather than three unrelated pictures.
//
// The mapping is a measurement, not a taste. Measured mid-flight, a wavefront's LEADING EDGE — the
// faintest part of the frame and the thing you actually need to see — is ~2e-3 of the frame max,
// and the faintest live decile is 3e-7 early, while the frame max itself swings ~2x within a run
// on top of a 385x first-frame-to-peak spread. So a global linear scale renders the early frames
// black and a per-frame one hides the decay. asinh against a percentile reference is what ships,
// and the backend sends the reference WITH the values (which stay in Pa) rather than leaving the
// choice implicit here.
function sliceNorm(v) {
  const ref = (sliceScale && sliceScale.ref) || 1;
  const amp = (sliceScale && sliceScale.amp) || ref;
  const den = Math.asinh(amp / ref) || 1;
  return Math.asinh(v / ref) / den;
}

function drawSlices(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0 || !sliceCvs) return;
  const meta = (payload && payload.meta) || {};
  const room = meta.room || {};
  const arr = meta.arrival || {};
  const base = idx * width;

  const pad = 10, gap = 8, labelH = 18, legendH = 16;
  const paneW = (W - 2 * pad - 2 * gap) / 3;
  const paneH = H - 2 * pad - labelH - legendH;
  // ONE metres-per-pixel for all three panes (the largest extent that must fit anywhere), so the
  // room reads at a single scale across the views instead of each pane zooming to its own crop.
  let mpp = 0;
  sliceCvs.forEach((rec) => {
    const e = rec.plane.extent;
    mpp = Math.max(mpp, e[0] / paneW, e[1] / paneH);
  });
  const S = mpp > 0 ? 1 / mpp : 1;
  let tallest = 0;
  sliceCvs.forEach((rec) => { tallest = Math.max(tallest, rec.plane.extent[1] * S); });

  sliceCvs.forEach((rec, k) => {
    const pl = rec.plane, n = pl.nu * pl.nv;
    const hctx = rec.cv.getContext("2d");
    const img = hctx.createImageData(pl.nu, pl.nv);
    for (let q = 0; q < n; q++) {
      // C order on shape (nu, nv): the LAST axis is fastest, so v varies fastest, not u.
      // Reading it the other way round transposes the picture, and on a smooth field with
      // unequal nu/nv that shows up as horizontal banding rather than as an obvious error —
      // which is exactly how it got past the payload assertions and into the browser.
      const v = q % pl.nv, u = (q / pl.nv) | 0;
      const c = divColor(sliceNorm(frames[base + rec.offset + q]));
      const o = (v * pl.nu + u) * 4;
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
    hctx.putImageData(img, 0, 0);

    // aspect-fit inside the pane from the PHYSICAL extent, so a non-cubic room reads as one
    const x0 = pad + k * (paneW + gap), y0 = pad + labelH;
    const ex = pl.extent[0] || 1, ey = pl.extent[1] || 1;
    const dw = ex * S, dh = ey * S;
    // tops aligned (they are three views of ONE room), the block centred in the slack
    const dx = x0 + (paneW - dw) / 2, dy = y0 + (paneH - tallest) / 2;
    g.imageSmoothingEnabled = true;
    g.drawImage(rec.cv, dx, dy, dw, dh);
    g.strokeStyle = "rgba(255,255,255,.14)"; g.lineWidth = 1;
    g.strokeRect(dx, dy, dw, dh);

    g.fillStyle = "rgba(255,255,255,.62)";
    g.font = "11px ui-monospace,monospace";
    const normal = pl.name === "xy" ? "z" : pl.name === "xz" ? "y" : "x";
    g.fillText(`${pl.u}${pl.v}   ${normal} = ${pl.at_m.toFixed(2)} m`, x0 + 2, pad + 11);

    // the port and the mic, drawn only on the planes they actually lie in/near — a marker on a
    // plane the source is not in would be a lie about where the sound started
    const axes = { x: 0, y: 1, z: 2 };
    const port = room.port_at || null, mic = arr.mic_at || null;
    const place = (pt, col, filled) => {
      if (!pt) return;
      const iu = pt[axes[pl.u]], iv = pt[axes[pl.v]];
      const mx = dx + (iu / ex) * dw, my = dy + (iv / ey) * dh;
      g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 1.5;
      g.beginPath(); g.arc(mx, my, 4.5, 0, 7);
      if (filled) g.fill(); else g.stroke();
    };
    place(port, "rgba(255,95,109,.95)", true);
    place(mic, "rgba(255,207,92,.95)", false);
  });

  // the scale legend — the mapping is printed, never implicit
  g.fillStyle = "rgba(255,255,255,.45)";
  g.font = "10px ui-monospace,monospace";
  const sc = sliceScale || {};
  g.fillText(`asinh(p / ${sc.ref.toExponential(2)}) · p${Math.round(sc.pctl)} ref`
    + ` · max ${sc.amp.toExponential(2)} Pa   ● port  ○ mic`, pad + 2, H - 2);
}

// The gong's dual field view (batch 19): the PLATE on the left, the ROOM it is radiating into on
// the right. b13's precedent (string + plate in one canvas), with the difference that the two halves
// run on DIFFERENT CLOCKS and say so — the plate pane is strided on the plate's first flexural mode
// and the room's on acoustic transit, because they are different oscillators and there is no single
// honest stride for both. The room index is therefore mapped by TIME and clamped, not shared: the
// plate window outlasts the room window, so the last slice frame holds while the plate keeps moving.
function drawVKRoomField(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0 || !heatCv) return;

  const pad = 10, gap = 12, labelH = 16;
  const plateW = Math.round((W - 2 * pad - gap) * 0.34);
  const roomW = W - 2 * pad - gap - plateW;
  const paneH = H - 2 * pad - labelH;

  // -- the plate, one device pixel per node into the offscreen buffer (drawHeatmap's own path) --
  const hctx = heatCv.getContext("2d");
  const img = hctx.createImageData(gridNx, gridNy);
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const base = idx * gridNx * gridNy;
  for (let p = 0; p < gridNx * gridNy; p++) {
    const o = p * 4;
    if (maskData && maskData[p] === 0) {
      img.data[o] = 22; img.data[o + 1] = 27; img.data[o + 2] = 34; img.data[o + 3] = 255;
    } else {
      const c = divColor(frames[base + p] / amp);
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
  }
  hctx.putImageData(img, 0, 0);
  const side = Math.min(plateW, paneH);
  const px = pad + (plateW - side) / 2, py = pad + labelH + (paneH - side) / 2;
  g.imageSmoothingEnabled = false;
  g.drawImage(heatCv, px, py, side, side);
  g.imageSmoothingEnabled = true;
  g.strokeStyle = "rgba(255,255,255,.18)"; g.lineWidth = 1;
  g.strokeRect(px + 0.5, py + 0.5, side - 1, side - 1);
  g.fillStyle = "rgba(255,255,255,.65)"; g.font = "11px ui-monospace,monospace";
  g.fillText(payload.model === "drumroom" ? "drum head — struck, then loaded by the air"
    : "plate — the shape that radiates", pad, pad + 11);

  // -- the room: three named orthogonal slices, on their own clock ------------------------------
  if (!roomSliceCvs || !roomFrames || roomNFrames === 0) return;
  const rIdx = Math.min(roomNFrames - 1,
    Math.max(0, Math.round((idx * animDt) / (roomAnimDt || animDt))));
  const rBase = rIdx * roomWidth;
  const den = Math.asinh(((roomScale && roomScale.amp) || 1) / ((roomScale && roomScale.ref) || 1))
    || 1;
  const norm = (v) => Math.asinh(v / ((roomScale && roomScale.ref) || 1)) / den;

  const cellW = (roomW - 2 * gap) / 3;
  let mpp = 0;
  roomSliceCvs.forEach((rec) => {
    const e = rec.plane.extent;
    mpp = Math.max(mpp, e[0] / cellW, e[1] / paneH);
  });
  const S = mpp > 0 ? 1 / mpp : 1;
  const x0 = pad + plateW + gap;
  roomSliceCvs.forEach((rec, k) => {
    const pl = rec.plane, n = pl.nu * pl.nv;
    const hc = rec.cv.getContext("2d");
    const im = hc.createImageData(pl.nu, pl.nv);
    for (let q = 0; q < n; q++) {
      // C order on shape (nu, nv): the LAST axis is fastest, so v varies fastest, not u. Reading
      // it the other way transposes the picture, and on a smooth field that renders as plausible
      // BANDING rather than as an obvious error — b18's scar, and no payload assertion sees it.
      const v = q % pl.nv, u = (q / pl.nv) | 0;
      const c = divColor(norm(roomFrames[rBase + rec.offset + q]));
      const o = (v * pl.nu + u) * 4;
      im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
    }
    hc.putImageData(im, 0, 0);
    const w = pl.extent[0] * S, h = pl.extent[1] * S;
    const ox = x0 + k * (cellW + gap) + (cellW - w) / 2;
    const oy = pad + labelH + (paneH - h) / 2;
    g.imageSmoothingEnabled = false;
    g.drawImage(rec.cv, ox, oy, w, h);
    g.imageSmoothingEnabled = true;
    g.strokeStyle = "rgba(255,255,255,.15)";
    g.strokeRect(ox + 0.5, oy + 0.5, w - 1, h - 1);
    g.fillStyle = "rgba(255,255,255,.55)"; g.font = "10px ui-monospace,monospace";
    g.fillText(`${pl.name} @ ${pl.at_m} m`, ox, pad + 11);
  });
  g.fillStyle = "rgba(255,255,255,.65)"; g.font = "11px ui-monospace,monospace";
  g.fillText("room (pressure)", x0, H - pad + 2);
}


function drawHeatmap(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0 || !heatCv) return;

  // Paint the decimated field into the offscreen buffer (one device pixel per node), masking
  // the exterior to the panel background so the domain shape (incl. the staircased rim) reads.
  const hctx = heatCv.getContext("2d");
  const img = hctx.createImageData(gridNx, gridNy);
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const base = idx * gridNx * gridNy;
  for (let p = 0; p < gridNx * gridNy; p++) {
    const o = p * 4;
    if (maskData && maskData[p] === 0) {            // outside the membrane
      img.data[o] = 22; img.data[o + 1] = 27; img.data[o + 2] = 34; img.data[o + 3] = 255;
      continue;
    }
    const c = divColor(frames[base + p] / amp);
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  hctx.putImageData(img, 0, 0);

  // Blit to the main canvas preserving the physical aspect ratio (snapped Ly for a rectangle).
  const extX = (gridMeta && gridMeta.extent_x) || 1, extY = (gridMeta && gridMeta.extent_y) || 1;
  const pad = 14, availW = W - 2 * pad, availH = H - 2 * pad;
  const scale = Math.min(availW / extX, availH / extY);
  const dw = extX * scale, dh = extY * scale;
  const dx = (W - dw) / 2, dy = (H - dh) / 2;
  g.imageSmoothingEnabled = true;
  g.drawImage(heatCv, dx, dy, dw, dh);

  // Strike marker (mallet only): the SNAPPED felt-contact node, drawn as a filled dot so it reads
  // distinctly from the hollow pickup cross. Coords come from the payload (the ctor snaps to the
  // nearest live node), not the raw slider, so the dot sits exactly where the felt actually landed.
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (sp && sp.kind === "mallet" && sp.strike_fx !== undefined) {
    const sx = dx + sp.strike_fx * dw, sy = dy + sp.strike_fy * dh;
    g.fillStyle = "rgba(255,95,109,.95)";
    g.beginPath(); g.arc(sx, sy, 5.5, 0, 7); g.fill();
    g.strokeStyle = "rgba(255,95,109,.55)"; g.lineWidth = 1.5;
    g.beginPath(); g.arc(sx, sy, 9, 0, 7); g.stroke();
  }

  // Pickup marker (x, y) in domain fractions → screen.
  const pkx = param("pickup_x"), pky = param("pickup_y");
  if (pkx !== undefined && pky !== undefined) {
    const mx = dx + pkx * dw, my = dy + pky * dh;
    g.strokeStyle = "rgba(255,207,92,.9)"; g.lineWidth = 1.5;
    g.beginPath(); g.arc(mx, my, 5, 0, 7); g.stroke();
    g.beginPath(); g.moveTo(mx - 8, my); g.lineTo(mx + 8, my);
    g.moveTo(mx, my - 8); g.lineTo(mx, my + 8); g.stroke();
  }
}

// ── plate body: the DUAL field view (batch 13) ────────────────────────────────────────────────
// The batch's new content, in ONE canvas: the distributed plate (the soundboard/cymbal) rings on
// the heatmap that FILLS the panel, while the string that drives it rides as a thin strip along the
// top. Showing both is the point — you watch the string pluck and the plate light up as the pluck's
// energy transfers in (~10 ms), the coupling made visible. The heatmap reuses the standard dims = 2
// path (a plate is a plate); the string strip is its own 1D buffer at the same frame count.
function drawPlateBody(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  if (!frames || nFrames === 0 || !heatCv) return;
  const stripH = Math.round(H * 0.24);         // the string strip along the top

  // --- the plate heatmap, into the lower region (its own aspect-fit box) --------------------------
  const hctx = heatCv.getContext("2d");
  const img = hctx.createImageData(gridNx, gridNy);
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const base = idx * gridNx * gridNy;
  for (let p = 0; p < gridNx * gridNy; p++) {
    const o = p * 4;
    if (maskData && maskData[p] === 0) {         // exterior of a supported plate → panel background
      img.data[o] = 22; img.data[o + 1] = 27; img.data[o + 2] = 34; img.data[o + 3] = 255;
      continue;
    }
    const c = divColor(frames[base + p] / amp);
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  hctx.putImageData(img, 0, 0);
  const extX = (gridMeta && gridMeta.extent_x) || 1, extY = (gridMeta && gridMeta.extent_y) || 1;
  const regY = stripH + 6, regH = H - stripH - 12, pad = 10;
  const availW = W - 2 * pad, availH = regH - 2 * pad;
  const scale = Math.min(availW / extX, availH / extY);
  const dw = extX * scale, dh = extY * scale;
  const dx = (W - dw) / 2, dy = regY + (regH - dh) / 2;
  g.imageSmoothingEnabled = true;
  g.drawImage(heatCv, dx, dy, dw, dh);
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText(payload.boundary === "free" ? "free cymbal (#5b)" : "soundboard (#5)", dx + 4, dy + 12);

  // --- the string strip along the top -------------------------------------------------------------
  const midY = stripH / 2, margin = 22;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, midY); g.lineTo(W, midY); g.stroke();
  if (strFrames && strWidth > 0) {
    const sxs = (W - 2 * margin) / (strWidth - 1);
    const sy = (midY - 6) / (strAmp > 0 ? strAmp : 1) * 0.9;
    const sbase = idx * strWidth;
    g.strokeStyle = "#4cc2ff"; g.lineWidth = 2; g.lineJoin = "round";
    g.beginPath();
    for (let i = 0; i < strWidth; i++) {
      const x = margin + i * sxs, y = midY - strFrames[sbase + i] * sy;
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
    g.fillStyle = "#8b98a8";
    g.beginPath(); g.arc(margin, midY, 3, 0, 7); g.fill();               // the nut (clamped)
    g.beginPath(); g.arc(W - margin, midY, 3.5, 0, 7); g.fill();         // the bridge terminus
  }
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("string", 4, 12);
}

// ── energy diagnostic ───────────────────────────────────────────────────────────────────────
// An actively DRIVEN model (the bow) reports an energy BALANCE — a third verdict type, and it
// replaces both branches below rather than joining them, because for a driven model both are
// actively wrong, not merely weaker: at σ=0 the bow pumps energy in, so "drift" is enormous by
// design and would read as a catastrophic FAIL; at σ>0 the energy RISES from rest to the Helmholtz
// limit cycle, so "monotone decrease" fails too. Either would paint a red badge on a correct run.
// Dispatched before both, like the von Kármán convergence override.
function drawBalance() {
  const g = energyCv.getContext("2d");
  const W = energyCv.logicalWidth, H = energyCv.logicalHeight, pad = 24;
  const e = payload.energy, b = e.balance;
  const t = e.time;
  const num = (a) => a.map((x) => (x == null ? 0 : x));
  const dE = num(b.delta_energy), work = num(b.work), diss = num(b.dissipation);
  const tmax = t[t.length - 1] || 1;
  const vmax = Math.max(1e-30, ...dE.map(Math.abs), ...work.map(Math.abs), ...diss.map(Math.abs));

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.strokeRect(pad, 8, W - pad - 8, H - pad - 8);
  const plot = (arr, colour, width) => {
    g.strokeStyle = colour; g.lineWidth = width; g.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (t[i] / tmax) * (W - pad - 8);
      const y = (H - pad) - (arr[i] / vmax) * (H - pad - 8);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
  };
  // Bow work drawn thick underneath, ΔE thin on top: at σ=0 the money test IS the visual — the two
  // are one curve, every joule the bow put in is sitting in the string.
  plot(work, "#e0b050", 3.5);
  plot(diss, "#6aa9e0", 1.5);
  plot(dE, "#5ad17a", 1.5);

  g.font = "10px ui-monospace, monospace";
  const key = b.measured
    ? [["mouth work", "#e0b050"], ["E−E₀", "#5ad17a"], ["jet + lip loss", "#6aa9e0"]]
    : [["bow work", "#e0b050"], ["E−E₀", "#5ad17a"], ["loss", "#6aa9e0"]];
  key.forEach(([label, colour], i) => {
    g.fillStyle = colour;
    g.fillRect(pad + 6 + i * 68, 14, 8, 3);
    g.fillText(label, pad + 18 + i * 68, 18);
  });
  g.fillStyle = "#8b98a8";
  g.fillText(`${tmax.toFixed(2)} s`, W - 48, H - 8);

  const badge = $("energy-verdict"), out = $("energy-readout");
  // The REED's branch, and it comes first because it is NOT sigma-gated. The bow's two branches
  // below both assume dissipation is INFERRED (work − ΔE), which makes its lossy residual
  // identically zero by construction. The reed measures the jet and lip-damping channels
  // independently and books the bell's radiation into E, so its residual is a number that can
  // genuinely fail — in every regime, which is why there is nothing to gate on.
  if (b.measured) {
    const mb = b.measured, ok = mb.pass;
    badge.textContent = ok ? "balanced" : "IMBALANCE";
    badge.className = "badge " + (ok ? "good" : "bad");
    const bud = payload.meta && payload.meta.budget;
    // Why E ramps or plateaus, said out loud: with a bell, radiated energy accumulates INSIDE the
    // book, so E rises for as long as the note sounds; on an ideal open end the limit cycle puts
    // work and loss on the same slope and ΔE flattens. Both are correct, and the bow's "the tone
    // grows without bound" line is true of neither.
    const shape = payload.meta && payload.meta.radiating
      ? "ΔE ramps: radiated energy accumulates in the book while the note sounds"
      : "ΔE plateaus: in the limit cycle the breath in and the jet loss out ride the same slope";
    const ledger = bud
      ? `\nwhere the breath goes — jet ${(100 * bud.jet_frac).toFixed(1)}%  ·  ` +
        `lip damping ${(100 * bud.damping_frac).toFixed(1)}%  ·  ` +
        `radiated ${(100 * bud.radiated_frac).toFixed(1)}%  ·  ` +
        (bud.wall_frac === undefined ? ""
          : `tube walls ${(100 * bud.wall_frac).toFixed(1)}%  ·  `) +
        (bud.fingers_frac === undefined ? ""
          : `moving fingers ${(100 * bud.fingers_frac).toFixed(3)}%  ·  `) +
        (bud.tongue_frac === undefined ? ""
          : `tongue ${(100 * bud.tongue_frac).toFixed(3)}%  ·  `) +
        (bud.lay_frac === undefined ? ""
          : `the lay ${(100 * bud.lay_frac).toFixed(1)}%  ·  `) +
        `stored ${(100 * bud.stored_frac).toFixed(1)}%`
      : "";
    out.textContent =
      `MEASURED balance · ΔE == mouth work − jet − lip damping` +
      `${b.channels && b.channels.walls ? " − walls" : ""}`
      + `${b.channels && b.channels.fingers ? " − fingers" : ""}`
      + `${b.channels && b.channels.tongue ? " − tongue" : ""}`
      + `${b.channels && b.channels.lay ? " − lay" : ""} · residual ` +
      `${mb.residual.toExponential(2)}\n` +
      `tol ${mb.tol.toExponential(0)}  →  ${ok ? "PASS ✓" : "FAIL ✗"}  ·  ` +
      `drop the measured loss and it is ${mb.naive_residual.toExponential(2)} ` +
      `(the channels are load-bearing)\n${shape}${ledger}`;
    return;
  }
  if (e.sigma_is_zero) {
    const ok = b.lossless.pass;
    badge.textContent = ok ? "balanced" : "IMBALANCE";
    badge.className = "badge " + (ok ? "good" : "bad");
    out.textContent =
      `lossless · E−E⁰ == bow work · residual ${b.lossless.residual.toExponential(2)}\n` +
      `tol ${b.lossless.tol.toExponential(0)}  →  ${ok ? "PASS ✓" : "FAIL ✗"}` +
      `  (the tone grows without bound — that is the price of exact closure)`;
  } else {
    // NOT a residual here, deliberately: with loss on, dissipation is never measured — it is
    // INFERRED as bow_work − ΔE, so a "balance residual" would be identically zero by construction,
    // a green tick that cannot fail. What is real is that the inferred loss only ever removes.
    const ok = b.lossy.pass;
    badge.textContent = ok ? "passive" : "NON-PASSIVE";
    badge.className = "badge " + (ok ? "good" : "bad");
    out.textContent =
      `lossy · bow work ${b.work_total.toExponential(2)} J = stored + loss ` +
      `${b.lossy.dissipation_total.toExponential(2)} J\n` +
      `inferred loss ≥ 0: ${b.lossy.non_negative ? "yes ✓" : "NO ✗"}  ·  ` +
      `never adds energy: ${b.lossy.monotone ? "yes ✓" : "NO ✗"}  →  ${ok ? "PASS ✓" : "FAIL ✗"}`;
  }
}

function drawEnergy() {
  const g = energyCv.getContext("2d");
  const W = energyCv.logicalWidth, H = energyCv.logicalHeight, pad = 24;
  g.clearRect(0, 0, W, H);
  if (!payload) return;
  const e = payload.energy;
  if (e.kind === "balance") { drawBalance(); return; }
  // The body (batch 12): the Energy card IS the money panel — the string ⇄ body energy EXCHANGE, not
  // the bare conservation line. The σ-gated verdict rides the badge + readout (on the ABSOLUTE
  // total), while the canvas shows the slosh; the bore's split-in-the-energy-panel precedent.
  // radbody (batch 15) rides the same panel with a FOURTH channel: the booked radiated energy.
  if (payload.model === "body" || payload.model === "platebody"
      || payload.model === "radbody" || payload.model === "airload") {
    drawBodyEnergy(e); return;
  }
  // The room (batch 18). Same booked-ledger idea, but the panel's headline is NOT the drift: the
  // coupling term cancels out of the scene total identically, so the total is structurally blind
  // to a wrong coupling constant (the air box's own batch-3 and batch-4 finding, and b17's). The
  // number that is not blind is the CROSS-LEDGER residual, and it gets the readout.
  if (payload.model === "airbox") { drawAirBoxEnergy(); return; }
  const t = e.time, v = e.value.map((x) => (x == null ? 0 : x));
  const tmax = t[t.length - 1] || 1;
  // Headroom only when the split is drawn: the total is flat AT the maximum, so without it the
  // conserving curve lies exactly on the frame's top edge and reads as part of the box rather than
  // as the result. Left untouched otherwise so every other model's panel stays pixel-identical.
  const vmax = (Math.max(...v) || 1) * (payload.energy.split ? 1.12 : 1);

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.strokeRect(pad, 8, W - pad - 8, H - pad - 8);
  const curve = (arr, colour, wdt) => {
    g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (t[i] / tmax) * (W - pad - 8);
      const y = (H - pad) - ((arr[i] == null ? 0 : arr[i]) / vmax) * (H - pad - 8);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
  };
  // The SPLIT (the bore). Without it a flat green "conserved, drift 1e-15 ✓" sits beside a pickup
  // that audibly decays — because acoustic energy is leaving to the radiated channel — and the
  // panel reads as self-contradictory, hiding the exact physics the model is about. With it: the
  // acoustic curve falls, the radiated curve rises, and the total stays flat. That is "watch the
  // sound leave the tube," and it is what makes R/Z₀ legible as a control.
  if (e.split) {
    curve(e.split.acoustic, "#4cc2ff", 1.5);
    curve(e.split.radiated, "#7fd4a0", 1.5);
    if (e.split.walls) curve(e.split.walls, "#ff9f6b", 1.5);
  }
  curve(v, "#5ad17a", 2);
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("E", 6, 16); g.fillText(`${tmax.toFixed(2)} s`, W - 48, H - 8);
  if (e.split) {
    [["total", "#5ad17a"], ["acoustic", "#4cc2ff"], ["radiated", "#7fd4a0"],
     ...(e.split.walls ? [["walls", "#ff9f6b"]] : [])]
      .forEach(([label, colour], i) => {
        g.fillStyle = colour;
        g.fillRect(pad + 6 + i * 66, 14, 8, 3);
        g.fillText(label, pad + 18 + i * 66, 18);
      });
  }

  const badge = $("energy-verdict"), out = $("energy-readout");
  // von Kármán convergence gate (catch): the energy identity telescopes ONLY at the Picard fixed
  // point, so a run with any non-converged step has a drift number that is iteration noise, not
  // physics. Overrides the pass/fail verdict in BOTH the lossless and lossy branches.
  // The same gate serves the tension string, whose per-step scalar root-find is a different solver
  // with different telemetry — so a model may supply its own `detail`/`note` wording. Absent those,
  // the von Kármán Picard wording stands unchanged.
  const conv = e.convergence;
  if (conv && !conv.all_converged) {
    badge.textContent = "NOT CONVERGED";
    badge.className = "badge bad";
    out.textContent = conv.detail ||
      (`Picard did not converge: ${conv.n_not_converged} step(s), worst residual ` +
       `${conv.worst_residual.toExponential(1)} > tol ${conv.couple_tol.toExponential(0)}\n` +
       `energy verdict N/A — lower the strike amplitude (w/e) or raise fs`);
    return;
  }
  const convNote = conv ? (conv.note || `  ·  Picard converged (≤ ${conv.max_iters} sweeps)`) : "";
  if (e.sigma_is_zero) {
    const ok = e.lossless.pass;
    badge.textContent = ok ? "conserved" : "DRIFT";
    badge.className = "badge " + (ok ? "good" : "bad");
    // The whirl needs NO new verdict type (unlike the bow's balance) — it is the ordinary lossless
    // drift check. What makes it a claim is WHAT it survives: a parametric instability is energy
    // REDISTRIBUTION between polarizations, so a correct scheme conserves straight through the
    // blow-up. That is exactly what separates a whirl from a diverging solve, the other thing that
    // makes |w| grow orders of magnitude — so the growth belongs next to the drift, not elsewhere.
    const sp = payload && payload.meta ? payload.meta.spectrum : null;
    const through = (sp && sp.kind === "whirl" && sp.seeded && sp.growth > 2)
      ? `  ·  THROUGH a ${sp.growth.toFixed(0)}× |w| blow-up` : "";
    out.textContent =
      `${e.split && e.split.walls ? "every loss booked" : "lossless"} · drift max|Eⁿ−E⁰|/E⁰ = ${e.lossless.drift.toExponential(2)}${convNote}${through}\n` +
      `tol ${e.lossless.tol.toExponential(0)}  →  ${ok ? "PASS ✓" : "FAIL ✗"}`;
  } else {
    const mono = e.lossy.monotone;
    badge.textContent = mono ? "passive" : "NON-MONOTONE";
    badge.className = "badge " + (mono ? "good" : "bad");
    // The 2σ decay oracle is dropped for a CLOSED driven-mass model (the mallet): its total energy
    // sits on a near-constant ½M·v₀² floor once the felt separates, so a fitted "2σ" would be a
    // meaningless ~0 against a nonzero oracle. Passivity (monotone non-increasing) is the honest
    // verdict there; the 2σ comparison only means something for a resonator decaying toward rest.
    const hasOracle = e.lossy.measured_2sigma !== undefined;
    const meas = e.lossy.measured_2sigma;
    // The decay_oracle=False readout is model-specific: the mallet decays from a ½M·v₀² floor, the
    // weinreich unison is a TWO-rate decay to a nonzero aftersound floor. Neither has a single
    // flat-loss oracle to compare against, so both report pure passivity — but for different reasons.
    const spec2 = payload && payload.meta ? payload.meta.spectrum : null;
    const isWein = spec2 && spec2.kind === "sympathetic" && spec2.regime === "weinreich";
    // The fret is keyed on the MODEL, not on hasOracle. It ships decay_oracle=False, so it would
    // otherwise fall into the mallet/weinreich `else` below and print "felt/membrane loss removes
    // energy from a ½M·v₀² floor" — nonsense for a string on a rail — while energy.decay_triple
    // went entirely unshown. The panel would still draw and the badge would still say "passive",
    // so a check of the form "does it render? does it pass?" would sail past a lying readout.
    const tri = isFret ? e.decay_triple : null;
    out.textContent = hasOracle
      ? `lossy · energy monotone decrease: ${mono ? "yes ✓" : "NO ✗"}${convNote}\n` +
        `measured 2σ = ${meas == null ? "—" : meas.toFixed(3)} s⁻¹` +
        `  (flat-loss oracle ${e.lossy.oracle_2sigma.toFixed(3)})`
      : tri
        ? `lossy · passive: energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}${convNote}\n` +
          `decay ${tri.rate == null ? "—" : tri.rate.toFixed(3)} s⁻¹ · naive 2σ₀ ` +
          `${tri.oracle_2sigma.toFixed(3)} · corrected 2σ₀·⟨2KE/E⟩ ` +
          `${tri.corrected == null ? "—" : tri.corrected.toFixed(3)}` +
          `${tri.agreement == null ? "" : ` (agree to ${(tri.agreement * 100).toFixed(2)} %)`}\n` +
          `"rate = 2σ₀" is really an EQUIPARTITION assumption ⟨KE⟩ = E/2 — true of harmonic ` +
          `motion, not of a string slapped by a stiff one-sided spring (⟨2KE/E⟩ = ` +
          `${tri.equipartition == null ? "—" : tri.equipartition.toFixed(4)}). A diagnostic ` +
          `triple, not a gate: both sides come from one run of one identity, and the barrier's ` +
          `losslessness is already certified at machine precision by the σ₀ = 0 drift.`
        : isWein
        ? `lossy · passive: total energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}` +
          `${convNote}\na two-rate decay to a nonzero aftersound floor — no single-exponential ` +
          `oracle; the two slopes are the claim (see the two-stage-decay panel)`
        : `lossy · passive: energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}${convNote}\n` +
          `felt/membrane loss removes energy from a ½M·v₀² floor — no decay-rate oracle for a ` +
          `closed struck system`;
  }
}

// ── the room: the lattice light cone (batch 18's claim) ──────────────────────────────────────
// The mic's pressure against STEP NUMBER, not time — because the claim is an integer number of
// steps and a time axis would blur it. On a 7-point Yee stencil the numerical domain of dependence
// after n steps is |di| + |dj| + |dk| <= n CELLS, so the first nonzero at the mic lands exactly on
// the Manhattan distance in cells. Three markers, and the point is that they DISAGREE: the cone
// (an integer), the Euclidean arrival at c₀, and the time to walk the Manhattan path at c₀. The
// precursor beats both physical ones, and the integer does not move when λ does.
// The gong's claim panel (batch 19). Two curves, four points each: the shape-radiation efficiency
// per observation window for the struck plate, and for the SAME plate with the nonlinearity turned
// off — one class and one flag apart, not two rigs. The loud arm's curve moves; the twin's is flat.
//
// Three things about what is drawn, all of them measured rather than styled:
//
//   * The RESOLVED band is the solid pair and the all-modes pair is faint, because only the
//     resolved one travels. Rig-invariance and duration-invariance both say so — across a 5x range
//     of window the resolved spread reads 1.044/1.053/1.050/1.053 while the all-modes figure falls
//     monotonically 1.395 -> 1.103.
//   * The axis is NOT zero-based. The effect is a few percent on a number near 0.65, so a
//     zero-based axis renders both curves as the same flat line and the panel says nothing.
//   * The spread is printed with its own caveat rather than as a headline. It is max/min of four
//     near-equal numbers, and it is NOT grid-converged: refining the air cell 12% takes it from
//     7.0% to 2.0% while the twin holds at 0.05-0.12%. The SEPARATION is the claim (never below
//     ~17x at any rig probed); the multiplier is not, and the panel is built to say exactly that.
function drawVKRoomClaim() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 44, padB = 30, top = 18, padR = 12;
  g.clearRect(0, 0, W, H);
  const c = payload.meta && payload.meta.claim;
  if (!c || !c.sigma_resolved || !c.sigma_resolved.length) return;
  const n = c.sigma_resolved.length;

  const series = [
    { v: c.sigma_resolved, col: "#7ee0a0", w: 2.2, label: "struck (resolved band)" },
    { v: c.sigma_resolved_twin, col: "#ff9f6e", w: 2.2, label: "same plate, LINEAR" },
    { v: c.sigma_shape, col: "rgba(126,224,160,.30)", w: 1.2, label: "struck (all modes)" },
    { v: c.sigma_shape_twin, col: "rgba(255,159,110,.30)", w: 1.2, label: "linear (all modes)" },
  ].filter((s) => s.v && s.v.length === n);

  let lo = Infinity, hi = -Infinity;
  series.forEach((s) => s.v.forEach((y) => { lo = Math.min(lo, y); hi = Math.max(hi, y); }));
  if (!(hi > lo)) { hi = lo + 1e-9; }
  const pad = 0.18 * (hi - lo);
  lo -= pad; hi += pad;
  const X = (i) => padL + (n === 1 ? 0.5 : i / (n - 1)) * (W - padL - padR);
  const Y = (v) => top + (1 - (v - lo) / (hi - lo)) * (H - top - padB);

  g.strokeStyle = "rgba(255,255,255,.08)"; g.lineWidth = 1;
  for (let i = 0; i < n; i++) {
    g.beginPath(); g.moveTo(X(i), top); g.lineTo(X(i), H - padB); g.stroke();
  }
  g.fillStyle = "rgba(255,255,255,.45)"; g.font = "10px ui-monospace,monospace";
  for (let i = 0; i < n; i++) g.fillText(`w${i + 1}`, X(i) - 6, H - padB + 14);
  g.fillText(hi.toFixed(3), 4, top + 4);
  g.fillText(lo.toFixed(3), 4, H - padB);
  g.save();
  g.translate(11, H / 2); g.rotate(-Math.PI / 2);
  g.fillText("σ_shape", -22, 0);
  g.restore();

  series.forEach((s) => {
    g.strokeStyle = s.col; g.lineWidth = s.w;
    g.beginPath();
    s.v.forEach((y, i) => (i ? g.lineTo(X(i), Y(y)) : g.moveTo(X(i), Y(y))));
    g.stroke();
    g.fillStyle = s.col;
    s.v.forEach((y, i) => { g.beginPath(); g.arc(X(i), Y(y), s.w > 2 ? 3 : 2, 0, 7); g.fill(); });
  });

  // the legend, and the honesty line with it
  const pct = (x) => `${(100 * (x - 1)).toFixed(2)}%`;
  const sep = (c.spread_resolved - 1) / Math.max(c.spread_resolved_twin - 1, 1e-12);
  g.font = "10px ui-monospace,monospace";
  const lines = [
    ["#7ee0a0", `struck: ${pct(c.spread_resolved)} over ${c.windows} windows`],
    ["#ff9f6e", `linear twin: ${pct(c.spread_resolved_twin)} — flat by construction`],
    ["rgba(255,255,255,.55)", `separation ~${sep.toFixed(0)}× · resolved ${c.n_resolved}/${c.n_modes} modes`],
    ["rgba(255,255,255,.40)", `modal-share drift ${c.modal_drift.toFixed(3)} vs ${c.modal_drift_twin.toFixed(3)}`],
  ];
  const lx = padL + 8, ly = top + 2;
  g.fillStyle = "rgba(12,16,22,.72)";
  g.fillRect(lx - 4, ly - 2, W - lx - padR, lines.length * 11 + 6);
  lines.forEach((L, i) => {
    g.fillStyle = L[0];
    g.fillText(L[1], lx, ly + 9 + i * 11);
  });
}


// One bar per mode, hanging from zero: the measured shift in cents (the air only ever lowers). A
// mode the read-out could not pin — a split, a peak outside its window — gets no bar and says why;
// the ring times ride the readout, because "too little decay" is an answer too, not a gap.
function drawDrumRoomAir() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 40, padB = 30, top = 16, padR = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const air = payload.meta && payload.meta.air;
  if (!air || !air.modes || !air.modes.length) { if (out) out.textContent = ""; return; }
  const modes = air.modes, n = modes.length;
  const shifts = modes.map((m) => m.shift_cents);
  const lo = Math.min(-100, ...shifts.filter((s) => s != null)) * 1.15;
  const slot = (W - padL - padR) / n;
  const X = (i) => padL + (i + 0.5) * slot;
  const Y = (c) => top + (c / lo) * (H - top - padB);

  g.strokeStyle = "rgba(255,255,255,.08)"; g.lineWidth = 1;
  g.fillStyle = "rgba(255,255,255,.45)"; g.font = "10px ui-monospace,monospace";
  for (let c = 0; c >= lo; c -= 100) {
    g.beginPath(); g.moveTo(padL, Y(c)); g.lineTo(W - padR, Y(c)); g.stroke();
    if (c % 200 === 0) g.fillText(`${c}`, 4, Y(c) + 3);
  }
  const why = (pk) => (pk.status === "split" ? "split" : pk.status === "outside window"
    ? "outside" : pk.status === "unresolved" ? "no peak" : "");
  modes.forEach((m, i) => {
    const s = m.shift_cents, x = X(i), bw = Math.min(28, slot * 0.6);
    if (s != null) {
      g.fillStyle = "#4cc2ff";
      g.fillRect(x - bw / 2, Y(0), bw, Y(s) - Y(0));
      g.fillStyle = "rgba(255,255,255,.75)";
      g.fillText(`${Math.round(s)}`, x - 10, Math.min(Y(s) + 12, H - padB - 2));
    } else {
      g.fillStyle = "#ff9f6e";
      g.fillText(why(m.room.peak) || why(m.twin.peak) || "—", x - 14, Y(0) + 14);
    }
    g.fillStyle = "rgba(255,255,255,.55)";
    g.fillText(`${Math.round(m.target.f)}`, x - 10, H - padB + 12);
    g.fillText(m.multiplicity > 1 ? "×2" : "", x - 6, H - padB + 23);
  });
  g.fillText("Hz", 4, H - padB + 12);

  if (!out) return;
  const ring = (r) => (r.t60 != null ? `${r.t60.toFixed(3)} s` : r.why);
  const rows = modes.map((m) => {
    const tgt = m.target.t60 != null ? `${m.target.t60.toFixed(3)} s` : "lossless";
    const f = (pk) => (pk.f2 !== undefined ? `${pk.f.toFixed(1)}/${pk.f2.toFixed(1)}`
      : pk.f !== undefined ? pk.f.toFixed(1) : "—");
    const grid = m.grid_split_cents > 0
      ? ` (grid splits it ${m.grid_split_cents.toFixed(1)} c)` : "";
    return `${m.target.f.toFixed(1)} Hz${grid}: in vacuo ${f(m.twin.peak)} Hz, ring `
      + `${ring(m.twin.ring)} (target ${tgt}) → in the room ${f(m.room.peak)} Hz, ring `
      + `${ring(m.room.ring)}`;
  });
  out.textContent = `${payload.tier}, ${payload.walls} walls — the head keeps `
    + `${(100 * air.head_energy_kept).toFixed(2)} % of its energy. ` + rows.join(" · ");
}

function drawAirBoxArrival() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padB = 26, top = 16;
  g.clearRect(0, 0, W, H);
  const a = payload.meta && payload.meta.arrival;
  if (!a) return;
  const tr = a.trace || [];
  const span = Math.max(a.span || tr.length, 1);
  const X = (s) => padL + (s / span) * (W - padL - 10);
  const Y = (v) => top + (1 - (v + 1) / 2) * (H - top - padB);

  g.strokeStyle = "rgba(255,255,255,.10)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(padL, Y(0)); g.lineTo(W - 10, Y(0)); g.stroke();

  const mark = (s, col, label, dash, row) => {
    if (!(s >= 0) || s > span) return;
    g.save();
    g.strokeStyle = col; g.lineWidth = 1.5;
    if (dash) g.setLineDash(dash);
    g.beginPath(); g.moveTo(X(s), top + 14); g.lineTo(X(s), H - padB); g.stroke();
    g.restore();
    g.fillStyle = col; g.font = "10px ui-monospace,monospace";
    // staggered rows: the three markers can land within a few steps of each other, and stacked
    // labels at one height is how the first draft rendered them illegible.
    g.fillText(label, X(s) + 3, top + 26 + (row || 0) * 12);
  };
  // drawn UNDER the trace so the data is never hidden by its own annotation
  mark(a.euclid_steps, "rgba(255,207,92,.75)", `euclid ${a.euclid_steps.toFixed(1)}`, [4, 3], 1);
  mark(a.manhattan_steps_physical, "rgba(200,140,255,.7)",
    `manh·c₀ ${a.manhattan_steps_physical.toFixed(1)}`, [4, 3], 2);

  g.strokeStyle = "rgba(120,180,255,.95)"; g.lineWidth = 1.6; g.beginPath();
  for (let i = 0; i < tr.length; i++) {
    const x = X(i), y = Y(tr[i]);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  // the cone last and solid — it is the claim
  mark(a.manhattan_cells, a.match ? "rgba(120,230,150,.95)" : "rgba(255,95,109,.95)",
    `cone ${a.manhattan_cells}`, null, 0);

  g.fillStyle = "rgba(255,255,255,.55)"; g.font = "10px ui-monospace,monospace";
  g.fillText("steps after the first nonzero injection", padL, H - 8);

  g.fillStyle = a.match ? "rgba(120,230,150,.95)" : "rgba(255,95,109,.95)";
  g.font = "12px ui-monospace,monospace";
  g.fillText(
    `|Δi|+|Δj|+|Δk| = ${a.manhattan_cells} cells   measured ${a.measured_cells}   `
    + (a.match ? "MATCH ✓" : "MISMATCH ✗"), padL + 4, H - 22);
  g.fillStyle = "rgba(255,255,255,.45)"; g.font = "10px ui-monospace,monospace";
  const th = (a.thresholds || []).map((q) => `${(q.frac * 100).toFixed(1)}% → ${q.steps}`)
    .join(",  ");
  g.fillText(`port ${a.port_cell.join(",")} → mic ${a.mic_cell.join(",")}`
    + `   λ_air ${a.lam_air.toFixed(3)}`, padL, top + 8);
  // The amplitude arrivals go on the BOTTOM line, not beside the header: they are the CONTRAST to
  // the claim (these move with λ, the cone does not), and crowding them onto the header line put
  // two right-aligned strings through each other at this panel width.
  const thTxt = `amplitude arrivals  ${th}`;
  g.fillText(thTxt, W - 10 - g.measureText(thTxt).width, H - 8);
}

// ── the room: five booked channels, and the number the total CANNOT see ──────────────────────
// Two axes, because the scene spans four decades and one axis would be a lie of omission. The
// mechanical channels (string, body, connection) carry ~everything and ride a linear axis, exactly
// as batch 12's do. The ROOM's channels — stored in the air, taken by the walls, handed over by the
// body — peak at ~2.5e-4 of the scene total at the shipped defaults, so on that same linear axis
// they are indistinguishable from zero. They get a LOG axis of their own underneath, which is the
// honest way to show a channel that is real and tiny rather than pretending it is absent.
//
// The headline is the CROSS-LEDGER residual, not the drift. `RoomLoadedBody.energy` folds the
// coupling term in such a way that it cancels out of the scene total identically — so the total
// stays flat at ~1e-14 whether or not the coupling constant is right, and a panel that led with
// the drift would be reporting a number with a known blind spot. |radiated − injected| has no such
// blind spot: it compares what the body says it handed over against what the room says it got.
function drawAirBoxEnergy() {
  const g = energyCv.getContext("2d");
  const W = energyCv.logicalWidth, H = energyCv.logicalHeight, padL = 30, padB = 16, top = 14;
  g.clearRect(0, 0, W, H);
  const gd = payload.meta && payload.meta.ledger;
  const badge = $("energy-verdict"), out = $("energy-readout");
  if (!gd) { out.textContent = "no ledger data"; return; }
  const num = (a) => (a || []).map((x) => (x == null ? 0 : x));
  const t = gd.time, tmax = t[t.length - 1] || 1;
  const es = num(gd.e_string_frac), eb = num(gd.e_body_frac), ec = num(gd.e_conn_frac);
  const ea = num(gd.e_acoustic_frac), ed = num(gd.e_dissipated_frac), tot = num(gd.total_frac);

  const splitY = top + (H - top - padB) * 0.60;
  const X = (i) => padL + (t[i] / tmax) * (W - padL - 8);

  // --- upper: the mechanical channels, linear fractions -----------------------------------------
  const vmax = 1.15;
  const Ylin = (v) => top + (1 - v / vmax) * (splitY - top);
  g.strokeStyle = "rgba(255,255,255,.10)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(padL, splitY); g.lineTo(W - 8, splitY); g.stroke();
  const line = (arr, col, Y, wdt) => {
    g.strokeStyle = col; g.lineWidth = wdt || 1.6; g.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = X(i), y = Y(arr[i]);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
  };
  line(tot, "rgba(120,230,150,.85)", Ylin, 2.2);
  line(es, "rgba(120,180,255,.9)", Ylin);
  line(eb, "rgba(255,160,80,.9)", Ylin);
  line(ec, "rgba(200,140,255,.8)", Ylin);
  g.fillStyle = "rgba(255,255,255,.55)"; g.font = "10px ui-monospace,monospace";
  g.fillText("1", 8, Ylin(1) + 3); g.fillText("0", 8, Ylin(0) + 3);

  // --- lower: the ROOM's channels, log axis (they are 4 decades down — see the note above) ------
  const roomAll = ea.concat(ed).filter((v) => v > 0);
  const hi = roomAll.length ? Math.max(...roomAll) : 1e-12;
  const loExp = Math.floor(Math.log10(hi)) - 4, hiExp = Math.ceil(Math.log10(hi));
  const Ylog = (v) => {
    const e2 = Math.log10(Math.max(v, 1e-300));
    const f = (e2 - loExp) / Math.max(hiExp - loExp, 1e-9);
    return splitY + 12 + (1 - Math.min(1, Math.max(0, f))) * (H - padB - splitY - 12);
  };
  for (let e2 = loExp; e2 <= hiExp; e2++) {
    const y = Ylog(Math.pow(10, e2));
    g.strokeStyle = "rgba(255,255,255,.06)";
    g.beginPath(); g.moveTo(padL, y); g.lineTo(W - 8, y); g.stroke();
    g.fillStyle = "rgba(255,255,255,.35)";
    g.fillText("1e" + e2, 4, y + 3);
  }
  line(ea, "rgba(90,220,255,.95)", Ylog);
  if (gd.dissipated_frac_end > 0) line(ed, "rgba(255,120,140,.9)", Ylog);

  g.fillStyle = "rgba(255,255,255,.62)"; g.font = "11px ui-monospace,monospace";
  g.fillText("E_string · E_body · E_conn · total (linear)", padL + 4, top + 10);
  const roomLbl = "air: stored" + (gd.dissipated_frac_end > 0 ? " · walls" : "") + "  (log)";
  g.fillText(roomLbl, W - 10 - g.measureText(roomLbl).width, splitY + 22);

  const resid = gd.residual_max, drift = Math.abs(gd.total_drift);
  const ok = resid < 1e-10;
  badge.textContent = ok ? "ledgers agree ✓" : "LEDGER MISMATCH ✗";
  badge.className = "badge " + (ok ? "ok" : "bad");
  out.textContent =
    `cross-ledger |radiated − injected| / E₀ = ${resid.toExponential(2)}  (max over `
    + `${gd.n_samples} samples, every ${gd.e_stride} steps)\n`
    + `scene total drift = ${drift.toExponential(2)} — SANITY ONLY: the coupling term cancels out `
    + `of the total identically, so the total is blind to a wrong coupling constant\n`
    + `air holds at most ${(gd.acoustic_frac_peak * 100).toExponential(2)} % of the scene; walls `
    + `took ${(gd.dissipated_frac_end * 100).toExponential(2)} % by the end  ·  walls = `
    + `${gd.walls}`;
}

// ── body: the string ⇄ body energy EXCHANGE (the money panel) ────────────────────────────────
// The batch's point is a CONTRAST, and it lives in one panel: the TOTAL conserves through the
// coupling (badge + readout, on the absolute total) WHILE E_string alone does not (the slosh on the
// canvas). Fractions of the instantaneous total, over a ~0.4 s window (~9 sloshes). E_conn is the
// cross-time spring term and GOES NEGATIVE (measured [−1.1 %, +17.8 %]) — so it is drawn on its own
// signed axis and NEVER clamped or stacked; a [0,1] clamp (the transfer panel's) would erase it.
// The flat green line at frac = 1 is the 100 % REFERENCE the three channels sum to by construction —
// it is NOT the conservation verdict (that is the badge, on the absolute total; at σ_body > 0 the
// absolute total decays while this reference line stays pinned at 1).
function drawBodyEnergy(e) {
  const g = energyCv.getContext("2d");
  const W = energyCv.logicalWidth, H = energyCv.logicalHeight, padL = 26, padB = 18, top = 18;
  g.clearRect(0, 0, W, H);
  const ex = payload.meta && payload.meta.exchange;
  const badge = $("energy-verdict"), out = $("energy-readout");
  if (!ex) { out.textContent = "no exchange data"; return; }
  // The distributed body IS a plate here (batch 13) — name it so; batch 12's lumped body keeps "body".
  const isPB = payload.model === "platebody";
  // batch 15: the air is a LOAD, so a FOURTH channel — the booked radiated energy — fills as the
  // three mechanical ones drain. They sum to the flat reference exactly (measured 1.6e-14).
  const isRB = payload.model === "radbody";
  // batch 17: the air is an IMPEDANCE, so it also STORES — a FIFTH channel, and the only one here
  // that both fills and empties. It rides the same panel because it is the same ledger; what makes
  // it a new claim is that at batch 15's own radiation weight it peaks at 0.7 % (invisible) and at
  // a physical one it peaks at 18 %.
  const isAL = payload.model === "airload";
  const bodyLbl = isPB ? "E_plate" : "E_body";
  const bodyWord = isPB ? "plate" : "body";
  const lossName = isPB ? "σ_plate" : "σ_body";
  const t = ex.time, tmax = t[t.length - 1] || 1;
  const num = (a) => (a || []).map((x) => (x == null ? 0 : x));
  const es = num(ex.e_string_frac), eb = num(ex.e_body_frac);
  const ec = num(ex.e_conn_frac), tot = num(ex.total_frac);
  const er = (isRB || isAL) ? num(ex.e_rad_frac) : null;
  const est = isAL ? num(ex.e_stored_frac) : null;
  // y window spans the negative E_conn excursion up to just past the 100 % reference. Never a
  // [0,1] clamp — the whole point of E_conn as its own channel is that it dips below zero.
  const ymin = Math.min(-0.05, ...ec) * 1.1;
  const ymax = Math.max(1.05, ...es, ...eb, ...tot) + 0.03;
  const plotW = W - padL - 8, plotH = H - padB - top;
  const px = (i) => padL + (t[i] / tmax) * plotW;
  const py = (v) => top + plotH - ((v - ymin) / (ymax - ymin)) * plotH;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);
  // frac = 0 baseline (dashed): the axis E_conn crosses — makes its sign legible.
  g.strokeStyle = "rgba(139,152,168,.28)"; g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(padL, py(0)); g.lineTo(padL + plotW, py(0)); g.stroke();
  g.setLineDash([]);
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  g.fillText("0", 8, py(0) + 3); g.fillText("100%", 2, py(1) + 3);

  const line = (arr, colour, wdt) => {
    g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const y = py(arr[i]);
      if (i === 0) g.moveTo(px(i), y); else g.lineTo(px(i), y);
    }
    g.stroke();
  };
  line(tot, "#5ad17a", 1.2);                    // the flat 100 % reference (NOT the verdict)
  line(ec, "#9d7bff", 1.2);                     // E_conn — the signed spring channel
  line(es, "#4cc2ff", 2.5);                     // E_string — drains
  line(eb, "#ff8f4c", 2.5);                     // E_body / E_plate — fills
  // AMBER, not the sweep panel's teal: the one pair that must never be confused is ∫P_rad (the
  // batch's headline) and the flat total (the reference it fills up to), and a teal curve reads as
  // the same colour as a green line at a glance. Amber against green is unmistakable.
  // E_stored goes UNDER ∫P_rad: the two are both "the air", but only one of them is gone. Drawn
  // in a dimmer amber-adjacent rose so the pair reads as related without either being mistakable
  // for the other — and thinner, because it is the smaller channel at every setting measured.
  if (est) line(est, "#ff7bac", 1.8);           // ½M_a·U_L² — air dragged along, and given back
  if (er) line(er, "#ffd166", 2.5);             // ∫P_rad — the booked channel the air fills
  g.font = "10px ui-monospace, monospace";
  const legend = [["E_string", "#4cc2ff"], [bodyLbl, "#ff8f4c"], ["E_conn", "#9d7bff"]];
  if (est) legend.push(["E_air", "#ff7bac"]);
  if (er) legend.push(["∫P_rad", "#ffd166"]);
  legend.push(["total", "#5ad17a"]);
  const step = est ? 54 : (er ? 62 : 74);
  legend.forEach(([label, colour], i) => {
    g.fillStyle = colour; g.fillRect(padL + 4 + i * step, 6, 8, 3);
    g.fillText(label, padL + 15 + i * step, 10);
  });
  g.fillStyle = "#8b98a8"; g.fillText(`${tmax.toFixed(2)} s`, W - 46, H - 5);

  // The σ-gated verdict — on the ABSOLUTE total (payload.energy), not on these fractions.
  const bp = (ex.body_frac_peak * 100).toFixed(0);
  const smin = (ex.string_frac_min * 100).toFixed(0);
  const smax = (ex.string_frac_max * 100).toFixed(0);
  // The radiation LOAD gets its own readout and RETURNS — the body/plate wording below would be
  // actively wrong here (it calls a conserving radiating run a slosh, and never mentions that the
  // air's share is booked, which is the only reason the total stays flat). The fret's
  // else-branch-lies lesson: branch and return, never let a shared tail speak for a new model.
  // The impedance load's readout, and it leads with a number no other panel here carries: the
  // LEDGER RESIDUAL. The drift below is blind to a mis-drawn ledger — the air's two channels come
  // out of one accessor, so one of them can be double-counted or dropped with the conserved total
  // untouched — so the panel states that the five lines it draws really do sum to the line it
  // draws them against. Same branch-and-return discipline as radbody's below.
  if (isAL) {
    const radEnd = (ex.rad_frac_end * 100).toFixed(1);
    const stPk = (ex.stored_frac_peak * 100).toFixed(1);
    const stWin = (ex.stored_frac_window_peak * 100).toFixed(1);
    const bpr = ex.body_frac_peak < 0.01 ? (ex.body_frac_peak * 100).toFixed(2)
                                         : (ex.body_frac_peak * 100).toFixed(0);
    const flat = ex.corner === 0;
    const ledger = `five channels sum to the total: max residual ${ex.ledger_residual.toExponential(2)}`
      + ` → ${ex.ledger_pass ? "PASS ✓" : "FAIL ✗"}`;
    if (e.sigma_is_zero) {
      const ok = e.lossless.pass && ex.ledger_pass;
      badge.textContent = ok ? "conserved" : (e.lossless.pass ? "LEDGER" : "DRIFT");
      badge.className = "badge " + (ok ? "good" : "bad");
      out.textContent =
        `lossless · TOTAL drift max|Eⁿ−E⁰|/E⁰ = ${e.lossless.drift.toExponential(2)} ` +
        `(tol ${e.lossless.tol.toExponential(0)}) → ${e.lossless.pass ? "PASS ✓" : "FAIL ✗"}\n` +
        `${ledger} — the drift alone cannot see a wrong panel, because the air's stored and ` +
        `radiated shares come out of ONE accessor.\n` +
        (flat
          ? `air_corner = 0 → M_a = ∞: the purely resistive load, so E_air is flat zero and this ` +
            `render is batch 15 bit-for-bit. Raise the corner to give the air its mass back.`
          : `The air takes ${radEnd}% of the pluck away and HOLDS up to ${stPk}% of it on the way ` +
            `— that stored share is returned, not lost, which is why the total is still flat. ` +
            // Only worth saying when the drawn window really does miss the peak: at the shipped
            // default the two are the same number, and printing "the run-wide peak comes later"
            // beside a picture that already shows it would be a readout contradicting its panel.
            (ex.stored_frac_window_peak < 0.9 * ex.stored_frac_peak
              ? `Inside the ${tmax.toFixed(2)} s drawn above it only reaches ${stWin}% — the peak ` +
                `is later in the run. `
              : "") +
            `E_air reads as a BAND rather than a curve because it oscillates at 2ω: energy moves ` +
            `in and out of the radiation mass twice per cycle. The ${bodyWord} peaks at ${bpr}%.`);
    } else {
      const mono = e.lossy.monotone;
      badge.textContent = mono ? "passive" : "NON-MONOTONE";
      badge.className = "badge " + (mono ? "good" : "bad");
      out.textContent =
        `lossy · TOTAL energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}\n` +
        `${ledger}\n` +
        `σ_body > 0 dissipates into nowhere — THAT is what drops the conservation verdict, not the ` +
        `air, whose ${radEnd}% radiated and ${stPk}% stored are both BOOKED and would conserve on ` +
        `their own. No 2σ oracle: the coupled decay is multi-rate AND frequency-dependent.`;
    }
    return;
  }
  if (isRB) {
    const radEnd = (ex.rad_frac_end * 100).toFixed(1);
    const radWin = (ex.rad_frac_window * 100).toFixed(0);
    // The conduit claim lives in the small digits — a heavily loaded body peaks at 0.1 %, and
    // rounding that to a bare "0%" reads as "the panel has no number" rather than as the finding.
    const bpr = ex.body_frac_peak < 0.01 ? (ex.body_frac_peak * 100).toFixed(2)
                                         : (ex.body_frac_peak * 100).toFixed(0);
    if (e.sigma_is_zero) {
      const ok = e.lossless.pass;
      badge.textContent = ok ? "conserved" : "DRIFT";
      badge.className = "badge " + (ok ? "good" : "bad");
      out.textContent =
        `lossless · TOTAL drift max|Eⁿ−E⁰|/E⁰ = ${e.lossless.drift.toExponential(2)} ` +
        `(tol ${e.lossless.tol.toExponential(0)}) → ${ok ? "PASS ✓" : "FAIL ✗"}\n` +
        `R = ${ex.R} Pa·s/m³ hands ${radEnd}% of the pluck to the air (${radWin}% inside this ` +
        `window) and the total STILL conserves — the radiated energy is a BOOKED channel, not a ` +
        `loss. Mechanical drains, ∫P_rad fills, the four sum to the flat reference. ` +
        (ex.body_frac_peak < 0.05
          ? `The ${bodyWord} itself peaks at only ${bpr}%: loaded by the air it stops being a ` +
            `reservoir and becomes a conduit (pull R to 0 to get batch 12's slosh back, exactly).`
          : `The ${bodyWord} still stores up to ${bp}% on the way through.`);
    } else {
      const mono = e.lossy.monotone;
      badge.textContent = mono ? "passive" : "NON-MONOTONE";
      badge.className = "badge " + (mono ? "good" : "bad");
      out.textContent =
        `lossy · TOTAL energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}\n` +
        `σ_body > 0 dissipates into nowhere — THAT is what drops the conservation verdict, not the ` +
        `radiation (whose ${radEnd}% is booked and would conserve on its own). No 2σ oracle: the ` +
        `off-harmonic coupled decay is multi-rate, so passivity is the honest verdict.`;
    }
    return;
  }
  if (e.sigma_is_zero) {
    const ok = e.lossless.pass;
    badge.textContent = ok ? "conserved" : "DRIFT";
    badge.className = "badge " + (ok ? "good" : "bad");
    out.textContent =
      `lossless · TOTAL drift max|Eⁿ−E⁰|/E⁰ = ${e.lossless.drift.toExponential(2)} ` +
      `(tol ${e.lossless.tol.toExponential(0)}) → ${ok ? "PASS ✓" : "FAIL ✗"}\n` +
      `the total conserves THROUGH the bridge (K = ${ex.K} N/m) while E_string alone does NOT: it ` +
      `sloshes ${smax}% → ${smin}% in counter-phase as the ${bodyWord} fills to ${bp}%. ` +
      `That contrast — conserved total, non-conserved part — is the batch.`;
  } else {
    const mono = e.lossy.monotone;
    badge.textContent = mono ? "passive" : "NON-MONOTONE";
    badge.className = "badge " + (mono ? "good" : "bad");
    out.textContent =
      `lossy · TOTAL energy monotone non-increasing: ${mono ? "yes ✓" : "NO ✗"}\n` +
      `the ${bodyWord} loss (${lossName}) drains the coupled system, but the off-modal spread makes ` +
      `the decay MULTI-RATE — no single 2σ oracle survives it (measured, not templated), so the ` +
      `honest verdict is passivity. E_string still sloshes to ${smin}% as the ${bodyWord} ` +
      `fills to ${bp}%.`;
  }
}

// ── second diagnostic panel: partials (string) | mode spectrum (2D) ──────────────────────────
// The reed's signature panel: the AC level vs gamma, log-y, with 1/3 marked and the user's own
// gamma shown against it. Log-y because the claim is an ONSET — the level jumps three orders of
// magnitude across it, and on a linear axis the entire silent branch collapses onto zero and the
// bracket becomes invisible.
function drawReedSignature() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, pad = 34;
  g.clearRect(0, 0, W, H);
  const sw = payload.meta.sweep, sp = payload.meta.spectrum;
  if (!sw || !sw.level.length) return;
  const gam = sw.gamma, lev = sw.level;
  const gmin = Math.min(...gam), gmax = Math.max(...gam);
  // A level can be EXACTLY 0 (the lossless open end below threshold is bit-silent), and log10 of a
  // clamped 1e-9 falls far below the axis floor — the point then draws outside the panel. So the
  // floor is the axis bound itself: a silent point sits ON the bottom, which is what it means.
  const floor = Math.max(1e-5, Math.min(...lev.filter((v) => v > 0), 1) * 0.6);
  const lo = Math.log10(floor);
  const hi = Math.log10(Math.max(...lev) * 1.6);
  const px = (v) => pad + ((v - gmin) / (gmax - gmin || 1)) * (W - pad - 12);
  const py = (v) => (H - pad)
    - ((Math.log10(Math.max(floor, v)) - lo) / (hi - lo || 1)) * (H - pad - 16);

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.strokeRect(pad, 8, W - pad - 12, H - pad - 8);

  // the speak gate, as a horizontal rule — everything under it is "did not speak"
  g.strokeStyle = "rgba(139,152,168,.45)"; g.setLineDash([3, 3]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(pad, py(sw.gate)); g.lineTo(W - 12, py(sw.gate)); g.stroke();
  g.setLineDash([]);

  // gamma = 1/3, the Dalmont/Kergomard small-oscillation threshold. On the grid EXACTLY (batch 9's
  // anechoic-null lesson) so the panel can say which side of it the reed is on.
  const third = px(1 / 3);
  g.strokeStyle = "rgba(255,207,92,.8)"; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(third, 8); g.lineTo(third, H - pad); g.stroke();
  g.fillStyle = "#ffcf5c"; g.font = "10px ui-monospace, monospace";
  g.fillText("γ = ⅓", third + 4, 20);

  // the level curve
  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2; g.beginPath();
  for (let i = 0; i < gam.length; i++) {
    const x = px(gam[i]), y = py(lev[i]);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();
  for (let i = 0; i < gam.length; i++) {
    g.fillStyle = sw.speaks[i] ? "#5ad17a" : "#55647a";
    g.beginPath(); g.arc(px(gam[i]), py(lev[i]), 3.2, 0, 7); g.fill();
  }

  // the user's own gamma, and where it lands
  const myG = payload.meta.gamma, myL = payload.meta.ac_level;
  if (myG >= gmin && myG <= gmax) {
    g.strokeStyle = "rgba(224,176,80,.9)"; g.lineWidth = 1; g.setLineDash([2, 2]);
    g.beginPath(); g.moveTo(px(myG), 8); g.lineTo(px(myG), H - pad); g.stroke();
    g.setLineDash([]);
    g.fillStyle = "#e0b050";
    g.beginPath(); g.arc(px(myG), py(myL), 4.5, 0, 7); g.fill();
  }

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("AC rms / p_closing", 4, 16);
  g.fillText(`γ  ${gmin.toFixed(2)} … ${gmax.toFixed(2)}`, W - 96, H - 8);

  // This panel has NO verdict badge — every sibling folds its verdict into the readout text, and
  // the canvas carries it too. (There is no #partials-verdict element; assuming one by analogy
  // with the energy panel throws on a null textContent, which the render handler swallows into a
  // generic "network error" status — invisible to every backend test.)
  const out = $("partials-readout");
  const br = sw.bracket;
  const spoke = payload.meta.speaks;
  // Below threshold is LABELLED, never FAILED — a reed blown too gently is correct physics, the
  // bow's Schelleng rule and the jawari's grazing rule, third customer.
  g.fillStyle = spoke ? "#5ad17a" : "#ffcf5c";
  g.font = "11px system-ui, sans-serif";
  g.fillText(spoke ? "the note SPEAKS" : "did not speak (too gentle — correct physics)", pad + 6, H - pad + 14);
  const pit = sw.pitch;
  const lines = [];
  const shape = payload.meta.shape, holes = payload.meta.holes;
  if (holes) lines.push(holes.note);
  if (shape) {
    lines.push(shape.note);
    if (shape.jumped) {
      lines.push(`⚠ blown this hard it jumps off its lowest note to ${payload.meta.f1.toFixed(1)} Hz, a `
        + `higher partial${shape.kind === "cone" ? ". That is what a cone does" : ""}; blow more gently for the low note.`);
    }
  }
  lines.push(
    `threshold brackets γ ∈ (${br[0] == null ? "?" : br[0].toFixed(3)}, ` +
    `${br[1] == null ? "?" : br[1].toFixed(3)}]  ·  Dalmont/Kergomard ⅓ = 0.333  ` +
    `(swept at N = ${sw.sweep_N}, ${sw.sweep_secs} s — the onset needs a long window)`);
  lines.push(
    `you are at γ = ${myG.toFixed(3)} → level ${myL.toExponential(2)} ` +
    `(gate ${sw.gate})  ·  ${spoke ? "the note SPEAKS" : "too gentle — the reed never oscillates"}`);
  if (pit) {
    lines.push(
      `pitch is the AIR COLUMN's: f_reed +${pit.reed_change_pct}% buys only ` +
      `${pit.pitch_change_pct > 0 ? "+" : ""}${pit.pitch_change_pct}% of pitch ` +
      `(${pit.cents[0]} → ${pit.cents[1]} cents vs ${holes ? "the tube's own note" : shape ? `the ideal ${shape.kind}` : "c/4L"}; a stiffer reed lands closer — ` +
      `its compliance is an end correction)`);
  }
  if (sp && sp.applies) {
    lines.push(
      `${shape && shape.kind === "cone" ? "a cone sounds the even harmonics too" : "odd harmonics"}: f₁/2f₁ = ${sp.odd_even}  ·  3f₁/2f₁ = ${sp.third_second}  ·  ` +
      `crest ${sp.crest} (1.0 = a perfect square wave)`);
    const curl = payload.meta.lay && payload.meta.lay.curl;
    if (curl) {
      lines.push(
        `it curls onto the mouthpiece below ${curl.from_mm.toFixed(2)} mm open, ${(100 * curl.time).toFixed(0)}% of the time, `
        + `and stiffens as it does: a steady breath would shut it at γ = ${curl.shuts_at.toFixed(1)}, not 1`);
    }
    const bt = payload.meta.beating;
    if (bt && bt.beats) {
      lines.push(
        `the reed beats shut ${bt.per_period}× per period, ${(100 * bt.duty).toFixed(0)}% duty ` +
        `(the duty is the primary number — a raw crossing count measures the chatter, not the slam)`);
      const lay = payload.meta.lay;
      if (lay) {
        lines.push(
          `it beats on the mouthpiece: ${(lay.past_shut_um / 1000).toFixed(3)} mm past shut at most, pushed back with up to `
          + `${lay.push_N.toFixed(2)} N`);
      }
    }
    if (sp.far_field) {
      lines.push(
        `CAVEAT — the audio is the MOUTHPIECE (that is the square wave). Outside the bell it is ` +
        `${sp.far_field.quieter_by}× quieter and spikier (crest ${sp.far_field.crest}): ` +
        `radiation differentiates, so this is not quite what a listener hears.`);
    } else if (sp.far_note) {
      // Withdrawn rather than faked: with no bell there is nothing radiating to compare against.
      lines.push(`the audio is the MOUTHPIECE square wave — ${sp.far_note}.`);
    }
  }
  out.textContent = lines.join("\n");
}

function drawDiagnostics() {
  // Cleared before the dispatch below picks a panel. Most panels have no axis a horizon can be
  // drawn on — the bow's stick-slip, the jawari's shimmer, the juari's tuning curve, the fret's
  // raster, the bore's reflection oracle — and every one of those scenes has a MEASURED horizon
  // that simply cannot be expressed on the axis it uses. A stale mark left over from the previous
  // render would then read as this panel's decision.
  window.__horizonMark = null;
  const spec = payload && payload.meta && payload.meta.spectrum;
  // Checked before the dims gate: the tension string is a 1-D model that still wants a spectrum
  // panel, not the linear per-partial cents bars (its peak moves tens of percent with amplitude).
  // The guitar outline (#5g): the claim panel takes the second pane from the plate's cents bars,
  // because the batch's content is the OUTLINE and the bars say nothing about it. Dispatched on
  // payload.outline, not on the model, since the guitar is a domain of the plate rather than a
  // model of its own.
  if (payload && payload.outline === "guitar") {
    partialsTitle.firstChild.textContent = "Waist crossing ";
    partialsSub.textContent = "deepen the waist and the fundamental swaps shape";
    drawWaistCrossing();
    return;
  }
  if (spec && spec.kind === "tension") {
    partialsTitle.firstChild.textContent = "Amplitude shift ";
    partialsSub.textContent = "measured vs exact Duffing";
    drawTensionSpectrum();
    return;
  }
  // The parametric regime: the claim is a PURITY trace on a log axis with the unstable run's
  // energy drift on the same axes — straight line up, flat line at machine precision.
  if (spec && spec.kind === "parametric") {
    partialsTitle.firstChild.textContent = "Mode purity ";
    partialsSub.textContent = "off-mode growth vs the energy drift of the same run";
    drawParametric();
    return;
  }
  // Also before the dims gate: another 1-D model that wants its own panel rather than cents bars.
  if (spec && spec.kind === "bow") {
    partialsTitle.firstChild.textContent = "Stick-slip ";
    partialsSub.textContent = "slip fraction vs β";
    drawStickSlip();
    return;
  }
  // The jawari: a 1-D model whose claim is a spectral CONTRAST, not its own partials.
  if (spec && spec.kind === "jawari") {
    partialsTitle.firstChild.textContent = "Sustained shimmer ";
    partialsSub.textContent = "late-window brightness vs a clean string";
    drawJawari();
    return;
  }
  // The juari: the TUNING CURVE (buzz vs thread position) is the headline, the band spectrum the
  // mechanism — two panes, because sliding the thread reshapes WHICH partials buzz.
  if (spec && spec.kind === "juari") {
    partialsTitle.firstChild.textContent = "Tuning curve ";
    partialsSub.textContent = "buzz vs thread position — slide the thread to retune";
    drawJuari();
    return;
  }
  // The fret: like the jawari, a spectral CONTRAST rather than its own partials — but with the
  // contrast's own non-monotonicity on screen, because here the slider disproves a monotone label.
  if (spec && spec.kind === "fret") {
    partialsTitle.firstChild.textContent = "Buzz brightness ";
    partialsSub.textContent = "vs an out-of-reach control — NOT monotone in clearance";
    drawFretSignature();
    return;
  }
  // The bore: a 1-D model whose headline is the BELL, not its partials. Odd harmonics are
  // table-stakes here (the boundary condition guarantees them), so the panel spends itself on the
  // reflection oracle instead and reports the partials as text.
  if (spec && spec.kind === "bore") {
    if (payload.meta.ring) {
      partialsTitle.firstChild.textContent = "Ring times ";
      partialsSub.textContent = "each partial, measured vs the tube's own resonance";
      drawTubeRing();
      return;
    }
    partialsTitle.firstChild.textContent = "Bell reflection ";
    partialsSub.textContent = "measured vs r = (R−Z₀)/(R+Z₀)";
    drawBoreOracle();
    return;
  }
  // The reed: the HEADLINE is that the clarinet speaks, not that the book balances. The balance
  // is necessary but not sufficient — a wrong-sign reed rings down and still closes it — so the
  // panel spends itself on the blowing threshold.
  if (spec && spec.kind === "reed") {
    partialsTitle.firstChild.textContent = "Blowing threshold ";
    partialsSub.textContent = "does the note speak? γ = p_mouth/p_closing";
    drawReedSignature();
    return;
  }
  // The body: the second panel is the radiated-pressure spectrum — the string's partials coloured
  // by the body (boosted near its modes, NOT clean formants — the off-harmonic avoided crossing).
  // The radiation LOAD: the second panel is the MAP the R slider walks — how fast the air empties
  // the string, against R. It replaces batch 12's far-field spectrum here because for one source
  // that spectrum is the body's (1/r and a delay only), and it is already shown one model over.
  if (spec && spec.kind === "radbody") {
    partialsTitle.firstChild.textContent = "Drain speed ";
    partialsSub.textContent = "t₅₀ vs radiation resistance — there is an optimum";
    drawRadBodySweep();
    return;
  }
  // The impedance load: the second panel is the frequency dependence itself — the per-mode decay
  // rate, measured one mode at a time, against the closed form and against the constant-R load
  // that CANNOT bend. It replaces radbody's t₅₀-vs-R map because the claim moved: there the
  // question was how fast one number empties the string, here it is what the air does differently
  // to each partial.
  // The room's claim panel: the lattice light cone, which is an INTEGER. Everything else in this
  // viewer's second panel is a curve or a sweep; this one's whole content is that a measured count
  // of grid cells equals a predicted count of grid cells, and that the two physical arrival times
  // it beats are both something else.
  // The gong's claim panel: shape-radiation efficiency per window, struck against the SAME
  // plate with its nonlinearity switched off. This is the one observable that separates them —
  // the obvious one (radiated energy per window, off the port's own books) does not, because the
  // room's own build-up moves it by as much as the effect does.
  // The drum in a room's panel: what the air did to each mode, measured — the room's peak against
  // a bare twin of the same head, struck the same way. The targets are met in vacuo (the human's
  // call, plan §13), so the twin sits on them and every cent here is the air's.
  if (payload.model === "drumroom") {
    partialsTitle.firstChild.textContent = "What the air does ";
    partialsSub.textContent = "per mode: the room's pitch against the same head in vacuo (cents)";
    drawDrumRoomAir();
    return;
  }
  if (payload.model === "vkroom") {
    partialsTitle.firstChild.textContent = "Radiation shape ";
    partialsSub.textContent =
      "σ_shape per window — a loud plate's pattern MOVES during the strike, a linear one's does not";
    drawVKRoomClaim();
    return;
  }
  if (payload.model === "airbox") {
    partialsTitle.firstChild.textContent = "Arrival ";
    partialsSub.textContent = "the lattice light cone — an exact integer, and λ-independent";
    drawAirBoxArrival();
    return;
  }
  if (spec && spec.kind === "airload") {
    partialsTitle.firstChild.textContent = "Per-mode decay ";
    partialsSub.textContent = "α(f) measured vs closed form · a constant R is the flat line";
    drawAirLoadSweep();
    return;
  }
  if (spec && (spec.kind === "body" || spec.kind === "platebody")) {
    partialsTitle.firstChild.textContent = "Radiated spectrum ";
    const modeWord = spec.kind === "platebody" ? "plate modes" : "body modes";
    partialsSub.textContent =
      `far-field |Q″(f)| · ${modeWord} marked · 1/r = level + latency only`;
    drawBodySpectrum(spec);
    return;
  }
  // The geometric string's four regimes, four panels — all 1-D, none of them cents bars.
  if (spec && spec.kind === "phantom") {
    partialsTitle.firstChild.textContent = "Phantom partials ";
    partialsSub.textContent = "combination tones in the bridge force";
    drawPhantom();
    return;
  }
  if (spec && spec.kind === "whirl") {
    partialsTitle.firstChild.textContent = "Whirl growth ";
    partialsSub.textContent = "envelope of max|w|, log scale";
    drawWhirl();
    return;
  }
  if (spec && (spec.kind === "rotating" || spec.kind === "planar")) {
    partialsTitle.firstChild.textContent = spec.kind === "rotating" ? "Rotating wave " : "Planar ";
    partialsSub.textContent = spec.kind === "rotating" ? "roundness + longitudinal rest"
      : "the reflection symmetry";
    drawGeomVerdict(spec);
    return;
  }
  // Sympathetic / coupled strings: the money panel energy CANNOT see. Normal → both bridge traces
  // (antisym ≡ 0 vs symmetric swinging); transfer → the per-string energy exchange.
  if (spec && spec.kind === "sympathetic") {
    if (spec.regime === "normal") {
      partialsTitle.firstChild.textContent = "Bridge motion ";
      partialsSub.textContent = "antisymmetric ≡ 0 vs symmetric";
    } else if (spec.regime === "weinreich") {
      partialsTitle.firstChild.textContent = "Two-stage decay ";
      partialsSub.textContent = "prompt + aftersound (log)";
    } else {
      partialsTitle.firstChild.textContent = "Sympathetic transfer ";
      partialsSub.textContent = "energy reaching the neighbour";
    }
    drawSympathetic(spec);
    return;
  }
  // The mallet is a 2D heatmap model, but its second panel is NOT a mode spectrum: a soft felt
  // low-passes the strike, so per-mode partial-locking would lock onto noise. The headline is the
  // CONTACT — a point mass is an inefficient membrane exciter (it bounces off with restitution ≈ 1,
  // the head keeps ~0.05 %) — so the panel shows the contact episode, not a tone.
  if (spec && spec.kind === "mallet") {
    partialsTitle.firstChild.textContent = "Contact ";
    partialsSub.textContent = "mallet bounce + felt force";
    drawMallet(spec);
    return;
  }
  if (dims !== 2) {
    partialsTitle.firstChild.textContent = "Partials ";
    partialsSub.textContent = "detected vs analytic";
    drawPartials();
    return;
  }
  const sp = payload && payload.meta && payload.meta.spectrum;
  const kind = sp && sp.kind;
  if (kind === "vk") {
    partialsTitle.firstChild.textContent = "Spectrum (nonlinear) ";
    partialsSub.textContent = "FFT vs linear modes + hardening";
    drawVkSpectrum();
  } else {
    partialsTitle.firstChild.textContent = "Mode spectrum ";
    partialsSub.textContent = kind === "plate" ? "FFT vs plate eigenmodes"
      : "FFT vs discrete eigenmodes";
    drawSpectrum();
  }
}

// Membrane: pickup magnitude spectrum with vertical markers at the discrete eigenfreqs (where the
// time-stepper actually rings — peaks landing on these = self-consistency) and fainter markers at
// the continuum oracle (the O(h) staircase offset; shown, NOT scored). Cf. advisor review 3.
function drawSpectrum() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 26, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no spectrum"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, y0 = top + plotH;
  const fmax = sp.fmax || (sp.freq[sp.freq.length - 1] || 1);
  const fx = (f) => x0 + (f / fmax) * plotW;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);
  // Before the markers, so the wash sits behind every mode line rather than over them.
  const horizonNote = drawHorizonOnFreqAxis(g, fx, fmax, x0, x0 + plotW, top, y0);

  // continuum (Bessel / rectangular) markers — faint, the geometry-tier reference
  g.strokeStyle = "rgba(139,152,168,.35)"; g.lineWidth = 1; g.setLineDash([3, 3]);
  (sp.modes_continuum || []).forEach((f) => {
    if (f == null || f > fmax) return;
    g.beginPath(); g.moveTo(fx(f), top); g.lineTo(fx(f), y0); g.stroke();
  });
  g.setLineDash([]);
  // discrete eigenmode markers — the honest lines the FFT peaks should land on
  g.strokeStyle = "rgba(76,194,255,.55)"; g.lineWidth = 1;
  (sp.modes_discrete || []).forEach((f) => {
    if (f == null || f > fmax) return;
    g.beginPath(); g.moveTo(fx(f), top); g.lineTo(fx(f), y0); g.stroke();
  });

  // FFT magnitude (normalized 0..1)
  g.strokeStyle = "#5ad17a"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i < sp.freq.length; i++) {
    const m = sp.mag[i] == null ? 0 : sp.mag[i];
    const x = fx(sp.freq[i]), y = y0 - m * (plotH - 4);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("|X(f)|", 3, top + 10);
  g.fillText(`${Math.round(fmax)} Hz`, W - 54, H - 4);

  const cf = sp.cents_fundamental, cg = sp.cents_geometry;
  // The geometry-tier gap means different things per model: the membrane's O(h) staircase (~9
  // cents by design), the SS plate's tight Navier tier (~1 cent), the free plate's Leissa anchor.
  const tierLabel = sp.kind === "plate" ? "geometry tier (continuum/Leissa)"
    : "geometry tier (O(h) staircase)";
  out.textContent =
    `f₁ = ${sp.f1_discrete.toFixed(2)} Hz (discrete)   peaks on blue lines = self-consistent\n` +
    `fundamental detected vs discrete: ${cf == null ? "—" : cf.toFixed(3) + " cents"}` +
    `   ·   ${tierLabel}: ${cg == null ? "—" : cg.toFixed(2) + " cents"}` +
    (horizonNote ? `\n${horizonNote}` : "");
}

// ── radiation load: the t₅₀-vs-R map the slider walks ────────────────────────────────────────
// The batch's second claim, and the one the ENERGY panel cannot make: radiation has an OPTIMUM.
// t₅₀ is the time for the booked channel to reach half the pluck's energy — a RATE, deliberately
// not "fraction radiated by time T", whose peak walks with T (measured: R = 3 → 10 → 30 as T goes
// 0.05 → 0.4 s; batch 14's window trap). Log-log, because the interesting structure spans decades
// the linear slider cannot. The curve is a CONTROLLED reference (fixed sweep N, σ_body = 0), so it
// stays put while the render's grid, loss and duration move; the marker is the operating point
// measured the same way, which is why it lies ON the curve rather than near it.
// ── the guitar outline: the waist SWAPS the fundamental ──────────────────────────────────────
// Two branch frequencies against waist, coloured by the mirror parity of the lowest mode — even
// (a long bender) below the crossing, odd (the twist) above. The parity is the whole detector and
// it reads exactly ±1: the outline |x| < W(y) is mirror-symmetric whatever the sliders do, so the
// two families cannot couple and the crossing cannot be avoided.
//
// Three things this panel deliberately does NOT draw:
//   · the gap between f₁ and f₂ at the crossing as if it measured anything. It measures only how
//     close the grid's representable waists landed — the outline is a staircase, so the crossing is
//     an INTERVAL between two adjacent reachable waists, and it is drawn as a band, not a line.
//   · a smooth curve through the points. Adjacent sweep points can be the SAME plate.
//   · the claim without the strike. A strike on the centre line has exactly zero overlap with every
//     odd mode, so past the crossing the fundamental would be silent while this panel said the modes
//     swapped — the overlap track along the bottom is what stops that being invisible.
function drawWaistCrossing() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 36, padB = 17, top = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const c = payload && payload.meta && payload.meta.claim;
  if (!c || !c.rows || !c.rows.length) { out.textContent = "no waist sweep"; return; }
  const rows = c.rows;
  const plotH = H - padB - top - 28;             // the bottom 28 px carry the strike-overlap track
  const plotW = W - padL - 10;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  const wlo = rows[0].waist, whi = rows[rows.length - 1].waist;
  let flo = Infinity, fhi = 0;
  rows.forEach((r) => {
    flo = Math.min(flo, r.f1); fhi = Math.max(fhi, r.f2);
  });
  // Fold the shipped plate's own pair into the range. It is computed on the SHIPPED grid at the
  // SHIPPED waist, so it need not land inside the sweep's spread — and a "you" marker clipped off
  // the axis is a marker that silently stops marking anything.
  if (c.you) {
    flo = Math.min(flo, c.you.f1); fhi = Math.max(fhi, c.you.f2);
  }
  flo *= 0.92; fhi *= 1.06;
  const px = (w) => padL + ((w - wlo) / (whi - wlo || 1)) * plotW;
  const py = (f) => top + plotH - ((f - flo) / (fhi - flo || 1)) * plotH;

  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  g.strokeStyle = "rgba(139,152,168,.15)"; g.setLineDash([2, 3]);
  for (let k = 0; k <= 4; k++) {
    const f = flo + (k / 4) * (fhi - flo);
    g.beginPath(); g.moveTo(padL, py(f)); g.lineTo(padL + plotW, py(f)); g.stroke();
    g.fillText(f.toFixed(0), 3, py(f) + 3);
  }
  [0, 0.25, 0.5, 0.75].forEach((w) => {
    if (w < wlo || w > whi) return;
    g.beginPath(); g.moveTo(px(w), top); g.lineTo(px(w), top + plotH); g.stroke();
    g.fillText(w.toFixed(2), px(w) - 8, H - 5);
  });
  g.setLineDash([]);
  g.fillText("Hz", padL + 4, top + 9);
  g.fillText("waist", W - 34, H - 5);

  // the crossing BRACKET — a band one quantisation step wide, never a line
  if (c.crossing) {
    const x0 = px(c.crossing[0]), x1 = px(c.crossing[1]);
    g.fillStyle = "rgba(255,209,102,.14)";
    g.fillRect(x0, top, Math.max(2, x1 - x0), plotH);
    g.fillStyle = "rgba(255,209,102,.85)";
    g.fillText("crossing", Math.min(x0 + 4, padL + plotW - 52), top + 10);
  }

  // the two branches. Points, not a line through them: adjacent samples can be the same plate.
  [["f1", "#4cc2ff"], ["f2", "#5fe3c0"]].forEach(([key, col]) => {
    g.strokeStyle = col; g.lineWidth = 1.5; g.globalAlpha = 0.45; g.beginPath();
    rows.forEach((r, i) => { const X = px(r.waist), Y = py(r[key]); if (i) g.lineTo(X, Y); else g.moveTo(X, Y); });
    g.stroke(); g.globalAlpha = 1;
  });
  // parity colours the MARKERS: filled = the lowest mode is odd (the twist), hollow = even (bender)
  rows.forEach((r) => {
    const odd = r.parity < 0;
    g.strokeStyle = "#4cc2ff"; g.fillStyle = "#4cc2ff";
    g.beginPath(); g.arc(px(r.waist), py(r.f1), 3, 0, 2 * Math.PI);
    if (odd) g.fill(); else g.stroke();
    g.strokeStyle = "#5fe3c0"; g.fillStyle = "#5fe3c0";
    g.beginPath(); g.arc(px(r.waist), py(r.f2), 3, 0, 2 * Math.PI);
    if (odd) g.stroke(); else g.fill();
  });

  // Where the shipped plate sits -- and the DOT is computed on the shipped plate itself, not read
  // off the nearest sweep sample, so it is the same number the spectrum panel marks.
  const xw = px(c.shipped_waist);
  g.strokeStyle = "rgba(255,143,76,.75)"; g.setLineDash([4, 3]); g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(xw, top); g.lineTo(xw, top + plotH); g.stroke(); g.setLineDash([]);
  if (c.you) {
    g.fillStyle = "#ff8f4c";
    [c.you.f1, c.you.f2].forEach((f) => {
      if (f >= flo && f <= fhi) {
        g.beginPath(); g.arc(xw, py(f), 4, 0, 2 * Math.PI); g.fill();
      }
    });
  }
  g.fillStyle = "rgba(255,143,76,.9)";
  g.fillText("you", Math.min(xw + 5, padL + plotW - 22), top + plotH - 4);

  // The two curves are the SORTED spectrum, so they touch rather than cross -- what swaps is which
  // SHAPE holds the lower slot, and the marker fill is what says so. Without this legend the picture
  // reads as two curves that merely approach, which is the opposite of the claim.
  g.font = "9px ui-monospace, monospace";
  g.fillStyle = "#4cc2ff";
  g.beginPath(); g.arc(padL + plotW - 118, top + 10, 3, 0, 2 * Math.PI); g.fill();
  g.fillStyle = "#8b98a8"; g.fillText("filled = twist (odd)", padL + plotW - 110, top + 13);
  g.strokeStyle = "#4cc2ff";
  g.beginPath(); g.arc(padL + plotW - 118, top + 23, 3, 0, 2 * Math.PI); g.stroke();
  g.fillStyle = "#8b98a8"; g.fillText("hollow = bender (even)", padL + plotW - 110, top + 26);

  // the strike-overlap track: how hard THIS strike hits the lowest mode, at every waist. A bar that
  // collapses is the claim going silent while the panel above still says it happened.
  const ty = top + plotH + 10, th = 12;
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  g.fillText("strike→f₁", 3, ty + 9);
  const bw = Math.max(2, plotW / rows.length - 1);
  rows.forEach((r) => {
    const h = Math.max(1, r.a1 * th);
    g.fillStyle = r.a1 < 0.05 ? "#ff6b6b" : r.a1 < 0.2 ? "#ffd166" : "rgba(76,194,255,.65)";
    g.fillRect(px(r.waist) - bw / 2, ty + th - h, bw, h);
  });

  const q = c.quantisation || {};
  const band = q.dead_band ? (q.dead_band[1] - q.dead_band[0]) : 0;
  // "none" is not "at": with no flip in the sweep there is no crossing to be at, and saying
  // "right at the crossing" there would be the panel stating the opposite of the truth.
  const family = (c.you && c.you.parity < 0) ? "the TWIST (odd under the mirror)"
                                             : "a long BENDER (even under the mirror)";
  const side = c.shipped_side === "twist" || c.shipped_side === "bender" ? family
             : c.shipped_side === "at" ? family + ", right at the crossing"
             : family;
  out.textContent =
    (c.n_flips === 1
      ? `The waist SWAPS the fundamental: parity flips once, between waist `
        + `${c.crossing[0]} and ${c.crossing[1]}. `
      : c.n_flips === 0
        ? "No crossing inside the sweep — the fundamental keeps ONE parity from waist 0 to the "
          + "slider's cap, so at this geometry there is nothing to swap. The crossing waist climbs "
          + "with the body's elongation (0.18 at aspect 1.08, 0.57 at 1.68), so a long enough body "
          + "pushes it past the cap entirely. "
        : `${c.n_flips} parity flips inside the sweep — read the markers, not this sentence. `)
    + `At your waist = ${c.shipped_waist} the lowest mode is ${side}. `
    + (c.crossing
        ? "The crossing is a BRACKET, not a number: the outline is a staircase, so waist only "
        : "The waist slider is QUANTISED: the outline is a staircase, so waist only ")
    + `changes the plate when a node crosses the rim — ${q.distinct} distinct plates over the slider `
    + `at this grid (sampled every ${q.sampling}), and your current waist holds from `
    + `${q.dead_band[0]} to ${q.dead_band[1]} (${band.toFixed(3)} of travel doing nothing). `
    + (c.centreline_warning
        ? `⚠ Your strike x = ${c.pluck_x} is on the centre line, which has EXACTLY zero overlap `
          + `with every odd mode — and ${c.you && c.you.parity < 0
              ? "your fundamental is one of them, so it is not being struck at all"
              : "whichever of the lowest pair is odd is not being struck at all"}. `
          + `Move the strike off centre or the sound will not show the claim.`
        : `The bars below the plot are how hard this strike hits the lowest mode; there is no strike `
          + `point that serves both branches (near the waist shows the bender, in a bout shows the `
          + `twist), so the compromise is reported rather than hidden.`);
}

function drawRadBodySweep() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padB = 17, top = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  const sw = sp && sp.sweep;
  if (!sw) { out.textContent = "no radiation sweep"; return; }
  const plotW = W - padL - 10, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  // K = 0 severs the bridge, so nothing ever reaches the body and every point would censor. The
  // sweep is SKIPPED rather than run to draw a row of nulls — labelled, never failed.
  if (sw.skipped) {
    g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
    g.fillText("no bridge coupling (K = 0) — nothing reaches the body,", padL + 10, top + 60);
    g.fillText("so nothing radiates and there is no drain to time.", padL + 10, top + 76);
    out.textContent =
      "sweep skipped: " + sw.note + ". Raise the bridge stiffness to couple the string to the "
      + "body — at K = 0 the string is a bare fixed/free string and the air never sees it.";
    return;
  }

  const rs = sw.r, ts = sw.t50_ms;
  const pts = [];
  for (let i = 0; i < rs.length; i++) if (ts[i] != null) pts.push([rs[i], ts[i]]);
  if (!pts.length) { out.textContent = "every sweep point censored — no drain inside the cap"; return; }
  const rmin = rs[0], rmax = rs[rs.length - 1];
  const tlo = Math.min(...pts.map((p) => p[1])) * 0.8;
  const thi = Math.max(...pts.map((p) => p[1])) * 1.25;
  const lx = (r) => padL + (Math.log(r / rmin) / Math.log(rmax / rmin)) * plotW;
  const ly = (t) => top + plotH - (Math.log(t / tlo) / Math.log(thi / tlo)) * plotH;

  // decade gridlines + the log-y ticks, so "3× slower" is readable off the picture
  g.strokeStyle = "rgba(139,152,168,.15)"; g.setLineDash([2, 3]);
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  [1, 10, 100].forEach((r) => {
    if (r < rmin || r > rmax) return;
    g.beginPath(); g.moveTo(lx(r), top); g.lineTo(lx(r), top + plotH); g.stroke();
    g.fillText(String(r), lx(r) - 4, H - 5);
  });
  [10, 30, 100, 300, 1000].forEach((t) => {
    if (t < tlo || t > thi) return;
    g.beginPath(); g.moveTo(padL, ly(t)); g.lineTo(padL + plotW, ly(t)); g.stroke();
    g.fillText(String(t), 4, ly(t) + 3);
  });
  g.setLineDash([]);
  // Units sit where nothing else does: the x unit AFTER the last decade label (a centred axis title
  // lands exactly on the "100" tick), and the y unit inside the plot's empty top-left corner (a
  // rotated axis title lands on the "300" tick). Both collisions were real in the first render.
  g.fillText("Pa·s/m³", W - 46, H - 5);
  g.fillText("t₅₀ ms", padL + 4, top + 9);

  // the basin: where the drain is within 25 % of its fastest — a BAND, because the minimum is broad
  // and pointing at one R would over-claim the resolution of a threshold-crossing measurement.
  if (sw.basin) {
    g.fillStyle = "rgba(95,227,192,.10)";
    g.fillRect(lx(sw.basin[0]), top, lx(sw.basin[1]) - lx(sw.basin[0]), plotH);
  }
  // the physical value: the free-space monopole R_a at the first body mode (the shipped default).
  if (sp.r_phys_f1 >= rmin && sp.r_phys_f1 <= rmax) {
    g.strokeStyle = "rgba(255,143,76,.55)"; g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(lx(sp.r_phys_f1), top); g.lineTo(lx(sp.r_phys_f1), top + plotH);
    g.stroke(); g.setLineDash([]);
    g.fillStyle = "rgba(255,143,76,.8)"; g.fillText("R_a(f₁)", lx(sp.r_phys_f1) - 20, top + 10);
  }

  g.strokeStyle = "#5fe3c0"; g.lineWidth = 2; g.beginPath();
  pts.forEach(([r, t], i) => { const X = lx(r), Y = ly(t); if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y); });
  g.stroke();
  g.fillStyle = "#5fe3c0";
  pts.forEach(([r, t]) => g.fillRect(lx(r) - 1.5, ly(t) - 1.5, 3, 3));

  // the minimum, and the operating point measured the SAME way (so it sits on the curve)
  if (sw.best_r != null) {
    g.strokeStyle = "#ffd166"; g.lineWidth = 1.5;
    g.beginPath(); g.arc(lx(sw.best_r), ly(sw.best_t50_ms), 5, 0, 2 * Math.PI); g.stroke();
  }
  if (sw.r_now > 0 && sw.t50_now_ms != null) {
    const X = Math.max(padL + 2, Math.min(padL + plotW - 2, lx(sw.r_now)));
    g.fillStyle = "#4cc2ff";
    g.beginPath(); g.arc(X, ly(sw.t50_now_ms), 4, 0, 2 * Math.PI); g.fill();
    g.fillStyle = "#4cc2ff"; g.font = "9px ui-monospace, monospace";
    g.fillText("you", X - 8, ly(sw.t50_now_ms) - 7);
  } else if (sw.r_now === 0) {
    // R = 0 has no place on a log axis and no t₅₀ at all (nothing radiates, ever). Say so on the
    // left edge rather than clamping it onto the curve, which would invent a drain that never runs.
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText("R = 0: off-axis, never drains", padL + 6, top + plotH - 6);
  }

  const modes = sp.body_modes || [], rp = sp.r_phys || [];
  const now = sw.t50_now_ms == null
    ? (sw.r_now === 0 ? "R = 0 — the air is decoupled, nothing radiates"
                      : `t₅₀ > ${sw.cap_ms} ms (censored: slower than the sweep cap)`)
    : `t₅₀ = ${sw.t50_now_ms.toFixed(0)} ms at R = ${sw.r_now}`;
  out.textContent =
    `${now}   ·   fastest ${sw.best_t50_ms == null ? "—" : sw.best_t50_ms.toFixed(0) + " ms"} at `
    + `R ≈ ${sw.best_r} (basin ${sw.basin ? sw.basin[0] + "–" + sw.basin[1] : "—"})\n`
    + `MORE air is not more sound: past the basin the load chokes the body it drains `
    + `(U = U_free/(1+RG) ⇒ P = R·U² → 0), so t₅₀ RISES again. σ_rad/ω₁ = ${sp.sigma_ratio} here.\n`
    + `R is CONSTANT in frequency; the true monopole R_a ∝ ω² spans ${rp[0]}–${rp[rp.length - 1]} `
    + `over the body modes (${modes.join(", ")} Hz), so one R cannot fit all four — `
    + (sw.r_now > 0 ? `this one is exact at ${sp.f_match} Hz` : "and R = 0 matches none of them")
    + `. Reference curve: N = ${sw.sweep_n}, σ_body = 0, ${sw.steps} steps.`;
}

// ── airload: the per-mode decay rate, and the flat line a constant R is stuck with ───────────
// The batch's claim, drawn. Re Z_a climbs with frequency below the corner, so α_i = a²ReZ(ω_i)/2m
// climbs with it: high partials radiate better and die first. Three things share the axes —
//   * the MEASURED α, one mode at a time (body alone, no string: with a shared radiation weight a
//     multi-mode body's modes are coupled through the net volume velocity and there is no per-mode
//     rate to report at all);
//   * the closed form `loaded_mode`, as an OVERLAY with a stated validity — it is a weak-loading
//     result whose residual is second order in α/ω, and the readout prints the measured
//     coefficient rather than pretending the two agree everywhere;
//   * batch 15's constant-R load matched at the fundamental, which needs no measurement: its α is
//     a constant and its pitch shift is exactly zero, both closed form.
// Log-log, because the claim spans two decades in α over four octaves in f and a linear axis would
// show one point and a corner. The pitch drop rides the same panel as a second trace on its own
// right-hand scale — it is the OTHER half of the same impedance, and splitting it into a third
// card would separate the two things a constant R fails at.
function drawAirLoadSweep() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padR = 30, padB = 17, top = 12;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  const sw = sp && sp.sweep;
  if (!sw) { out.textContent = "no air-load sweep"; return; }
  const plotW = W - padL - padR, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  // R = 0 severs the air entirely: nothing radiates, so every point would run its full length to
  // report a rate of zero. SKIPPED and labelled, never a row of nulls (radbody's K = 0 precedent).
  if (sw.skipped) {
    g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
    g.fillText("R = 0 — the air is decoupled from the body,", padL + 10, top + 60);
    g.fillText("so no mode radiates and there is no rate to measure.", padL + 10, top + 76);
    out.textContent =
      "sweep skipped: " + sw.note + ". Raise the radiation resistance to couple the air — at "
      + "R = 0 the body is a bare ModalBody and the load is a no-op, bit-for-bit.";
    return;
  }

  const fs = sw.f, al = sw.alpha, ao = sw.alpha_oracle, dm = sw.df_meas;
  const pts = [];
  for (let i = 0; i < fs.length; i++) if (al[i] != null) pts.push([fs[i], al[i], i]);
  if (!pts.length) {
    g.fillStyle = "#8b98a8"; g.font = "11px ui-monospace, monospace";
    g.fillText("every mode is past critical damping at this load —", padL + 10, top + 60);
    g.fillText("nothing oscillates, so there is no decay rate to fit.", padL + 10, top + 76);
    out.textContent =
      `all ${fs.length} points CENSORED: with the reactance removed (corner = 0) at R = ${sw.r_flat}`
      + " the load is far past critical damping, so no mode rings and no α exists. Labelled, not"
      + " guessed — lower the resistance or raise the corner.";
    return;
  }
  const fmin = fs[0], fmax = fs[fs.length - 1];
  const alo = Math.min(sw.alpha_flat, ...pts.map((p) => p[1])) * 0.6;
  const ahi = Math.max(sw.alpha_flat, ...pts.map((p) => p[1])) * 1.6;
  const lx = (f) => padL + (Math.log(f / fmin) / Math.log(fmax / fmin)) * plotW;
  const ly = (a) => top + plotH - (Math.log(a / alo) / Math.log(ahi / alo)) * plotH;

  // octave gridlines on x, decade gridlines on y — "×10 per octave" has to be readable off the
  // picture, not only off the readout.
  g.strokeStyle = "rgba(139,152,168,.15)"; g.setLineDash([2, 3]);
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  [110, 220, 440, 880, 1760].forEach((f) => {
    if (f < fmin || f > fmax) return;
    g.beginPath(); g.moveTo(lx(f), top); g.lineTo(lx(f), top + plotH); g.stroke();
    g.fillText(String(f), lx(f) - 9, H - 5);
  });
  [1, 10, 100, 1000].forEach((a) => {
    if (a < alo || a > ahi) return;
    g.beginPath(); g.moveTo(padL, ly(a)); g.lineTo(padL + plotW, ly(a)); g.stroke();
    g.fillText(String(a), 4, ly(a) + 3);
  });
  g.setLineDash([]);
  // Units in the empty corners, radbody's collision lesson — with one correction that only the
  // rendered page showed: "Hz" after the last octave label OVERLAPS it, because the last tick is
  // 1760 and its label is centred on the axis end. The bottom-LEFT gutter under padL is the one
  // spot on this panel nothing else uses.
  g.fillText("Hz", 4, H - 5);
  g.fillText("α s⁻¹", padL + 4, top + 9);

  // the corner: where the air stops being a mass and becomes a resistance. Everything LEFT of it
  // is where Re Z_a climbs, which is the entire reason the measured curve has a slope at all.
  if (sp.corner > fmin && sp.corner < fmax) {
    g.strokeStyle = "rgba(255,123,172,.5)"; g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(lx(sp.corner), top); g.lineTo(lx(sp.corner), top + plotH); g.stroke();
    g.setLineDash([]);
    g.fillStyle = "rgba(255,123,172,.85)"; g.fillText("corner", lx(sp.corner) - 18, top + 9);
  }
  // the body's own four modes, so the sweep's frequency axis is anchored to the rig it describes
  (sp.body_modes || []).forEach((f) => {
    if (f < fmin || f > fmax) return;
    g.strokeStyle = "rgba(255,143,76,.22)";
    g.beginPath(); g.moveTo(lx(f), top + plotH - 5); g.lineTo(lx(f), top + plotH); g.stroke();
  });

  // batch 15's load, matched at the fundamental: ONE rate for every mode, and it is a straight
  // horizontal line by construction, not a fit. This is the negative control, drawn.
  if (sw.alpha_flat > alo && sw.alpha_flat < ahi) {
    g.strokeStyle = "#8b98a8"; g.lineWidth = 1.4; g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(padL, ly(sw.alpha_flat)); g.lineTo(padL + plotW, ly(sw.alpha_flat));
    g.stroke(); g.setLineDash([]);
    g.fillStyle = "#8b98a8"; g.fillText("constant R", padL + plotW - 60, ly(sw.alpha_flat) - 4);
  }
  // the closed form, UNDER the measurement and thinner: it is the overlay, not the result.
  g.strokeStyle = "rgba(255,209,102,.75)"; g.lineWidth = 1.4; g.beginPath();
  let started = false;
  for (let i = 0; i < fs.length; i++) {
    if (ao[i] == null) continue;
    const X = lx(fs[i]), Y = ly(ao[i]);
    if (!started) { g.moveTo(X, Y); started = true; } else g.lineTo(X, Y);
  }
  if (started) g.stroke();
  // the measurement
  g.strokeStyle = "#5fe3c0"; g.lineWidth = 2; g.beginPath();
  pts.forEach(([f, a], i) => { const X = lx(f), Y = ly(a); if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y); });
  g.stroke();
  g.fillStyle = "#5fe3c0";
  pts.forEach(([f, a]) => g.fillRect(lx(f) - 1.5, ly(a) - 1.5, 3, 3));

  // The pitch drop on its own right-hand scale — the OTHER half of Z_a, and the half a constant R
  // cannot attempt at all (Im Z ≡ 0 → exactly zero shift, so there is no second control to draw).
  const dfv = dm.filter((x) => x != null);
  if (dfv.length) {
    const dlo = Math.min(0, ...dfv) * 1.15, dhi = 0.02;
    const dy = (v) => top + plotH - ((v - dlo) / (dhi - dlo)) * plotH;
    g.strokeStyle = "#4cc2ff"; g.lineWidth = 1.6; g.setLineDash([3, 2]); g.beginPath();
    let st2 = false;
    for (let i = 0; i < fs.length; i++) {
      if (dm[i] == null) continue;
      const X = lx(fs[i]), Y = dy(dm[i]);
      if (!st2) { g.moveTo(X, Y); st2 = true; } else g.lineTo(X, Y);
    }
    g.stroke(); g.setLineDash([]);
    // The right-hand scale carries NUMBERS only. An axis title here lands on the corner marker's
    // label at the top of the plot, and the legend already names the trace — so the unit rides the
    // legend entry instead of being written twice.
    g.fillStyle = "#4cc2ff"; g.font = "9px ui-monospace, monospace";
    g.fillText(dlo.toFixed(0), W - padR + 2, dy(dlo) - 2);
    g.fillText("0", W - padR + 2, dy(0) + 8);
  }

  g.font = "10px ui-monospace, monospace";
  const legend = [["measured α", "#5fe3c0"], ["closed form", "#ffd166"], ["Δf %", "#4cc2ff"]];
  legend.forEach(([label, colour], i) => {
    g.fillStyle = colour; g.fillRect(padL + 4 + i * 74, top - 8, 8, 3);
    g.fillText(label, padL + 15 + i * 74, top - 4);
  });

  const df0 = dm.find((x) => x != null);
  const coef = sw.resid_coef;
  const censored = sw.n_censored
    ? ` ${sw.n_censored} point${sw.n_censored > 1 ? "s" : ""} CENSORED (past critical damping — no `
      + `rate exists, so none is drawn).`
    : "";
  const trunc = sw.truncated ? " Sweep TRUNCATED at the work budget; the tail is labelled, not"
    + " dropped." : "";
  out.textContent =
    `α spans ${sw.span}× over ${fs[0].toFixed(0)}–${fs[fs.length - 1].toFixed(0)} Hz, while batch `
    + `15's constant R — matched to this load at the first body mode (R = ${sw.r_flat} Pa·s/m³) — `
    + `sits flat at ${sw.alpha_flat} s⁻¹ and under-damps the top by ${sw.flat_ratio_top}×. `
    + `High partials radiate better and die first; one number cannot do that.\n`
    + (df0 != null
      ? `The air is also a MASS: the fundamental goes ${Math.abs(df0).toFixed(2)}% FLAT `
        + `(~${Math.round(Math.abs(df0) * 17.31)} cents), measured against the scheme's own `
        + `unloaded frequency — a constant R shifts it by exactly zero, because a real resistance `
        + `has no reactance. `
      : "")
    + `\nThe closed form is a WEAK-loading result: its residual is second order in α/ω`
    + (coef ? `, and measured here that coefficient is ${coef[0]}–${coef[1]} across the sweep — so `
      + `the disagreement at the top is the formula's own stated order, not a scheme error. `
      : ". ")
    + `${sw.n_weak}/${fs.length} points sit inside α/ω ≤ ${sw.weak_max}. `
    + `Curve pinned at ${(sw.fs / 1000).toFixed(0)} kHz (NOT the render's rate: at the render's own `
    + `rate the leapfrog's warping would outweigh the shift it is measuring).${censored}${trunc}`;
}

// ── body: the radiated-pressure spectrum ─────────────────────────────────────────────────────
// The far-field |Q″(f)| (a monopole radiates ∝ volume ACCELERATION), normalised to its band max —
// the SHAPE reads here, the level story is the 1/r readout. Faint dashed markers sit at the body's
// modal freqs: every neighbouring partial is BOOSTED but there are NO clean formants — the coupled
// system splits into doublets straddling each mode (avoided crossing), the honest reason. The
// partials are peak-picked by the backend; NOTHING imposes a 100·n ladder (the string is fixed/free
// and the coupled spectrum is hybridised — an overlaid ladder would read backwards, the batch-8
// off-grid lesson). ω² consistency is a near-tautology sanity number, NOT a radiation oracle.
function drawBodySpectrum(sp) {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 30, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  if (!sp || !sp.f || !sp.f.length) { out.textContent = "no radiated spectrum"; return; }
  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, y0 = top + plotH;
  const fmax = sp.f_max || (sp.f[sp.f.length - 1] || 1);
  const fx = (f) => x0 + (f / fmax) * plotW;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);
  // body modal freqs — faint dashed, SHOWN not scored (the boost + doublet split is the story).
  g.strokeStyle = "rgba(255,143,76,.45)"; g.lineWidth = 1; g.setLineDash([3, 3]);
  (sp.body_modes || []).forEach((f) => {
    if (f == null || f > fmax) return;
    g.beginPath(); g.moveTo(fx(f), top); g.lineTo(fx(f), y0); g.stroke();
  });
  g.setLineDash([]);

  // the radiated magnitude (normalised 0..1)
  g.strokeStyle = "#5ad17a"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i < sp.f.length; i++) {
    const m = sp.mag[i] == null ? 0 : sp.mag[i];
    const x = fx(sp.f[i]), y = y0 - m * (plotH - 4);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("|Q″(f)|", 3, top + 10);
  g.fillText(`${Math.round(fmax)} Hz`, W - 58, H - 4);
  const isPB = sp.kind === "platebody";
  g.fillStyle = "rgba(255,143,76,.9)";
  g.fillText(isPB ? "│ plate modes" : "│ body modes", padL + 6, top + 10);

  // The terminus glide + the two honest read-outs (ω² sanity, 1/r shape-invariance). For the plate
  // body the glide is the OPPOSITE story per boundary (measured, matched to the core diagnostic):
  // the pinned soundboard lands NEAR c/2L, the FREE cymbal OVERSHOOTS it (a reactive mass-spring).
  const tf = sp.terminus_f1, o2 = sp.omega2_consistency;
  const modeWord = isPB ? "plate" : "body";
  let terminusStory;
  if (isPB) {
    // The present-tense STATE is derived from the measured value (it is strongly K-dependent: free
    // reads ~60 at K=200, ~96 at K=1000, ~117 only at K≳3000) — never hardcoded per boundary, or a
    // low-K panel would claim "OVERSHOOTS 100" while SHOWING 60. The boundary supplies only the
    // MECHANISM (a tendency true at any K): the free plate overshoots at stiff K, the soundboard
    // lands near. The number and the words can never contradict (the duration-flip lesson, one dim over).
    const clamp = sp.f1_clamped, freeF = sp.f1_free;
    const mech = sp.boundary === "free"
      ? "the floating plate loads the end as a reactive mass-spring → overshoots c/2L at stiff K"
      : "the pinned soundboard is a near-rigid termination → lands near c/2L at stiff K";
    let state;
    if (tf == null) state = `terminus between free c/4L = ${freeF} and clamped c/2L = ${clamp} Hz`;
    else if (tf > clamp * 1.03) state = `OVERSHOOTS clamped c/2L = ${clamp} Hz`;
    else if (Math.abs(tf - clamp) <= clamp * 0.06) state = `lands NEAR clamped c/2L = ${clamp} Hz`;
    else state = `climbing from free c/4L = ${freeF} toward clamped c/2L = ${clamp} Hz as K stiffens`;
    terminusStory = `— ${state} (${mech})`;
  } else {
    terminusStory =
      `— glides free c/4L = ${sp.f1_free} toward clamped c/2L = ${sp.f1_clamped} Hz as the bridge ` +
      `stiffens (asymptotes below ${sp.f1_clamped}: the guard caps K and the body is finite-mass)`;
  }
  const boostStory = isPB
    ? `boosted near the plate modes [${(sp.body_modes || []).map((f) => Math.round(f)).join(", ")}] `
      + `Hz — shown, not scored (off-modal, no clean formants)`
    : `boosted near the body modes [${(sp.body_modes || []).map((f) => Math.round(f)).join(", ")}] `
      + `Hz — doublets, NOT formants (avoided crossing)`;
  out.textContent =
    `terminus f₁ = ${tf == null ? "—" : tf.toFixed(1)} Hz ${terminusStory}\n` +
    `${boostStory}  ·  monopole ω² law = ${o2 == null ? "—" : o2.toFixed(2)} ` +
    `(sanity vs ${modeWord} volume displacement, not an oracle)\n` +
    `1/r: at r = ${sp.distance} m, gain·r = ${sp.gain_times_r} (const) → distance changes LEVEL + ` +
    `latency (${sp.latency_ms} ms) only, never this shape`;
}

// von Kármán: the marker lines are the LINEAR (w→0) modes; the real peaks sit ABOVE them by the
// amplitude hardening. So this reads the gap as a *hardening shift*, never a cents error. On the
// free cymbal the fundamental is a mode wash (no clean f0) — report the cascade, not a percentage.
function drawVkSpectrum() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 26, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no spectrum"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, y0 = top + plotH;
  const fmax = sp.fmax || (sp.freq[sp.freq.length - 1] || 1);
  const fx = (f) => x0 + (f / fmax) * plotW;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);
  // With the nonlinearity OFF this is a simply-supported Kirchhoff plate again and has a horizon;
  // with it on the payload refuses, and this call then draws nothing. Same function, both arms.
  const horizonNote = drawHorizonOnFreqAxis(g, fx, fmax, x0, x0 + plotW, top, y0);

  // linear (w→0) eigenmode markers — the peaks harden ABOVE these, so they are a reference floor
  g.strokeStyle = "rgba(139,152,168,.5)"; g.lineWidth = 1; g.setLineDash([3, 3]);
  (sp.modes_linear || []).forEach((f) => {
    if (f == null || f > fmax) return;
    g.beginPath(); g.moveTo(fx(f), top); g.lineTo(fx(f), y0); g.stroke();
  });
  g.setLineDash([]);
  // the detected hardened fundamental (supported gong only)
  if (sp.f0_detected != null && sp.f0_detected <= fmax) {
    g.strokeStyle = "#ffcf5c"; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(fx(sp.f0_detected), top); g.lineTo(fx(sp.f0_detected), y0); g.stroke();
  }

  // FFT magnitude (normalized 0..1)
  g.strokeStyle = "#5ad17a"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i < sp.freq.length; i++) {
    const m = sp.mag[i] == null ? 0 : sp.mag[i];
    const x = fx(sp.freq[i]), y = y0 - m * (plotH - 4);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("|X(f)|", 3, top + 10);
  g.fillText(`${Math.round(fmax)} Hz`, W - 54, H - 4);

  const tail = horizonNote ? `\n${horizonNote}` : "";
  if (sp.shift_pct != null) {
    out.textContent =
      `linear f₁ = ${sp.f1_linear.toFixed(1)} Hz (grey)   ·   hardened f₀ = `
      + `${sp.f0_detected.toFixed(1)} Hz (yellow)\n`
      + `amplitude hardening: ${sp.shift_pct >= 0 ? "+" : ""}${sp.shift_pct.toFixed(1)}% — the peak `
      + `rides ABOVE the linear mode (not a cents error)` + tail;
  } else {
    out.textContent =
      `linear modes (grey) at ${sp.f1_linear.toFixed(1)} Hz and up\n`
      + `free-edge crash: a multi-mode wash — no single hardened fundamental to report` + tail;
  }
}

// Tension-modulated string: the headline is the *amplitude shift* ω(A) − ω(A→0), not an absolute
// frequency — a measured ω(A) carries the θ-scheme's linear dispersion error and so does ω(A→0), so
// their difference cancels it and isolates the nonlinear physics. Both come from a short LOSSLESS
// pair of runs, never from the (deliberately lossy, deliberately gliding) audio pickup.
function drawTensionSpectrum() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 26, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no spectrum"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, y0 = top + plotH;
  const fmax = sp.fmax || 1;
  const fx = (f) => x0 + (f / fmax) * plotW;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);

  // linear mode-1 reference (grey): the peak rides ABOVE it by the hardening
  g.strokeStyle = "rgba(139,152,168,.6)"; g.lineWidth = 1; g.setLineDash([3, 3]);
  if (sp.f_linear <= fmax) {
    g.beginPath(); g.moveTo(fx(sp.f_linear), top); g.lineTo(fx(sp.f_linear), y0); g.stroke();
  }
  g.setLineDash([]);
  if (sp.f_hardened != null && sp.f_hardened <= fmax) {
    g.strokeStyle = "#ffcf5c"; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(fx(sp.f_hardened), top); g.lineTo(fx(sp.f_hardened), y0); g.stroke();
  }

  g.strokeStyle = "#5ad17a"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i < sp.freq.length; i++) {
    const m = sp.mag[i] == null ? 0 : sp.mag[i];
    const x = fx(sp.freq[i]), y = y0 - m * (plotH - 4);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("|X(f)|", 3, top + 10);
  g.fillText(`${Math.round(fmax)} Hz`, W - 54, H - 4);

  const dt = `ΔT/T₀ = ${sp.dT_over_T.toFixed(2)}`;
  if (sp.shift_measured == null) {
    // The mode broke up (parametric instability): the Duffing reduction no longer describes the
    // motion, so report nothing rather than a lying number.
    out.textContent =
      `linear f₁ = ${sp.f_linear.toFixed(2)} Hz (grey)   ·   ${dt}\n`
      + `mode broke up (off-mode ${sp.purity.off_mode.toExponential(1)}) — shift N/A`;
    return;
  }
  const err = sp.shift_rel_error == null ? "" :
    `   ·   error ${(sp.shift_rel_error * 100).toFixed(2)}%`;
  out.textContent =
    `linear f₁ ${sp.f_linear.toFixed(2)} Hz (grey)  →  hardened ${sp.f_hardened.toFixed(2)} Hz `
    + `(yellow)   ·   ${dt}\n`
    + `shift ${sp.shift_measured.toFixed(2)} Hz vs exact Duffing ${sp.shift_oracle.toFixed(2)} Hz`
    + `${err}   ·   ${sp.shift_cents == null ? "" : `+${sp.shift_cents.toFixed(0)} cents`}`;
}

// Bowed string: the bow-point relative velocity over ~3 settled periods. Helmholtz motion is a
// two-state cycle — the string STICKS to the bow (v_rel ≈ 0, inside the shaded band) for 1−β of
// the period, then SLIPS back once, for a fraction β. The oracle is that slip fraction == β, with
// the bow-position slider sitting directly on its free parameter.
//
// It is scored ONLY when the motion really is one-slip-per-period. Outside Schelleng's force
// window (which narrows as the bow moves off the bridge) the note crushes or goes raucous and the
// match legitimately breaks — that is real physics faithfully reproduced, not a solver failure, so
// the panel labels it and scores nothing rather than painting a red FAIL on a correct run.
function drawStickSlip() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 26, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no stick-slip trace"; return; }

  const v = sp.v_rel.map((x) => (x == null ? 0 : x));
  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, yMid = top + plotH / 2;
  const vmax = Math.max(1e-12, ...v.map(Math.abs)) * 1.1;
  const vy = (val) => yMid - (val / vmax) * (plotH / 2);

  // the stick band: |v_rel| < half the bow speed, the detector's own threshold
  g.fillStyle = "rgba(90,209,122,.10)";
  g.fillRect(x0, vy(sp.stick_threshold), plotW, vy(-sp.stick_threshold) - vy(sp.stick_threshold));
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);
  g.strokeStyle = "rgba(139,152,168,.5)"; g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(x0, vy(0)); g.lineTo(x0 + plotW, vy(0)); g.stroke();
  g.setLineDash([]);

  g.strokeStyle = "#e0b050"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i < v.length; i++) {
    const x = x0 + (i / Math.max(1, v.length - 1)) * plotW;
    if (i === 0) g.moveTo(x, vy(v[i])); else g.lineTo(x, vy(v[i]));
  }
  g.stroke();
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("v_rel", 4, top + 10);
  g.fillText("stick band", x0 + 4, vy(0) - 3);

  if (!sp.helmholtz) {
    out.textContent =
      `${sp.slips_per_period.toFixed(1)} slips/period — outside the Helmholtz window (clean `
      + `bowing is 1)\nreal physics, not a solver failure: Schelleng's force window narrows off `
      + `the bridge — slip = β not scored`;
    return;
  }
  const ok = sp.slip_matches_beta;
  const pitch = sp.pitch_cents == null ? "" :
    `   ·   pitch ${sp.f_detected.toFixed(1)} Hz = f₁ ${sp.f1.toFixed(0)} Hz `
    + `${sp.pitch_cents >= 0 ? "+" : ""}${sp.pitch_cents.toFixed(0)} c`;
  out.textContent =
    `Helmholtz: ${sp.slips_per_period.toFixed(2)} slips/period ✓${pitch}\n`
    + `slip fraction ${sp.slip_fraction.toFixed(3)} vs β = ${sp.beta.toFixed(3)}  (Δ `
    + `${sp.slip_error >= 0 ? "+" : ""}${sp.slip_error.toFixed(3)}, tol ${sp.slip_tol})  →  `
    + `${ok ? "PASS ✓" : "FAIL ✗"}`;
}

// ── mallet: the contact episode ──────────────────────────────────────────────────────────────
// The mallet's headline, not a tone spectrum. Two curves over the (auto-zoomed) contact window:
// the mallet velocity — which crosses zero and comes out POSITIVE, the visible signature of a
// bounce — over a signed centred axis, and the felt force as a filled pulse underneath (its own
// scale, since force ≥ 0). A dashed line marks separation. The readout carries the physics the
// picture can't: restitution ≈ 1 and the head keeping ~0.05 % — a point mass is an inefficient
// membrane exciter (the local reactive dimple returns almost all the energy to the mallet).
function drawMallet(sp) {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 26, padB = 16, top = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  if (!sp || !sp.vel) { out.textContent = "no contact trace"; return; }

  const vel = sp.vel.map((x) => (x == null ? 0 : x));
  const force = sp.force.map((x) => (x == null ? 0 : x));
  const t = sp.t.map((x) => (x == null ? 0 : x));
  const plotW = W - padL - 8, plotH = H - padB - top;
  const x0 = padL, yMid = top + plotH / 2;
  const tmax = t[t.length - 1] || 1;
  const vmax = Math.max(1e-9, ...vel.map(Math.abs)) * 1.1;
  const fmax = Math.max(1e-9, ...force);
  const tx = (i) => x0 + (t[i] / tmax) * plotW;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, top, plotW, plotH);
  // zero-velocity line: crossing it upward IS the bounce.
  g.strokeStyle = "rgba(139,152,168,.5)"; g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(x0, yMid); g.lineTo(x0 + plotW, yMid); g.stroke();
  g.setLineDash([]);

  // felt force as a filled pulse from the baseline (its own scale, drawn first/underneath).
  g.fillStyle = "rgba(224,176,80,.18)"; g.beginPath(); g.moveTo(x0, top + plotH);
  for (let i = 0; i < force.length; i++) g.lineTo(tx(i), top + plotH - (force[i] / fmax) * plotH);
  g.lineTo(x0 + plotW, top + plotH); g.closePath(); g.fill();

  // separation marker.
  if (sp.separated && sp.contact_ms != null) {
    const xs = x0 + (sp.contact_ms / 1e3 / tmax) * plotW;
    g.strokeStyle = "rgba(255,95,109,.6)"; g.lineWidth = 1; g.setLineDash([2, 3]);
    g.beginPath(); g.moveTo(xs, top); g.lineTo(xs, top + plotH); g.stroke(); g.setLineDash([]);
  }

  // velocity trace on the signed axis.
  g.strokeStyle = "#4cc2ff"; g.lineWidth = 1.8; g.beginPath();
  for (let i = 0; i < vel.length; i++) {
    const y = yMid - (vel[i] / vmax) * (plotH / 2);
    if (i === 0) g.moveTo(tx(i), y); else g.lineTo(tx(i), y);
  }
  g.stroke();

  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("mallet v", 4, top + 10);
  g.fillText("felt force", x0 + 4, top + plotH - 4);
  g.fillText(`${(tmax * 1e3).toFixed(0)} ms`, W - 40, H - 4);

  const dur = sp.separated ? `${sp.contact_ms.toFixed(1)} ms`
    : (sp.contact_ms == null && sp.restitution === 1 && sp.peak_force === 0
      ? "no contact" : "still in contact at window end");
  const note = sp.resolved ? "" :
    `\n⚠ felt under-resolved (~${sp.steps_per_contact.toFixed(0)} steps/contact < 8) — raise fs `
    + `(lower λ) or soften K; energy still conserves, the strike just aliases`;
  out.textContent =
    `restitution ${sp.restitution.toFixed(3)}  ·  contact ${dur}  ·  peak felt force `
    + `${sp.peak_force.toFixed(2)} N\n`
    + `head keeps ${sp.final_head_pct.toFixed(3)} % of the strike (peak ${sp.peak_head_pct.toFixed(0)} `
    + `% mid-contact) — a point mass barely rings a drum${note}`;
}

// ── geometric string: the whirl envelope (log-y) ─────────────────────────────────────────────
// A straight line on log axes IS the Mathieu instability — nothing else makes max|w| climb like
// that, and it is legible after ~2 e-foldings, long before the orbit visibly opens (at the
// affordable 0.06 s max|w|/max|u| has only reached ~0.08, which still reads as a line on equal
// axes). So this panel, not the orbit, is where the whirl is proven. What is plotted is the ENVELOPE
// (a sliding
// ~1-period max), never the raw max|w|: every node crosses zero twice a period, so the instantaneous
// value oscillates non-monotonically and the line underneath is lost in the spikes.
// One strip of the phantom panel: a dB spectrum over [f_lo, f_hi] with two marker families.
// dB, not linear: the four combination tones span orders of magnitude (the difference tone towers
// over 2f₁), and on a linear axis the weakest of them is a flat line on the floor.
function phantomStrip(g, sp, x0, y0, w, h, fLo, fHi, freq, mag, opts) {
  const fx = (f) => x0 + ((f - fLo) / Math.max(fHi - fLo, 1e-9)) * w;
  const DB_FLOOR = -70;
  const dy = (m) => {
    const db = 20 * Math.log10((m == null ? 0 : m) + 1e-12);
    return y0 + h - Math.max(0, (db - DB_FLOOR) / -DB_FLOOR) * (h - 3);
  };
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0, y0, w, h);

  // Where transverse partials ARE (shown, never scored — the discrete ladder). The phantoms land
  // in the GAPS between these; a longitudinal peak sitting ON one would mean the fields are coupled
  // linearly, which is the bug this excludes.
  g.strokeStyle = "rgba(255,110,110,.65)"; g.lineWidth = 1; g.setLineDash([3, 3]);
  (opts.partials || []).forEach((f) => {
    if (f == null || f < fLo || f > fHi) return;
    g.beginPath(); g.moveTo(fx(f), y0); g.lineTo(fx(f), y0 + h); g.stroke();
  });
  g.setLineDash([]);
  // Where the phantoms ARE: the quadratic combinations of the MEASURED partials.
  g.strokeStyle = "#5ad17a"; g.lineWidth = 1.2;
  (opts.combos || []).forEach((f) => {
    if (f == null || f < fLo || f > fHi) return;
    g.beginPath(); g.moveTo(fx(f), y0); g.lineTo(fx(f), y0 + h); g.stroke();
  });

  g.strokeStyle = "#cdd6e2"; g.lineWidth = 1; g.beginPath();
  let started = false;
  for (let i = 0; i < freq.length; i++) {
    if (freq[i] < fLo || freq[i] > fHi) continue;
    const x = fx(freq[i]), y = dy(mag[i]);
    if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
  }
  g.stroke();

  // Labels go over a knocked-out background: the trace's peaks reach the top of the strip, and
  // plain text there is unreadable (the first cut was drawn straight through by the spectrum).
  g.font = "9px ui-monospace, monospace";
  if (opts.label) {
    const tw = g.measureText(opts.label).width;
    g.fillStyle = "rgba(16,20,28,.82)";
    g.fillRect(x0 + 2, y0 + 1, tw + 5, 11);
    g.fillStyle = "#8b98a8";
    g.fillText(opts.label, x0 + 4, y0 + 9);
  }
  const hz = `${Math.round(fHi)} Hz`;
  g.fillStyle = "rgba(16,20,28,.82)";
  g.fillRect(x0 + w - g.measureText(hz).width - 6, y0 + h - 11, g.measureText(hz).width + 5, 10);
  g.fillStyle = "#8b98a8";
  g.fillText(hz, x0 + w - g.measureText(hz).width - 4, y0 + h - 3);
  return fx;
}

// The phantom panel — model #9's first refusal, discharged. TWO strips, and that is not decoration:
// the claim has two halves and no single axis carries both. Wide (0 → 4.8 f₁) shows the four
// combination tones, which is the mechanism; but there the 4.6 Hz defect is ~4 px, so the half that
// says "and NOT on a partial" renders as its own opposite — exactly the trap the diagnose figure hit
// on a 2 kHz axis. The zoom strip frames the f₁ / (f₂−f₁) pair where 4.6 Hz is ~31 px and the two
// lines are plainly separate.
function drawPhantom() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 6, gap = 8;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp || !sp.wide_freq || !sp.wide_freq.length) { out.textContent = "no bridge spectrum"; return; }

  const combos = Object.values(sp.combos);
  const stripH = (H - gap - 4) / 2, plotW = W - padL - 8;
  phantomStrip(g, sp, padL, 2, plotW, stripH, sp.band[0], sp.band[1], sp.wide_freq, sp.wide_mag,
               { partials: sp.ladder, combos, label: "bridge force EA·v_x(0)" });
  const fx = phantomStrip(g, sp, padL, 2 + stripH + gap, plotW, stripH, sp.zoom[0], sp.zoom[1],
                          sp.zoom_freq, sp.zoom_mag,
                          { partials: [sp.f1], combos: [sp.combos["f2-f1"]],
                            label: "zoom: f₂−f₁ vs f₁" });

  // The defect, drawn: a bracket between the partial and the phantom that is supposed to miss it.
  if (sp.f1 >= sp.zoom[0] && sp.f1 <= sp.zoom[1]) {
    const yb = 2 + stripH + gap + stripH - 12;
    const xa = fx(sp.f1), xb = fx(sp.combos["f2-f1"]);
    g.strokeStyle = "#ffcf5c"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(xa, yb); g.lineTo(xb, yb); g.stroke();
    g.fillStyle = "#ffcf5c"; g.font = "9px ui-monospace, monospace";
    g.fillText(`${Math.abs(sp.defect).toFixed(2)} Hz`, Math.min(xa, xb) + 3, yb - 3);
  }

  const err = sp.combo_err == null ? "—" : sp.combo_err.toFixed(3);
  const dom = sp.dominance == null ? "—" : sp.dominance.toFixed(1) + "×";
  const d1 = sp.displacements[0], d2 = sp.displacements[1];
  // The harness control, and it comes FIRST: on a linear string (EA = T₀ ⇒ a = 0) the phantom
  // channel does not exist at all and the bridge force is bit-exactly zero. That is a result, not a
  // failure — and checking it before `resolved` is what stops an empty spectrum reading as a claim.
  if (sp.linear) {
    out.textContent =
      `EA = T₀ ⇒ a = 0 · the bridge force is ${sp.bridge_max === 0 ? "BIT-EXACTLY zero" : "zero"} — `
      + `there is no phantom channel to look in\n`
      + `the nonlinear excess a(r²v_x/2 + r⁴/8) vanishes outright, so the three fields decouple and `
      + `v, started at rest, never leaves it. The control that proves the readout is not `
      + `manufacturing its own result.`;
    return;
  }
  // Label, never FAIL (the bow's Schelleng window, the free cymbal's null): a too-harmonic string
  // genuinely has no phantom signature. Nothing is broken — there is just nothing to discriminate.
  if (sp.defect < sp.defect_min) {
    out.textContent =
      `not discriminating · defect f₂−2f₁ = ${sp.defect.toFixed(2)} Hz (need ≥ ${sp.defect_min}), `
      + `at κ = ${sp.kappa}, N = ${payload.frames.width - 1}\n`
      + `the phantoms have collapsed onto the partials: on a harmonic string f₂−f₁ = f₁ and 2f₁ = f₂ `
      + `EXACTLY, so there is no gap to land in. TWO knobs open it — κ is the microscope, but the `
      + `θ-scheme's own dispersion drags f₂ flat and eats the stiffness on a coarse grid `
      + `(at κ=8 the defect is +0.4 Hz at N=8 and +4.4 at N=32). Raise κ, or N, or both.`;
    return;
  }
  if (!sp.resolved) {
    out.textContent =
      `only ${sp.n_peaks} in-band peak${sp.n_peaks === 1 ? "" : "s"} detected — fewer than the 4 `
      + `quadratic combinations the claim is about, so nothing is scored here.`;
    return;
  }
  // The lobe caveat belongs here, not on the strip: the zoom's peak is ~40 Hz wide (a 0.1 s Hann
  // main lobe, 4/T) while the defect is ~4.6 Hz, so a reader who knows their DSP will immediately
  // ask how a 4.6 Hz gap is claimed inside one lobe. The answer is that peak POSITION is not
  // Rayleigh-limited — f₁ is absent from v, so the phantom has no neighbour to be resolved from,
  // and parabolic refinement locates it to ~0.04 Hz. Answering it unasked is the difference between
  // a panel that is trusted and one that is caught out.
  const lobe = Math.round(4 / (payload.meta.num_steps / payload.fs_sim));
  out.textContent =
    `the 4 strongest in-band peaks ARE the 4 quadratic combinations (max err ${err} Hz), `
    + `${dom} over the strongest non-combo\n`
    + `defect f₂−2f₁ = ${sp.defect.toFixed(2)} Hz · the difference tone misses f₁ by `
    + `${d1 == null ? "—" : d1.toFixed(2)} Hz and 2f₁ misses f₂ by ${d2 == null ? "—" : d2.toFixed(2)} `
    + `Hz — the same number, from both sides, with no oracle\n`
    + `(the zoom's peak is ~${lobe} Hz wide — a 0.1 s Hann lobe. Its POSITION is the claim, and `
    + `position is not resolution: f₁ is absent from v, so nothing neighbours the phantom to blur it.)`;
}

// ── jawari: the shimmer, as a spectral CONTRAST ──────────────────────────────────────────────
// Two late-window spectra on ONE shared vertical scale — the jawari's and the same string with the
// bridge dropped out of reach. Shared is the whole point: the claim is that the curved contact
// keeps re-injecting high partials, so it is the RELATIVE height of the two traces up the band
// that carries it. Normalizing each to its own peak would show two similar-looking curves and
// silently delete the result.
function drawJawari() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padB = 16, top = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp || !sp.spectra) { out.textContent = "no jawari spectra"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  const fMax = sp.spectra.f_max || 2000;
  const px = (f) => padL + (f / fMax) * plotW;
  // Log magnitude over 4 decades: the re-injected partials are 10⁻²–10⁻³ of the fundamental, which
  // on a linear axis is a flat line along the bottom for BOTH traces — the contrast would vanish
  // into the axis exactly where it lives.
  const floor = 1e-4;
  const py = (m) => {
    const v = Math.max(m || floor, floor);
    return top + plotH - ((Math.log10(v) - Math.log10(floor)) / 4) * plotH;
  };
  for (let d = 0; d >= -4; d--) {
    const y = py(Math.pow(10, d));
    g.strokeStyle = "rgba(139,152,168,.15)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText(`1e${d}`, 3, y + 3);
  }
  // f1 marker: the clean string collapses onto it, the jawari does not.
  if (sp.f1) {
    g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]);
    g.beginPath(); g.moveTo(px(sp.f1), top); g.lineTo(px(sp.f1), top + plotH); g.stroke();
    g.setLineDash([]);
  }

  const trace = (data, colour, wdt) => {
    if (!data || !data.f) return;
    g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
    let started = false;
    for (let i = 0; i < data.f.length; i++) {
      const X = px(data.f[i]), Y = py(data.mag[i]);
      if (!started) { g.moveTo(X, Y); started = true; } else g.lineTo(X, Y);
    }
    g.stroke();
  };
  trace(sp.spectra.clean, "#8b98a8", 1.5);
  trace(sp.spectra.jawari, "#ff8f4c", 2);

  g.font = "10px ui-monospace, monospace";
  g.fillStyle = "#ff8f4c"; g.fillText("jawari", padL + 6, top + 12);
  g.fillStyle = "#8b98a8"; g.fillText("clean string", padL + 6, top + 24);
  g.fillText(`${Math.round(fMax)} Hz`, W - 52, H - 5);

  const c = sp.centroid;
  const wrap = sp.wrap || {};
  // The elevation is the gate; the sustain ratio is printed but deliberately NOT gated — it wobbles
  // 0.9–1.3 with the decay rate and window placement, so a render could flip on nothing physical.
  const verdict = sp.shimmering
    ? `SHIMMER ✓  late brightness ${sp.elevation.toFixed(2)}× the clean string (gate ${sp.elevation_gate}×)`
    : sp.grazing
      ? `GRAZING — not a jawari at these settings (${sp.elevation.toFixed(2)}× < ${sp.elevation_gate}×)`
      : `weak — ${sp.elevation.toFixed(2)}× < ${sp.elevation_gate}×`;
  const geometry = sp.grazing
    ? `\ndownswing/depth = ${sp.ratio} < ${sp.ratio_floor}: the string only grazes the crest, so the `
      + `contact is a stiff POINT, not a wrap — raise amplitude or reduce depth. A legitimate `
      + `config, just not this timbre.`
    : `\ndownswing/depth = ${sp.ratio} (floor ~${sp.ratio_floor}) — the swing clears the curve, so `
      + `the string wraps rather than grazing`;
  out.textContent =
    `${verdict}\n`
    + `centroid late: jawari ${c.jawari_late} Hz vs clean ${c.clean_late} Hz  `
    + `(early ${c.jawari_early} / ${c.clean_early})\n`
    + `sustain jawari ${sp.sustain_ratio == null ? "—" : sp.sustain_ratio.toFixed(2)}× vs clean `
    + `${sp.clean_sustain_ratio == null ? "—" : sp.clean_sustain_ratio.toFixed(2)}× (late/early — reported, not gated)`
    + geometry
    + `\nwrap edge sweeps nodes ${wrap.min_node}–${wrap.max_node} of ${wrap.support}, std `
    + `${wrap.std}, in contact ${(wrap.duty * 100).toFixed(0)} % of the run — the suite's flat rail `
    + `at matched clearance pins at std ${wrap.flat_rail_std} (tests/collision_jawari.rs)`;
}

// ---- juari: the TUNING CURVE (the map) + the band spectrum (the mechanism) -------------------
// Left, the headline: late-window buzz elevation vs thread position, drawn as DISCRETE POINTS at
// node resolution (the point contact snaps to the grid — the quantization is honest content, not a
// rendering flaw), with the clean 1.0x and the jawari's flat, position-INDEPENDENT reference lines
// so the separator reads in one glance. The current thread sits on the curve; the sweet spot is
// marked. Right, the mechanism: the band spectrum at the selected position vs the clean string —
// what a point contact does that the jawari cannot, select WHICH partials buzz by position.
function drawJuari() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp || !sp.tuning) { out.textContent = "no juari tuning curve"; return; }

  const splitX = Math.round(W * 0.58);
  drawJuariTuning(g, sp, 0, 0, splitX, H);
  drawJuariSpectrum(g, sp, splitX, 0, W - splitX, H);

  const t = sp.thread, ss = sp.sweet_spot, q = sp.quantization;
  const ref = sp.reference || {};
  const verdict = sp.buzzing
    ? `BUZZING ✓  ${sp.elevation.toFixed(2)}× the clean string at x = ${t.x} L (gate ${sp.elevation_gate}×)`
    : `weak here — ${sp.elevation.toFixed(2)}× < ${sp.elevation_gate}× at x = ${t.x} L (a legitimate `
      + `position, just quiet: slide the thread toward the sweet spot)`;
  const jref = ref.jawari == null ? "—" : `${ref.jawari.toFixed(2)}×`;
  out.textContent =
    `${verdict}\n`
    + `sweet spot x = ${ss.x} L (node ${ss.node}), ${ss.elevation.toFixed(2)}× — near the nut, and it `
    + `rivals the whole curved jawari bridge (${jref}, flat: the jawari cannot select by position)\n`
    + `centroid at the thread ${sp.centroid.juari_late} Hz vs clean ${sp.centroid.clean_late} Hz — `
    + `the thread suppresses the fundamental and pumps energy into the partials with an antinode on `
    + `it (clean at low order, washing out at high n)\n`
    + `grid resolution h = ${q.h} L: the thread snaps to a node, so the curve is only as fine as the `
    + `spacing — coarsest exactly near the nut, where ${q.near_nut_nodes} distinct positions exist `
    + `(x ≤ ${q.near_nut_frac} L) and the sweep drew ${q.swept_near_nut}`;
}

function drawJuariTuning(g, sp, x0, y0, w, h) {
  const padL = 30, padB = 18, top = 22, padR = 8;
  const plotW = w - padL - padR, plotH = h - padB - top;
  const tn = sp.tuning;
  const fracs = tn.frac, elev = tn.elevation;
  const fMax = Math.max(...fracs) * 1.06;
  const eMax = Math.max(sp.reference && sp.reference.jawari ? sp.reference.jawari : 0,
                        ...elev.filter((v) => v != null)) * 1.12;
  const eMin = 0.85;
  const px = (f) => x0 + padL + (f / fMax) * plotW;
  const py = (e) => y0 + top + plotH - ((e - eMin) / (eMax - eMin)) * plotH;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0 + padL, y0 + top, plotW, plotH);
  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText("buzz × clean  vs  thread position (·L)", x0 + padL, y0 + 14);

  g.font = "9px ui-monospace, monospace";
  for (let e = 1; e <= Math.floor(eMax); e++) {
    const Y = py(e);
    g.strokeStyle = "rgba(139,152,168,.12)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0 + padL, Y); g.lineTo(x0 + padL + plotW, Y); g.stroke();
    g.fillStyle = "#8b98a8"; g.fillText(`${e}×`, x0 + 6, Y + 3);
  }
  for (const f of [0, 0.2, 0.4, 0.6]) {
    if (f > fMax) continue;
    g.fillStyle = "#8b98a8"; g.fillText(f.toFixed(1), px(f) - 6, y0 + h - 5);
  }

  g.strokeStyle = "#8b98a8"; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(px(0), py(1)); g.lineTo(px(fMax), py(1)); g.stroke();
  g.fillStyle = "#8b98a8"; g.fillText("clean 1×", x0 + padL + 4, py(1) - 4);
  if (sp.reference && sp.reference.jawari != null) {
    const jy = py(sp.reference.jawari);
    g.strokeStyle = "#ff8f4c"; g.setLineDash([5, 4]); g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(px(0), jy); g.lineTo(px(fMax), jy); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#ff8f4c";
    g.fillText(`jawari ${sp.reference.jawari.toFixed(1)}× (flat)`, x0 + padL + 4, jy - 4);
  }
  const gy = py(sp.elevation_gate);
  g.strokeStyle = "rgba(255,207,92,.4)"; g.setLineDash([2, 3]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(px(0), gy); g.lineTo(px(fMax), gy); g.stroke(); g.setLineDash([]);

  g.strokeStyle = "rgba(76,194,255,.35)"; g.lineWidth = 1;
  g.beginPath();
  let started = false;
  for (let i = 0; i < fracs.length; i++) {
    if (elev[i] == null) continue;
    const X = px(fracs[i]), Y = py(elev[i]);
    if (!started) { g.moveTo(X, Y); started = true; } else g.lineTo(X, Y);
  }
  g.stroke();
  for (let i = 0; i < fracs.length; i++) {
    if (elev[i] == null) continue;
    g.fillStyle = "#4cc2ff";
    g.beginPath(); g.arc(px(fracs[i]), py(elev[i]), 2.6, 0, 7); g.fill();
  }

  const ss = sp.sweet_spot;
  if (ss) {
    g.strokeStyle = "#8fe388"; g.lineWidth = 1.5;
    g.beginPath(); g.arc(px(ss.frac), py(ss.elevation), 6, 0, 7); g.stroke();
    g.fillStyle = "#8fe388"; g.fillText("sweet", px(ss.frac) - 10, py(ss.elevation) - 9);
  }
  const t = sp.thread;
  if (t && t.elevation != null) {
    const X = px(t.frac), Y = py(t.elevation);
    g.strokeStyle = "rgba(255,107,107,.5)"; g.setLineDash([3, 3]); g.lineWidth = 1;
    g.beginPath(); g.moveTo(X, y0 + top); g.lineTo(X, y0 + top + plotH); g.stroke();
    g.setLineDash([]);
    g.fillStyle = "#ff6b6b";
    g.beginPath(); g.arc(X, Y, 4.5, 0, 7); g.fill();
  }
}

// The mechanism, borrowing the jawari's shared-scale log spectrum: the two late-window spectra
// (thread vs clean) so the RELATIVE height up the band shows which partials the thread lifted.
function drawJuariSpectrum(g, sp, x0, y0, w, h) {
  const padL = 30, padB = 18, top = 22, padR = 8;
  const plotW = w - padL - padR, plotH = h - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(x0 + padL, y0 + top, plotW, plotH);
  g.fillStyle = "#8b98a8"; g.font = "11px system-ui, sans-serif";
  g.fillText("which partials buzz (late)", x0 + padL, y0 + 14);
  if (!sp.spectra) return;
  const fMax = sp.spectra.f_max || 2000;
  const px = (f) => x0 + padL + (f / fMax) * plotW;
  const floor = 1e-4;
  const py = (m) => {
    const v = Math.max(m || floor, floor);
    return y0 + top + plotH - ((Math.log10(v) - Math.log10(floor)) / 4) * plotH;
  };
  g.font = "9px ui-monospace, monospace";
  for (let d = 0; d >= -4; d--) {
    const Y = py(Math.pow(10, d));
    g.strokeStyle = "rgba(139,152,168,.13)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0 + padL, Y); g.lineTo(x0 + padL + plotW, Y); g.stroke();
    g.fillStyle = "#8b98a8"; g.fillText(`1e${d}`, x0 + 4, Y + 3);
  }
  if (sp.f1) {
    g.strokeStyle = "rgba(255,207,92,.35)"; g.setLineDash([4, 4]);
    g.beginPath(); g.moveTo(px(sp.f1), y0 + top); g.lineTo(px(sp.f1), y0 + top + plotH); g.stroke();
    g.setLineDash([]);
  }
  const trace = (data, colour, wdt) => {
    if (!data || !data.f) return;
    g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
    let started = false;
    for (let i = 0; i < data.f.length; i++) {
      const X = px(data.f[i]), Y = py(data.mag[i]);
      if (!started) { g.moveTo(X, Y); started = true; } else g.lineTo(X, Y);
    }
    g.stroke();
  };
  trace(sp.spectra.clean, "#8b98a8", 1.5);
  trace(sp.spectra.juari, "#ff6b6b", 2);
  g.font = "10px ui-monospace, monospace";
  g.fillStyle = "#ff6b6b"; g.fillText("thread", x0 + padL + 6, y0 + top + 12);
  g.fillStyle = "#8b98a8"; g.fillText("clean", x0 + padL + 6, y0 + top + 24);
  g.fillText(`${Math.round(fMax)} Hz`, x0 + w - 50, y0 + h - 5);
}

// ── the fret's signature: brightness against a control, and the label it may NOT carry ────────
// Two things, deliberately, because one of them is a warning. Left: the centroid the rail buys
// against a control that is the SAME string with the rail dropped out of reach — a baseline that
// reads exactly f₁, because a rail-free mode-1 pluck is a pure sinusoid, so the whole elevation is
// harmonic content the rail added. Right: where the current clearance sits against the clearance
// where the elevation PEAKS — the panel's own disclaimer, drawn. `test_closer_barrier_is_brighter`
// compares 4 mm vs 1 mm and passes by a hair (2.50 vs 2.59); a "closer is brighter" label would be
// disproved by this model's own star slider, which samples the range that two-point test never did.
function drawFretSignature() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, top = 22, padB = 20;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no fret signature"; return; }
  const barsW = Math.round(W * 0.42), plotH = H - top - padB;

  // Left: the two centroids, on a shared linear Hz axis with f₁ marked.
  const hi = Math.max(sp.centroid_fret, sp.centroid_control, sp.f1) * 1.15 || 1;
  const by = (v) => top + plotH - (v / hi) * plotH;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(30, top, barsW - 38, plotH);
  const yf1 = by(sp.f1);
  g.strokeStyle = "rgba(255,207,92,.4)"; g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(30, yf1); g.lineTo(barsW - 8, yf1); g.stroke(); g.setLineDash([]);
  g.font = "9px ui-monospace, monospace"; g.fillStyle = "#ffcf5c";
  // In the axis margin, NOT on the line. The control's centroid IS f₁, so its bar-top label already
  // sits on this exact height — and when the rail is out of reach the fret's bar joins it, putting
  // three labels on one baseline. The number is on the bars; the marker only needs naming.
  g.fillText("f₁", 6, yf1 + 3);
  [["control", sp.centroid_control, "#8b98a8"], ["fret", sp.centroid_fret, "#ff8f4c"]]
    .forEach(([label, v, colour], i) => {
      const bw = (barsW - 54) / 2, bx = 38 + i * (bw + 8);
      g.fillStyle = colour; g.fillRect(bx, by(v), bw - 6, top + plotH - by(v));
      g.fillStyle = "#c9d3de";
      g.fillText(`${Math.round(v)}`, bx, by(v) - 4);
      g.fillStyle = "#8b98a8"; g.fillText(label, bx, H - 8);
    });
  g.fillStyle = "#8b98a8"; g.fillText("Hz", 6, top + 8);

  // Right: the clearance axis, with the measured peak named and the user's setting on it.
  const cx0 = barsW + 18, cw = W - cx0 - 12, cMax = 0.008;
  const cy = top + plotH * 0.62;
  const cxp = (c) => cx0 + Math.min(1, c / cMax) * cw;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(cx0, cy); g.lineTo(cx0 + cw, cy); g.stroke();
  // A hump, not a ramp — the shape IS the claim being withheld.
  g.strokeStyle = "#ff8f4c"; g.lineWidth = 1.5; g.beginPath();
  for (let i = 0; i <= 40; i++) {
    const c = (i / 40) * cMax;
    const d = (c - sp.peak_clearance) / 0.0022;
    const X = cxp(c), Y = cy - 26 * Math.exp(-d * d) - 4;
    if (i === 0) g.moveTo(X, Y); else g.lineTo(X, Y);
  }
  g.stroke();
  g.strokeStyle = "rgba(139,152,168,.5)"; g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(cxp(sp.peak_clearance), cy - 34); g.lineTo(cxp(sp.peak_clearance), cy);
  g.stroke(); g.setLineDash([]);
  g.fillStyle = "#8b98a8";
  g.fillText(`peak ~${(sp.peak_clearance * 1000).toFixed(1)} mm`, cxp(sp.peak_clearance) - 26,
             cy - 38);
  g.fillStyle = "#4cc2ff";
  g.beginPath(); g.arc(cxp(sp.clearance), cy, 4, 0, 7); g.fill();
  g.fillText(`you: ${(sp.clearance * 1000).toFixed(1)} mm`, cxp(sp.clearance) - 20, cy + 14);
  g.fillStyle = "#8b98a8";
  g.fillText("brightness vs clearance — non-monotone", cx0, cy + 34);
  g.fillText(`0 … ${cMax * 1000} mm`, cx0, H - 8);

  out.textContent =
    `brightness ${sp.elevation}× the out-of-reach control — centroid ${sp.centroid_fret} Hz vs `
    + `${sp.centroid_control} Hz. The control reads exactly f₁ = ${sp.f1} Hz (a rail-free mode-1 `
    + `pluck is a pure sinusoid), so the entire elevation is harmonic content the rail added.\n`
    + `NOT monotone in clearance: the elevation peaks near `
    + `${(sp.peak_clearance * 1000).toFixed(1)} mm and falls either side as the string begins to `
    + `pin — the suite's two-point 4 mm vs 1 mm comparison does not license a "closer is brighter" `
    + `law, and this slider would disprove one.\n`
    + `zero-crossing rate ${sp.crossing_rate} Hz vs ${sp.crossing_rate_control} Hz control `
    + `(${sp.crossing_cents} cents) — a crossing RATE, deliberately not called pitch: a buzz adds `
    + `crossings *within* a period, so this mixes f₁ with the rail's contribution. It gates nothing.\n`
    + `magnitude credential (cited, not re-run): the static-equilibrium oracle `
    + `${sp.static_oracle.claim} holds to ${sp.static_oracle.residual.toExponential(1)} at `
    + `α = ${sp.static_oracle.alpha} — model #8's exact money test for the contact force.`;
}

// ── the bell: one bounce against a closed form, on a log R/Z₀ axis ────────────────────────────
// The curve is FREE — r = (ratio−1)/(ratio+1) is geometry-invariant, so the analytic sweep costs no
// simulation. Only one point is measured (the user's own R/Z₀), from a centred Gaussian that splits
// into two halves and bounces once. Log axis because the interesting range is five decades wide and
// the two landmarks — a physical clarinet at 3e-4 and the anechoic match at 1 — are 3.5 decades
// apart; on a linear axis every real bell would pile onto the left edge.
// The real tube's claim: how long each partial rings, measured on this render against the scheme's
// own resonance condition. Falling to the right is the point — on the flat tube the row is level.
function drawTubeRing() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 42, padB = 18, top = 12;
  g.clearRect(0, 0, W, H);
  const m = payload.meta, rows = m.ring.partials, out = $("partials-readout");
  if (!rows.length) { out.textContent = "this tube does not ring"; return; }
  const plotW = W - padL - 10, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);
  const tMax = 1.12 * Math.max(...rows.map((q) => Math.max(q.t60, q.measured_t60 || 0)));
  const fMax = 1.08 * rows[rows.length - 1].f;
  const px = (f) => padL + (f / fMax) * plotW, py = (t) => top + plotH - (t / tMax) * plotH;
  g.font = "10px ui-monospace, monospace"; g.fillStyle = "#8b98a8";
  g.fillText(`${tMax.toFixed(2)}`, 6, top + 8); g.fillText("0 s", 6, top + plotH);
  g.strokeStyle = "#7fd4a0"; g.lineWidth = 2; g.beginPath();
  rows.forEach((q, i) => (i ? g.lineTo(px(q.f), py(q.t60)) : g.moveTo(px(q.f), py(q.t60))));
  g.stroke();
  for (const q of rows) {
    g.fillStyle = "#8b98a8"; g.fillText(`${Math.round(q.f)}`, px(q.f) - 10, H - 5);
    if (q.measured_t60 === null) continue;
    g.fillStyle = "#ffcf5c";
    g.beginPath(); g.arc(px(q.f), py(q.measured_t60), 4, 0, 7); g.fill();
  }
  g.fillStyle = "#7fd4a0"; g.fillText("resonance", W - 150, top + 14);
  g.fillStyle = "#ffcf5c"; g.fillText("measured", W - 72, top + 14);
  const lines = rows.map((q) => `${q.f.toFixed(1)} Hz rings ${q.t60.toFixed(3)} s`
    + (q.measured_t60 === null ? "" : ` (measured ${q.measured_t60.toFixed(3)})`)
    + `, ${Math.abs(q.cents).toFixed(1)} cents ${q.cents < 0 ? "flat" : "sharp"} of the ideal tube`
    + (m.shape ? `, ${(q.f / rows[0].f).toFixed(2)} × the first` : ""));
  out.textContent = (m.shape ? `${m.shape.note}\n` : "") + `${m.ring.width_mm.toFixed(1)} mm tube, time to fall 60 dB:\n${lines.join("\n")}\n`
    + `over this render the walls took ${(100 * m.wall_frac).toFixed(1)}% of the sound and `
    + `${(100 * m.radiated_frac).toFixed(1)}% left the end`;
}

function drawBoreOracle() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 38, padB = 18, top = 12;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const m = payload && payload.meta;
  const rb = m && m.reflection;
  if (!rb) { out.textContent = "no bell data"; return; }

  const plotW = W - padL - 10, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  const lo = -4, hi = 1.5;                       // log₁₀(R/Z₀) span of the shipped curve
  const px = (r) => padL + ((Math.log10(r) - lo) / (hi - lo)) * plotW;
  const py = (s) => top + plotH - (s / 0.55) * plotH;
  for (let d = lo; d <= hi + 1e-9; d++) {
    const x = px(Math.pow(10, d));
    g.strokeStyle = "rgba(139,152,168,.15)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, top + plotH); g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText(`1e${d}`, x - 8, H - 6);
  }
  // The 0.5 ceiling: a centred pulse sends only HALF its energy at the bell, so even a perfect
  // absorber cannot shed more. Marking it stops the anechoic point reading as "only 50 % — a leak".
  g.strokeStyle = "rgba(139,152,168,.25)"; g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(padL, py(0.5)); g.lineTo(padL + plotW, py(0.5)); g.stroke();
  g.setLineDash([]);
  g.fillStyle = "#8b98a8";
  g.fillText("½ — the whole right-going half", padL + plotW - 158, py(0.5) - 5);

  g.strokeStyle = "#7fd4a0"; g.lineWidth = 2; g.beginPath();
  rb.curve.ratio.forEach((r, i) => {
    const x = px(r), y = py(rb.curve.shed[i]);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  });
  g.stroke();

  if (rb.radiating) {
    const x = px(rb.ratio), y = py(rb.measured);
    g.strokeStyle = "rgba(255,207,92,.4)"; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, top + plotH); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#ffcf5c";
    g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.fill();
  }
  g.font = "10px ui-monospace, monospace";
  g.fillStyle = "#7fd4a0"; g.fillText("oracle ½(1−r²)", padL + 6, top + 12);
  if (rb.radiating) { g.fillStyle = "#ffcf5c"; g.fillText("measured", padL + 6, top + 24); }

  const sp = m.spectrum, dp = m.dispersion, pa = sp && sp.partials;
  const verdict = !rb.radiating
    ? "NO BELL — the ideal open end is a perfect mirror (r = −1); nothing radiates."
    : rb.pass
      ? `MATCH ✓  shed ${rb.measured.toFixed(6)} vs oracle ${rb.oracle.toFixed(6)} `
        + `(|err| ${rb.abs_error.toExponential(1)}${rb.anechoic ? ", the ANECHOIC null" : ""})`
      : `MISMATCH — shed ${rb.measured.toFixed(6)} vs oracle ${rb.oracle.toFixed(6)}`;
  // The signature claims need a standing wave. At a heavily-absorbing bell there is none — that is
  // a correct render with nothing to measure, so it is LABELLED, never failed.
  const sig = !sp ? "" : sp.applies
    ? `\nclarinet signature ✓  odd/even = ${sp.odd_even.ratio.toExponential(2)} `
      + `(gate ${sp.odd_even.gate.toExponential(0)}) — only odd resonances exist for a closed-open `
      + `tube, so this is the boundary condition made audible`
      + `\npartials vs the EIGENVALUE oracle: worst `
      + `${Math.max(...pa.cents_vs_eigen.map(Math.abs)).toFixed(4)} cents; the oracle itself sits `
      + `${Math.max(...pa.eigen_vs_continuum.map(Math.abs)).toFixed(4)} cents off the continuum `
      + `(λ = 1 is dispersionless, at every N)`
    : `\nno standing wave at R/Z₀ = ${m.r_ratio.toExponential(2)}: the bell absorbs the pulse `
      + `before it can return, so the odd-harmonic and partial claims do not apply here. Not a `
      + `failure — there is nothing to measure. The envelope degrades to the pulse's single pass.`;
  const disp = !dp ? "" : `\nλ (from the OPERATOR, no stepping): worst departure `
    + `${dp.coarse[0].toFixed(3)} cents at λ = ${dp.lambda[0]} on N = ${dp.n_coarse}, `
    + `${dp.fine[0].toFixed(3)} on N = ${dp.n_fine} — a ratio of ${dp.order[0]}, i.e. O(h²) — `
    + `collapsing to ${dp.fine[dp.fine.length - 1].toFixed(4)} at λ = 1`;
  // The "and it STILL conserves" line only means something when something actually left. With no
  // bell it would boast about booking a channel that carried nothing.
  const book = rb.radiating
    ? `\nradiated ${(100 * m.radiated_frac).toFixed(2)} % of E₀ over the run — and the total still `
      + `conserves, because the bell's loss is BOOKED (see the energy panel's split)`
    : `\nnothing radiated: the split in the energy panel is the whole total, and conservation here `
      + `is the ordinary lossless kind`;
  out.textContent = verdict + book + sig + disp;
}

// ── the parametric instability: the mode coming apart, and the tongue it crosses ─────────────
// Two panes in the wide canvas (the fret's layout). LEFT: the string itself — a clean m-lobe sine
// losing its shape is the most legible thing this viewer can draw, so the animation IS a claim and
// needs no new primitive. The dashed overlay is the CURRENT projection onto mode m, not frame 0:
// the mode's amplitude breathes with the Duffing hardening, so a frozen reference would drift out
// of phase and read as off-mode content that isn't there. The gap between solid and dashed is
// exactly what the purity panel plots. RIGHT: the tongue, where the threshold's SHARPNESS lives.
function drawParametricViz(idx) {
  const g = stringCv.getContext("2d");
  const W = stringCv.logicalWidth, H = stringCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const animW = Math.round(W * 0.46);
  drawParamString(g, idx, 0, 0, animW, H);
  drawParamTongue(g, animW, 0, W - animW, H);
}

function drawParamString(g, idx, x0, y0, w, h) {
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!frames || nFrames === 0 || !sp) return;
  const m = sp.m || 1, margin = 20, midY = y0 + h * 0.5;
  const amp = fieldAmp > 0 ? fieldAmp : 1;
  const sx = (w - 2 * margin) / (width - 1);
  const sy = (h / 2 - margin) / amp * 0.9;
  const px = (i) => x0 + margin + i * sx;
  const py = (v) => midY - v * sy;
  const base = idx * width;

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x0 + 6, midY); g.lineTo(x0 + w - 6, midY); g.stroke();

  // the mode-m component of THIS frame: q = <u, phi> / <phi, phi>
  let num = 0, den = 0;
  for (let i = 0; i < width; i++) {
    const phi = Math.sin((m * Math.PI * i) / (width - 1));
    num += frames[base + i] * phi; den += phi * phi;
  }
  const q = den > 0 ? num / den : 0;

  g.strokeStyle = "rgba(139,152,168,.55)"; g.lineWidth = 1.2; g.setLineDash([5, 4]);
  g.beginPath();
  for (let i = 0; i < width; i++) {
    const y = py(q * Math.sin((m * Math.PI * i) / (width - 1)));
    if (i === 0) g.moveTo(px(i), y); else g.lineTo(px(i), y);
  }
  g.stroke(); g.setLineDash([]);

  g.strokeStyle = "#4cc2ff"; g.lineWidth = 2.4; g.lineJoin = "round";
  g.beginPath();
  for (let i = 0; i < width; i++) {
    const y = py(frames[base + i]);
    if (i === 0) g.moveTo(px(i), y); else g.lineTo(px(i), y);
  }
  g.stroke();

  g.fillStyle = "#8b98a8";
  g.beginPath(); g.arc(px(0), midY, 3.5, 0, 7); g.fill();
  g.beginPath(); g.arc(px(width - 1), midY, 3.5, 0, 7); g.fill();
  g.font = "11px ui-monospace, monospace"; g.fillStyle = "#c8d2e0";
  g.fillText("driven mode m = " + m, x0 + margin, y0 + 18);
  g.fillStyle = "rgba(139,152,168,.85)"; g.font = "10px ui-monospace, monospace";
  g.fillText("dashed: the mode-m component that remains", x0 + margin, y0 + h - 10);
}

// The tongue. x is dT/T0, y is the SATURATED off-mode level on a log axis — not a growth rate (no
// single exponential exists above the edge: overlapping tongues saturate within ~5 periods) and not
// a time-to-break (the near-edge points never break at ANY cap; they plateau at a bounded level).
// Stable points sit ON the seed floor, drawn hollow, because "it did not grow" is a measurement.
function drawParamTongue(g, x0, y0, w, h) {
  const sp = payload && payload.meta && payload.meta.spectrum;
  const sw = sp && sp.sweep;
  if (!sw || !sw.points || !sw.points.length) return;
  const padL = x0 + 44, padR = 14, padB = 30, top = y0 + 26;
  const plotW = w - (padL - x0) - padR, plotH = h - (top - y0) - padB;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  const pts = sw.points.filter((pt) => !pt.truncated);
  const floors = pts.map((pt) => pt.floor).filter((f) => f > 0);
  const lo = Math.floor(Math.log10(Math.min.apply(null, floors.concat([1e-7])))) - 1;
  const hi = 0;                                     // levels are bounded by ~0.5 — a fixed ceiling
  const dts = sw.points.map((pt) => pt.dt);
  const dMin = Math.min.apply(null, dts), dMax = Math.max.apply(null, dts);
  const px = (d) => padL + ((d - dMin) / Math.max(dMax - dMin, 1e-9)) * plotW;
  const py = (v) => top + plotH - ((Math.log10(Math.max(v, Math.pow(10, lo))) - lo)
                                   / (hi - lo)) * plotH;

  for (let d = lo; d <= hi; d++) {
    const y = py(Math.pow(10, d));
    g.strokeStyle = "rgba(139,152,168,.15)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText("1e" + d, x0 + 8, y + 3);
  }

  // the edge, as a BRACKET: its fine position moves with N (measured 2.00/2.00/2.25 at N=100/150/
  // 200, plus an N=200-only tongue at 1.75), so a single line would claim a stillness that is not
  // there. The band is the honest width of what was resolved.
  if (sw.edge_lo != null && sw.edge_hi != null) {
    g.fillStyle = "rgba(255,143,76,.10)";
    g.fillRect(px(sw.edge_lo), top, Math.max(px(sw.edge_hi) - px(sw.edge_lo), 2), plotH);
    g.fillStyle = "rgba(255,143,76,.75)"; g.font = "9px ui-monospace, monospace";
    g.fillText("edge", px(sw.edge_lo) + 3, top + plotH - 6);
  }

  // the claim pair, so this panel and the purity panel are visibly the same experiment
  const marks = [[sp.dt_below, "#4cc2ff"], [sp.dt_above, "#ff8f4c"]];
  for (let k = 0; k < marks.length; k++) {
    const dt = marks[k][0];
    if (dt == null || dt < dMin || dt > dMax) continue;
    g.strokeStyle = marks[k][1]; g.globalAlpha = 0.45; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(px(dt), top); g.lineTo(px(dt), top + plotH); g.stroke();
    g.setLineDash([]); g.globalAlpha = 1;
  }

  g.strokeStyle = "#5ad17a"; g.lineWidth = 2; g.beginPath();
  let started = false;
  for (const pt of pts) {
    if (!pt.unstable) { started = false; continue; }
    const x = px(pt.dt), y = py(pt.level);
    if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
  }
  g.stroke();

  for (const pt of sw.points) {
    if (pt.truncated) {
      g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
      g.fillText("—", px(pt.dt) - 3, top + plotH / 2);
      continue;
    }
    const x = px(pt.dt), y = py(pt.unstable ? pt.level : pt.floor);
    g.beginPath(); g.arc(x, y, 3.4, 0, 7);
    if (!pt.unstable) { g.strokeStyle = "#8b98a8"; g.lineWidth = 1.4; g.stroke(); }
    else if (!pt.saturated) { g.strokeStyle = "#ffcf5c"; g.lineWidth = 1.8; g.stroke(); }
    else { g.fillStyle = "#5ad17a"; g.fill(); }
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText(pt.dt.toFixed(1), x - 7, top + plotH + 12);
  }

  g.fillStyle = "#c8d2e0"; g.font = "11px ui-monospace, monospace";
  g.fillText("the tongue — saturated off-mode level", padL, y0 + 16);
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  g.fillText("ΔT/T₀", padL + plotW / 2 - 14, top + plotH + 25);
  g.fillText("fixed N = " + sw.N + ", σ = 0, seed " + fmtExp(sw.seed_rel),
             padL, top + plotH + 25);
  if (sw.n_unsaturated) {
    g.fillStyle = "#ffcf5c";
    g.fillText("○ still growing at the cap", padL + plotW - 132, top + 12);
  }
}

function fmtExp(v) {
  if (!v) return "0";
  return "1e" + Math.floor(Math.log10(Math.abs(v)));
}

// The headline: off-mode growth and the SAME RUN's energy drift, on one log axis. Straight line up,
// flat line at machine precision — a numerical instability grows the energy, a parametric one only
// redistributes it, and putting both on one pair of axes is the whole argument.
function drawParametric() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padB = 16, top = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp || !sp.above) { out.textContent = "no purity trace"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  const series = [
    { v: sp.below.env, t: sp.below.t, col: "#4cc2ff", lw: 1.8, dash: null },
    { v: sp.above.env, t: sp.above.t, col: "#ff8f4c", lw: 2, dash: null },
    { v: sp.drift_trace, t: sp.above.t, col: "#c8d2e0", lw: 1.4, dash: [3, 3] },
  ];
  let vmin = Infinity, vmax = 0;
  for (const sr of series) {
    for (const v of sr.v) {
      if (v == null || !(v > 0)) continue;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
  }
  if (!(vmax > 0)) { out.textContent = "nothing to plot"; return; }
  const lo = Math.floor(Math.log10(vmin)), hi = Math.ceil(Math.log10(vmax));
  const span = Math.max(hi - lo, 1);
  const tmax = Math.max(sp.above.t[sp.above.t.length - 1], 1e-12);
  const px = (t) => padL + (t / tmax) * plotW;
  const py = (v) => top + plotH - ((Math.log10(Math.max(v, Math.pow(10, lo))) - lo) / span) * plotH;

  for (let d = lo; d <= hi; d += Math.max(1, Math.round(span / 6))) {
    const y = py(Math.pow(10, d));
    g.strokeStyle = "rgba(139,152,168,.15)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText("1e" + d, 3, y + 3);
  }

  for (const sr of series) {
    g.strokeStyle = sr.col; g.lineWidth = sr.lw;
    if (sr.dash) g.setLineDash(sr.dash);
    g.beginPath();
    let started = false;
    for (let i = 0; i < sr.v.length && i < sr.t.length; i++) {
      const v = sr.v[i];
      if (v == null || !(v > 0)) continue;
      const x = px(sr.t[i]), y = py(v);
      if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
    }
    g.stroke(); g.setLineDash([]);
  }

  g.font = "10px ui-monospace, monospace";
  g.fillStyle = "#ff8f4c"; g.fillText("off-mode, ΔT/T₀ = " + sp.dt_above, padL + 5, top + 11);
  g.fillStyle = "#4cc2ff"; g.fillText("off-mode, ΔT/T₀ = " + sp.dt_below, padL + 5, top + 23);
  g.fillStyle = "#c8d2e0"; g.fillText("energy drift of the unstable run", padL + 5, top + 35);
  g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
  g.fillText((tmax * 1e3).toFixed(0) + " ms  ·  " + sp.periods + " periods of mode " + sp.m,
             W - 152, H - 5);

  const c = sp.cascade || {};
  const tops = (c.top || []).slice(0, 3)
    .map((kv) => "m=" + kv[0] + " " + (kv[1] * 100).toFixed(1) + "%").join(", ");
  const grid = c.over_grid == null ? "—" : c.over_grid.toExponential(1) + "×";
  const lines = [];
  if (sp.straddles) {
    lines.push("the pair straddles the tongue · ΔT/T₀ " + sp.dt_below
      + " stays pure (" + sp.below.growth + "× the seed), " + sp.dt_above + " grows "
      + sp.above.growth + "× to " + (sp.above.level * 100).toFixed(1) + "% off-mode");
  } else if (sp.above.unstable && sp.below.unstable) {
    lines.push("BOTH runs are above the tongue — lower ΔT/T₀ (stable run) for the contrast");
  } else {
    lines.push("NEITHER run crossed the tongue for m = " + sp.m + " — this mode is more robust "
      + "than m = 3; the sweep shows where its edge is");
  }
  lines.push("the energy landed in " + (tops || "no partner yet") + " — " + grid
    + " above the grid scale (modes ≥ " + c.grid_from + "), which is what separates a Mathieu "
    + "tongue from a blow-up");
  // NOT "both runs are equally nonlinear" — at the shipped default that reads 59 % vs 42 %, and
  // calling those equal is a claim the numbers beside it refute. The defensible statement is the
  // weaker one, which is also the one that matters: the stable run is not a LINEAR control.
  lines.push("the stable run is no linear control: " + (sp.below.nl_fraction * 100).toFixed(0)
    + "% of its energy is in the stretch against " + (sp.above.nl_fraction * 100).toFixed(0)
    + "% — both are deep in the nonlinear regime; the tongue is the difference, not nonlinearity");
  lines.push("seed " + fmtExp(sp.seed_rel) + "·A over modes 1.." + sp.seed_modes
    + ", fixed — the growth RATE is seed-independent, only the onset time is not");
  out.textContent = lines.join("\n");
}

function drawWhirl() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, padL = 34, padB = 16, top = 10;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const sp = payload && payload.meta && payload.meta.spectrum;
  if (!sp) { out.textContent = "no whirl trace"; return; }

  const plotW = W - padL - 8, plotH = H - padB - top;
  g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);

  // The honesty gate: unseeded, max|w| is bit-exact 0.0 — there is nothing to plot, and that is the
  // result. Every growth ratio on this panel rests on it (without it, growth partly measures a leak).
  if (!sp.seeded) {
    g.fillStyle = "#5ad17a"; g.font = "12px ui-monospace, monospace";
    g.fillText("max|w| = 0.0   (bit-exact)", padL + 14, top + plotH / 2);
    out.textContent =
      "honesty gate · seed = 0 → max|w| is bit-exact zero, at the tongue's centre\n"
      + "the out-of-plane field cannot be excited by the in-plane one: nothing leaks, so every "
      + "growth ratio here is real";
    return;
  }

  const t = sp.time, e = sp.envelope.map((x) => (x == null || x <= 0 ? 1e-300 : x));
  const lo = Math.log10(Math.min(...e)), hi = Math.log10(Math.max(...e));
  const span = Math.max(hi - lo, 1e-9);
  const tmax = Math.max(t[t.length - 1], 1e-12);
  const px = (i) => padL + (t[i] / tmax) * plotW;
  const py = (val) => top + plotH - ((Math.log10(val) - lo) / span) * plotH;

  // decade gridlines — the eye reads "straight over N decades" off these
  g.strokeStyle = "rgba(139,152,168,.18)"; g.lineWidth = 1;
  for (let d = Math.ceil(lo); d <= Math.floor(hi); d++) {
    const y = py(Math.pow(10, d));
    g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
    g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
    g.fillText(`1e${d}`, 3, y + 3);
  }

  g.strokeStyle = "#ff8f4c"; g.lineWidth = 2; g.beginPath();
  for (let i = 0; i < e.length; i++) {
    if (i === 0) g.moveTo(px(i), py(e[i])); else g.lineTo(px(i), py(e[i]));
  }
  g.stroke();
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("max|w| (log)", padL + 4, top + 10);
  g.fillText(`${tmax.toFixed(3)} s`, W - 46, H - 5);

  const rate = sp.measured_rate == null ? "—" : sp.measured_rate.toFixed(1);
  if (sp.degenerate) {
    // A degenerate string has no tongue — rotational symmetry forces ω_w = ω_u at any amplitude.
    // Which seed you use decides what you learn, and the curve's SHAPE is the discriminator: a
    // velocity kick injects angular momentum and grows SECULARLY (linear in t ⇒ bends on log axes);
    // a displaced w is the rotation generator, so the run is just planar motion in a rotated plane.
    out.textContent = sp.seed_velocity
      ? `degenerate (δ = 0) · |w| grows ${sp.growth.toFixed(2)}× — but LINEARLY, not exponentially\n`
        + `a velocity seed injects angular momentum ⇒ secular growth (it BENDS on log axes). `
        + `Marginal, not unstable — no tongue exists at δ = 0.`
      : `degenerate (δ = 0) · |w| grows ${sp.growth.toFixed(2)}× — it cannot whirl\n`
        + `a displaced w IS the rotation generator: this is the same planar motion in a rotated `
        + `plane. Tick "velocity seed" to see the marginal (secular) growth instead.`;
    return;
  }
  if (!sp.in_tongue) {
    out.textContent =
      `outside the tongue · δ/(εA²) = ${sp.tongue_position} > ½ → |w| grows ${sp.growth.toFixed(2)}×\n`
      + `no parametric resonance: the pump cannot reach the detuned polarization. The upper edge is `
      + `SOFT (leading-order ε), so growth fades rather than switching off.`;
    return;
  }
  // Tier C, reported and never scored: the measured rate runs 5–11% BELOW the closed form, and
  // systematically so (leading-order ε, plus the seed's non-growing component). Dressing that as a
  // pass/fail would invent a bar the physics does not support.
  out.textContent =
    `inside the tongue · δ/(εA²) = ${sp.tongue_position} (peak ${sp.peak_at}) → |w| grows `
    + `${sp.growth.toFixed(1)}×, κ_w = ${sp.kappa_w}\n`
    + `rate ${rate} s⁻¹ vs Mathieu (Ω/2)√(q²−σ²) = ${sp.predicted_rate.toFixed(1)} s⁻¹  `
    + `(${sp.rate_ratio == null ? "—" : (sp.rate_ratio * 100).toFixed(0) + "%"} — runs `
    + `systematically low; reported, not scored)`;
}

// ── geometric string: the planar + rotating verdicts ─────────────────────────────────────────
// Both are exact statements rather than plots, so the panel is the number. Planar: max|w| == 0.0 is
// the w → −w reflection symmetry, not a small number. Rotating: the helix is an EXACT solution of
// the scheme, so its own roundness is the oracle, and the longitudinal field holds still.
function drawGeomVerdict(sp) {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const rows = sp.kind === "planar"
    ? [["max|w|", sp.max_w === 0 ? "0.0" : sp.max_w.toExponential(2),
        sp.exact_zero ? "bit-exact ✓" : "NOT zero ✗"]]
    : [["roundness (r_max−r_min)/r̄", sp.roundness.toExponential(2),
        sp.bvp_converged ? "a true circle ✓" : "BVP DID NOT CONVERGE ✗"],
       ["longitudinal KE / E", sp.long_kin_over_e.toExponential(2), "it does not move ✓"],
       ["BVP frequency", sp.bvp_frequency.toFixed(3) + " Hz", `${sp.bvp_iterations} Newton iters`]];

  g.font = "12px ui-monospace, monospace";
  rows.forEach(([k, v, note], i) => {
    const y = 26 + i * 34;
    g.fillStyle = "#8b98a8"; g.fillText(k, 12, y);
    g.fillStyle = "#e8edf3"; g.font = "15px ui-monospace, monospace";
    g.fillText(v, 12, y + 18);
    g.font = "12px ui-monospace, monospace";
    g.fillStyle = "#5ad17a"; g.fillText(note, W - 12 - g.measureText(note).width, y + 18);
  });

  out.textContent = sp.kind === "planar"
    ? "max|w| is bit-exact zero — the reflection symmetry w → −w, not a small number.\n"
      + "This is the orbit model #9 can draw. The other two are what it structurally cannot."
    : "The helix is an EXACT solution of the scheme, so it is round from the first frame — no\n"
      + "growth needed. ψ (the static stretch) is NONZERO and held: v does not move, it leans.";
}

// ── sympathetic / coupled strings: the panel energy cannot see ───────────────────────────────
// Normal: BOTH bridge traces — the antisymmetric mode pins w_b at zero (the discriminating oracle),
// the symmetric mode swings it. A flat zero alone reads as "broken", so the contrast is the point.
// Transfer: the per-string energy fractions — string A (plucked) drains into a tuned neighbour B.
function drawSympathetic(sp) {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, pad = 26;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const t = sp.time, tmax = t[t.length - 1] || 1;
  const num = (a) => a.map((x) => (x == null ? 0 : x));
  const xat = (i) => pad + (t[i] / tmax) * (W - pad - 8);
  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.strokeRect(pad, 8, W - pad - 8, H - 24);
  g.font = "10px ui-monospace, monospace";

  if (sp.regime === "normal") {
    const anti = num(sp.wb_anti), sym = num(sp.wb_sym);
    const vmax = Math.max(1e-30, ...sym.map(Math.abs), ...anti.map(Math.abs));
    const mid = 8 + (H - 24) / 2;                    // signed trace: 0 at the vertical centre
    g.strokeStyle = "#3a4452"; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(pad, mid); g.lineTo(W - 8, mid); g.stroke(); g.setLineDash([]);
    const plot = (arr, colour, wdt) => {
      g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const y = mid - (arr[i] / vmax) * ((H - 24) / 2 - 4);
        if (i === 0) g.moveTo(xat(i), y); else g.lineTo(xat(i), y);
      }
      g.stroke();
    };
    plot(sym, "#ff8f4c", 1.5);                       // symmetric: swings
    plot(anti, "#4cc2ff", 2.5);                      // antisymmetric: dead flat on the axis
    g.fillStyle = "#4cc2ff"; g.fillText("antisym w_b", pad + 6, 20);
    g.fillStyle = "#ff8f4c"; g.fillText("symmetric w_b", pad + 92, 20);
    g.fillStyle = "#8b98a8"; g.fillText(`${tmax.toFixed(2)} s`, W - 46, H - 6);
    out.textContent =
      `antisym max|w_b| = ${sp.anti_max === 0 ? "0.0 (bit-exact ✓)" : sp.anti_max.toExponential(2)}` +
      `  ·  symmetric max|w_b| = ${sp.sym_max.toExponential(2)} m\n` +
      `the antiphase pair rings on a mode the bridge cannot feel (E_body → ` +
      `${sp.body_frac_anti.toExponential(1)}); the symmetric pair loads the body to ` +
      `${(sp.body_frac_sym * 100).toFixed(0)}%. Energy conservation passes BOTH — this is the claim ` +
      `it cannot see.`;
    return;
  }

  if (sp.regime === "weinreich") {
    // Log-y string-energy envelope: strike-ONE shows the fast prompt → slow/flat aftersound knee;
    // strike-BOTH (the pure symmetric mode) decays away single-slope with no aftersound — the
    // contrast that proves the strike-one plateau is the un-decaying antisymmetric mode, not a
    // floor. drawWhirl's log-axis is the precedent.
    const padL = 30, padB = 16, top = 10;
    const one = num(sp.env_one).map((x) => (x <= 0 ? 1e-300 : x));
    const both = num(sp.env_both).map((x) => (x <= 0 ? 1e-300 : x));
    const plotW = W - padL - 8, plotH = H - padB - top;
    g.clearRect(0, 0, W, H);
    const lo = -3, hi = Math.log10(1.5);            // fixed 1e-3 .. ~1.5 window (matches the sweep)
    const span = hi - lo;
    const px = (i) => padL + (t[i] / tmax) * plotW;
    const py = (v) => top + plotH - ((Math.log10(v) - lo) / span) * plotH;
    g.strokeStyle = "#2a3340"; g.lineWidth = 1; g.strokeRect(padL, top, plotW, plotH);
    g.strokeStyle = "rgba(139,152,168,.18)";
    for (let d = -3; d <= 0; d++) {
      const y = py(Math.pow(10, d));
      g.beginPath(); g.moveTo(padL, y); g.lineTo(padL + plotW, y); g.stroke();
      g.fillStyle = "#8b98a8"; g.font = "9px ui-monospace, monospace";
      g.fillText(`1e${d}`, 2, y + 3);
    }
    const line = (arr, colour, wdt) => {
      g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const y = Math.max(top, Math.min(top + plotH, py(arr[i])));
        if (i === 0) g.moveTo(px(i), y); else g.lineTo(px(i), y);
      }
      g.stroke();
    };
    line(both, "#ff8f4c", 1.5);                     // strike-both: decays away (no aftersound)
    line(one, "#4cc2ff", 2.5);                      // strike-one: prompt → aftersound plateau
    g.font = "10px ui-monospace, monospace";
    g.fillStyle = "#4cc2ff"; g.fillText("strike one", padL + 6, top + 12);
    g.fillStyle = "#ff8f4c"; g.fillText("strike both", padL + 78, top + 12);
    g.fillStyle = "#8b98a8"; g.fillText(`${tmax.toFixed(2)} s`, W - 46, H - 5);
    const flat = sp.sigma_zero;
    const ratio = sp.aftersound_rate > 1e-6 ? (sp.prompt_rate / sp.aftersound_rate) : Infinity;
    out.textContent = flat
      ? `body loss = 0 → nothing decays: both curves ring on flat (the energy verdict is the ` +
        `conservation-drift check, not passivity).\nRaise body loss to load the symmetric mode and ` +
        `split the decay into a fast prompt + a lingering aftersound.`
      : `prompt ${sp.prompt_rate.toFixed(1)} s⁻¹ → aftersound ${sp.aftersound_rate.toFixed(2)} s⁻¹` +
        `${ratio === Infinity ? "" : ` (${ratio.toFixed(0)}× slower)`}: strike-one keeps ` +
        `${(sp.floor_one * 100).toFixed(0)}% of its energy in the un-decaying mode, while strike-both ` +
        `falls to ${(sp.both_final * 100).toFixed(0)}%.\n` +
        (sp.detune < 0.005
          ? `at unison the aftersound is EXACTLY lossless (the antisymmetric mode is bit-exactly ` +
            `bridge-decoupled — the normal-mode oracle). Dial detune up for a finite piano aftersound.`
          : `~${(sp.detune * 100).toFixed(0)} cents mistuned: the antisymmetric mode loads the bridge ` +
            `a little, so the aftersound decays slowly instead of flat — the real piano unison.`);
    return;
  }

  const f0 = num(sp.frac0), f1 = num(sp.frac1);
  const base = H - 18, top = 22;                      // fraction axis: 0 at bottom, 1 at top
  const plot = (arr, colour, wdt) => {
    g.strokeStyle = colour; g.lineWidth = wdt; g.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const y = base - Math.max(0, Math.min(1, arr[i])) * (base - top);
      if (i === 0) g.moveTo(xat(i), y); else g.lineTo(xat(i), y);
    }
    g.stroke();
  };
  plot(f0, "#4cc2ff", 1.5);                          // string A (plucked): drains
  plot(f1, "#ff8f4c", 2.5);                          // string B (neighbour): rings up
  g.fillStyle = "#4cc2ff"; g.fillText("A (plucked)", pad + 6, 18);
  g.fillStyle = "#ff8f4c"; g.fillText("B (neighbour)", pad + 86, 18);
  g.fillStyle = "#8b98a8"; g.fillText(`${tmax.toFixed(2)} s`, W - 46, H - 6);
  out.textContent = sp.tuned
    ? `unison: the neighbour drains ${(sp.peak_neighbour * 100).toFixed(0)}% of the total energy — ` +
      `near-complete coupled-oscillator exchange.\nDetune it and watch the transfer collapse ` +
      `(the coupling is frequency-selective at K = ${sp.K} N/m).`
    : `Δ ${sp.detune.toFixed(1)} semitones off unison: the neighbour peaks at only ` +
      `${(sp.peak_neighbour * 100).toFixed(0)}%.\noff the partial the bridge barely couples the two ` +
      `— why a sympathetic string lights up for the right note and no other.`;
}

// ── partials diagnostic ─────────────────────────────────────────────────────────────────────
function drawPartials() {
  const g = partialsCv.getContext("2d");
  const W = partialsCv.logicalWidth, H = partialsCv.logicalHeight, pad = 24, mid = H / 2;
  g.clearRect(0, 0, W, H);
  const out = $("partials-readout");
  const pa = payload && payload.meta.partials;
  if (!pa) { out.textContent = "no partials in band"; return; }

  const cents = pa.cents;
  let worst = 0;
  cents.forEach((c) => { if (c != null && Math.abs(c) > worst) worst = Math.abs(c); });
  const scale = Math.max(worst, 1);

  const n = cents.length, bw = (W - pad - 16) / n;

  // The horizon, in this panel's own units. The axis here IS a mode index, so the mark is a
  // partial COUNT and never a frequency — section 12.3's warning has a mirror image, and quoting
  // the hertz ceiling on an index axis would be the same overstatement pointing the other way.
  // Drawn before the bars so the wash sits behind them.
  const hb = horizonBand();
  let horizonNote = "";
  if (!hb) {
    markHorizon("refused");
  } else if (hb.saturated) {
    markHorizon("whole-grid", hb.modes, "partial");
    horizonNote = `horizon: every one of the grid's ${hb.modes} modes is inside ${hb.cents}¢ — `
      + `nothing on this panel is beyond it`;
  } else if (hb.modes >= n) {
    // Past the last partial DRAWN, which is a fact about this panel's length rather than about the
    // scheme: shading nothing is the honest picture and the number goes in the text instead.
    markHorizon("off-panel", hb.modes, "partial");
    horizonNote = `horizon: ${hb.modes} partials at ${hb.cents}¢ — above this panel, which draws `
      + `${n}`;
  } else if (hb.modes === 0) {
    markHorizon("zero-modes", 0, "partial");
    shadeBeyondHorizon(g, pad, W - 8, 2, H - 2, `nothing inside ${hb.cents}¢`);
    const off = hb.limit_cents == null ? "out of tune" : `${Math.abs(hb.limit_cents).toFixed(1)}¢ `
      + `${hb.limit_cents < 0 ? "flat" : "sharp"}`;
    horizonNote = `horizon: none at ${hb.cents}¢ — even ${hb.limited_by} is ${off}`;
  } else {
    markHorizon("drawn", hb.modes, "partial");
    shadeBeyondHorizon(g, pad + hb.modes * bw, W - 8, 2, H - 2, `past the ${hb.cents}¢ horizon`);
    horizonNote = `horizon: ${hb.modes} partial${hb.modes === 1 ? "" : "s"} inside ${hb.cents}¢ — `
      + `shaded beyond`;
  }

  g.strokeStyle = "#2a3340"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(pad, mid); g.lineTo(W - 8, mid); g.stroke();   // 0-cent line
  for (let i = 0; i < n; i++) {
    const c = cents[i];
    if (c == null) continue;
    const h = (c / scale) * (H / 2 - 14);
    const x = pad + i * bw + 2;
    g.fillStyle = Math.abs(c) < 1 ? "#4cc2ff" : "#ffcf5c";
    g.fillRect(x, mid - Math.max(h, 0), bw - 4, Math.abs(h) || 1);
    if (h < 0) g.fillRect(x, mid, bw - 4, -h);
  }
  g.fillStyle = "#8b98a8"; g.font = "10px ui-monospace, monospace";
  g.fillText("+cents", 2, 14); g.fillText("−cents", 2, H - 6);

  out.textContent =
    `f₁ = ${payload.meta.f1.toFixed(2)} Hz   ·   partials shown: ${n}\n` +
    `worst error = ${worst.toFixed(3)} cents` + (horizonNote ? `\n${horizonNote}` : "");
}

// ── audio ───────────────────────────────────────────────────────────────────────────────────
// One output for everything the page sounds: the volume, then a limiter, because several keys of
// a sound already normalized to full scale add up past it.
let masterGain = null;

function audioOut() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = +$("volume").value;
    const limiter = audioCtx.createDynamicsCompressor();
    limiter.threshold.value = -3; limiter.knee.value = 0; limiter.ratio.value = 20;
    limiter.attack.value = 0.002; limiter.release.value = 0.1;
    masterGain.connect(limiter);
    limiter.connect(audioCtx.destination);
  }
  if (audioCtx.state === "suspended") audioCtx.resume();
  return masterGain;
}

function audioBuffer() {
  if (!audioBuf && audioSamples) {
    audioBuf = audioCtx.createBuffer(1, audioSamples.length, audioFs);
    audioBuf.copyToChannel(audioSamples, 0);
  }
  return audioBuf;
}

let audioStarted = 0, audioOffset = 0;    // the context time and the position play began at

function stopAudio() {
  if (audioSrc) {
    audioSrc.onended = null;
    try { audioSrc.stop(); } catch (e) { /* already stopped */ }
    audioSrc = null;
  }
  playAudioBtn.textContent = "▶ Play sound";
}

// Seconds into the sound, or null when it is not playing.
function audioPosition() {
  if (!audioSrc || !audioBuf) return null;
  const t = audioOffset + audioCtx.currentTime - audioStarted;
  return audioSrc.loop ? t % audioBuf.duration : Math.min(t, audioBuf.duration);
}

function playAudio(from = 0) {
  if (!audioSamples) return;
  const out = audioOut();
  stopAudio();
  audioSrc = audioCtx.createBufferSource();
  audioSrc.buffer = audioBuffer();
  audioSrc.loop = loopAudio.checked;
  audioSrc.connect(out);
  audioSrc.onended = stopAudio;
  audioStarted = audioCtx.currentTime;
  audioOffset = from;
  audioSrc.start(0, from);
  playAudioBtn.textContent = "■ Stop";
}

// ── overlay + misc ──────────────────────────────────────────────────────────────────────────
function showOverlay(msg) { canvasMsg.textContent = msg; canvasMsg.hidden = false; }
function hideOverlay() { canvasMsg.hidden = true; }
function fmt(x) { return Math.round(x).toLocaleString(); }

// ── transport wiring ────────────────────────────────────────────────────────────────────────
animToggle.addEventListener("click", () => {
  animPlaying = !animPlaying;
  animToggle.textContent = animPlaying ? "⏸ Pause" : "▶ Play";
  if (animPlaying) animStart = 0;     // re-anchor on resume
});
speedInput.addEventListener("input", () => {
  speed = +speedInput.value;
  speedVal.textContent = speed.toFixed(3) + "×";
  animStart = 0;                       // re-anchor so the new speed is continuous
});
scrub.addEventListener("input", () => { scrubbing = true; currentFrame = +scrub.value; });
scrub.addEventListener("change", () => { scrubbing = false; animStart = 0; });
// The cents bound is a DISPLAY control, not a simulation parameter: every bound is already in the
// payload, so retuning the claim costs no round trip and never re-runs the physics.
$("horizon-bands").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button[data-cents]");
  if (!btn) return;
  horizonCents = +btn.dataset.cents;
  drawHorizon();
  // The panel carries the same claim, so it retunes with the strip. Without this the strip's
  // number would move while the shading stayed put — the read-out contradicting itself on screen,
  // which is worse than never having drawn it. `drawDiagnostics` only reads state and paints, so
  // calling it again is safe; the guard is for the buttons existing before the first render does.
  if (payload) drawDiagnostics();
});
playAudioBtn.addEventListener("click", () => { if (audioSrc) stopAudio(); else playAudio(); });
loopAudio.addEventListener("change", () => {
  if (!audioSrc) return;
  const at = audioPosition();
  audioSrc.loop = loopAudio.checked;
  audioStarted = audioCtx.currentTime;
  audioOffset = at;
});
renderBtn.addEventListener("click", render);

// ── boot ────────────────────────────────────────────────────────────────────────────────────
// Optional deep-link: ?model=membrane&domain=circle preselects the model/domain before the first
// render (also what the headless-browser verification drives).
// The deep link's `set_by` is the plate's thickness-or-pitch select, or a drum's tension-or-pitch
// one — the same request key, a different select per model.
function setBySelId() {
  return DRUM_MODELS.includes(modelSel.value) ? "drum-set-by" : "plate-set-by";
}

function applyUrlParams(q) {
  const m = q.get("model");
  if (m && [...modelSel.options].some((o) => o.value === m)) modelSel.value = m;
  populateDomain(modelSel.value);          // options depend on the (possibly just-set) model
  populateControls(modelSel.value);
  const d = q.get("domain");
  if (d && domainSel && [...domainSel.options].some((o) => o.value === d)) domainSel.value = d;
  // ?controls=musical, and the plate's three selects by their request keys, for the deep link
  // and the headless check.
  const c = q.get("controls");
  if (c && controlsSel && [...controlsSel.options].some((o) => o.value === c)) controlsSel.value = c;
  for (const [key, id] of [["material", "plate-material"], ["set_by", setBySelId()],
                           ["grain", "plate-grain"], ["head", "drum-head"],
                           ["losses", "wind-losses"], ["shape", "wind-shape"], ["fingers", "wind-fingers"], ["play", "wind-play"], ["lay", "reed-lay"],
                           ["walls", "drumroom-walls"], ["string_material", "string-material"],
                           ["split", "coupled-split"], ["detune_tuning", "coupled-detune"],
                           ["sweep_grid", "coupled-sweep"]]) {
    const v = q.get(key), sel = $(id);
    if (v !== null && sel && [...sel.options].some((o) => o.value === v)) sel.value = v;
  }
  for (const [key, id] of TEXTS) if (q.has(key)) $(id).value = q.get(key);
  // Seed the regime tracker so the FIRST domain change after a deep link knows what it is leaving.
  prevDomain = domainSel ? domainSel.value : null;
}

// The deep link carries CONTROL settings too, not just model/domain — and for the whole of Phase D
// it silently did not. Batch 19's two headless cases were written as
// `?model=vkroom&audio_duration=0.02` precisely to keep them cheap, and the parameter was dropped
// on the floor: both ran the full 0.12 s default, ~23 s each rather than the ~7 s their own comment
// claimed. Nothing failed, which is why it survived a batch — a deep link that ignores what it is
// handed reads exactly like one that honoured it.
//
// Three rules, each the repo's own doctrine one level up:
//   · values are in the BACKEND's units (what gatherParams sends), so `data-scale` is undone here —
//     `?e=0.001` is 1 mm, matching the payload rather than the slider's label;
//   · a name that is not a control, a value that is not a number, and a value the input CLAMPS or
//     SNAPS are all reported rather than swallowed ("the snap is the resolution");
//   · it must run AFTER applyModelRanges(), which rewrites `val` for the selected model and would
//     otherwise overwrite whatever the link asked for.
function applyUrlSliders(q) {
  const notes = [];
  q.forEach((raw, key) => {
    if (key === "model" || key === "domain" || key === "view") return;
    if (TEXTS.some(([k]) => k === key)) return;
    // The plate's selects, set by applyUrlParams; a value no option carries is reported, not
    // swallowed (the rule above, for a select).
    const selId = { controls: "controls", losses: "wind-losses", shape: "wind-shape", fingers: "wind-fingers", play: "wind-play", lay: "reed-lay", material: "plate-material", set_by: setBySelId(),
                    grain: "plate-grain", head: "drum-head", walls: "drumroom-walls",
                    string_material: "string-material", split: "coupled-split",
                    detune_tuning: "coupled-detune", sweep_grid: "coupled-sweep" }[key];
    if (selId) {
      const sel = $(selId);
      if (!sel || sel.value !== raw) notes.push(`${key}: ${raw} is not an option here`);
      return;
    }
    if (key === "nonlinear" || key === "seed_velocity" || key === "ring_time") {
      const chk = { nonlinear: nonlinearChk, seed_velocity: seedVelChk,
                    ring_time: $("coupled-ring") }[key];
      if (!chk) { notes.push(`${key}: no such control`); return; }
      chk.checked = !(raw === "0" || raw === "false");
      return;
    }
    const inp = sliders[key];
    if (!inp) { notes.push(`${key}: no such control`); return; }
    const scale = scaleOf[key] || 1;
    const want = +raw / scale;
    if (raw === "" || !Number.isFinite(want)) {
      notes.push(`${key}: ${raw} is not a number`);
      return;
    }
    setSlider(key, want);
    const got = +inp.value;
    if (Math.abs(got - want) > 1e-9 * Math.max(1, Math.abs(want))) {
      notes.push(`${key}: asked ${raw}, got ${got * scale}`);
    }
  });
  window.__urlParamNotes = notes;    // the headless harness reads this; empty is the pass
  if (notes.length) console.warn("deep-link parameters not applied as given: " + notes.join("; "));
}

// The page's other controls and what index.html opens them at, by request key.
const SELECTS = [["losses", "wind-losses"], ["shape", "wind-shape"], ["fingers", "wind-fingers"], ["play", "wind-play"], ["lay", "reed-lay"],
                           ["material", "plate-material"], ["grain", "plate-grain"], ["head", "drum-head"],
                 ["walls", "drumroom-walls"], ["string_material", "string-material"],
                 ["split", "coupled-split"], ["detune_tuning", "coupled-detune"],
                 ["sweep_grid", "coupled-sweep"]];
const CHECKS = [["nonlinear", "nonlinear"], ["seed_velocity", "seed-velocity"],
                ["ring_time", "coupled-ring"]];

const TEXTS = [["melody", "wind-melody"]];

// Put the page in the state a deep link describes, from a clean start: every control the link does
// not name is at that model's default, whatever was on the page before.
function loadQuery(q) {
  for (const k in sliders) {
    const h = homeOf[k], inp = sliders[k];
    inp.min = String(h.min); inp.max = String(h.max); inp.step = String(h.step);
    fixedOf[k] = h.fixed; unitOf[k] = h.unit;
    setSlider(k, h.val);
  }
  rerangedBefore = [];
  for (const id of [...SELECTS.map(([, i]) => i), "plate-set-by", "drum-set-by"]) {
    $(id).selectedIndex = 0;
  }
  for (const [, id] of CHECKS) $(id).checked = $(id).defaultChecked;
  for (const [, id] of TEXTS) $(id).value = $(id).defaultValue;
  controlsSel.innerHTML = domainSel.innerHTML = "";   // so neither keeps the last page's choice
  applyUrlParams(q);
  applyModelRanges();
  limitTubeWidth();
  limitReedAudio();
  applyUrlSliders(q);
  updateVisibility();
  updateLambdaHint();
  updateGuitarHint();
}

// The deep link for the page as it stands: the model, its selects, and every slider shown for it
// that is off its default, in the backend's units. loadQuery of this gives this state back.
function currentQuery() {
  const m = modelSel.value;
  const q = new URLSearchParams({ model: m });
  if (DOMAIN_MODELS.includes(m)) q.set("domain", domainSel.value);
  if (!$("controls-field").hidden) q.set("controls", controlsSel.value);
  // Gated by updateVisibility, on the control itself or on a group it sits in.
  const gated = (el) => !!el.closest("[hidden]");
  const shown = [...SELECTS, ["set_by", setBySelId()]];
  for (const [key, id] of shown) if (!gated($(id)) && $(id).value !== "") q.set(key, $(id).value);
  for (const [key, id] of CHECKS) {
    if (!gated($(id)) && $(id).checked !== $(id).defaultChecked) q.set(key, $(id).checked ? "1" : "0");
  }
  for (const [key, id] of TEXTS) if (!gated($(id))) q.set(key, $(id).value);
  for (const k in sliders) {
    if (!gated(sliders[k]) && Math.abs(+sliders[k].value - defaultOf[k]) > 1e-9) {
      q.set(k, String(+(+sliders[k].value * scaleOf[k]).toPrecision(12)));
    }
  }
  return q;
}

buildSliders();
buildFingers();
loadQuery(new URLSearchParams(location.search));
speedVal.textContent = speed.toFixed(3) + "×";
requestAnimationFrame(tick);
// studio.js, loaded next, picks the opening sound and calls render().
