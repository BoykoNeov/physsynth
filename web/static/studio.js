"use strict";
/* The player's side of the page: the Play / Lab views, the sound list, the waveform, the keyboard,
 * MIDI and the WAV download. It sits on app.js and adds no physics of its own. Two things it does
 * could be mistaken for a render, and both say so on the page: a key in "Play keys" replays the
 * finished sound faster or slower, as a sampler does; only "Set pitch" computes a new note. */

// ── small storage: a private window may refuse it, and the page works without ───────────────
function recall(key, otherwise) {
  try {
    const v = localStorage.getItem("physsynth." + key);
    return v === null ? otherwise : JSON.parse(v);
  } catch (e) { return otherwise; }
}
function remember(key, value) {
  try { localStorage.setItem("physsynth." + key, JSON.stringify(value)); return true; }
  catch (e) { return false; }
}

// ── views ───────────────────────────────────────────────────────────────────────────────────
let view = "play";

function setView(v) {
  view = v === "lab" ? "lab" : "play";
  document.body.classList.toggle("view-play", view === "play");
  document.querySelectorAll("#view-switch button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.view === view));
  });
  document.querySelectorAll(".slider .name").forEach((el) => {
    const k = el.closest(".slider").dataset.param;
    const technical = LABELS[k] || k;
    el.textContent = view === "play" ? PLAY_LABELS[k] || technical : technical;
    el.title = `${technical} — double-click for its default`;
  });
  $("measurements").open = view === "lab";
}

$("view-switch").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-view]");
  if (!b) return;
  setView(b.dataset.view);
  remember("view", view);
});

// A new instrument in the Play view opens on its musical controls where it has them. The ring time
// on a coupled instrument starts off: solving for it takes many times longer than the pitch alone.
modelSel.addEventListener("change", () => {
  if (view !== "play") return;
  const m = modelSel.value;
  if (COUPLED_MODELS.includes(m)) $("coupled-ring").checked = false;
  const sel = m === "damped" ? domainSel : CONTROL_OPTS[m] ? controlsSel : null;
  if (sel && sel.value !== "musical") {
    sel.value = "musical";
    sel.dispatchEvent(new Event("change"));
  }
});

// A read-out cut to two lines opens on a click; one that warns is never cut.
document.querySelectorAll(".panel .hint").forEach((el) => {
  const mark = () => el.classList.toggle("warn", el.textContent.includes("⚠"));
  new MutationObserver(mark).observe(el, { childList: true, characterData: true, subtree: true });
  mark();
  el.addEventListener("click", () => el.classList.toggle("open"));
});

// ── sounds ──────────────────────────────────────────────────────────────────────────────────
// Each is a deep link: only what differs from that instrument's defaults.
const PRESETS = [
  ["Strings", [
    ["Guitar string", "model=damped&domain=musical&f0=110&t60_low=4&t60_high=0.6&pluck_position=0.2"],
    ["Low piano string", "model=damped&domain=musical&f0=55&inharmonicity=0.0004&t60_low=8&t60_high=1.5&pluck_position=0.12&audio_duration=4"],
    ["Harp string", "model=ideal&controls=musical&f0=220&t60_low=2.5&pluck_position=0.5"],
    ["Slack string, plucked hard", "model=tension&domain=duffing&controls=musical&f0=82.41&amplitude=0.02"],
    ["Bowed string", "model=bow&controls=musical&f0=196"],
    ["Beating unison", "model=sympathetic&domain=weinreich"],
  ]],
  ["Buzzing strings", [
    ["Sitar", "model=jawari&controls=musical&f0=146.83&audio_duration=1.5"],
    ["Tanpura", "model=juari&controls=musical&f0=146.83&audio_duration=0.6"],
    ["Fret buzz", "model=fret&controls=musical&f0=98&audio_duration=0.6"],
  ]],
  ["Winds", [
    ["Clarinet, low note", "model=reed&domain=radiating&controls=musical&f0=146.83&audio_duration=1"],
    ["Clarinet blown hard, the reed beating on the mouthpiece", "model=reed&domain=radiating&controls=musical&gamma=0.85&lay=wood&f0=146.83&audio_duration=1"],
    ["Clarinet, six holes, playing sol", "model=reed&domain=radiating&controls=musical&fingers=xxoooo&f0=146.83&audio_duration=1"],
    ["Clarinet, a scale in one breath", "model=reed&domain=radiating&controls=musical&fingers=xxxxxx&play=scale&f0=146.83&audio_duration=2"],
    ["Clarinet, a melody", "model=reed&domain=radiating&controls=musical&fingers=xxxxxx&play=melody&melody=do+re+mi+do:2+re+mi+do+mi+fa+sol:2+mi+fa+sol:2&f0=146.83&audio_duration=5"],
    ["Clarinet, a tongued melody", "model=reed&domain=radiating&controls=musical&fingers=xxxxxx&play=melody&melody=do+do+sol+sol+la+la+sol:2+fa+fa+mi+mi+re+re+do:2+-&lay=wood&f0=146.83&audio_duration=7.5"],
    ["Clarinet trill", "model=reed&domain=radiating&controls=musical&fingers=xxxooo&play=trill&trill_rate=10&f0=146.83&audio_duration=1.5"],
    ["Clarinet with a bell", "model=reed&domain=radiating&controls=musical&shape=bell&f0=146.83&audio_duration=1"],
    ["Sax-like cone, low note", "model=reed&domain=radiating&controls=musical&shape=cone&width_mm=12&f0=146.83&audio_duration=1"],
    ["Sax-like cone, a scale in one breath", "model=reed&domain=radiating&controls=musical&shape=cone&width_mm=12&fingers=xxxxxx&play=scale&f0=146.83&audio_duration=2"],
    ["Pop of a tube", "model=bore&domain=radiating&controls=musical&f0=146.83"],
  ]],
  ["Drums and metal", [
    ["Tom", "model=membrane&domain=circle&controls=musical&f0=110&t60_low=0.8&t60_high=0.25"],
    ["Mallet on a drum", "model=mallet&domain=circle&controls=musical&f0=90&t60_low=1.2&t60_high=0.4"],
    ["Glass plate", "model=plate&domain=free&controls=musical&material=glass&f0=440&t60_low=1.5&t60_high=0.4"],
    ["Guitar top, tapped", "model=plate&domain=guitar&controls=musical&material=sitka+spruce&t60_low=0.5&t60_high=0.1"],
    ["Gong", "model=vk&domain=supported&controls=musical&material=bronze&audio_duration=1"],
    ["Cymbal", "model=vk&domain=free&controls=musical&material=brass&audio_duration=1"],
  ]],
];

function chip(text, pressed) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  b.textContent = text;
  if (pressed !== undefined) b.setAttribute("aria-pressed", String(pressed));
  return b;
}

let soundName = null;               // the listed sound the page is on, until a control moves

function setSoundName(name) {
  soundName = name;
  document.querySelectorAll("#sounds .chip[aria-pressed]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.textContent === name));
  });
}

function openSound(name, query) {
  loadQuery(new URLSearchParams(query));
  setSoundName(name);
  render();
}

function chipRow(title) {
  const t = document.createElement("p");
  t.className = "chips-title";
  t.textContent = title;
  const row = document.createElement("div");
  row.className = "chips";
  return [t, row];
}

function buildPresets() {
  for (const [title, sounds] of PRESETS) {
    const [t, row] = chipRow(title);
    for (const [name, q] of sounds) {
      const b = chip(name, false);
      b.addEventListener("click", () => openSound(name, q));
      row.append(b);
    }
    $("presets").append(t, row);
  }
}

function buildMySounds() {
  const mine = recall("sounds", []);
  const box = $("my-sounds");
  box.replaceChildren();
  box.hidden = mine.length === 0;
  const [t, row] = chipRow("My sounds");
  mine.forEach((s, i) => {
    const pair = document.createElement("span");
    pair.className = "chip-pair";
    const open = chip(s.name, s.name === soundName);
    open.addEventListener("click", () => openSound(s.name, s.q));
    const del = chip("×");
    del.setAttribute("aria-label", `Delete ${s.name}`);
    del.addEventListener("click", () => {
      if (!window.confirm(`Delete “${s.name}”?`)) return;
      remember("sounds", mine.filter((_, j) => j !== i));
      buildMySounds();
    });
    pair.append(open, del);
    row.append(pair);
  });
  box.append(t, row);
}

function flash(button, text) {
  const was = button.dataset.text || (button.dataset.text = button.textContent);
  button.textContent = text;
  clearTimeout(button.flashTimer);
  button.flashTimer = setTimeout(() => { button.textContent = was; }, 1600);
}

$("save-sound").addEventListener("click", () => {
  const label = soundName || modelSel.selectedOptions[0].textContent.split(" — ")[0];
  const name = (window.prompt("Name this sound", label) || "").trim();
  if (!name) return;
  const mine = recall("sounds", []).filter((s) => s.name !== name);
  mine.push({ name, q: currentQuery().toString() });
  const kept = remember("sounds", mine);
  buildMySounds();
  setSoundName(name);
  flash($("save-sound"), kept ? "Saved" : "This browser refused");
});

$("copy-link").addEventListener("click", async () => {
  const url = `${location.origin}${location.pathname}?${currentQuery()}`;
  history.replaceState(null, "", url);     // the address bar has it even if the clipboard refuses
  try {
    await navigator.clipboard.writeText(url);
    flash($("copy-link"), "Copied");
  } catch (e) { flash($("copy-link"), "In the address bar"); }
});

for (const type of ["input", "change"]) {
  document.querySelector(".panel").addEventListener(type, (ev) => {
    if (ev.target.id !== "autorender") setSoundName(null);
  });
}

// ── what note the sound is ──────────────────────────────────────────────────────────────────
let basePitch = null;               // Hz, or null when the page has no pitch to go by

// The pitch of the render on the page, and whether it is the note itself (solved for, or measured
// on the run) or the model's nominal fundamental, which stiffness, a bridge or a blow can move.
function pitchOf(data) {
  // With tone holes the pitch asked for is the lowest note's; this one was read off the run.
  const holes = data.meta && data.meta.holes;
  if (holes && holes.notes) {
    // The keys go by the note the sound starts on.
    const [a, b] = holes.notes.map((n) => n.played || n.still);
    const last = holes.notes[holes.notes.length - 1];
    const to = ["scale", "melody"].includes(holes.play) ? last.played || last.still : b;
    if (a) return { hz: a, exact: true, to, back: holes.play === "trill" };
    return { hz: holes.own, exact: false };
  }
  if (holes) {
    return holes.played ? { hz: holes.played, exact: true } : { hz: holes.own, exact: false };
  }
  const t = data.tuning, sp = (data.meta && data.meta.spectrum) || {};
  const bowed = data.model === "bow" && Number.isFinite(sp.pitch_cents)
    ? Math.pow(2, sp.pitch_cents / 1200) : 1;
  const known = t && ((t.note && t.note.f) || t.played || t.f0
    || (renderedParams && renderedParams.f0));
  if (known) return { hz: known * bowed, exact: true };
  const f1 = data.meta && data.meta.f1;
  return f1 > 0 ? { hz: f1 * bowed, exact: false } : null;
}

function showPitch(data) {
  const p = data.audio ? pitchOf(data) : null;
  basePitch = p && p.hz;
  $("sound-pitch").textContent = !p ? ""
    : `${p.exact ? "" : "≈ "}${noteName(p.hz)}`
      + `${p.to ? ` ${p.back ? "⇄" : "→"} ${noteName(p.to)}` : ` · ${p.hz.toFixed(1)} Hz`}`;
  $("sound-pitch").title = !p || p.exact ? "" : "The model's nominal fundamental; what you hear can sit a little off it.";
}

// ── the waveform ────────────────────────────────────────────────────────────────────────────
const waveCv = $("waveform");
let wavePeaks = null;

function measureWave() {
  wavePeaks = null;
  if (!audioSamples || !audioSamples.length) return;
  const n = waveCv.width, per = audioSamples.length / n;
  wavePeaks = new Float32Array(2 * n);
  for (let c = 0; c < n; c++) {
    let lo = 0, hi = 0;
    const end = Math.min(audioSamples.length, Math.ceil((c + 1) * per));
    for (let i = Math.floor(c * per); i < end; i++) {
      if (audioSamples[i] < lo) lo = audioSamples[i];
      if (audioSamples[i] > hi) hi = audioSamples[i];
    }
    wavePeaks[2 * c] = lo; wavePeaks[2 * c + 1] = hi;
  }
}

function drawWave() {
  const g = waveCv.getContext("2d"), W = waveCv.width, H = waveCv.height, mid = H / 2;
  g.clearRect(0, 0, W, H);
  if (!wavePeaks) return;
  const at = audioPosition();
  const head = at === null ? -1 : (at * audioFs / audioSamples.length) * W;
  for (let c = 0; c < W; c++) {
    g.fillStyle = c <= head ? "#4cc2ff" : "#3d6d8c";
    const top = mid - wavePeaks[2 * c + 1] * mid * 0.95;
    g.fillRect(c, top, 1, Math.max(1, (wavePeaks[2 * c + 1] - wavePeaks[2 * c]) * mid * 0.95));
  }
  if (head >= 0) { g.fillStyle = "#ffcf5c"; g.fillRect(head, 0, Math.max(1, W / 900), H); }
}

function sizeWave() {
  const ratio = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  const w = Math.round(waveCv.clientWidth * ratio), h = Math.round(waveCv.clientHeight * ratio);
  if (w === 0 || (w === waveCv.width && h === waveCv.height)) return;
  waveCv.width = w; waveCv.height = h;
  measureWave();
  drawWave();
}
new ResizeObserver(sizeWave).observe(waveCv);

let waveLive = false;
(function follow() {
  const playing = !!audioSrc;
  if (playing || waveLive) drawWave();      // once more after the end, to clear the playhead
  waveLive = playing;
  requestAnimationFrame(follow);
})();

waveCv.addEventListener("click", (ev) => {
  if (!audioSamples) return;
  const at = (ev.offsetX / waveCv.clientWidth) * audioSamples.length / audioFs;
  playAudio(Math.max(0, at));
});

$("volume").value = recall("volume", 0.8);
$("volume").addEventListener("input", () => {
  if (masterGain) masterGain.gain.setTargetAtTime(+$("volume").value, audioCtx.currentTime, 0.01);
  remember("volume", +$("volume").value);
});

// Mono 32-bit float WAV: the samples exactly as the page got them.
function wavBytes(samples, fs) {
  const v = new DataView(new ArrayBuffer(58 + 4 * samples.length));
  const text = (at, s) => { for (let i = 0; i < s.length; i++) v.setUint8(at + i, s.charCodeAt(i)); };
  text(0, "RIFF"); v.setUint32(4, 50 + 4 * samples.length, true); text(8, "WAVEfmt ");
  v.setUint32(16, 18, true); v.setUint16(20, 3, true); v.setUint16(22, 1, true);
  v.setUint32(24, fs, true); v.setUint32(28, 4 * fs, true);
  v.setUint16(32, 4, true); v.setUint16(34, 32, true); v.setUint16(36, 0, true);
  text(38, "fact"); v.setUint32(42, 4, true); v.setUint32(46, samples.length, true);
  text(50, "data"); v.setUint32(54, 4 * samples.length, true);
  for (let i = 0; i < samples.length; i++) v.setFloat32(58 + 4 * i, samples[i], true);
  return v.buffer;
}

$("download-wav").addEventListener("click", () => {
  if (!audioSamples) return;
  const note = basePitch ? "-" + noteName(basePitch).split(" ")[0].replace("♯", "sharp") : "";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([wavBytes(audioSamples, audioFs)], { type: "audio/wav" }));
  a.download = `${payload.model}${note}.wav`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
});

// ── the keyboard ────────────────────────────────────────────────────────────────────────────
const KEY_COUNT = 37;                            // three octaves, C to C
const COMPUTER_KEYS = "KeyA KeyW KeyS KeyE KeyD KeyF KeyT KeyG KeyY KeyH KeyU KeyJ KeyK KeyO KeyL KeyP Semicolon".split(" ");
const MAX_VOICES = 24;
let lowKey = 36;                                 // the MIDI number of the leftmost C
let keysMode = "play";
const voices = new Map();                        // who is holding it -> { src, gain, midi }
const ringing = [];                              // every source still sounding, oldest first

// Set pitch needs a pitch control on the page: the musical controls, with the pitch as the input.
function canTune() { return !sliders.f0.closest("[hidden]"); }

function drawKeys() {
  const box = $("keyboard");
  box.replaceChildren();
  const isBlack = (m) => [1, 3, 6, 8, 10].includes(m % 12);
  const whites = 22, w = 100 / whites;
  const base = basePitch ? Math.round(midiOf(basePitch)) : -1;
  let x = 0;
  for (let i = 0; i < KEY_COUNT; i++) {
    const midi = lowKey + i, black = isBlack(midi);
    const b = document.createElement("button");
    b.type = "button";
    b.tabIndex = -1;                             // the computer keys are the way in without a mouse
    b.className = `key ${black ? "black" : "white"}${midi === base ? " base" : ""}`;
    b.dataset.midi = midi;
    b.style.left = `${black ? (x - 0.31) * w : x * w}%`;
    b.style.width = `${black ? 0.62 * w : w}%`;
    const name = noteName(hzOf(midi));
    const letter = i < COMPUTER_KEYS.length ? COMPUTER_KEYS[i].replace("Key", "").replace("Semicolon", ";") : "";
    b.textContent = letter + (midi % 12 === 0 ? `\n${name}` : "");
    b.setAttribute("aria-label", name);
    if (!black) x++;
    box.append(b);
  }
  $("octave-label").textContent = `${noteName(hzOf(lowKey))}–${noteName(hzOf(lowKey + KEY_COUNT - 1))}`;
}

function lightKey(midi, on) {
  const el = document.querySelector(`.key[data-midi="${midi}"]`);
  if (el) el.classList.toggle("down", on);
}

function fadeVoice(v, seconds) {
  const now = audioCtx.currentTime;
  v.gain.gain.cancelScheduledValues(now);
  v.gain.gain.setTargetAtTime(0, now, seconds / 4);
  v.src.stop(now + seconds);
}

function noteOn(holder, midi, velocity) {
  if (voices.has(holder) || !audioSamples || !basePitch) return;
  lightKey(midi, true);
  if (keysMode === "tune") {
    voices.set(holder, { midi });
    if (!canTune()) return;
    setSlider("f0", hzOf(midi));
    setSoundName(null);
    updateLambdaHint();
    render();
    return;
  }
  const out = audioOut();
  const src = audioCtx.createBufferSource(), gain = audioCtx.createGain();
  src.buffer = audioBuffer();
  src.playbackRate.value = hzOf(midi) / basePitch;
  gain.gain.value = velocity;
  src.connect(gain);
  gain.connect(out);
  const v = { src, gain, midi };
  src.onended = () => {
    gain.disconnect();
    const i = ringing.indexOf(v);
    if (i >= 0) ringing.splice(i, 1);
  };
  // The same key again takes its string back, as on an instrument; past the limit the oldest goes.
  const again = ringing.find((o) => o.midi === midi && !o.fading);
  const oldest = ringing.filter((o) => !o.fading);
  const drop = again || (oldest.length >= MAX_VOICES ? oldest[0] : null);
  if (drop) { drop.fading = true; fadeVoice(drop, 0.06); }
  src.start();
  ringing.push(v);
  voices.set(holder, v);
}

function noteOff(holder) {
  const v = voices.get(holder);
  if (!v) return;
  voices.delete(holder);
  if (![...voices.values()].some((o) => o.midi === v.midi)) lightKey(v.midi, false);
  if (v.src && !v.fading && !$("let-ring").checked) { v.fading = true; fadeVoice(v, 0.2); }
}

function allNotesOff() { for (const h of [...voices.keys()]) noteOff(h); }

function shiftOctave(by) {
  allNotesOff();
  lowKey = Math.min(84, Math.max(12, lowKey + 12 * by));
  drawKeys();
}

function showKeys() {
  const usable = !!(audioSamples && basePitch);
  $("keys-card").classList.toggle("off", !usable);
  document.querySelectorAll("#keys-mode button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.keys === keysMode));
    if (b.dataset.keys === "tune") b.disabled = !canTune();
  });
  $("keys-note").textContent = !usable ? "This sound has no pitch to play from."
    : keysMode === "tune" ? "Each key computes the real note at that pitch."
    : "Keys replay this sound faster or slower, like a sampler. Set pitch computes the real note.";
}

$("keys-mode").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-keys]");
  if (!b) return;
  keysMode = b.dataset.keys;
  showKeys();
});
$("octave-down").addEventListener("click", () => shiftOctave(-1));
$("octave-up").addEventListener("click", () => shiftOctave(1));

// Mouse and touch: every finger holds one key and may slide to the next.
const keyUnder = (ev) => {
  const el = document.elementFromPoint(ev.clientX, ev.clientY);
  return el && el.classList.contains("key") ? +el.dataset.midi : null;
};
$("keyboard").addEventListener("pointerdown", (ev) => {
  ev.preventDefault();
  $("keyboard").setPointerCapture(ev.pointerId);
  const midi = keyUnder(ev);
  if (midi !== null) noteOn("p" + ev.pointerId, midi, 0.8);
});
$("keyboard").addEventListener("pointermove", (ev) => {
  const held = voices.get("p" + ev.pointerId);
  if (!held || keysMode === "tune") return;      // a slide must not start a render per key
  const midi = keyUnder(ev);
  if (midi === null || midi === held.midi) return;
  noteOff("p" + ev.pointerId);
  noteOn("p" + ev.pointerId, midi, 0.8);
});
for (const type of ["pointerup", "pointercancel"]) {
  $("keyboard").addEventListener(type, (ev) => noteOff("p" + ev.pointerId));
}

// The computer keyboard, by position rather than letter so it is a piano on any layout.
document.addEventListener("keydown", (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const tag = ev.target.tagName;
  if (tag === "SELECT" || (tag === "INPUT" && ev.target.type === "text")) return;
  if (ev.code === "Space") {
    if (tag === "BUTTON" || tag === "SUMMARY" || ev.target.type === "checkbox") return;
    ev.preventDefault();
    if (!ev.repeat) playAudioBtn.click();
    return;
  }
  if (ev.repeat) return;
  if (ev.code === "KeyZ") shiftOctave(-1);
  else if (ev.code === "KeyX") shiftOctave(1);
  else {
    const i = COMPUTER_KEYS.indexOf(ev.code);
    if (i >= 0) { noteOn(ev.code, lowKey + i, 0.8); ev.preventDefault(); }
  }
});
document.addEventListener("keyup", (ev) => noteOff(ev.code));
window.addEventListener("blur", allNotesOff);

// Arrow keys on the pitch slider go by semitones; its 0.01 Hz step is for typed values.
sliders.f0.addEventListener("keydown", (ev) => {
  const by = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[ev.key];
  if (!by) return;
  ev.preventDefault();
  const m = midiOf(+sliders.f0.value);
  setSlider("f0", hzOf(by > 0 ? Math.floor(m + 0.01) + 1 : Math.ceil(m - 0.01) - 1));
  setSoundName(null);
  onControlChange("f0");
});

// ── MIDI ────────────────────────────────────────────────────────────────────────────────────
if (navigator.requestMIDIAccess) {
  $("midi-connect").hidden = false;
  $("midi-connect").addEventListener("click", async () => {
    let access;
    try { access = await navigator.requestMIDIAccess(); }
    catch (e) { flash($("midi-connect"), "MIDI refused"); return; }
    audioOut();
    const listen = () => {
      let n = 0;
      for (const input of access.inputs.values()) { input.onmidimessage = onMidi; n++; }
      $("midi-connect").textContent = n ? `MIDI: ${n} input${n === 1 ? "" : "s"}` : "MIDI: nothing plugged in";
    };
    access.onstatechange = listen;
    listen();
  });
}

function onMidi(ev) {
  const [status, a, b] = ev.data;
  const kind = status & 0xf0, holder = `m${status & 0x0f}.${a}`;
  if (kind === 0x90 && b > 0) noteOn(holder, a, b / 127);
  else if (kind === 0x80 || kind === 0x90) noteOff(holder);
}

// ── a finished render ───────────────────────────────────────────────────────────────────────
document.addEventListener("scene", (ev) => {
  const data = ev.detail;
  showPitch(data);
  if (basePitch) {
    const m = Math.round(midiOf(basePitch));
    // Follow the sound only when its own note has left the keyboard.
    if (m < lowKey || m >= lowKey + KEY_COUNT) lowKey = Math.min(84, Math.max(12, 12 * Math.floor(m / 12)));
  }
  drawKeys();
  showKeys();
  for (const v of voices.values()) lightKey(v.midi, true);
  measureWave();
  drawWave();
  for (const id of ["waveform", "download-wav"]) $(id).hidden = !data.audio;
  // A browser lets a page sound only after a click or a key press on it.
  const allowed = !navigator.userActivation || navigator.userActivation.hasBeenActive;
  if (data.audio && $("auto-play").checked && allowed) playAudio();
});

// ── boot ────────────────────────────────────────────────────────────────────────────────────
buildPresets();
buildMySounds();
drawKeys();
showKeys();
{
  const q = new URLSearchParams(location.search);
  setView(q.get("view") || recall("view", "play"));
  $("auto-play").checked = recall("autoplay", view === "play");
  $("auto-play").addEventListener("change", () => remember("autoplay", $("auto-play").checked));
  // A link opens what it names. With none, the Play view opens on a sound rather than on the
  // Lab's lossless reference string.
  if (!q.has("model") && view === "play") openSound(PRESETS[0][1][0][0], PRESETS[0][1][0][1]);
  else render();
}
