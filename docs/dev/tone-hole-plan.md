| a cone's pull on its tube's own note, blown at 0.4 and 0.51, without the lay and with it | -0.5 to +4.8 cents; -5.7 to +1.8 |
# Tone holes: open them and the note goes up

Asked for by the human, 2026-12-29. The core is done, and so are six holes under
the fingers on the reed page (§6), on a cylinder or a cone (§10).

## 1. What a hole is

To a wave much longer than the hole is wide, a T-junction (Keefe 1982): a branch to the side, and a
small *negative* mass in the tube, where the main flow finds more room. For a hole of radius `b` through
a wall `t` in a bore of radius `a`, `d = b/a`, the T is five lengths:

| length | what | formula |
|---|---|---|
| `t_a` open | the bore's own air, shortened | `(-0.35 + 0.06 tanh(2.7 t/b)) b d²` |
| `t_a` shut | | `(-0.12 - 0.17 tanh(2.4 t/b)) b d²` |
| `t_i` | the air turning in | `(0.822 - 0.095d - 1.566d² + 2.138d³ - 1.640d⁴ + 0.502d⁵) b` |
| `t_m` | the gap between a disc and a round tube, less the same outside | `g(a) - g(a+t)`, `g(r) = b²/8r (1 + 0.207 (b/r)³)` |
| `t_r` | the air moving outside | `0.8216b - 0.47b (b/(a+t))^0.8` |

Lefebvre and Scavone (JASA 131, 2012), Dalmont, Nederveen and Joly (JSV 244, 2001) and Nederveen et al.
(1998). **The originals were not read**: the numbers are as printed in arXiv 2409.04853, app. B. That paper
scales the side branch by the *bore's* impedance; it must be the *hole's* (arXiv 1207.5490, eq. 25).
Checked independently: both `t_a` meet at `-0.29 b d²` in a deep hole, which cannot know whether it is
shut; `t_i` and `t_r` tend to the flanged pipe's `0.82 b`; `t_m` against its integral.

## 2. The ruler

`physsynth_analysis::tone_hole`: transfer matrices, Kirchhoff's walls in bore and chimney, Levine and
Schwinger's openings, `t_m` integrated. It shares the published fits with the core and nothing else, so
it cannot say how good the fits are.

## 3. The model

`physsynth_core::tone_hole`, `Params::with_tone_holes`. All parts positive, so passive whatever the fits.

- **Side branch:** mass, spring, and with no finger on it mass and `open_end`'s circuit. The chimney
  splits a third and two thirds: a shut hole then has its right volume *and* first mass.
- **Negative mass:** a segment lighter by `f` is the old one with `M(1-f)/f` *beside* it. A lighter segment
  in the explicit scheme would break `lambda = 1`. The share is spread over the hole's width, so it
  works on any grid.
- **That mass must be rubbed too.** Without the segment's own drag, a steady flow leaks into the loop of
  the two and dies over seconds. It showed only as 3e-8 in the kick bar (now 2e-14).
- **Between two nodes** a hole hangs on both, behind a mass `z(1-z)M`: exactly the air between. Without
  it the first note of six open holes was 1.6 to 3.1 cents off at `N = 128`; with it, under 0.1.
- **The solve** is one symmetric tridiagonal system over the nodes the holes touch, factored once.

A hole must lie between the second and the last-but-one node, clear of its neighbours; a reed at node 0
and an open end at node `N` keep their own scalar solves.

## 4. How close

Peaks of the input impedance, 16 mm by 0.6 m, six holes over the lower half, `N = 256`, cents from the
ruler (`cargo run --release -p physsynth-core --example tone_hole_probe`):

| hole radius, wall, open | peak 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 2.5, 4 mm, 0 open | 139.3 Hz: +0.02 | +0.00 | +0.01 | +0.00 | -0.00 | +0.00 | +0.00 | +0.00 |
| 2.5, 4 mm, 1 open | 148.4 Hz: +0.05 | +0.04 | +0.07 | +0.08 | +0.08 | +0.06 | +0.02 | +0.00 |
| 2.5, 4 mm, 6 open | 228.9 Hz: +0.08 | +0.15 | +0.60 | +0.35 | +0.30 | +0.17 | +0.16 | +0.10 |
| 4.0, 4 mm, 0 open | 139.4 Hz: +0.09 | +0.02 | +0.03 | +0.02 | +0.02 | +0.02 | +0.02 | +0.03 |
| 4.0, 4 mm, 1 open | 152.4 Hz: +0.13 | +0.09 | +0.15 | +0.21 | +0.30 | +0.38 | +0.22 | +0.05 |
| 4.0, 4 mm, 6 open | 240.1 Hz: +0.09 | +0.18 | +0.47 | +2.37 | +1.22 | +1.11 | +1.08 | +0.70 |
| 5.5, 4 mm, 0 open | 139.6 Hz: +0.23 | +0.05 | +0.07 | +0.07 | +0.06 | +0.09 | +0.07 | +0.12 |
| 5.5, 4 mm, 1 open | 155.0 Hz: +0.27 | +0.18 | +0.31 | +0.51 | +0.82 | +1.48 | +1.44 | +0.30 |
| 5.5, 4 mm, 6 open | 245.8 Hz: +0.10 | +0.32 | +0.78 | +3.89 | +7.81 | +4.32 | +5.11 | +4.20 |
| 4.0, 10 mm, 0 open | 138.9 Hz: +0.09 | +0.02 | +0.04 | +0.03 | +0.03 | +0.05 | +0.05 | +0.10 |
| 4.0, 10 mm, 1 open | 149.3 Hz: +0.12 | +0.02 | -0.04 | -0.19 | -0.36 | -0.45 | -0.25 | +0.04 |
| 4.0, 10 mm, 6 open | 232.9 Hz: +0.07 | -0.14 | -1.49 | -1.80 | -1.95 | -1.33 | -1.79 | -1.51 |

**Not in the model:**

- `t_i` grows with frequency (eq. B8). With 4 mm walls it is most of the later
  columns: with that term off in the ruler too, they shrink with the grid. A passive stand-in would ring somewhere in the audible band.
- A deep chimney is one spring, not a tube: part of what the 10 mm row shows.
- Sound going from hole to hole outside. In neither model nor ruler, so not in the table.
- A hole's jets when blown hard, and a finger pad's give.

## 5. Bars

Twelve in core's `tests/tone_hole.rs`, four in the ruler's module.

| claim | measured |
|---|---|
| first three peaks, five fingerings and a second gas and tube; the first of a wide hole in a thin wall | ≤ 0.45 c, heights within 0.5% |
| a hole anywhere between two nodes, 7 mm apart | ≤ 0.17 c |
| the steps against the solved impedance, a kick at 4 frequencies | 2e-14 |
| books: two shapes, three pairs of ends, walls or not, `lambda` 1 and 0.7 | < 1e-10 |
| widest holes, `lambda = 1`, 20,000 steps | never grows |
| the air blown in leaves by the openings | < 1e-6 |
| a reed, breath at half closing, 0 / 2 / 4 / 6 open | 137.7 / 161.9 / 191.3 / 233.3 Hz, 22 to 45 c flat of the tube |

**Plants, each red (15):** the outside left out of `t_m`; the open `t_a` for the shut; the negative mass left out, or not
rubbed; no air between nodes; the hole's flow given to the wrong node; the chimney split in halves; either mass or the
spring of the chimney not rubbed; no spring; the node's walls left out of the solve; the bore's radius taken from the
node before; a fixed density in the spring; the thin wall's excess dropped. The last was red only as a hole wrongly accepted
until a wide hole in a thin wall joined the peaks (-1.8 c planted, +0.2 c not).

`tube_resonance` counts partials as peaks of `wind_tuning::input_impedance` once a tube has holes: past
the frequency where open holes let the wave by, they are no longer evenly spaced.

## 6. On the reed page

Six holes under six fingers, on the cylinder with real losses. Request key `fingers`, six letters from the
reed down: `x` a finger on its hole, `o` one lifted; without it the page is as it was. Hole and wall are the tube's
proportions (half its width, half its radius).

**The fingers only open and shut holes.** Tube and holes follow from the other controls alone, so that lifting
one finger after another from the open end plays a major scale:

- *Musical controls:* the pitch is the note with every finger down, and the scale is what the reed **plays**. It
  pulls each note flat by its own amount, and one allowance for all left up to 28 cents. So the server
  plays all seven, moves each hole by what its note missed, and repeats until all are within 1 cent
  (`viewer/src/fingers.rs`). Two to nine seconds on four cores; the last instrument is remembered,
  so the next fingering takes about two. Another breath or reed is another instrument, as for the tube's length.
- *Physics controls:* the length is given, and the scale is the tube's own notes', solved in core
  (`RealTube::with_scale`).

Measured at 0.5 s, reed 2500 Hz: within 1 cent of the scale from 10 to 24 mm wide, 65 and 147 Hz, breath
0.4 to 1. Refused, with the reason: a tube too wide for its length (the semitone's two holes would overlap; 16 mm
at 300 Hz), one so narrow the reed finds no note (8 mm at 147 Hz), a cone or a bell. After four rounds
the page draws what it has and says how many cents off the note is.

Bars: `viewer/tests/fingers.rs` (six), core's `the_holes_are_placed_for_a_scale`, two browser cases that also
check the pitch named beside the play button.

**Plants, each red (12):** a step of the scale; the fingers counted from the wrong end; one reach for every finger;
the reach backwards; the hole's width; holes not moved after playing; the scale played with another step count than
the render; the remembered instrument blind to the reed, or to the tube; the render named by the lowest note; the
expected note blind to the holes; the physics page's fingers never lifting. The one before last passed until a
reed too gently blown to speak had a bar.

## 7. Next: the human's call

- **Holes on the bell,** and on the bore page. (The cone's are done, §10.)
- **The curled reed as the page's default** (§14)? It is there to be chosen; the page still opens on §13's.

## 8. Fingers that move during a note

Asked for by the human, 2026-12-30. `Params::with_fingers(Finger { rim, lift })` puts one over every hole;
`Bore::move_fingers(&heights)` before a step puts them at those heights (m); `ReedBore` passes it on.

**The physics.** A finger at height `g` leaves a flat ring-shaped slit from the hole's radius `b` to the finger's
`b + w`. Its air is in series with the hole's: a mass `rho ln(1 + w/b) / (2 pi g)` and a viscous drag
`6 mu ln(1 + w/b) / (pi g^3)` (both less their value at `lift`, so a lifted finger is no finger). The hole's own
small differences between open and shut (§1) follow the share of the outflow's mass that is the hole's own.

**The step.** The drag is one more resistance in the trapezoidal branch, passive at any height. When a finger has
moved, every mass that changed keeps its momentum, not its flow. That changes its energy: the finger works
against the suction under it. `Bore::finger_work` books it, so energy + wall loss - finger work is constant.
A finger that lands stops the flow; the air outside rings on alone.

**Bars**, twelve in core's `tests/moving_fingers.rs` and one beside the code:

| claim | measured |
|---|---|
| a finger at rest, up or down, is the still hole | to the bit |
| books, three fingers thrown about, one from end to end in a step | 7e-15 |
| a jar leaks under a finger 18 and 25 µm up as through a slit | time constant to 4 digits |
| a jar rings on the mass in the slit | 1e-3 or better |
| a slow finger keeps a ringing jar's energy over its pitch (Ehrenfest), down and up an octave | 5e-5 |
| a finger 1e-9 m from down is as good as down, and lifting only raises the note | 0.009 c |
| the air outside rings on after a finger lands; a hovering finger only takes energy; a kick is answered as the impedance says | |
| a reed slurs up a tone and back in 15 ms each: the three notes against the still fingerings' | 0.13 c |

**Plants, 20 red:** the slit's mass doubled, its drag doubled or going as `g^2`, a fixed density, half its rim, the
lifted finger still felt; the flow kept instead of the momentum, the walls' memory not following; the work of a mass
that changes, or of a landing, not booked, a landed finger's flow kept, the drag's heat lost, the reed's book without
the work; the drag left out of the impedance; the outside silent once a finger lands; no blend between the open and
shut shapes; the masses beside the bore's left as they were; fingers forgotten when walls are added; all starting up;
no check that a hole can open. Three passed until they had bars of their own (the memory, the outside, the blend).
Not clamping a height above the lift changes nothing.

**Not modelled:** the air the finger itself pushes (a key's pop), the jet through a narrow slit, and how a hovering
finger covers the outside of the hole.

## 9. Moving fingers on the reed page

Request key `play`, with `fingers` as the first note: `slur`, to the next note halfway; `trill`, back and forth with it,
`trill_rate` notes a second (2 to 20); `scale`, through every note from there on; `hold`, or no key, the page of §6 to the
last number. The next note is the lowest finger that is down, lifted; with every finger lifted already they
come down instead. `finger_ms` (5 to 100, 20 unless asked) is how long a finger takes, setting off and arriving gently, over 10 mm. Its pad reaches
3 mm past the hole.

Such a render may last 3 s, a held one still 1 s. The holes are placed by runs of at most 0.5 s. Each note is
read on its own; one too short to read is named by what the same fingers play held. What the page says of the sound (level, spectrum, beating)
is said of the last note, if it stands alone for 0.1 s. The picture shows the first finger to move, and the
energy book has the fingers' work in it.

Measured, reed 2500 Hz, 16 mm, D3: slur and scale notes within 0.4 cents of the same fingerings held; books to 1e-13.
Bars: `viewer/tests/slurs.rs` (six; the slur's notes also by a Fourier reading), three browser cases.

**Plants, 15 red:** fingers that never move, move late, or lift from the reed down; no way down from the top; a trill that does not
return; the travel time or the trill's rate ignored; a finger that moves at one speed; the fingers' work off the
books, or with the wrong sign; the picture taken at the end; the spectrum of the whole run (it passed until the scale's
last note had a bar); a note read into the next; short notes not played held; a held note let past 1 s. Building the
tube with the last fingering changes nothing: the fingers are put right before the first step.

## 10. Holes on the cone

Asked for by the human, 2026-12-31. The scheme needed nothing: a hole already took the tube's radius where it is.

**The ruler** is `physsynth_analysis::tone_hole::tapered_impedance`: Kirchhoff's equations marched along any profile, each
hole the T it is in a cylinder as wide as the tube there. Against a cylinder's matrices 1e-7; against a spherical
wave in a cone with next to no walls 4e-3 or better. A cone's slope under the hole itself is in neither model nor ruler.

**The holes** are half as wide as the tube where they are, so on the page's cone the lowest is about twice the highest,
through one wall all along (half the narrow end's radius). `RealTube::with_scale` places them as before.

Measured with `cargo run --release -p physsynth-core --example cone_holes_probe`:

- *Against the ruler,* 8 to 20 mm at the narrow end, 0.3 to 1.2 m, 0, 1, 3 and 6 open: the first peak within 0.41 cents.
  The second is within 1.7 up to 6 open but for the widest for its length (8 mm at 0.3 m, 16 mm at 0.6 m), where past
  the open holes' cutoff it is 10 cents off, or two peaks run into one. That is the inner length's growth again (§4).
- *The reed* (2500 Hz, breath 0.4 to 0.7; N = 128): at breath 0.51 every note of the scale is the lowest register's from 12 to
  20 mm. From 0.6 some notes jump an octave, not the lowest first: at 16 mm, 0.6 m it is re. On an 8 mm cone the reed pulls
  by hundreds of cents.

**On the page** `fingers` and `play` go with `shape: "cone"`; a bell is still refused. When a note of the scale jumps
or is silent at the breath asked for, the page names it. `widths_mm` replaces `width_mm` in the payload.
A cone too wide for its length (12 mm at 0.3 m, 20 mm at 0.6 m) is refused: the semitone's holes would overlap.

**The placing took more rounds.** Moving a cone's hole changes how far the reed pulls its note, so a round can leave
0.6 of the miss: 13 mm at 196 Hz was still 5 cents out after four, and is within 1.5 after eight, the limit now. A
secant step was tried and overshot, by 24 cents beside a jump. An instrument takes 3 to 6 seconds.

Bars: two in the ruler's module, two in core's `tests/tone_hole.rs`, four in the viewer's `tests/fingers.rs`, browser cases
`reed_cone_holes` and `reed_cone_scale`.

**Plants, each red (12):** every hole as wide as the narrow end's; a wall that thickens with the tube; a hole keeping its
first width when moved; the bore's radius, the air between nodes and the mass beside taken from the closed end; the
radius from the open one; one width in the payload; the lost notes unnamed, or the played ones named; a bell let
through; four rounds. The step a hole is moved by is only the search's speed: halved, it finds the same holes.

## 11. A melody

Asked for by the human, 2026-12-31. `play: "melody"` plays what `melody` lists: notes apart by spaces, each `do` to `ti`
or a fingering's six letters, then `:` and its beats unless that is 1 (`do re mi:2 xxxoxx:0.5`). The beats share out
`audio_duration`, up to 8 s, on a step budget of its own (900 000). At most 64 notes. `fingers` says only that there are holes; on
the page the finger row is what the button adds to the text. The same note twice running was one longer note until
the tongue (§12). Everything else is §9's.

Measured at D3, reed 2500 Hz, N = 128: thirteen notes in 5 s, and leaps up to do-ti, within 0.3 cents of the
same fingerings held on the 16 mm cylinder; 3.5 cents on the 12 mm cone at a quarter second a note.

Bars: three in the viewer's `tests/slurs.rs`, browser case `reed_melody`.

**Plants, each red (5):** the same note twice left as two; every note one beat long; the shortest note's time taken as
the average; the step budget of the other plays; the melody starting on `fingers`.

## 12. The tongue

Asked for by the human, 2026-12-31. `physsynth_core::tongue`, `reed::Params::with_tongue(Tongue { stiffness, resistance, away })`;
`ReedBore::move_tongue(height)` before a step puts its face there, over the reed's rest; negative presses.

**The physics.** A soft pad, a spring and a dashpot side by side, that pushes the reed shut and never pulls it.
The breath stays on. With the channel shut the tube rings out on its own losses; lifted, the reed springs back and speaks again.

**The step.** The spring's energy is `psi^2 / 2`, `psi` stepped beside the reed at its centred velocity, and the force is the mean
of `psi` before and after. The reed's next place stays linear in the pressure drop, so the scalar solve is the same
with other coefficients, and passive at any stiffness. Away from the reed the step is the old one to the bit. What the player
puts in by moving it is booked (`State::work`), and what it takes (`State::loss`). A meeting is counted from the first step
that starts in contact, so the face is misplaced by up to about a step of its travel.

**On the page** the melody has `'` before a note to tongue it, and `-` for a rest. The same note twice running is always tongued.
`tongue_ms` (15 to 100, 40 unless asked) is how long the tongue stays between two notes, taken from the first; for a rest it
stays the rest. It takes 5 ms to come and 5 to go. The fingers change under it, there by the time it lifts. It is pressed until the
still reed is a tenth past shut, whatever the reed. A melody starts with a note and may end on a rest; what is
said of the last note is said of it alone, not of the silence after. Payload: `meta.holes.tongue` (its way to the reed, a frame each),
`until` for each note, and a `tongue` channel in the energy book.

**The tongue's numbers are chosen, not measured:** 3000 N/m and 0.3 N s/m, near critical damping on a 2500 Hz reed.

Measured:

| claim | measured |
|---|---|
| books, pressed, thrown about, jumping between two steps, fingers moving too | 1.3e-13 of the breath |
| held on the reed: rings, dies and settles on both springs and dampings, against the closed form | 4e-4 of the swing |
| pushed steadily: how far the reed follows behind | 7e-4 |
| snatched away: the reed goes back on its own spring | 1.4e-4 |
| a stopped note, half a second on; started again | -94 dB; the same pitch to 0.001 cents |
| the page's tongued notes against the same fingers held; a rest of 0.4 s | 0.2 cents or so; -71 dB |

**A rest is not silent on the grid.** At `lambda = 1` the ripple at half the sample rate loses nothing to the walls, so a stopped tube
keeps it: 31 dB under the note on a 64-segment tube, at 22 kHz. The page's sound is filtered below that, and the page
already warns when half the sample rate is in hearing.

**Not modelled:** the tongue's own mass, and a breath that changes as the tongue works.

Bars: seven in core's `tests/tongue.rs`, six in the viewer's `tests/slurs.rs`, browser case `reed_tongued`.

**Plants, each red (33).** *Core:* the spring's growth within a step or the dashpot left out of the solve; the tongue's speed ignored
or one-sided; its heat, its work's sign, or what the spring held at parting wrong in the books; the spring kept at
parting; a tongue that pulls; one put on the reed with its spring slack; the force from one side of the step; its energy left
out; the air not feeling the stiffer reed; the reed's last place undragged; the force not divided; one that starts on the reed.
*Page:* a tongue that never moves, comes slowly, or presses no harder on a stiff reed; the fingers waiting for the note; the same
note or a marked one slurred; a rest that ends early, is too short, or is forgotten at the end; a note said to last under the tongue;
the tongue off the books or with the wrong sign; its time ignored; the picture taken at the finger; and the last note's
level, beating or spectrum read on into the silence. Two passed until they had bars of their own: starting on the reed, and the silence.

## 13. The lay

The human's go-ahead, 2027-01-01. `physsynth_core::lay`, `reed::Params::with_lay(Lay { stiffness, exponent, loss })`.

**The physics.** Once shut, the reed meets the mouthpiece: a spring that only pushes and a dashpot that grips as hard as the
spring is squeezed, `F = K e^a (1 + c e')`, `e` being how far past shut it is (Hunt and Crossley). Without it a reed blown
at 0.8 of its closing pressure went 0.25 mm past shut, on an opening of 0.4 mm.

**The step.** The spring's force is its energy's change over the change of `e` from the last step to the next, as the mallet's is, so
it never pulls and its work is exact at any stiffness. The tongue's way of stepping was not used: it drops what is left in the
spring at parting, which is nothing much for a tongue and would be a loss every cycle for a beating reed. The dashpot's grip is
taken where the reed is now, so it only adds damping. What is left is one equation in the reed's next place, always rising;
solved by Newton inside a bracket, and then the old scalar solve runs once more with the force known, so the books are as tight
as before. A reed clear of the lay has the old step to the bit.

**The numbers.** The exponent 2 and the damping 2 s/m are those of Chatziioannou, Pàmies-Vilà and Hofmann (JASA Express Lett. 4,
033201, 2024). **The stiffness is chosen, not measured:** 2e9 N/m². Theirs (1.97e6, in units that do not fit their equation as
printed) goes with a contact that starts at an opening of 0.16 mm; this one starts at shut.

**On the page** "When it shuts" is simple or real (`lay`: `none` or `wood`). Real is the page's default (the
human's call, 2027-01-02); simple is the old page to the bit, and what a request naming no `lay` still gets, as the frozen payloads
do. An old link that names none opens on the real one. The
musical controls tune the tube for the reed as chosen. Payload: `meta.lay` (`past_shut_um`, `push_N`, both of the settled last note),
`budget.lay_frac`, and a `lay` channel in the energy book.

Measured:

| claim | measured |
|---|---|
| books: beating, tongued, fingers moving, `K` from 3e3 to 3e7 | 8e-14 of the breath |
| the same at `K` = 1e9 N/m, a stone | 8e-11 |
| a blow without loss: speed back; depth, against the closed form | 1e-6; 1e-4 |
| a blow with loss: speed back; depth | 2e-4; 2e-4 |
| blown past shut and pressed by the tongue: the springs balance | 6 digits |
| the page's lay at 0.8 of the closing pressure: how far past shut | 0.015 mm, from 0.25 |
| the note, for the reed turning back sooner | 16 cents up; 0.3 at 0.51 |
| the same note on 64, 128 and 256 segments | within 0.3 cents |

**The heat is small:** 1% of the breath, blown hard. The level hardly moves.

**Not modelled here:** the reed curls onto a real lay from its root, so it stiffens before it is shut. That is §14.

Bars: five in core's `tests/lay.rs`, six in the viewer's, browser cases `reed_lay`, `reed_lay_tongued` and `reed_no_lay`.

**Plants, each red (22).** *Core:* the dashpot out of the solve, halved, or without the exponent; its heat unbooked or
booked from the wrong place; the spring's energy left out or taken at one step; its force too small, not felt by the air, pointwise,
or taken where the reed would have gone; the solve deaf to the jet or to the reed's sweep; the last place taken for the one before; the
midpoint used too widely; the lay at the wrong height. *Page:* the sweep or the tuning search without it; its heat off the
books; on unasked; the push read on into a rest; the opening shown for the depth.
Marking the reed as touched when it is not changes no bit.

## 14. The reed curls onto its lay

The human's go-ahead, 2027-01-02. `physsynth_core::curl`, `reed::Params::with_curl(Curl { reach })`, with §13's lay or without.

**The curve is measured.** Gazengel, Dalmont, Gaillard, Brasseur and Taillard (Acta Acustica 9, 5, 2025) pressed 24 tenor-saxophone reeds
slowly shut and fitted the opening `s` (of that at rest) against the pressure `x` (of `P_M`, which would shut the plain spring): `1 - x`
up to `1 - a`, then the parabola `(1 + a - x)²/4a`, and shut at `1 + a`. Turned round, the lay's own share of the pressure is a perfect
square, `(√a - √s)²` below `s = a`.

**The one number** is `a`, their elbow pressure over their closing pressure: 0.40 for classic cane reeds of both strengths, 0.35 and 0.33 for
the jazz cut (read off their figures 13 and 14, so to a few per cent). The page's is 0.4. A clarinet reed agrees: Dalmont, Gilbert and Ollivier
(2003) saw theirs leave the straight line a little below 40 of 73 mbar, which makes `a` about 0.45.

**The step** is §13's, the energy's change over the opening's. In `√s` the quotient divides out, so no small difference is left in it. Both
pushes are found in the one solve. The reed pushes while the channel is open now, and across shut, where the stiffness jumps, Newton
can go to and fro for ever (it did, for one step in 36000 of one note, and the books showed it: 3e-9). After a dozen steps the solve halves its bracket instead.

**On the page** a third choice of "When it shuts": `lay=curl`, §13's lay and this. `gamma` is still over the plain spring's closing pressure, so a
steady breath shuts this reed at 1.4. Payload: `meta.lay.curl` (`from_mm`, `shuts_at`, and `time`, the part of the note it is
on the lay). It stores and gives back, so the energy book has no new channel.

Measured:

| claim | measured |
|---|---|
| held by a steady breath: the opening, against their equation, `a` from 0.15 to 1 | 1e-5 of the rest |
| let go without loss: how far in; the period, against a quadrature | 2e-5; 4e-6 |
| books: beating, tongued, fingers moving, `a` from 0.1 to 1 | 5e-13 of the breath |
| the note on 64, 128 and 256 segments | within 0.1 cents |

**What it does,** on the page's cylinder (0.55 m, 96 segments) against §13's reed:

| `gamma` | pitch | level | shut, of the time |
|---|---|---|---|
| 0.38 | the same | the same | never; never |
| 0.42 | +0.6 cents | -0.4 dB | never; never |
| 0.51 | +5.1 | -0.6 | 37%; never |
| 0.6 | +5.7 | -0.1 | 46%; 1% |
| 0.7 | +4.3 | 0 | 47%; 10% |
| 1.0 | +1.6 | 0 | 49%; 48% |

So it is a reed of ordinary breaths that hears it: it starts to beat later, and leaks a little where the other was shut.

**Not modelled:** the curled reed is lighter as well as stiffer; it opens a little differently from how it shuts; it gives up no heat to the
lay before it is shut. The measurement is of a slow reed and says nothing of these. The reeds were a saxophone's.

Bars: six in core's `tests/curl.rs`; in the viewer's `tests/lay.rs` one of its own and two widened; browser case `reed_curl`.

**Plants (16), 14 red:** the push unsquared, pointwise, with a wrong coefficient, without its shut part, unfelt, a tenth too small, from the wrong
last place, or needing §13's lay; the energy wrong, without its shut part, off the books, or taken at one step; the solve without its
halving; a reach of nothing let in. Green: a wrong or missing slope for Newton, which costs steps and finds the same place.
