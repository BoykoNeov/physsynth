# Tubes with a shape: cones, then flares

Every wind sound so far is a clarinet's: a cylinder closed at the reed, sounding the odd harmonics and
overblowing at the twelfth. A saxophone or an oboe is a cone, sounds them all and overblows at the
octave. The human chose this direction on 2026-12-29, cones first, then a flared bell.

**Status: DONE 2026-12-29** — the core (§4), the cone on the pages (§7) and the bell (§8).

---

## 1. The physics

In a tube of radius `r(x)`, `ψ = r p` turns Webster's equation into `ψ'' + (κ² − r''/r) ψ = 0`.

- **A cone** has `r'' = 0`: a wave travels undistorted, and only the closed end sees the shape, as
  `ψ' = (r'/r) ψ`. Its partials solve `κ cos κL + (r'/r)₀ sin κL = 0`, running from a cylinder's
  1 : 3 : 5 to a pointed cone's 1 : 2 : 3.
- **A flare** `e^{mx}` or `cosh mx` has `r''/r = m²` everywhere: nothing below `c0 m` travels.

The ruler is `physsynth_analysis::horn`: these closed forms, and for walls, which have none once the
layer changes along the tube, an integration of Kirchhoff's equations from the closed end.

**One pressure per cross-section.** For a cone that is exact, if `x` is read as the slant length and `S`
as the spherical cap. For a wide or fast flare it is a low-frequency theory, and nothing here
measures where it stops.

## 2. The scheme

Nothing in the step changes. The bore already carried its areas as arrays; `Params::tapered` fills them:

```text
S_{l+½} = π r_l r_{l+1},     C_l ρ0c0² = (h/4)(S_{l−½} + 2S_l + S_{l+½}),  an end keeping its own half
```

- **A cone's interior is exact at `λ = 1`:** the update is d'Alembert's leapfrog for `ψ`. (The
  recommendation that opened this batch said a cone would lose that. With these areas it does not.)
- **Any shape is stable to `λ = 1`:** Gershgorin's bound, weighted by `1/r`, is `4/h²` at every node
  whatever the radii.

Walls take each segment's and node's own radius; the branch tables are dimensionless, so they are the
same ones. Each open end is its own circuit at its own radius.

## 3. Part 0 — what the probe measured

`cargo run --release -p physsynth-analysis --example cone_probe`. Tube 0.6 m, `λ = 1`, `N = 64`, cents
off the exact partials 1 and 12, and the largest stable `λ`:

| areas | cone 6–24 mm | cone 1–19 mm | exponential 6–36 mm |
|---|---|---|---|
| midpoint, `C = hS` (the obvious one) | +0.13, +0.34; **0.99957** | +0.14, +1.88; **0.985** | +0.18, +0.25; **0.9998** |
| geometric, `C = hS` | +0.07, +0.22; **0.9997** | +0.03, +1.04; **0.990** | +0.18, +0.25; **0.9998** |
| midpoint, cell volume | −0.04, −0.05; 1.00002 | −0.09, −0.21; **0.9992** | −0.09, −0.12; 1.00008 |
| **geometric, cell volume** (taken) | −0.04, −0.11; 1.00008 | −0.02, −0.51; 1.00008 | −0.09, −0.12; 1.00008 |

Bold is unstable at `λ = 1`, the only setting the wind pages use. The one taken is not always the most
accurate, but it is the only one stable on every shape. What error it has comes from the closed end's half cell
and is second order.

## 4. The core (done 2026-12-29)

`bore::Params::tapered`; `wall_loss` with a layer per place; `wind_tuning::tube_resonance` for any
shape, by marching the scheme's own nodes at a complex frequency. Equal radii are the cylinder bit for
bit, and a cylinder still goes the way it did.

**Bars** (`crates/physsynth-core/tests/cone.rs`, 12):

| claim | measured |
|---|---|
| a pulse runs up a cone for 150 steps and keeps its shape | < 1e-11 |
| books close: 4 shapes (one jagged, neighbours 3× apart), 7 pairs of ends, walls or not, `λ` 1 and 0.7 | < 1e-10 |
| partials of two cones and two flares, `N` 64 → 128 | ≤ 0.12 c, falling by 4 |
| the response to a kick, against the equations marched in the test, every radius in its place | ≤ 4.5e-13 |
| what the walls pull, against Kirchhoff's integrated tube, on three shapes and two gases | 0.01 c of 98 |
| a solved resonance, put back into those equations | ≤ 5.5e-14 left over |
| a tube read backwards | < 1e-12 |
| the reed's balance on a cone | 4.1e-15 |

**Plants, each red:** the segment area from the mean radius; `C = hS`; either end's node gain taken from
the other; either end's compliance rate left a cylinder's; the left opening's radius or `Z0` taken from
the right; the scalar radius from the left end; the reed's half cell left a cylinder's, and its gain
from the far end; every wall layer the first one; a segment's wall radius from its left node, or from the
arithmetic mean; the solver's end admittance off its average, and its end node's walls from the closed
end. The left opening's two are red on the backwards tube alone. The last was red nowhere until it got its
own bar: a solved resonance must leave nothing over in the equations as the test writes them.

## 5. A reed needs the rest of the cone

A cone must be cut short to be blown, and a cut cone is not harmonic: 6 mm opening at 0.02 over 0.6 m has
partials 1 : 2.22 : 3.55, and the reed drops the first and plays the second at a moderate breath.
Real mouthpieces hold about the air of the missing tip. Given that much:

| cone | tip's air in a mouthpiece | second over first | plays, at breath 0.4 / 0.5 / 0.7 |
|---|---|---|---|
| 6 mm, slope 0.02, 0.6 m | none | 2.22 | 1st (sharp) / 2nd / 2nd |
| | half | 2.15 | 2nd / 1st / 2nd |
| | all | 2.09 | 1st / 1st / 2nd |
| | 1.5 times | 2.06 | 1st / 1st / 1st |
| 4 mm, slope 0.03, 0.6 m | all | 2.01 | 1st / 1st / 1st |

It needs no new model: the mouthpiece is a wider stretch at the start of the same profile. Blown harder,
a cone jumping to its second register is what the instrument does, but on a page it reads as a wrong note.

## 6. What the human decided (2026-12-29)

- **The control:** one switch, *cylinder* or *cone*, the cone's shape set for the player.
- **The mouthpiece:** always there on a cone, with a line on the page that says so.

## 7. The pages (done 2026-12-29)

Request key `shape` (`"cylinder"`, absent = cylinder, or `"cone"`), on a tube with real losses only;
a request without it answers exactly as before. `wind_tuning::Shape::Cone` is the geometry.

**Fixed proportions, not a fixed angle**, so the shape stays the same while the pitch search changes the
length, and its ideal partials go exactly as `1/L`. The width is the narrow end's: a clarinet reed
on a narrow opening is pulled hundreds of cents flat, so a width set at the wide end would mostly be a
control for that.

**The mouthpiece** is a straight stretch as wide as the narrow end and a third as long as the missing
tip, which is the tip's air exactly. It adds no step in the outline.

**How far the cone opens** was measured, with this mouthpiece, at 8 to 22 mm, 0.3 to 1.2 m and breath
0.4 to 0.9:

| wide end over narrow | second, third partial over first | 16 mm, 0.6 m plays, at breath 0.4 / 0.51 / 0.6 / 0.7 |
|---|---|---|
| 2.5 | 2.11, 3.38 | 1st / 1st / 1st / 2nd |
| **3.5** (taken) | 2.03, 3.14 | 1st / 1st / 1st / 2nd |
| 4.5 | 2.01, 3.06 | 1st / 1st / 1st / 3rd |
| 5.5 | 2.01, 3.03 | 1st / 2nd / 2nd / 3rd |

At 3.5, tubes of 12 and 16 mm hold their lowest note at the page's default breath (0.51) at all three
lengths; at 4.5 and 5.5 a short one does not.
Without the mouthpiece the 3.5 cone's partials are 1 : 2.17 : 3.42.

**Blown hard it jumps an octave.** The physics page says so and names the note it hears; the musical
page refuses and says to blow more gently. The width stops at 20 mm (70 mm at the open end, where the
plane wave is alone up to 6 kHz).

**The ring-time window had to double.** A cone's partials stand one first partial apart, not two, and
in the old window a neighbour put a measured ring time 5% off.

**Bars:** three in core's `tests/cone.rs` (the geometry; the ideal partials against the closed form of
a cylinder running into a cone, 0.05 cents; the tuned length) and six in the viewer's
`tests/wind_musical.rs`. Browser cases `bore_cone`, `reed_cone`, `reed_cone_hard`.

**Plants, each red:** the mouthpiece half as long as the tip; the cone's slope not steepened for it; the
ideal partials taken with the real open end; the search started from a cylinder's note; the jump never
flagged; the note looked for beside the first partial after a jump; the ideal length taken from
`c0/4L`; the old ring-time window; the width limit. One survived, harmlessly: the note reader
centred on `c0/4L`, which it only searches around, two octaves each way. Two more survived until a
bar was written for each: the step budget counted on a cylinder, and the page's pitch check listening at `c0/4L`.

## 8. The flared bell (done 2026-12-29)

The human's calls: a cylinder ending in a bell, not a flare from end to end, and the limit of the
one-pressure theory measured first.

**The ruler** is `physsynth_analysis::flare`: the whole sound field in a rigid flaring tube, over the
modes of a disc (Pagneux, Amir and Kergomard, JASA 100, 1996). One mode is the bore's theory. Leaving
modes out costs one over their number, so four and eight are extrapolated; that is within 0.6% of ten and twenty. The
mouth is taken two ways, held at `p = 0` and running into an endless tube, and the larger error counts.

**What it says** (`cargo run --release -p physsynth-analysis --example flare_probe`): the whole field
puts every partial tried up to 4 kHz flat of the theory's. The error is there from the first partial and largest just above the bell's
cutoff; it does not simply grow with frequency. It falls about as the square of width over length. Worst of
partials 1 to 6, 8 and 12, in cents:

| opens, over the last | 16 mm, 0.3 m | 16 mm, 0.6 m | 16 mm, 1.2 m | 20 mm, 0.6 m |
|---|---|---|---|---|
| 3 times, 0.15 | 24 | 5.4 | 1.4 | 8.3 |
| **3 times, 0.25** (taken) | 16 | 4.2 | 1.1 | 6.6 |
| 4 times, 0.1 | 46 | 19 | 4.4 | 37 |
| 4 times, 0.2 | 57 | 12 | 3.1 | 18 |
| 4 times, 0.3 | 42 | 8.0 | 2.0 | 12 |
| 5 times, 0.2 | 72 | 21 | 5.5 | 32 |

So the bell opens 3 times over the last quarter: a real clarinet's opens nearer 4, and there the theory is
wrong by more than the 5 cents the pages warn at. Its ideal partials are 1 : 2.98 : 4.86 : 6.59 : 8.21. A reed
on it held the lowest note at breath 0.4 to 0.8, 8 to 20 mm and 0.3 to 1.2 m, but for one silence
(20 mm, 1.2 m, breath 0.4).

**The page asks the ruler itself**, for each render's own tube, at up to sixteen partials, and names the
last frequency within 5 cents, or says that even the lowest is not. No fitted rule. A tube with a bell may be 4 to
20 mm wide. It is `shape: "bell"`, on real losses only, and `RealTube` builds it.

**Not measured:** the open end. It is still a thin pipe's as wide as the mouth (Levine and Schwinger), and
the air sees a flared lip.

**Bars:** five in `flare.rs` (a spherical wave in a wide cone solves the equations; one mode against the
closed form; the field's books; a corner at the throat; the shift against solved resonances), five in
core's `tests/bell.rs`, six in the viewer's `tests/wind_musical.rs`. Browser cases `bore_bell`,
`bore_bell_steep`, `reed_bell`.

**Plants, each red:** the bell's share; an exponential for the `cosh`; its slope; the coupling transposed;
an evanescent mode taken as travelling; no extrapolation; the resonance's slope from the straight part
alone; the shift's sign; one mouth only; a looser limit; the whole tube for its straight part; the limit
one partial on; the odd-harmonic verdict left on. Two survived until a bar was written: the tube's higher modes left out at the
throat, and a reed on a bell looked for beside the tube's own note (29 cents out on a short tube with a soft reed).

## 9. Next

Tone holes were chosen (`docs/dev/tone-hole-plan.md`). After them, not chosen: a lip reed for the bell, or the flared mouth's own radiation.
