# Real losses in the wind tube

The bore's wall loss is a flat `−2σU` drag and its bell a plain resistor. Both were declared
placeholders (`crates/physsynth-core/src/bore.rs`, module header). The consequence is audible: every
partial rings for exactly the same time, which no tube does. The human chose this direction on
2026-12-28.

**Status: DONE 2026-12-29.** The walls (§6), the open end (§7) and the pages (§8).

---

## 1. The physics

**Walls.** Air at a wall is held still (viscosity) and at the wall's temperature (heat). For a
tube much narrower than a wavelength this has a closed form (Kirchhoff; Zwikker & Kosten). With
`F = 2J1(z)/(z J0(z))`, `z² = −jx`, `x_v = ωa²/ν`, `x_t = Pr·x_v`, per metre:

```text
Z = (jωρ0/S) / (1 − F(x_v)),      Y = (jωS/ρ0c0²)(1 + (γ−1) F(x_t))
```

**The key fact: both are exactly infinite sums of positive first-order relaxations**, over the
zeros of `J2` and `J0`:

```text
1/(1−F(x)) = 1 + 8/(jx) + Σ 4/(j²_{2,n} + jx)        F(x) = Σ 4/(j²_{0,n} + jx)
```

Each term is a resistor and an inductor (or capacitor) with positive values, so each is passive on
its own and any finite set of positive terms is too. `8/(jx)` is Poiseuille's steady drag. `x` is
dimensionless, so **one table of terms serves every tube, radius and gas**.

**The open end** (slice 2). An unflanged pipe radiates as `(ka)²/4` and holds an extra
`0.6127a` of air (Levine & Schwinger 1948; their `0.6133` is a hand integration, a little high). A
resistor in parallel with an inductor has both limits and is passive — but see §7, it is not enough.

## 2. The scheme

Per segment `j`, `β = ν/a²`, branches `(w_i, s_i)` with memory flow `q_i`; per node, `β_t = β/Pr`,
branches with memory pressure `π_i` (centred averages barred):

```text
M (U⁺ − U⁻)/k + 8βM Ū + Σ w_i β M (Ū − q̄_i) = −Δp,       (q_i⁺ − q_i⁻)/k = s_i β (Ū − q̄_i)
C (p⁺ − p⁻)/k + Σ (γ−1) w_i β_t C (p̄ − π̄_i) = −div U,    (π_i⁺ − π_i⁻)/k = s_i β_t (p̄ − π̄_i)
```

Every memory variable is local, so each segment and node is still a closed-form scalar update, and
the interior CFL `λ ≤ 1` is unchanged.

**The energy needed a new spelling.** The bore's cross-time `½M U⁺U⁻` does not telescope to a
sign-definite loss once `U` is damped: its step change is `½k U^{n+½}(fⁿ + fⁿ⁺¹)`, not a square.
Take the loss back out of the product and it does. With `f` the loss,

```text
Eⁿ = ½ Σ C p² + ½ Σ M U⁺(U⁺ + (k/M) Δp) + ½ Σ M (w_i/s_i) q_i² + ½ Σ C (γ−1)(w_i/s_i) π_i²
```

equals the old energy when `f = 0`, is positive under the same CFL, and changes by exactly
`−k(Ūf + …)`, a sum of squares, for walls and bell together. (The flat `σ` keeps its old energy, whose
monotone fall is observed rather than guaranteed.)

## 3. Part 0 — what the probe measured (2026-12-28)

`cargo run --release -p physsynth-analysis --example wall_loss_fit`. The ruler is
`physsynth_analysis::tube`, which evaluates `F` by a continued fraction and so never sees a
Bessel zero.

**How many terms.** Worst relative error of the complex kernel over `x ∈ [0.1, 1e7]` (a 20 mm
tube at 20 kHz is `x = 3.4e6`):

| terms | exact sum cut short, viscous / thermal | fitted, viscous / thermal |
|---|---|---|
| 8 | 1.00 / 1.00 | 3.4e-2 / 5.1e-2 |
| 10 | 1.00 / 1.00 | 9.3e-3 / 1.5e-2 |
| 12 | 1.00 / 1.00 | 2.4e-3 / 4.0e-3 |
| **14** | 0.99 / 0.99 | **5.9e-4 / 1.0e-3** |
| 16 | 0.99 / 0.99 | 1.4e-4 / 5.0e-4 |
| 512 | 0.78 / 0.78 | — |

Cutting the exact sum short is useless; fitting converges by a factor of four per two terms. The
fit runs in the logarithms of `w` and `s`, so it cannot leave the passive cone. **14 taken** (the
agent's call): 0.1% of a wall effect of 31 cents is 0.03 cents.

**What the walls do.** Exact theory, closed–open tube, ideal open end; shift against the lossless
partial, and ring time:

| tube | partial 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| L 0.5, a 8 mm (the page's default) | −26.9 c, 0.416 s | −15.5, 0.240 | −12.0, 0.186 | −8.9, 0.139 | −6.1, 0.096 |
| L 0.584, a 7.5 mm (D3) | −31.0 c, 0.422 s | −17.8, 0.244 | −13.8, 0.189 | −10.3, 0.141 | −7.1, 0.097 |
| L 2, a 8 mm | −54.1 c, 0.833 s | −31.0, 0.481 | −24.0, 0.372 | −17.9, 0.278 | −12.3, 0.191 |

**The loss is also a pitch.** A `√ω` loss carries an equal reactance, so the walls pull every
partial flat, the low ones most: the series is no longer harmonic, by 13 cents between the first two
partials at D3. Attenuation at 1 kHz agrees with the textbook `3e-5 √f / a` to 1%.

## 4. Order of work

1. **The walls, core** — `wall_loss.rs`, the bore's optional walls, the reed on such a bore.
2. **The open end, core** — a passive circuit, against Levine–Schwinger.
3. **The pages** — with the human's answers to §5.

With no walls asked for, the bore must stay bit-for-bit what it was.

## 5. Questions for the human, before slice 3

**Answered 2026-12-29:** the control becomes the **width**; real losses are the **default in musical
mode** and a **switch in the physics controls**.

- Musical mode today sets one ring time, exact at every partial. With real walls the tube's width
  sets the ring times. Should the control become the bore's **width**, or stay a ring time at the
  fundamental, from which a width is solved?
- Should real losses be the pages' default, or a switch?

## 6. Slice 1 — the walls, core (done 2026-12-28)

`bore::Params::with_walls(WallAir)`; the branches in `crates/physsynth-core/src/wall_loss.rs`. The
bore books what the walls take (`Bore::wall_loss`), so `energy() + wall_loss()` is conserved, and
`energy()` alone only falls. Refused beside the flat `sigma`. The reed rides on such a tube with one
change: its flow moves the mouthpiece node by `1/node_gain` as much, because the thermal layer
stiffens the node.

**Bars** (`crates/physsynth-core/tests/wall_loss.rs`, 7):

| claim | measured |
|---|---|
| air + bell + walls conserved: 8 rigs, every kind of end, down to a 20 µm capillary; energy never rises | ≤ 8.6e-13 |
| a kicked mode's response at ten complex frequencies, against the scheme's closed form | ≤ 8.4e-14 |
| the same against the exact theory, as a share of the walls' effect | ≤ 2.7e-4 |
| a struck partial's pitch, against `tube::resonance` | within 0.1 c of a 104 c pull |
| its ring time | within 0.2% |
| the reed's balance, with walls and a bell | 6.1e-14 |

**A reed on the default tube plays 15 cents flatter for the walls**: between the first partial's 27
and the second's 15, because the note is locked to all of them at once.

**The transform bar is the one that pins the coefficients.** A 1% error in one branch weight is
red there and nowhere else. Every other bar passes on it, the books included: any positive table
conserves. It is also the cheap way to test a many-branch linear scheme to rounding: no eigenvalue
problem over 28 memories a node, and no fit to a decaying tail.

**Plants, each red:** Poiseuille's 8 as 7; the Prandtl number dropped; `γ` for `γ − 1`; one weight
off 1%; the node gain missing from the right bell, the left bell and the reed; the kinetic term off by
0.1%; the heat memory never advanced; the density hard-wired; the memory surviving a fresh start.
The left bell's was red on the two-belled rig alone, and the reed's on its own balance alone.

## 7. Slice 2 — the open end, core (done 2026-12-29)

`End::Unflanged`; the circuit in `crates/physsynth-core/src/open_end.rs`; the ruler in
`physsynth_analysis::open_end`, which evaluates Levine & Schwinger's integrals.

**The planned resistor and inductor are too coarse.** Worst relative error of the end's impedance:

| circuit | `ka ≤ 0.5` | `≤ 1` | `≤ 2` | `≤ 3.8` |
|---|---|---|---|---|
| resistor ∥ inductor | 1.4e-2 | 6.6e-2 | 0.23 | 0.58 |
| Bauer's four parts | 2.1e-2 | 6.3e-2 | 0.13 | 0.17 |
| **Aarts's, five resonant branches** (arXiv 2612.05873, table 1, B) | | | | **1.1e-3** (7.3e-4 to 3.5) |

Taken: the third. Every part is positive, so it is passive whatever its accuracy, and it is
dimensionless, so one table serves every tube. Each branch is trapezoidal and local to the end node:
the node's solve stays scalar and `λ ≤ 1` is unchanged. What the coils and capacitors hold is in
`energy()`; what the resistors take is `radiated_energy()`.

**The ring times are no longer a closed form, but still an exact condition.**
`wind_tuning::tube_resonance` solves the scheme's own resonance for a complex frequency, for any loss
but the flat `sigma`, and `RealTube::length_for` finds the length a pitch asks for.

**Bars** (`crates/physsynth-core/tests/open_end.rs`, 10): the books close to 3.2e-14 on eight rigs;
the simulated end's admittance is the circuit's to 5.3e-14 at real and complex frequencies; a run rings at
the solved resonance to 1e-6 in pitch and 1e-4 in ring time; the partials are the exact theory's:

| tube | partial | pull | off the theory by | ring time, scheme / theory |
|---|---|---|---|---|
| L 0.5, 16 mm (the page's default) | 1 | −43.6 c | 0.09 c | 0.4213 / 0.4199 s |
| | 2 | −32.3 c | 0.05 c | 0.2370 / 0.2363 s |
| | 8 | −23.3 c | 0.02 c | 0.0816 / 0.0814 s |

**A wide tube is not a long ring.** Walls lose less in a wide tube, the end loses more, so the high
partials peak and turn (at D3, ring times of partials 1, 3 and 5):

| width | 1 | 3 | 5 |
|---|---|---|---|
| 4 mm | 0.109 s | 0.049 | 0.036 |
| 16 mm | 0.449 | 0.192 | 0.134 |
| 30 mm | 0.834 | 0.289 | 0.163 |
| 40 mm | 1.078 | 0.292 | 0.142 |
| 80 mm | 1.507 | 0.158 | 0.061 |

**Plants, each red:** `M` as 0.6133; one inductor off; the sound speed hard-wired; a branch's memory
dropped; the capacitor's step halved; the loss off by 1%; the sign of the held flow; the memories
surviving a fresh start; the node gain missing at either end; the solver off 1%. The admittance bar
alone sees the dropped memory, the fresh-start bar alone the last-but-two, and the books alone the
left end's gain.

## 8. Slice 3 — the pages (done 2026-12-29)

`crates/physsynth-viewer/src/wind.rs`, shared by both pages. Request keys: `losses` (`"real"` or
`"flat"`, absent = flat; musical mode is always real) and `width_mm` (4–40, default 16, the old fixed
bore). A flat request answers bit for bit what it always did (the frozen payloads). The tube's
walls are a third booked channel beside the sound that left. The bore page draws each partial's ring
time, measured on the render against the solved one; both name the tube's own partials.

**A long render broke the `1e-10` bar.** 1.5 s at N = 256 is 75 million small wall losses. Drift at
4, 16 and 40 mm: added one by one 4.5e-11, 3.3e-10, 1.8e-10; once a step 1.3e-13, 1.8e-12, 1.4e-14;
once a step and compensated, as built, 1.2e-13, 9.2e-14, 9.2e-15.

**The harmonic panel must sit on the note.** In the physics controls the reed's panel sat on `c0/4L`,
which the note a reed plays on a real tube misses by over 80 cents; its window is a few bins wide. On a real tube it now sits on the note read off the render.

**The grid buzz is mostly gone** (`wind-mapping-plan.md` §7): 45 Hz at N 64 reads −36 dB. It is
still loud on a 40 mm tube blown hard, and the warning stays. Squeaks remain on 4 mm tubes near
the onset.

**Bars** (`crates/physsynth-viewer/tests/wind_musical.rs`, 16) and browser cases `bore_real`,
`reed_real`. Plants, each red:
the width ignored; the found length ignored; the walls missing from the bore's book, and from the
reed's; the walls' total not compensated; the reed's panel on the tube instead of the note; either
page naming `c0/4L`; the lossless end radiating; musical mode on the flat tube.
