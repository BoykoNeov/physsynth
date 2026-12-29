# Scientific hurdles — the register

> **What this is.** Every open *scientific* problem in the project in one place: what is known,
> the evidence (with the file or plan section that measured it), and a costed approach where one
> exists. The migration's *porting* findings live in `docs/dev/rust-migration-findings.md`; this
> file is about the physics and the numerics, and it exists because the open problems were spread
> over twenty memory notes, fourteen plan documents and a handful of docstrings, each recorded
> "not fixed" in its own place and none listing the others.
>
> **How to read the status column.** *Fixed* — closed with code and a test. *Accounted for* — the
> oracle predicts it exactly, no test asserts it is gone. *Refused, measured* — a configuration
> the model declines at construction, on evidence. *Open* — a real gap with a proposed approach.
> *Deferred* — a stage this project has not reached (real-time, plugin).
>
> Started 2026-09-02. Add a row when a batch records a defect; move it, never delete it.

## 0. Summary table

| # | Hurdle | Where it lives | Status |
|---|--------|----------------|--------|
| 1 | DG Jacobian `(v,v)` block cancelled two `O(1)` terms at musical strain | `string_geometric` | **Fixed 2026-09-02** (§1) |
| 2 | Room energy books were a tolerance rather than exact across the port | `airbox` (Rust) | **Fixed 2026-09-02** (§2) |
| 3 | An exact-equality assertion is a claim about every rounding and threshold on its path. First instance: NumPy's own transcendentals disagree with libm by an ulp on some CPUs, so a read-out asserted exactly across languages fails on one runner and passes on another. **Second instance 2026-09-06, no transcendental and no language boundary**: a scale-invariance asserted `== 0.0` held on Windows and read `3.52e-13` on Linux, because the physics is homogeneous of degree one and the *solver* is not — a 0/0 Taylor-branch threshold and a bracketed root find carry absolute scales | `airbox.mode_frequency`, four `pow`s, one `tan`, `exp`, `cos`/`sin`; `mallet.VkPlate` + `collision`'s scalar solve | **Both symptoms cleared** (2026-09-03, 2026-09-07 — the second after nineteen red runs on one test); the **rule** stays live and got wider (§3) |
| 4 | The θ-scheme suppresses every discrete decay rate by `1/(1+θk²Q)`; "highs die faster" turns over past mode ~32 | `string_damped`, `string_stiff`, both plates | Accounted for; fix derived, not built — and the **payoff claim is FALSIFIED 2026-09-06**: the rate suppression and the scheme's *pitch* flattening are one factor and its square root, so a mode's decay is never audibly wrong before that same mode is most of a semitone flat, and the turnover never lands closer than **330 cents** from in tune over 90 realistic configurations. The observations all stand; "an audible payoff in the whole register" does not (§4) |
| 5 | The von Kármán Picard iteration stops contracting at large amplitude / high strain / high `fs` — the gong-on-a-string, the gong in a room and grid coarsening all die there | `plate.VKPlate`, `connection`, `airbox` | Open, **narrowed 2026-09-06** — the `1/h⁴` mechanism is falsified, a third of the wall was the sweep cap, and Newton is **built** behind `couple_method` (default still Picard), the boundary is **mapped** (2–4× in amplitude; a root is a resolved *plate* only where the **deflection** is smooth), and the **gong on a string is no longer iteration-bound** — two of this row's three scenes were misfiled (one was never built), and the **wrapper block is gone 2026-09-06** — the room seam drives the model's own kernel against the loaded factorization, so the gong in a room runs under Newton too, and its wall moves ~1.6-1.9x in amplitude depending on the grid. **The default moved 2026-09-07** and it is a *fallback*, not a flip: `couple_method="auto"` runs the sweeps and re-solves with Newton only where they fail, so a converging step is bit-identical to the old default and Part 0's canonical 60-thickness wall now converges (§5) |
| 6 | The geometrically exact string blows up past `λ_long ≈ 5–10`, and `h`-refinement makes it worse | `string_geometric` | **Explained 2026-12-29, and fixed as an option**: the scheme's conserved energy stops bounding the motion at `λ_long = 1.066`, and `Params::with_theta_long(0.5)` makes it bound it at any. The earlier "convergence edge" at 4 was a stopping rule asking for less than rounding leaves, fixed too (§6) |
| 7 | A point port's added mass is a grid quantity: refinement makes it *worse* | `airbox.RoomPort` | Refused, measured — `radius` has no default (§7) |
| 8 | At `λ = 1/√3` the room's corner mode is defective: broadband content grows linearly while the energy stays flat | `airbox` | Accounted for — a flat energy is not a stability certificate here (nor in §6's under-resolved band, found 2026-09-03) (§8) |
| 9 | The conserved total is blind to a wrong coupling constant; `radiated == injected` is blind to half of them | every coupled scene | Accounted for — three detectors, jointly (§9) |
| 10 | Aliasing around every nonlinearity | bow, reed, mallet, VK plate, both nonlinear strings | Mitigated by oversampling; no anti-aliased scheme (§10) |
| 11 | Twenty ARPACK oracles were not bit-reproducible run to run | `analysis/modal.py` | Fixed in §24.9 — kept here as the pattern (§11) |
| 12 | Raw physics is not a musician's interface (parameter mapping) | `string_tuning`, `coupled_tuning`, `coupled_plate`, `plate_tuning`, `membrane_tuning`, `wind_tuning`; the viewer's strings (all but the geometric one), plates, drums, gong and cymbal, bore and reed | **Started 2026-10-18** for the damped string (five musical targets, met exactly by the *simulated* string at two partials, the drift of the rest reported and warned) and the same day for the three linear plates (material, thickness or pitch, two ring times — exact on the supported plate, ≤ 0.05 cents on the free ones; a new loss term `σ₁`). The drum followed the same day (a cited head, pitch or tension, two ring times — exact on both shapes; a new loss `σ₁`; a drum-in-a-room page showing the air lower it 2.7–3.9 semitones). The gong and the cymbal followed on 2026-10-19 (a metal, the *settled* pitch or the thickness, two ring times — exact as a strike tends to zero; a hard strike's start and settle read out; the page guarded where the solve cannot settle). The bowed string and the tension string followed the same day (the bow on a tuned string, its bowed pitch read out; the tension string from a cited material and gauge, its *settled* note exact). The ideal string, the stiff string and the three barrier pages followed the same day (the ideal string exact at every partial's ring time, its sample rate following the pitch; the stiff string's anchor stiffness from a one-root quadratic). The strings on a body or a bridge followed on 2026-10-20, tuned *through* the coupling (the note the coupled system plays; both notes where it splits). **Closed 2026-10-20:** the geometrically exact string stays raw, the human's call — its page plays no note. **The winds followed the same day** (`wind-mapping-plan.md`): the tube's pitch and ring time in closed form, exact at every partial; the reed's *played* note by a search on the tube's length, read by autocorrelation (§12) |
| 13 | Which models can ever run in real time | engine, room | Deferred, and now decoupled from the language (§13) |
| 14 | `piston_radiation_resistance`'s `ka < 1e-8` series threshold was about three decades too small: just above it the direct form cancelled catastrophically and was 544% wrong | `core/radiation.py` | **Fixed 2026-09-03** — three Taylor terms below `ka = 3e-2`; worst error 5.24 → 6.7e-13 (§14) |
| 15 | No model states where its own answer stops being in tune, and the boundary is much lower than anyone assumed | every resonator | **Measured 2026-09-06** — two families with opposite signs (implicit errors compound into a hard floor at ~8% of the grid; explicit errors cancel at the magic Courant number), the plate is space-limited at every `fs` the suite uses, and the membrane's ceiling cancellation is **diagonal-only**; the 2-D plate's band was **derived 2026-09-07** by splitting its spectrum by mode family, the **orthotropic** plate measured the same day — one floor in mode index, per-direction only in hertz — and the **membrane's block** the same day too: the 2-D CFL ceiling **is** the minimum over the spectrum of each mode's own cancellation Courant number, so no mode is ever sharp, and a block's worst corner **flips** below the ceiling for every block — the plate's corner rule is inverted on a membrane, not weakened (§15) |

---

## 1. The DG Jacobian's `(v,v)` block — fixed

**What it was.** `GeometricString._dg_jacobian` (and `geo::dg_jacobian`) assembled the
longitudinal-longitudinal entry of the Newton Jacobian as
`chi/2 − 1/2 + (1+v̄_x)(1+v_x⁺)/(2Λ̄²Λ⁺)`: two `O(1)` terms cancelling to an `O(strain²)`
remainder. The memory note recorded 7e-11 relative at strain 1e-3 with `q⁺ = q⁻`; measured on
2026-09-02 against a 60-digit reference with `q⁺ ≠ q⁻` (the case the solver actually sees) it is
worse and grows like `1/strain²`:

| strain | old spelling | new spelling |
|---|---|---|
| 0.1 | 3.9e-11 | 8.5e-16 |
| 1e-2 | 2.4e-9 | 8.2e-16 |
| 1e-3 | 1.2e-6 | 7.3e-16 |
| 1e-4 | 5.8e-5 | 9.7e-16 |

Musical strings sit at 1e-4 … 1e-3, so the Jacobian the Newton solve steered by was wrong in its
fifth digit exactly where the model is used.

**Why it was harmless, and why it was fixed anyway.** The residual defines the root; the Jacobian
only steers the iteration, so no trajectory or energy number depended on it. But §29's finding is
that this model's cost *is* its Newton iteration (a factorization per iteration per step), a
worse Jacobian is more iterations, and the cross-check test in `test_geometric_rotating_wave.py`
(now `crates/physsynth-core/tests/string_geometric_helix.rs`, retirement plan §36) had to block at 1e-8 with a note saying "if this is ever reused where accuracy matters, this is
the note".

**The fix.** With `Λ̄ − 1 = mean(Λ − 1)` the three terms collapse exactly to
`((1+v̄_x)(1+v_x⁺)/Λ⁺ − Λ̄)/(2Λ̄²)`, and with `d = Λ − (1 + v_x)` (the stable third output of
`_stretch_terms`, `d̄ = mean(d)`) the numerator is exactly `−(d⁺(1+v̄_x) + d̄Λ⁺)/Λ⁺`, so

```
J_vv = −a (d⁺ (1 + v̄_x) + d̄ Λ⁺) / (2 Λ⁺ Λ̄²)
```

At `q⁺ = q⁻` this is `−a r²/(2Λ³)`, half the continuum Hessian, which is what the cross-check
asserts — now at 1e-12 like the other three blocks. Both languages spell it identically and the
parity file's `array_equal` on the Jacobian still holds. The general form is the one
`_stretch_terms` already stated: **any quantity that is `O(strainⁿ)` must be assembled from
quantities that are `O(strainⁿ)`**, and a Newton Jacobian is not exempt because it "only steers".

## 2. The room's energy books — fixed

**What it was.** Plan §30 declined to make `AirBox.acoustic_energy`, the per-face wall flux and
the port injection bit-identical across the port, because `np.sum` is pairwise-blocked above
eight terms and the smallest room has exactly eight nodes. §31 found the blocking is one fixed
algorithm and transcribed it (`crate::reduce`) for the ports, whose sums reach the update; the
books were left as a parked tightening for five batches (§31.11, §33.11, §34.10).

**The fix.** `reduce::sum_by` — the same blocking read through a closure, so a computed term
array costs no allocation — now carries all six sums. Measured: `acoustic_energy`, `dissipated`,
`injected` and `energy` are **equal** on all five wall types over 2,000 steps, and the port book
is equal at one node and at 123. The parity assertions moved from `<= 1e-13` to `==`. What that
buys is not a number but a detector: a mis-transcribed booking now fails by a bit instead of
hiding inside a tolerance that was there for a different reason.

## 3. NumPy's transcendentals are not libm — symptom cleared, rule live

**What it is.** Plan §22.1: NumPy computes `sin`, `cos`, `tan`, `exp`, `arcsin` and non-shortcut
`pow` with its own CPU-dispatched SIMD routines, chosen at import from the machine's feature set.
CPython's `math.*` and Rust's `f64::*` call the platform libm. So a value that passes through one
of NumPy's routines and is asserted **exactly** against Rust is a claim about the runner's CPU.

**Evidence.** The parity step of the `rust` CI job has been red on `main` for the last four runs
(2026-08-31 to 2026-09-01, 2 failed of 2,517). On this session's Linux x86-64 box,
`tests/test_rust_parity_airbox.py::test_the_exact_discrete_mode_is_bit_identical_and_so_is_its_frequency`
failed on **unchanged code** at mode `(3,2,2)`: `np.arcsin` and `math.asin` differ by one ulp
(0.4456879574695274 vs 0.44568795746952744) while `sin` agrees — §22.6's "per-function and
per-CPU" exactly.

**The fix taken here.** `AirBox._mu_squared` and `mode_frequency` take the portable spelling
(`math.sin`, `math.asin`, `math.sqrt`), §22.3's manoeuvre a seventh time. The rule is now stated
in one line: **a read-out asserted exactly across languages must not pass through
`np.<transcendental>`; a field quantity may, because it is compared by the physics bars.** The
remaining exposed surface §22.6 enumerated (four `pow`s, one `tan`, one `exp`, three `cos`/`sin`)
is bounded by ulp assertions rather than exact ones and stays as it is.

**Confirmed green 2026-09-03.** The question above — whether the runner's two failures were this
test or a sibling in the same class — is answered by five consecutive green runs of the `rust`
job's parity step (`33739866073`, `33740337663`, `33740757804`, `33747940441`, `33749384028`), and
`tests/test_rust_parity_airbox.py` is in that step's file list. So it was this test, the portable
spellings fixed it, and there is no sibling to chase.

**The rule stands even though the symptom is gone**, and that is the reason this section is not
marked fixed: nothing prevents the next batch from asserting a `np.<transcendental>` read-out
exactly across languages, and the failure would again appear only on a runner with the wrong CPU,
with no local repro (§22.2). The bounded exposure §22.6 enumerated — four `pow`s, one `tan`, one
`exp`, three `cos`/`sin` — is still bounded by ulp assertions rather than exact ones, deliberately.

**And the rule's second instance arrived 2026-09-06, by a different mechanism — the class is wider
than "transcendentals".** `test_mallet_gong.py`'s headline asserted a linear plate's departure from
an exactly scaled response `== 0.0`, on the argument that the exciter is homogeneous of degree one
and the loud/quiet ratio is an exact power of two. It read `0.0` on Windows and a byte-identical
`3.52e-13` on **every** Linux runner, so `main` was red for nineteen consecutive runs (2026-09-06
to 2026-09-07) on one test while every other job stayed green. There is no transcendental in it and
no cross-language comparison: the two trajectories were computed by the same code on the same
machine. What broke the identity is that the *physics* is homogeneous and the *solver* is not — the
discrete-gradient contact force's 0/0 Taylor-branch threshold and the bracketed scalar root find
both carry **absolute** scales, which a four-times-larger trajectory meets at a different place.
Exact power-of-two scaling is necessary and not sufficient, and the fixture-dependence is visible
on the machine that reads zero: `ratio=8` and `strike_velocity=1.5` each read `4.30e-13`. (The
Python file retired 2026-10-06; the bar is native, unchanged at `1e-10`, as
`crates/physsynth-core/tests/mallet_gong.rs::on_a_linear_plate_an_alpha_one_felt_scales_exactly_and_a_gong_does_not`.)

So the generalised rule is **an exact-equality assertion is a claim about every rounding and every
threshold on the path, not about the invariance being tested** — a `sin` on a different CPU and a
tolerance on a different amplitude are two ways for the same assertion to be about the wrong thing.
The remedy is the same one taken here: hold the invariance at the project's tier-1 `1e-10` bar and
state the *separation* from the effect being measured (twelve orders, here) as what carries the
attribution. Correcting the core's tolerance semantics to be scale-relative was considered and
rejected: it would move numbers across the whole contact family, and the absolute Taylor threshold
is model #7's deliberate 0/0 guard rather than an oversight.

## 4. The θ-scheme's rate suppression — accounted for, fix derived

**What it is.** Every implicit θ-scheme string and plate in this project discretizes loss as
`−2σ δ_t· u` (and `+2σ₁ δ_t· δ_xx u`), while the stiffness sits under the θ average. In the modal
domain, with `Q = c²p² + κ²p⁴` the eigenvalue of the linear operator, the per-step energy decay is
`g_m = (1 + θk²Q − σ_eff k)/(1 + θk²Q + σ_eff k)`, so the discrete rate is

```
Γ_m ≈ 2 σ_eff(m) / (1 + θ k² Q_m)        (continuum: 2 σ_eff(m))
```

The denominator grows like `p⁴` with stiffness, so "highs die faster" — the whole point of
model #3 — turns over past mode ~32 at `N = 128, κ = 2` (`docs/memory/damped-string-state.md`),
and the plate family inherits it with a fourth-power denominator. The oracle
`analysis/damping.py` predicts `g_m` exactly, the tests assert the rise only over `[1..16]`, and
the state is recorded as "symptom-cured, not fixed. No test asserts the artifact is gone."

**Why it matters — RETRACTED 2026-09-06, and the retraction is the useful part.** This paragraph
used to read: "Frequency-dependent loss is the model's *audible* claim, and the scheme silently caps
it in the band where a piano's or a plate's partials are densest. It is also the one artifact that a
later calibration against recordings (HANDOFF §6.6, §12D) would fit *around* rather than through."

Both sentences are wrong, for one reason. **The rate suppression and the θ-scheme's frequency
suppression are the same factor.** The lossless amplification factor gives
`sin²(ωk/2) = k²Q / (4(1 + θk²Q))`, so the discrete frequency carries `1/√(1 + θk²Q)` while the
decay rate carries `1/(1 + θk²Q)` — and in the unit a listener uses,

```
pitch error (cents) = 600 · log₂(S)          S = the decay-rate suppression 1/(1 + θk²Q)
```

verified to 0.57 cents over 108 string configurations wherever `S > 0.99`
(`docs/dev/theta-loss-compensation-plan.md` §2). A mode whose T60 comes out 10% long — about one
decay-time JND — is **82 cents flat**, some fifteen pitch JNDs. There is no register in which the
loss artifact is audible first, so it is not "the model's audible claim" and a calibration would be
fitting around the *pitch* error, which the compensation does not touch. The turnover is worse still:
swept over 90 configurations with `(σ₀, σ₁)` derived from real T60 targets, the closest it ever came
to being in tune was mode 26 at **330 cents flat**, a minor third (§2.4 there). The one knob that
fixes both halves is a smaller `k`.

The *observations* in this section all stand — the turnover exists, the rates are suppressed, the
plate inherits it worse. What was falsified is the payoff framing, the same distinction §5's probe
drew when it kept that section's observations and threw out its mechanism.

**The fix, derived (not built).** Pre-compensate the loss operator by the θ-denominator:

```
−2σ δ_t· u        →   −2 (σ₀ I − σ₁ D₂)(I + θ k² 𝓛) δ_t· u
```

In the modal domain `σ_eff → σ_eff (1 + θk²Q)`, and `g_m` becomes `(1 − σ_eff k)/(1 + σ_eff k)`
for **every** mode — the continuum rate up to the bilinear warp `(1/k) ln((1+σk)/(1−σk)) =
2σ(1 + σ²k²/3 + …)`, which is `O(k²)` and mode-independent. Properties, each checkable by the
existing rig:

* **Passivity is kept.** Under simply-supported boundaries `𝓛 = −c²D₂ + κ²D₂²` and `D₂` are
  polynomials in one SPD matrix, so `(σ₀I − σ₁D₂)(I + θk²𝓛)` is SPD and the loss power
  `−⟨δ_t· u, M δ_t· u⟩ ≤ 0` is a sum of squares — the same SBP argument as today, with `M` in
  place of `σI`. On a free plate the operators still commute (both built from the same free
  stiffness), so the argument transfers; on the *guitar outline* it does not automatically and
  must be checked (the masked operators need not commute).
* **The energy form is unchanged** — loss never enters `E^n`, only its rate — so `energy()`,
  every drift bar and every reduction anchor (`σ₁ = 0`, `EA = 0`, `EA = T`) survive as long as
  the compensation is behind a flag that defaults off.
* **The cost is bandwidth.** `A` gains a `D₂³` term: the string's pentadiagonal system becomes
  heptadiagonal (the banded Cholesky takes a bandwidth argument, so this is a constructor change,
  not a solver change); the plate's `splu` does not care.
* **The oracle already exists.** `discrete_damped_mode_decay` returns `g_m` for the uncompensated
  scheme; the compensated one is the same function with `σ_eff (1 + θk²Q)` in place of `σ_eff`,
  and the test that pins the per-mode rate to 5e-4 pins the fix the same way. The test that
  *cannot* exist today — "the rate rises monotonically over the whole resolved band" — becomes
  writable.

**Where it should be built, if it is.** Under plan §6 (the frontier flipped at the end of Phase 2),
new physics is written in Rust first. This is a `Params` flag on `string_damped` and the two plates,
a bandwidth change in `banded.rs` (`kd` 2 → 3, and `apply_ainv` has three external consumers), and
one new oracle branch. `docs/dev/theta-loss-compensation-plan.md` §4 scopes it in five parts.

**It is not "the smallest physics change with an audible payoff in the whole register"** — that
sentence stood here until 2026-09-06 and is retracted above. What a build would still buy is stated
honestly in that plan's §3: the rate's error constant improves by about seven orders of magnitude,
`loss_coefficients_from_T60` starts delivering what it promises (today 2.75% long at its own second
target mode, 19% by mode 40), the coarse-timestep plate's tail stops running 7.4× long, and the
monotone-rate test this section says cannot exist becomes writable. **The human's call, made
2026-09-06: record the finding and do not build it**, and open the wider thread the probe exposed —
that the *pitch* error is what actually bounds every accuracy claim in this project, and no model has
its resolution horizon written down.

## 5. Von Kármán Picard non-convergence — the deep end's wall

**What it is.** `VKPlate.step` solves the conservative coupled step by fixed-point (Picard)
iteration: predictor `2w^n − w^{n−1}`, then sweeps of "Airy solve → bracket → linear solve"
until the relative increment is below `couple_tol` (default 1e-13) or `couple_max_iter` (50)
runs out. Picard contracts only while the nonlinear coupling is small against the linear
operator, and the contraction factor grows with `k²` and with the **strain** — the curvature of the
deflection, of which `(amplitude/thickness)²` is only one factor. It dies three ways, all measured:

* **Amplitude.** `w ≈ 10e` at 96 kHz blows up (76k non-converged steps, overflow — "NOT a
  cascade", `docs/memory/von-karman-plate-state.md`) and converges only at 384 kHz.
* **Geometry.** Shrinking the plate breaks it too; an audio-band string-drivable
  Picard-convergent gong "cannot all hold at this sample rate" (`string-vk-bridge-state.md`).
* **The room.** Coarsening the air grid to buy affordability breaks the plate's fixed point,
  because the room sets `fs` and the plate's `k` with it (72 sweeps at 57.9 kHz, NaN at 33 kHz —
  `air-box-state.md` batch 6).

**Corrected 2026-09-06 — this section said `k² · (amplitude/thickness)² / h⁴`, and the `h` half was
wrong.** `docs/dev/vk-newton-plan.md` §2.2 measured all three legs separately. Refining the grid
**4.3×** at fixed plate size *and fixed absolute strike width* costs two sweeps and then flattens
(12 → 22 max sweeps from `N = 12` to `N = 52`). Shrinking the plate at **fixed `h`** hits the cap
(11 → 50 sweeps from 40 cm to 16 cm). And narrowing the *strike* alone — fixed plate, fixed grid,
fixed peak amplitude — does the same (7 → 11 → 22 → 50 for a 12 / 8 / 5 / 3 cm Gaussian). Grid
refinement is therefore nearly free, and the two observations filed above under "geometry" are one
observation about **curvature**. The observations stand; the attributed mechanism did not.

**And two measurements narrow the wall itself.** A third of it is the 50-sweep **cap** rather than
divergence: of the six failing fixtures, three come back green on the energy bar at a generous cap
and at essentially no wall-clock cost, because the expensive steps are rare — 143, 724 and 76
sweeps, drifts 4.1e-13, 4.3e-13, 6.0e-13 (§2.3, re-drawn as a per-step verdict in §9.3). Only three
are genuine divergence, and in those `ρ` is not a constant: it climbs *through* 1 mid-solve, so the
recoverable failures are the **stalling** ones, which is exactly what a quadratically convergent
step is for. The wall is also decided on step **zero** — every divergent fixture is already
expansive on its first step from rest, at both caps (§9.4) — which is what makes a convergence map
affordable from one step per point rather than a 300-step run.

The bridge's exact linear guard is provably sufficient and the failure mode *migrates* past it to
non-convergence, "which a quadratic form can't see". §27.5 and §28.6 then found that the Picard
sweep count is the discriminator between the random-walk and the chaotic parity regimes.

**Why it is the deep end.** Gongs and cymbals are the payoff HANDOFF §2.2 chose the energy
framework *for*. This section used to say that "every composition that reaches them — the gong on a
string, the gong in the room, the mallet on the gong — is currently bounded by the iteration rather
than by the physics", and **two thirds of that list was wrong** (`vk-newton-plan.md` §14.1): the
gong in a room is blocked at the wrapper tier rather than by the iteration, and **the mallet on the
gong was never built at all** — `MalletMembrane` casts its collaborator to a `Membrane`, and the
phrase came from a plan that *recommended* a mallet for a future batch. The gong on a string was
real, was bounded by the iteration, and **is not any more** (§14.5): under Newton it runs to a pluck
4.3–15× past best-effort Picard's ceiling, deflecting the plate to 150–550× its thickness in four
to six iterations — far outside von Kármán's moderate-rotation range, so the binding constraint on
that scene is now the model rather than the solver.

**The approach, now built: Newton on the discrete-gradient system, as model #10 already does.**
`couple_method="newton"` ships behind a flag as of 2026-09-06 (`vk-newton-plan.md` Parts 1–2), and
since 2026-09-07 the **default** is `"auto"` — the sweeps first, Newton only where they fail
(§15 there, and the four bullets at the end of this section); on the three fixtures §9.4 classifies
as expansive-on-step-zero it
converges in 4–6 iterations with 300-step energy drifts of 6.3e-13 to 1.4e-12 (§11.7). That is a
property of the *iteration*, not yet a claim about the territory: the convergence map and the
refined-`k` reference are Part 3, and until they land the honest reading is "the solver got there",
not "the plate is audible". The VK
step is a nonlinear system `G(w^{n+1}) = 0` whose residual is exactly what the Picard loop
evaluates; Newton on it converges quadratically wherever Picard converges linearly and keeps
converging where Picard's factor exceeds one. Three facts make it cheaper than it looks:

1. **The Jacobian is available in closed form.** `∂/∂w` of the bracket term is
   `L(·, F̄) + L(w̄, ∂F/∂w ·)` with `∂F/∂w` the Airy solve applied to `L(w̄, ·)` — a product of
   sparse operators and one factorization the model already holds. Assembling it explicitly is
   dense-ish (the Airy inverse is dense); the right form is **Newton–Krylov**: a matrix-free
   Jacobian-vector product (two brackets and one Airy solve per product), GMRES preconditioned by
   the linear plate's existing `splu` (which is the exact Jacobian at zero amplitude).
2. **Energy conservation is a property of the root, not of the iteration.** Any root of the
   discrete-gradient equation conserves exactly (§29's corollary: "any root … conserves
   exactly"), so switching the iteration changes no bar, and the Picard loop can stay as the
   fallback and as the parity reference.
3. **The measurement exists.** `n_iters`, `converged` and `last_residual` are public — verified,
   with getters and setters at `crates/physsynth-py/src/plate.rs`. Since 2026-09-06 the model also
   reports *which* failure it had (`capped` versus `expansive`), because "did not converge"
   conflated a number with a wall (§9.1). The claim to make is a **convergence map** over
   `(w/e, strike curvature, fs)` — note `h` is not an axis, per the correction above — drawn twice,
   once for best-effort Picard and once for Newton.

**Status.** The flag, the closed-form Jacobian-vector product, the matrix-free GMRES and the Armijo
line search are built and asserted, and the map is drawn (Parts 0–3; no new dependency, the crate's
allowlist is still empty). **What the map says**, in `vk-newton-plan.md` §13: Newton's amplitude
boundary is two to four times Picard's wherever the comparison is not censored at the top of the
grid; Picard is *cheaper* at easy points (0.55–0.85×) and up to 68× more expensive at hard ones,
which is the measured argument for leaving it the default; the boundary is **not monotone** in
amplitude in at least one cell; a 300-step run holds a lower boundary than a single step does in
five cells of fifteen; and trap 3's answer is **graded** — at a broad strike a Newton root refines
at the scheme's claimed second order and is a plate, while at a 3 cm strike the 48 kHz solution is
37% away from the 96 kHz one at 83 µs, so the root is real arithmetic and not a resolved plate. **The
curvature axis that sets Picard's wall also sets the resolution horizon, and Newton moves only the
first**, which is why §3's refusal of an audio-band string-drivable gong stands — now with a
mechanism behind it rather than an iteration failure.

**The wrapper-tier work is done (2026-09-06, `docs/dev/air-box-vk-newton-plan.md`).**
`_VKPlateSurface.solve` no longer carries its own transcription of the Picard sweep: the core's
coupled step now reaches its theta-scheme operator through a trait, so the seam points that step at
the loaded factorization and gets `couple_method`, `residual_ratio` and `n_solves` with it. Measured
on the room scene, Picard blows up on step zero from `w = 4.5e` and Newton runs clean to `6e` at
N=20 (to `10e` on the suite's own N=8 fixture) with an energy drift of 1e-13. Two things came out of
that measurement and neither was predicted: the air load does **not** move the wall — room and bare
transition cell for cell, so this was never the room's fault — and the amplitude gain is **1.6-1.9x
rather than §5's 2-4x**, because the boundary moves with sample rate *and* with resolution. There is
no single payoff number for this hurdle; there is a fixture and a measurement.

**The mallet composes with it too (2026-09-06, `docs/dev/mallet-vk-room-plan.md`).** `MalletVKPlate`
now takes a room wrapper, reaching the loaded operator through a trial-solver closure in
`vk_plate_step`; the room half of the step is assembled once and the port is injected once however
long the outer chord runs. Three measurements came out of it and two of them move this row:

* **The air load does not move the mallet's wall either.** Room and bare die at the same strike
  velocity with the same number of non-converged steps, and `n_solves` agrees within 0.5% at every
  amplitude. That is the second independent confirmation of the same fact.
* **A mallet reaches much further than a displacement strike on the same grid** — `w/e = 7.8`
  against the initial-condition strike's 4.5, because a mallet builds its amplitude over hundreds
  of steps while an IC arrives with all of it at once. The wall is a property of how the amplitude
  is *delivered*, not only of how large it is.
* **Newton is cheaper below the wall at 8 kHz**, crossing one at `w/e ≈ 4.3` and settling at
  **0.71x** — which contradicts `mallet-gong-plan.md` §10's "Newton buys nothing here" and dates
  rather than overturns it: that measurement is at 48 kHz, where the mallet never reaches the wall.

**The default moved on 2026-09-07 (`docs/dev/vk-newton-plan.md` §15), and it is a fallback rather
than a flip.** The obvious move — make Newton the default — is the one the measurement forbids:
§13.3 has Picard cheaper in six of eleven mapped cells at musical amplitude. So `couple_method`
gained a third spelling, `"auto"`, now the default: it runs the sweeps, returns their result
untouched when they converge, and re-solves the step with Newton when they do not. Four things are
worth carrying out of it.

* **A converging step is bit-identical to the old default** — `assert_eq!` on `w`, on the stress
  cache and on all five diagnostics, twenty steps across six fixtures. That is what makes moving
  the default a change to what *fails* rather than to what the suite has recorded.
* **The rescue re-seeds from `2 w^n - w^{n-1}`**, never from the sweeps' exit iterate. On an
  expansive exit that iterate is where the overflow is parked, and a Newton seeded from a NaN
  returns a NaN while reporting `converged: false` — an `"auto"` step strictly worse than either
  method alone, with nothing in the read-outs to say so. The bar for it is bit equality with a solo
  Newton run, because two Newton solves from *different* seeds still agree to ~1e-13 and any
  tolerance loose enough to be safe against that would pass on the bug.
* **The sweep cap is now a waste budget.** A rescued step spends `2 · couple_max_iter` on the
  abandoned sweeps before Newton starts: 1.4-3.0x solo Newton at the default cap of 50, and 15.8x
  at a cap of 400. Raising the cap to help Picard now also raises the price of every rescue.
* **It rescues failure, not slowness.** Where the sweeps converge expensively and Newton would have
  been cheaper, `"auto"` still pays the sweeps. A cost-aware rule would have to *predict* the
  outcome, and §13.5 is the standing reason not to: the boundary is not monotone in amplitude, so
  a cheap prediction returns a clean wrong answer.

Part 0's canonical wall — the sixty-thickness strike whose whole point was that no cap at any size
converges it — converges under the default on all twenty steps.

What is left is the *scientific* half: Newton has its own wall (between `6e` and `9e` at N=20), and
it arrives there by becoming unaffordable rather than by diverging. This remains the largest
scientific unlock in the register and the one the human has to prioritise against §4.

## 6. `λ_long` — the geometric string's unresolved regime

**Explained 2026-12-29. The blow-up is the scheme's, not the solver's.** The rest of this section, below the
table, is the record from before and reads Newton's failure as the cause; it is the consequence.

The scheme averages its linear forces at `θ = 0.28` and its nonlinear excess at `½`. Neither part has a
floor alone: only their sum is a potential, `V ≥ 0`. Put both on one average and the conserved energy is
(checked to 1e-11 on arbitrary motions)

```text
E = Σ_f (ρ/2)⟨d, (1 + (½ − θ_f) k² L_f) d⟩ + (V(qⁿ) + V(qⁿ⁻¹))/2,        d = δ_t− of field f
```

so it bounds the motion while `1 − (½ − θ_f)(4λ_f² + 16(κ_f k/h²)²) ≥ 0` for each field, and for the
longitudinal one at 0.28 that ends at **`λ_long = 1.066`**: where `LAM_LONG_WARN` had been put by trial. Past
it a flat energy allows any speed. Some strings hold a while (1.066 is sufficient, not sharp); the ones
that do not grow first and break Newton second, which is what the energy edge at 5–10 was.

**The fix is one weight on one field.** `with_theta_long(0.5)` leaves the transverse fields, and so the
pitch, at 0.28. The bound is then the transverse one, `λ_long ≈ 24` on a flexible string at `EA/T = 500`,
less with bending. Lossless string, 10 ms, against `λ_long = 1/16` on the same grid:

| `λ_long` | transverse error, pluck (4 mm, N 32), 0.28 | with `½` along | mode 1 (20 mm, N 24), 0.28 | with `½` along |
|---|---|---|---|---|
| 1 | 5.8e-4 | 7.1e-4 | 3.3e-4 | 7.8e-4 |
| 4 | 7.6e-3 | 7.4e-3 | 3.2e-3 | 2.6e-3 |
| 8 | 4.1e-2 | 1.3e-2 | 1.8e-2 | 8.9e-3 |
| 16 | blows up | 2.5e-2 | blows up | 3.5e-2 |
| 30 | blows up | 7.5e-2 | blows up | 0.12 |

Every step of the right-hand columns is solved to 1e-12 or better and drifts under 1e-10. A loud third
mode is harder: 7% at 4, 28% at 8. **Stable is still not accurate along the string**: the longitudinal
field is not resolved above `λ_long ≈ 1` at any weight, so phantom partials still need the fine step.

**The "convergence edge" at about 4 is not one.** The stalled steps there have residuals of 1 to 7e-15 of
the motion against a bar of 1e-15, and rounding grows as `λ_long²`. They are solved, and cost sixty
factorizations each to say they are not. **Fixed the same day:** when no Newton step lowers the residual
and it is under half an epsilon of the terms it adds up, the step is solved and the solver stops
(`NewtonReport::at_rounding`). Solved steps ended at 0.1 to 0.9 of that estimate, failed ones orders above it.
On nine cells the drift is unchanged, and the steps still reported as failures are the blow-up's own:
mode 3 at `λ_long = 8` goes from 33 to none and from 8.4 factorizations a step to 3.4.

**The human's call (2026-12-29):** the default stays at `θ` everywhere (moving it changes every recorded
number of this model), and the page still stops at `λ_long = 1`.
Pinned by `crates/physsynth-core/tests/string_geometric_bounded.rs`.

### The record before 2026-12-29

**What it is.** The longitudinal wave speed is `√(EA/ρ)`, 10–30× the transverse one, so the
"familiar `lam = 0.5`" silently means `λ_long ≈ 11`. The θ-scheme is unconditionally stable, so
nothing refuses it; what happens instead is that Newton stops converging past `λ_long ≈ 4`
(drift 1e+3 … 1e+5), and `h`-refinement makes it *worse* because `λ_long ∝ 1/h`. The constructor
warns at `LAM_LONG_WARN = 1.0`; `λ_long = 2` conserves to 1e-12, so a hard bar would forbid
working configurations (`docs/memory/geometric-string-state.md`, the human's call).

**Status then.** Warned, not understood — and as of 2026-09-03 the §1 candidate cause is **eliminated
by measurement**, so the mechanism is the fixed point's and §5's Newton–Krylov applies here too.

**The measurement (2026-09-03).** `scripts/sweep_geometric_lam_long.py` runs both Jacobian
spellings — the current one and the pre-§1 expression, carried verbatim in the script as
`OldJacobianString` — on identical fixtures in one process, over nine `(N, amplitude, IC)` cells.
Comparing against the old table instead would have attributed to the Jacobian whatever else drifted
in the rig over the intervening months.

**The edge did not move: 9 cells of 9, identical.** Not "close" — the same grid point.

**Why it could not have moved, which is the useful half.** The old Jacobian's relative error grows
like `1/strain²` (§1's table: 3.9e-11 at strain 0.1, 5.8e-5 at 1e-4), so it is worst where the
string is *quietest*. The Newton solve's difficulty grows with the nonlinearity, so it is worst
where the string is *loudest*. The amplitude sweep shows the two regions are disjoint: at strain
1.9e-4 — where the old spelling was ~5e-5 wrong — both spellings converge in 1–2 iterations with
zero stalls at every `λ_long` up to 10; at strain 3.8e-2 — where the stalls and the blow-up live —
the old spelling was already ~1e-11 right. In the narrow overlap (strain ~9e-3) the corrected
Jacobian does trim cap-hits, 14–16 against 18–20 per 300 steps, but the sign is not systematic:
across the nine cells the first-stall `λ_long` differs in two, once in each direction. **A fix to
an accuracy that is worst at small amplitude cannot rescue a convergence failure that only exists
at large amplitude.**

**What the measurement did find — there are two edges, and the old table conflated them.** Reading
the Newton iteration counter beside the drift (§1's own argument says drift alone cannot see a
Jacobian change) separates:

| | `λ_long` | what happens |
|---|---|---|
| **Convergence edge** | **4** (7 of 9 cells) | steps begin to exhaust `newton_maxiter` |
| **Energy edge** | **5–10**, case-dependent | drift breaks the 1e-10 gate, runs to 1e+5 |

The old table's `λ_long = 4` row was right about *convergence* and its `1e+3 … 1e+5` drift belonged
to a different, higher threshold. Between the two the solve stalls on up to a fifth of its steps
and the energy still conserves to ~1e-15 — better, in fact, than a well-resolved long run, because
there are fewer steps to accumulate round-off over. **This is the second place in the project where
a flat energy is not a stability certificate** (§8 is the first), and unlike §8 it is blind in the
safe-looking direction. `LAM_LONG_WARN` stays at 1.0 — the human's call, and its 4× margin is now
explicitly margin against the *convergence* edge.

Pinned by `crates/physsynth-core/tests/string_geometric_harness.rs::a_flat_energy_is_not_a_convergence_certificate_in_the_under_resolved_band`
(carried from the retired `tests/test_geometric_energy.py`, retirement plan §35),
which asserts both halves at `λ_long = 6` (stalls fire, gate passes) against a `λ_long = 2` control,
and names the sweep script as the thing to re-run if the edge ever moves. The expensive nine-cell
sweep stays in the script: the suite is bulk-bound and a run that blows up on purpose is not a cheap
test.

**Re-taken on the Rust model (2026-09-28), and the convergence edge is implementation-sensitive.**
The script could no longer import (its A/B control subclassed a class that is now Rust), so it was
replaced by `crates/physsynth-core/examples/geometric_lam_long.rs` (retirement plan §22), and the
original was re-run at its own commit `305661f` in a worktree to check the port. **The energy edge is
identical in 9 cells of 9** (7, 5, 9, 10, 7, 10, 7, 9, 6). **The convergence edge differs in 4 of 9, in
both directions — by one grid point in three cells and by two in the fourth, the pinned test's** — Python `4, 3, 8, 4, 4, 4, 4, 9, 4`, Rust
`4, 4, 9, 4, 4, 6, 4, 9, 3` — and the example agrees to the cell with the same sweep driven through
the binding, so the port is faithful and the difference is the implementation's. (The "7 of 9" above
counted cells at *or below* 4 in the Python column; the Rust count is 6.) A stall is a step whose
Newton residual fails a `1e-15` tolerance, which sits at round-off, so which step first fails is a
last-bit event — the same flip-both-ways sensitivity the Jacobian A/B showed. **Quote the
convergence edge as "about 4", never per cell.** The pinned test's cell is the `6` in the Rust row:
at `λ_long = 6` it sees 2 stalls in ~95 steps and none at 5, so its "stalls fire" half now has half a
grid step of margin where it had two.

## 7. The point port does not converge — refused, measured

A `radius=None` port is a sphere of radius `≈ h/3.1`, so refining the grid halves its equivalent
radius and doubles the added mass it hangs on the body; a fixed-radius ball barely moves (0.493,
0.496 against 1.045, 1.038 over two halvings). The energy identity is exact either way; the
*magnitude* of a point port's load is a grid quantity. Settled by making `radius` mandatory and
the point port an explicit opt-in (`airbox.py`, `RoomPort`), and the spread port's shape factor
confirmed to 0.3% (the 6/5 uniformly-injecting ball). Nothing to do but not to forget it: any
future "coarsen the room" work reopens it.

## 8. The defective corner mode at the 3-D CFL ceiling — accounted for

At `λ = 1/√3` the corner mode's dispersion argument reaches exactly 1 (`ω_d k = π`), the
leapfrog's amplification matrix is defective, and broadband content grows **linearly** while the
energy stays flat — the one place in this repo where a flat energy is not a stability certificate
(`airbox.py` module docstring). The same ceiling is the only dispersionless direction (the grid
diagonal). Accounted for by construction: the room is run a hair below the ceiling, and the modal
test asserts the exact frequency law. Worth a line here because it is the counterexample to the
project's own first rule ("energy is the primary bug detector") and every new 3-D scheme has to
be checked against it.

## 9. Detector blind spots — three detectors, jointly

Four air-box batches found four blind spots (`docs/memory/air-box-state.md`):

* the **conserved total** telescopes against whatever pressure each side used, so it is flat while
  the coupling constant is wrong (drift 4.9e-15 with the wall-closure factor dropped, *smaller*
  than the correct run's);
* **`radiated == injected`** catches that and misses a `1×` in place of the dipole's `2` when it
  is consistent on both sides;
* the **coupled residual** at two timesteps against the room's own post-closure pressure jump
  catches both;
* and a `drive_index` differing between two runs fools all three (`string-vk-room-chain-state.md`).

The standing rule is that no single one is sufficient and a scene test carries all three. Kept
here because it is the project's most important negative result about its own method.

## 10. Aliasing around nonlinearities — mitigated, not solved

Every nonlinear element (bow friction, reed, mallet contact, the fret barrier, the two nonlinear
strings, the VK plate) folds high-frequency content down as garbage. The project's answer is
oversampling (HANDOFF §8, `plate.py:964`, `mallet.py:195`'s "raise fs" refusal, the bore's
oversampled rate for the reed). That is the correct accuracy-first answer and the expensive one;
an anti-aliased formulation (band-limited nonlinearities, or the energy-based schemes' own
implicit averaging used as a filter) is §12C territory and is not proposed here. It interacts
with §5: raising `fs` for aliasing is what breaks Picard, so the two hurdles push in opposite
directions on the same knob.

## 11. Oracle reproducibility — fixed, keep the pattern

Plan §7's "four non-reproducible oracles" were twenty: every `eigsh` call without a start vector
wobbled in its last digits, and the ones returning *eigenvectors* fed to `set_state` made two
exactly-degenerate rigid modes come back 1e-1 apart run to run (§24.9). Fixed by pinning `v0`.
The pattern to keep: **an oracle that is not bit-reproducible reads as a cross-language
discrepancy the first time someone tightens a comparison**, so every randomised or iterative
oracle takes a seed or a start vector, and every new one is checked by running it twice.

## 12. Parameter mapping — started for the damped string

Raw physics (Young's modulus, tension, `σ₀/σ₁`, `EA`) is not a musician's interface. HANDOFF §8
budgets "real work" for it and §12D proposes learning it.

**2026-10-18, the first piece** (`docs/dev/parameter-mapping-plan.md`, the human's call):
`crates/physsynth-core/src/string_tuning.rs` maps pitch, inharmonicity, two ring times and a
reference frequency onto model #3's `T, κ, σ₀, σ₁`, and the viewer's damped string has a
"musical" control set built on it. What carries forward:

- **The inversion is exact and closed-form, not fitted.** Each mode of a θ-scheme string is a root
  pair of a two-step recurrence whose coefficients are linear in that mode's stiffness and loss, so
  a `(pitch, T60)` target fixes one mode exactly, and two anchors fix four coefficients. Read back
  from the simulation: `3.4e-10` in pitch, `1.1e-8` in T60 over 108 fixtures.
- **Exact at two partials only** — the fundamental and the one nearest the reference. The rest
  drift where §4 and §15 put them (up to ~47 cents between the anchors on a coarse grid). The
  human's call: build anyway, report the drift, warn past 5 cents.
- **The textbook mapping** (`c = 2Lf₀`, `loss_coefficients_from_t60`) is within a few cents on the
  fundamental and up to 163 cents and 18 % in T60 off at the high anchor — the correction's payoff
  is the brightness.
- **A harmonic target (`B = 0`) maps to `κ > 0`**: the grid and the θ average flatten high modes,
  and the anchor needs stiffness to hold it up.

**2026-10-18, the second piece: the three linear plates** (`docs/dev/plate-mapping-plan.md`, the
human's calls: all three plates, thickness or pitch behind a switch, a second loss term, woods with
grain). `crates/physsynth-core/src/plate_tuning.rs` maps a material (cited presets — the USDA
*Wood Handbook* for five woods, Engineering ToolBox for metals and glass — or custom), a grain
direction, a size and either a thickness or a pitch, plus two ring times, onto the plate. What
carries forward:

- **The plate needed a model change first.** It had one loss coefficient, so one ring time. It now
  has Bilbao's `2σ₁Δu_t` (`plate::PlateSpec::sigma1`), skipped at `σ₁ = 0` so every existing plate
  and the viewer freeze are bit-identical. The human chose the Laplacian law (ring time falling in
  proportion to frequency) over a stiffness-proportional one (exact everywhere, but highs dying as
  frequency squared).
- **Exact where the loss shares the modes, first-order where it does not.** The supported plate's
  `−L` shares every eigenvector with `B` (grain included — a Kronecker build), so both anchors land
  to rounding (`1.3e-7` cents over 96 fixtures). A free edge's gradient form does not; the loss
  eigenvalue is then each mode's Rayleigh quotient, and the scheme's own roots miss by ≤ 0.05 cents
  and ≤ 0.3 % in ring time (Part 0, worst inside a near-degenerate cluster). The free form also
  damps a rigid **tilt**, sub-audio, accepted.
- **One stiffness constant, so one free pitch.** Unlike the string's `c²` and `κ²`, the plate's
  whole spectrum moves with `κ`; mode 1 fixes it, the anchor's pitch is whatever the geometry gives,
  and only its ring time is a target.
- **A fixed low ring time bounds the high one on both sides** (`σ₀ ≥ 0`, `σ₁ ≥ 0`); the refusal
  names the range. On a free plate the twist fundamental's large loss eigenvalue makes the short end
  bite early.
- **The textbook mapping misses audibly at the fundamental here** — 5–21 cents and up to 30 % in
  ring time (the continuum law `p² = ω/κ` is a supported-plate identity, wrong for the free twist) —
  unlike the string, where it was close at the fundamental.

**2026-10-18, the third piece: the drum** (`docs/dev/membrane-mapping-plan.md`, the human's calls:
both shapes, cited heads with a tension-or-pitch switch, the drum and mallet pages, and a new
drum-in-a-room page). `crates/physsynth-core/src/membrane_tuning.rs` maps a head (clear polyester
film by ply construction — Remo's product pages, DuPont's film density — or a custom areal
density), the drum's size, a pitch or a tension, and two ring times onto the membrane. What
carries forward:

- **The membrane needed the plate's model change.** It now has an explicit `2σ₁ L δ_t− u` loss
  (`membrane::Params::sigma1`) with its energy correction, skipped at `σ₁ = 0` so every existing
  drum and the viewer freeze are bit-identical. Being explicit, it tightens the 2-D bound to
  `λ² + 4σ₁k/h² ≤ ½`, refused past it.
- **Exact on both shapes**, the staircased circle included: the loss operator is `−L` itself, so
  it shares every mode with the stiffness and the per-mode recurrence inverts exactly (worst
  `5.7e-9` cents over 64 round trips).
- **The textbook mapping is 10–25 cents flat on the round drum**, from the staircase rim — the
  plate's lesson again, unlike the string.
- **The air is not part of the tuning, and the room page shows by how much.** Targets are met in
  vacuo; in a room the air's mass lowers the drum a few semitones — the fundamental 2.7 set in a
  wall, 3.9 hung, a heavy two-ply head about half that — and radiation shortens its ring time
  15-fold baffled. Tuning *through* the air is open: it needs the coupled system's modes, which
  the room's size and walls change.

**2026-10-19, the fourth piece: the gong and the cymbal** (`docs/dev/vk-mapping-plan.md`, the
human's calls: the pitch you set is the **settled** note, the strike stays "how hard", one page,
the cymbal tuned too). `plate_tuning::tune_vk_plate` is a thin adapter over the plate's mapping —
the gentle-strike gong *is* its linear half — handing back `E`, `ν` and the volume density the
gong takes. What carries forward:

- **The gong needed the plate's loss term, and only had to be handed it**: `VkSpec::sigma1`,
  forwarded to the linear half, which every coupled solver, the mallet, the bridge and the room
  seam already step through; the books close at a membrane share over half (≤ 7e-13 of `E0`).
- **Exact in the gentle limit, and the residual is the bend**: struck at 1e-4 thicknesses the
  nonlinear gong reads 2.6e-6 cents and 6.6e-9 in ring time; at 1e-3, 100× that — the bend grows
  as the strike's square.
- **The bend at a fixed strike depends on the outline, `ν`, the grid and `f₀k` only** — not on
  the metal's stiffness, its density or the size (identical to nine digits across 0.25–0.6 m and
  two metals given one `ν`), so one strike setting bends every gong alike.
- **A hard strike starts above the note and glides onto it** (+195 cents falling to +0.7 within
  0.56 s on a lossy steel gong); the page reads an early and a late window. The cymbal has no
  starting pitch — its pickup locks onto a higher tone through the whole crash — so it reads when
  its lowest mode settles; that mode is a **twist**, which a centred strike cannot excite at all.
- **The cost wall is predictable for the gong and not for the cymbal.** The gong's class (clean,
  rescued by Newton, or broken) depends on `f₀k` and the strike only — the same across grids,
  `ν` and outlines — so the page refuses its broken settings before running. The cymbal's moves
  from clean to broken with the strike's width or the outline at an `f₀k` the table calls safe,
  and every broken cymbal failed on its **first** step, so it is stopped there; a counted work cap
  stops the rest. The old page budget never counted Newton's rescue and admitted settings that
  would have run for hours; both control sets are guarded now.

**2026-10-19, the fifth piece: the bowed string and the tension string**
(`docs/dev/string-mapping-plan.md`, slice 1 of three; the human's calls: the solo strings first,
the string alone tuned and what is attached to it read out, the tension string set by a material
and a gauge). `string_tuning::tune_tension_string` takes steel, nylon or gut and a diameter.
Nylon's modulus is Lynch-Aird and Woodhouse's stress fit, evaluated at the tuned stress. What
carries forward:

- **The bowed note is not the string's mode 1, and its offset moves with the grid.** The same
  tuned 110 Hz string bows 13 cents flat at 44.1 kHz and 4 cents sharp at 22.05 kHz. What sets
  the offset is open: the partials between the two the mapping pins stay within 3 cents at every
  setting tried, and the one with the least drift bows furthest off (plan §11). The page reports
  the offset and says its cause is not established.
- **The tension string's gauge sets how far a pluck starts sharp, not where it settles.** A 3 mm
  pluck starts 0.6–41 cents sharp across the presets; the settled note is exact (≤ 3e-8 cents).

**2026-10-19, the sixth piece: the ideal string, the barrier pages and the stiff string** (the
same plan, slices 2 and 3). What carries forward:

- **The ideal string is exact everywhere, with its sample rate following the pitch** (the human's
  call: `λ = 1` kept). One equation in the time step pins the pitch, and every partial shares the
  ring time. With a short ring the partials above the fundamental run *sharp* of m·f₀, up to
  +128 cents at a 0.1 s thud on 27.5 Hz: a damped oscillator's frequency falls by a larger share
  at a low pitch. Physics, not the grid; the page warns.
- **The stiff string's anchor is a quadratic with one valid root.** One loss leaves the anchor's
  ring time to the scheme (a read-out). Lossless, the pitch falls strictly as stiffness rises, so
  the squaring's second root is spurious, and its sign test is load-bearing (planted, red).
- **A wiring bar must hear what the mapping sets.** The ideal page's pitch bars could not hear its
  loss; a plant reading the loss slider passed them all. On the ideal string the energy decay is
  that check, because every mode shares one rate. On the theta-scheme strings it is not: one σ
  decays mode `m` at `2σ/(1 + θX_m)`, so a pluck's energy falls at a blend (1.98/s against the
  fundamental's 6.91/s). There, the musical page against its physics twin on the mapped string,
  to 1e-9, is the bar.

**2026-10-20, the seventh piece: the strings on a body or a bridge** (the same plan, slice 4,
§16–§18). What carries forward:

- **A body that weighs about what the string does moves the note 2–13 semitones, and near a body
  mode the note splits in two.** So the string alone could not be tuned and the shift read out
  (the plan's first premise, overturned by its probe). The human chose to tune through the
  coupling: the pitch is the note the coupled system plays, found on the rig's own one-step map,
  and both notes are shown where it splits. A ring time adds a string loss, searched over every
  tension and loss.
- **The string on a plate needed its own fast modal solver** — the dense one-step map took minutes
  per tuning — and a second, finer pass of the ring-time search, which the other body pages do not
  run.

**The series is closed** (plan §19, the human's call, 2026-10-20). The geometrically exact string
keeps its physics controls: its page is a viewer of four physics claims whose only sound is a
0.1 s click, so a pitch or a ring time would be set and never heard. Smoothing a moving control
belongs to the real-time stage.

**2026-10-20, the eighth piece: the wind instruments** (`docs/dev/wind-mapping-plan.md`, a series
of its own). What carries forward:

- **The tube is exact at every partial, in pitch and ring time, in closed form.** At `λ = 1` the
  scheme carries a wave without dispersion, the closed end reflects it with `+1` and the bell with
  exactly `(R − Z0)/(R + Z0)` at every frequency, so a round trip scales the whole state by one
  number: `L = c0/4f0`, `R/Z0 = tanh(3 ln10 · L/(c0 T60))`. Measured on the one-step map to 1e-9.
  The other root (`R > Z0`) rings as long and is a closed end, an octave up.
- **The reed pulls the note flat, by more than the tube's own error ever was:** 62 cents at the
  page's default, a few semitones on a short tube with a soft reed; the reed's stiffness and the
  tube's length set it, the breath moves it ~8 cents. The human chose the note you hear: the tube
  is solved so the reed's played note lands on the target (plan §3, §6): a search on the length,
  2–6 short runs of the page's own rig, the bell rebuilt from each trial length.
- **Reading the played note was the hard part.** A reed's square-ish wave rings at its edges and
  carries a third harmonic up to its fundamental's strength: a crossing count read a note flat as
  a sharp squeak, and a hysteresis count read the third harmonic as the note. The period is read
  by autocorrelation, the smallest lag that correlates nearly as well as the best. A Fourier peak
  agrees within a cent at ordinary settings; a few cents at the extremes and on short renders.
- **A squeak can be steady**, so a run counts only as the tube's fundamental when its note is at
  or below the tube's own: settledness alone would have let a squeak steer the search.

## 13. Which models are real-time — deferred, decoupled

The room's cost runs as `h⁻⁴` and it sets the sample rate of everything coupled to it; it will
not be real-time in any language. The migration decoupled this from the language decision (plan
§8) but did not answer it. The measurements that will: §29's 15.5× and §34's 22× on the geometric
string's step, §28's 2.99× on the VK step, the room's ~1.1–1.5× above 4,000 nodes (§30.11). The
answer is a table of per-model per-step costs at their shipped fixtures, which the parity files
already print and nothing collects.

---

## 14. The baffled piston's series threshold was three decades too small — fixed

**What it is.** `physsynth/core/radiation.py`'s `piston_radiation_resistance` computes Rayleigh's
result

    R_a(ka) = (rho0 c0 / S) [1 - J1(2ka)/(ka)],    S = pi a^2,   k = omega/c0

and the bracket is a genuine `0/0` as `ka -> 0`, since `J1(2ka)/ka -> 1`. The function guards it
with a series branch:

```python
bracket = 0.5 * ka * ka if ka < 1e-8 else 1.0 - j1(2.0 * ka) / ka
```

The guard is in the right place and the threshold is in the wrong one. The bracket's true value is
`(ka)²/2`, so the subtraction `1 - J1(2ka)/ka` is removing two numbers that agree to about
`-log10((ka)²/2)` digits. At `ka = 1e-8` that is sixteen digits — the entire mantissa — and the
answer is noise.

**Measured (2026-09-03), with SciPy's own `j1` doing the work, against the exact series:**

| `ka` | relative error of the shipped direct branch |
|---|---|
| 1e-8 (just above the threshold) | **5.4** — i.e. 544% |
| 1e-7 | 2.3e-2 |
| 1e-6 | 3.1e-4 |
| 1e-5 | 8.3e-8 |
| 1e-4 | 6.1e-9 |

So the function returns a number with no correct digits for `ka` just above its own cutoff, and
does not reach `1e-6` accuracy until about `ka = 1e-5`.

**Why it has never shown.** Nothing calls it in the band. The two call sites the suite makes are at
`ka = 9.2e-5` (`test_radiation.py`'s Rayleigh-limit test, which asks for `rel = 1e-6` and gets
6e-9) and `ka = 1.83` (its Bessel-formula test at `rel = 1e-12`). The bore's bell sits around
`ka = 2e-2`. A caller *would* land in the band for a small radiator at a low frequency — a 1 mm
source below 1 Hz, say — which is not a musical configuration, and that is the whole reason this is
a register entry rather than a bug report.

**How it was found.** Phase 7 batch 2 wrote a Rust `J1` and a native bar asserted that the two
branches meet at the threshold. They do not, by a factor of six, and the disagreement was in the
*Python* all along: two implementations of `J1` differing in their last bits disagree by 300% after
the cancellation eats sixteen digits. The port reproduces the threshold rather than moving it,
because changing a shipped physics number inside a porting batch is not a port
(`crates/physsynth-analysis/src/radiation.rs` and the Python footer both say so), and
`tests/test_rust_parity_analysis.py::test_the_pistons_cancellation_band_is_reported_and_no_caller_is_in_it`
measures the band so a future caller arriving in it fails there.

**The fix, as applied 2026-09-03 (the human's call).** One expression on each side, in one commit,
as §1 and §2 got. Three terms of the bracket's own Taylor series in Horner form, below `ka = 3e-2`:

```python
ka2 = ka * ka
bracket = (ka2 * (0.5 - ka2 * (1.0 / 12.0 - ka2 / 144.0))
           if ka < PISTON_SERIES_CUTOFF_KA else 1.0 - j1(2.0 * ka) / ka)
```

**Measured against a 60-digit `mpmath` reference over `ka ∈ [1e-10, 10]`**, worst relative error of
the whole function:

| variant | worst |
|---|---|
| shipped (one term, `ka < 1e-8`) | **5.24** |
| one term, `ka < 2e-4` (its optimum) | 1.3e-8 |
| two terms, `ka < 5e-3` | 9.2e-12 |
| **three terms, `ka < 3e-2` (shipped)** | **6.7e-13** |

An improvement of **7.8e12×**, and the branches agree to 7e-13 across the seam, so the function has
no step in it.

**The correction worth keeping, and it is why this section is longer than the fix.** The threshold
above was *measured*; the estimate written into the first draft of this section was **wrong**. That
draft derived the one-term crossover algebraically as `ka ≈ 7.2e-4` giving 8.6e-8; the measured
optimum is `2e-4` giving 1.3e-8 — off by 3.6× in the threshold and 6.6× in the error. And the
shipped choice is not at a crossover at all: `3e-2` sits deliberately *past* the direct form's own
noisy region (~5e-12 around `ka = 3e-3 .. 1e-2`), which is what buys the last order of magnitude
over the two-term option. Plan §36.2's "measure the margin before you claim it" applies to fixes,
not only to ports.

**What the fix does and does not make exact across the two languages**, also measured rather than
assumed — the first draft of the code comment claimed the whole function was now bit-identical, and
it is not:

* **Below the cutoff: bit-identical, 0 of 3,000 sampled values differ.** The series is `+ - * /`
  only, so IEEE-754 pins it, and `tests/test_rust_parity_analysis.py` asserts equality there.
* **Above it: 1,444 of 3,000 differ, worst 9.8e-13.** The direct form runs through two different
  `J1` implementations (Cephes vs a Miller recurrence) and never can be exact. That 9.8e-13 is far
  larger than the ~1e-16 the two `J1`s differ by, and the factor is the threshold's whole
  justification: at `ka = 3e-2` the bracket is 4.5e-4, so the subtraction still amplifies a last bit
  about 2,200×. Lower the cutoff and more of the domain goes to a branch that magnifies
  disagreement; raise it and more goes to a truncated series.

**What moved for existing callers.** Nothing that any bar can see. The bore's bell (`ka = 2.5e-2`)
moves by 4.1e-14; `test_radiation.py`'s Rayleigh-limit fixture (`ka = 9.2e-5`) moves by 6.9e-9,
which is the error it was previously carrying, *toward* the truth and against a `rel = 1e-6` bar;
the Bessel-formula fixture (`ka = 1.83`) is on the direct branch and does not move at all.

**The two tests that asserted the defect are replaced, not deleted.**
`crates/physsynth-analysis/tests/oracles.rs` now asserts that the branches *meet* at the seam (the
property a future threshold edit would break, and which no physics bar in this project could see),
plus that the series really is the bracket's Taylor expansion term by term — checked against the
expansion written out flat rather than in Horner form, so a transposed coefficient shows and a
re-association does not. The parity file asserts the exact/tolerant split above.

## 15. The resolution horizon — measured 2026-09-06, and it is small

**What it is.** Every accuracy claim this project makes about a mode is bounded by whether that
mode's *frequency* is right, and until 2026-09-06 no model had that boundary written down. §4's
probe forced the question: the θ-scheme's decay error is locked to its pitch error, so the pitch
error is what actually binds. `docs/dev/resolution-horizon-plan.md` is the measurement,
`tests/test_resolution_horizon.py` the 188 tests that keep it honest, and
`physsynth.analysis.horizon.pitch_horizon` the primitive — promoted out of the test folder into
the library on 2026-09-07 (plan §11), where a viewer read-out can reach it.

**The structural finding, and the first draft of it was wrong.** The horizon is **not**
`min(time floor, space floor)`. Whether the two errors add or cancel depends on their signs, and
the two scheme families here have opposite answers. The implicit θ-scheme's time factor
`1/√(1 + θk²Q)` and the spatial `sinc(u)` are **both flat**, so they compound and there is a hard
floor no sample rate passes. The explicit leapfrog's time factor is **sharp**, so it cancels the
spatial droop exactly at `λ = 1`. **"Refine the timestep" is correct advice for one family and
actively wrong for the other.**

**The numbers that should change what somebody does.**

* The **space floor has a closed form** and no `k`, `c`, `L` or `fs` in it: `sin(u)/u =
  2^(−cents/1200)`, `m*/N = 2u/π`. At 5 cents that is **8.38% of the grid** for a pure wave, and
  stiffness lowers it (6.6% at `κ=2`, 5.9% at `κ=8`, and it keeps falling under refinement).
* The canonical `λ = 1` damped string at `N = 256` resolves **eleven partials**. A 64× sample-rate
  increase takes that to nineteen and then stops dead.
* The **plate is space-limited at every sample rate the suite uses** — a 40× change of `fs` moves
  its horizon by at most one mode. At the `N = 16` fixture the fundamental is **9.6 cents flat**
  and the (2,2) mode is 83 cents flat. Its floor has the **same closed form as the string's, at
  half the cents budget** (`sinc(u)² = 2^(−c/1200)`): **5.925% of the grid** at 5 cents.
* The **membrane's CFL-ceiling cancellation is diagonal-only.** At `λ = 1/√2` the diagonal modes
  are exact (127 of 127) and the axial modes are not (15 of 127). Reading only the diagonal would
  have produced "the membrane is in tune at the ceiling", a claim about one mode family.

**Status.** Measured and asserted for the string family, the rectangular membrane, the supported
plate and the beam. Four rows of the plan's inventory are explicitly **not** done and say why: the
staircased domains (circular membrane, guitar outline) fail a cents comparison because the reference
is a different *shape*; the free plate's reference is a table rather than a formula; the nonlinear
family has no linear modal oracle and needs a refinement horizon instead (one point already exists
in `vk-newton-plan.md` §13); the bore's question is the area function's resolution. The named
follow-on — converting the suites' hand-picked assertion bands into derived ones — was **done
2026-09-07** and mostly answered *no*. Of **sixteen** hand-picked bands (thirteen rows in that
plan's table), **two** are bounded by pitch and were derived — the stiff string's 10 became 48 and
the beam's 1 and 4 became 2 and 6. **Eight** compare against the scheme's **own** discrete oracle,
so the horizon is irrelevant by construction and the limiter is detectability. **Three** sit at
`λ = 1`, where the explicit family is **exact** and there is no horizon to read — a larger exclusion
than dispersion itself. **One** is a staircased domain. **One** is the band §6 named as its example,
which is a **decay-rate** band limited by a turnover at `~m=32`; deriving it would have shrunk the
range from 16 to 5. And **one** — the 2-D plate's — is a genuine pitch band that could not be
derived, blocked on splitting a mixed mode family. Every literal turned out conservative, none
over-claiming (`resolution-horizon-plan.md` §7).

**The blocked one was built 2026-09-07** (§8), and the prediction inside the refusal was
backwards. The plate's two mode families are **identical** in mode index at every grid and every
bound — the membrane's factor-of-nine gap is the *explicit* scheme's cancellation at its Courant
ceiling, and the implicit plate has no ceiling to cancel at. What actually made the mixed list
unreadable is that it is **not monotone**: sorted by frequency, `(3,1)` is lower in pitch than
`(2,3)` and further out of tune, because the droop weight `(m⁴+n⁴)/(m²+n²)` orders differently
from `m²+n²`. Where the families *do* differ is **pitch**: at the same frequency an axial mode is
**exactly twice** as flat, so a horizon quoted as a mode index is family-independent and one
quoted in hertz is not. The band was derivable after all — through the block's **diagonal
corner**, which is always its worst mode — and it came out **exactly saturated** (horizon 2,
band 2, the `3×3` block 1.41 cents out), the one place the audit's "every literal was
conservative" needed amending.

**The orthotropic plate was measured 2026-09-07** (`resolution-horizon-plan.md` §9), closing
the last row of that inventory that had a stated shape and no numbers. Its prediction was half
wrong in the same direction as §8's: in **mode index** a grained plate has one floor and it is the
isotropic plate's, exactly `sinc(u)²` along the diagonal for any grain at all; only in **hertz** is
it per-direction, because the two axial families sit `√(g_x/g_y)` apart at the same index (3.7× for
spruce). What the grain does cost is a **direction bar**: an axial family's space floor sits a hair
*above* the closed form, which on an isotropic plate hides under the integer quantisation, so §8's
`horizon ≤ predicted` was passing on rounding rather than on its stated mechanism — and on the soft
axis of a grained plate it crosses. Two further conditions came out of it: reading a block through
its diagonal corner is exact for every real wood but fails below `g_h = −1/m_max²`, a bound that
tightens as the block grows; and a block's worst error is grain-blind only as `k → 0`, the grain
returning through the time droop in proportion to `(m_max/N)²`.

**The membrane's block was built 2026-09-07** (`resolution-horizon-plan.md` §10), closing the
last row of that plan that had been deferred twice — and, like §8 and §9, the reason
inside the refusal was wrong. Both deferrals said a membrane needs its own corner argument
"because its weight is `√`-ed". The weight is the *same function* for both models, and a
monotone square root cannot reorder a block: in space the plate's rule transfers unchanged. What
breaks it is the term the implicit plate does not have. An explicit scheme's time error is
**sharp**, so every mode has a Courant number at which its two errors cancel exactly,
`λ_cancel = √(m⁴+n⁴)/(m²+n²)`, and three things follow that were
previously recorded as measurements with no mechanism under them:

* **the 2-D CFL ceiling *is* the minimum of `λ_cancel` over the whole spectrum**, attained by
  the diagonal family and by nothing else. The "magic Courant number" is not a coincidence that
  lands on the stability bound — the stability bound and the best attainable tuning are the
  same worst-case over the same spectrum. In 1-D the formula degenerates to exactly `1` for every
  mode, which is why a string at `λ = 1` resolves its entire grid while a membrane at its own
  ceiling resolves one family;
* **no mode is ever sharp on a stable membrane**, since `λ ≤ 1/√2 ≤
  λ_cancel` always. Every mode is flat or exact, so no "the errors average out" reading is
  available;
* **a block's worst corner flips** at `λ = 1/√(M²+1)`, which is *below* the ceiling
  for every block and falls like `1/M`. So at every Courant number a membrane is actually run at,
  the worst mode of a block is an **axial** corner — the plate's diagonal-corner rule is not
  weakened here, it is **inverted**, and a caller applying it would name the exactly wrong mode.
  `mode_block`'s docstring was stating the plate's answer as the general licence and is amended.

§4.1's hand-measured "about 12% of the grid" is now a closed form: at the ceiling the axial
family resolves exactly `√2` times the share the string's space floor allows (`0.1185 N`
against `0.0838 N` at 5 cents), and the diagonal family's horizon is not approximately the family
but *is* it, because its cancellation is an identity at every `N` rather than a limit.
