# Physical Synthesis Simulator — Handoff & Specification

> **What this is.** A self-contained brief for continuing development of a physical-modeling
> sound-synthesis tool (standalone + DAW plugin). It is written so a fresh Claude Code session
> with no prior context can pick up and continue. It captures the decisions already made (so they
> are not re-litigated), the mathematical foundation, the validation-as-code strategy, and a
> concrete, testable first milestone.
>
> **Companion file:** `CLAUDE.md` is the lean, always-loaded version of the non-negotiables.
> This document is the deep reference behind it.

---

## 0. How to use this document

- Read sections 1–3 first; they are the load-bearing decisions.
- Section 4 is the math you implement from.
- Section 6 is the test suite — build it *before* expanding features.
- Section 10 is the very first thing to build. Start there.
- Section 11 is a **decision record** — its five items are all closed (2026-08-10). Read it before
  re-opening any of them. New questions still go to the human rather than being guessed silently.

---

## 1. Vision

A physical-modeling synthesis instrument that:

- Runs both **standalone** and as a **DAW plugin**.
- Incorporates **multiple physical-synthesis methods**, starting with one done well, then expanding
  in two directions: **breadth** (more methods) and **depth** (more physics per method).
- Is **interactive** and **beautifully visualized** — the vibrating object itself is the visual.

**Primary optimization target (decided): physical depth / accuracy over polish and over real-time.**
Fidelity comes first. Real-time performance is a *later port*, not a day-one constraint.

---

## 2. Decisions already made — do not re-litigate

1. **Accuracy-first.** Offline rendering at high sample rates / fine grids is acceptable and
   preferred while validating correctness. Real-time is deferred.
2. **Energy-based / passive numerical methods** are the mathematical foundation (the Bilbao
   framework — see §4 and §13). This is chosen over plain digital waveguides specifically because
   it (a) gives provable stability, (b) makes fidelity measurable, and (c) extends to the nonlinear
   models (gongs, cymbals, large plates) that are the eventual payoff.
3. **Prototype stack: Python (NumPy/SciPy).** Julia is an acceptable alternative if the developer
   prefers it (better for numerical PDEs; weaker agent ecosystem). **Not** C++/JUCE for the
   prototype phase — that is for the later real-time port.
4. **Headless DSP core**, fully decoupled from UI and visualization. The core is pure, importable,
   and testable with no audio I/O and no graphics. Everything else wraps it.
5. **Validation is code, not listening.** Correctness is asserted numerically against closed-form
   physics (see §6). This is the central reason the project suits an AI-driven workflow: the agent
   cannot hear bugs, but it can run `pytest` against analytic ground truth.
6. **Unifying abstraction:** every method decomposes into
   `exciter -> resonator (+- nonlinear coupling) -> body/radiation`.
   "Adding a method" usually means writing a new resonator or exciter behind a stable interface,
   not building a new synth.
7. **Depth before breadth for the first arc.** Deepen one resonator family (string) through its
   physics before sprawling into many methods.

---

## 3. Architecture

### 3.1 Layering

```
+-----------------------------------------------------------+
|  Wrappers:  standalone app  |  DAW plugin (later, native)  |
+-----------------------------------------------------------+
|  Visualization / diagnostics (notebook plots -> web later) |
+-----------------------------------------------------------+
|  HEADLESS DSP CORE  (pure, no I/O, no graphics, testable)  |
|    exciter | resonator | coupling | body | engine/loop     |
+-----------------------------------------------------------+
|  Validation harness  (energy, modal, convergence, ...)     |
+-----------------------------------------------------------+
```

The core never imports plotting or audio libraries. Visualization and wrappers depend on the core,
never the reverse. This keeps the physics portable to C++/Rust later without re-derivation.

### 3.2 Core interfaces (conceptual — refine in code)

- **Exciter**: produces an excitation signal or initial/boundary condition.
  `pluck`, `strike`, `bow`, `blow`. Continuous exciters expose per-sample force.
- **Resonator**: a discretized object that advances state one timestep given inputs.
  Must expose: `step()`, current `state` (for visualization snapshots), and an `energy()` method
  returning the discrete energy quantity (see §4) — energy reporting is mandatory, not optional.
- **Coupling**: nonlinear interactions between exciter and resonator (bow friction, reed/lip,
  hammer-felt) and between resonators (string-to-body, sympathetic strings).
- **Body / radiation**: maps resonator motion to output pressure (modal body, or convolution later).
  The air node itself is built in three tiers, all in `core/radiation.py`: a monopole **read-out**
  (`AirRadiation`, no back-reaction), a constant-resistance **load** (`RadiatedBody`), and the
  **frequency-dependent** load (`RationalAirLoad` / `ReactiveRadiatedBody`) — the exact first-order
  impedance `Z_a = R·jωτ/(1+jωτ)`, a resistance in parallel with the radiation mass, so the air
  stores as well as dissipates and the energy identity carries both. Mind that the **`R` of the
  second and third tiers are different physical quantities**: `RadiatedBody`'s is a *compact-source*
  resistance `ρ₀ω²/(4πc₀)` evaluated at one frequency, `RationalAirLoad`'s is the *saturated*
  plane-wave `ρ₀c₀/S`, and they meet only at `ka = 1`. The viewer surfaces the third tier as
  `airload` (web-viewer batch 17), where `air_corner = 0` walks it back to the second bit-for-bit.
  Above all three sits the
  **distributed** tier, `core/airbox.py` (`AirBox`, §12H): a 3-D Yee grid of actual air, which the
  lumped port structurally cannot stand in for — room modes, travel time, several listeners. It
  *contains* the lumped tier: far from the walls it reproduces `AirRadiation`'s monopole law. Its
  own back-reaction rung is `RoomPort` / `RoomLoadedBody` (batch 2): within one step the room seen
  from a port is a Thévenin source `p̄ = p̄_free + R_room·q`, so the body's load closes in a single
  division and `1 + G·R_room ≥ 1` makes it unconditionally passive. What that buys over any `R(ω)`
  is a **delayed echo** — a one-port's impulse response is a decaying exponential and never a
  reflection. `SurfacePort` / `RoomLoadedPlate` (batch 3) is the same rung for a body with **area**:
  the port becomes a matrix, and what that buys is a surface radiating by the *shape* of its motion
  rather than by its net volume — the thing no lumped terminal has the length scale to express. And
  `InteriorSurfacePort` / `RoomSuspendedPlate` (batch 4) is the last rung: the surface stops being a
  patch of *wall* and becomes an **object** in the room, loaded on both faces (`2·TᵀRT`) and blocking
  a path through it even at rest — which buys a radiation resistance that *crosses* the baffled
  case's rather than scaling it, and a far-field **direction** where every lumped tier is a monopole.
- **Engine**: owns the timestep loop, parameter smoothing, and (eventually) the audio callback.
  Today `engine.simulate()` drives exactly one resonator; polyphony needs it to drive a *scene* of N,
  some of which take many excitations internally — see §11.3a for which models are which.

### 3.3 Real-time safety (for the later native port — note now, enforce later)

- Audio callback: no allocation, no locks, no blocking, ever.
- Parameter changes are smoothed; never apply a raw jump (zipper noise / clicks).
- Visualization reads model state via a **lock-free snapshot / double buffer** — never shares the
  audio thread's working memory directly.

---

## 4. Mathematical foundation: energy-based FDTD

This is the spine. Every model follows the same five moves; the ideal string shows all of them.

### 4.1 The recipe (apply to every model)

1. Write the continuous energy `E(t)`; confirm `dE/dt = (dissipation <= 0) + (boundary flux)`.
2. Discretize. **Put the potential-energy term across two time levels** (a product of the
   spatial gradient at step `n` with the gradient at step `n-1`). This is the non-obvious move that
   makes energy conservation *exact*, not approximate.
3. Form the discrete energy `E^n`; **demand `E^n >= 0`**. That requirement *is* the stability
   condition (CFL for explicit schemes; unconditional for implicit).
4. Implement, then assert: lossless run -> `E^n` flat to machine precision (~1e-13); lossy run ->
   `E^n` monotonically decreasing at the analytic rate.
5. Only then add the next feature.

### 4.2 Ideal string

PDE (transverse displacement `u(x,t)`, wave speed `c = sqrt(T/rho)`, domain `[0,L]`):

```
u_tt = c^2 * u_xx
```

Continuous energy = kinetic + potential (strain):

```
E(t) = (rho/2) * integral_0^L (u_t)^2 dx  +  (T/2) * integral_0^L (u_x)^2 dx
```

Differentiating, substituting the PDE, and integrating by parts gives `dE/dt = T*[u_t*u_x]` at the
boundaries only — interior terms cancel exactly. Fixed (Dirichlet) or free (Neumann) ends kill the
boundary term, so `dE/dt = 0`.

**Grid:** `u[l,n] ~= u(l*h, n*k)`, with `h = L/N` the spacing and `k = 1/fs` the timestep.

**Difference operators** (see Appendix A for the full set):

```
delta_tt u = (u[l,n+1] - 2u[l,n] + u[l,n-1]) / k^2
delta_xx u = (u[l+1,n] - 2u[l,n] + u[l-1,n]) / h^2
```

**Explicit scheme** `delta_tt u = c^2 * delta_xx u`, rearranged:

```
u[l,n+1] = 2u[l,n] - u[l,n-1] + lambda^2 * (u[l+1,n] - 2u[l,n] + u[l-1,n])
where  lambda = c*k/h          (the Courant number — everything hinges on this)
```

**Discrete energy** (the conserved quantity; `<f,g> = h * sum_l f[l]*g[l]`):

```
E^n = (1/2)*||delta_t- u^n||^2  +  (c^2/2)*< delta_x+ u^n , delta_x+ u^{n-1} >
       \___ kinetic ___/          \________ potential, ACROSS two time levels ________/
```

This satisfies `E^{n+1} - E^n = 0` (interior, lossless) as an algebraic identity.

**Stability from positivity.** The kinetic term is a sum of squares (>= 0). The potential term is a
cross-time product and is not obviously non-negative. Requiring `E^n >= 0` forces:

```
lambda = c*k/h <= 1            (the CFL condition)
```

- At `lambda = 1` exactly: zero numerical dispersion; the scheme is *exact* and coincides with the
  digital waveguide / d'Alembert solution. Tune toward `lambda = 1`.
- For `lambda < 1`: numerical dispersion (high partials travel too slowly), worse as `lambda` shrinks.

### 4.3 Damping -> passivity

Add loss: `u_tt = c^2 u_xx - 2*sigma*u_t`, `sigma >= 0`, discretizing the loss with a centered
difference. The energy balance becomes:

```
E^{n+1} - E^n = -2*sigma*k*||delta_t. u^n||^2  <= 0
```

Energy only decreases — the scheme is **passive**, mirroring the physics. Frequency-dependent
damping (high partials dying faster, as real strings do) needs a richer loss operator but the same
passivity bookkeeping.

### 4.4 Boundaries -> summation by parts (SBP)

The discrete analog of integration by parts:

```
< f , delta_xx g > = - < delta_x+ f , delta_x+ g > + (boundary terms)
```

Fixed/free ends kill the boundary terms (energy conserved). A lossy/radiating termination is built
by making the boundary term a controlled negative-definite quantity. **Most "mystery energy leaks"
in a new model live in the boundary handling** — check SBP first when `E^n` drifts.

### 4.5 Why this foundation (implicit + nonlinear)

- **Implicit schemes:** define the potential term via a time-average (mu) -> an implicit update
  (solve a sparse system per step) -> **unconditional stability** (no CFL limit) and better accuracy
  for stiff systems. Given accuracy-first, this trade is usually worth it.
- **Nonlinearity:** frequency-domain (von Neumann) stability analysis does **not** apply to nonlinear
  systems. Energy analysis does. This is the only robust route to stable nonlinear plates
  (von Karman equations -> gongs, cymbals), which are the eventual sonic payoff.

---

## 5. Method ladder (roadmap by method, accuracy-first ordering)

| # | Model | New physics | Validate against | Notes |
|---|-------|-------------|------------------|-------|
| 1 | Ideal string (FDTD) + analytic modal solver | wave equation | harmonic series `f_n = n*c/(2L)` | **First milestone.** Build the validation harness here. |
| 2 | Stiff string | + bending term `-kappa^2 * u_xxxx` | stretched partials `f_n = n*f_1*sqrt(1+B*n^2)` | First model that sounds like a real instrument (piano-like). CFL bound tightens. |
| 3 | Damped string | + frequency-dependent loss | measured decay rates per partial | Passivity test: energy decreases monotonically. |
| 4 | Membrane (2D) | 2D wave equation, circular rim | Bessel zeros `f_{mn} = c*j_{m,n}/(2*pi*a)` | Visual showpiece begins. |
| 5 | Plate (Kirchhoff) | biharmonic operator | `f_{mn} = (pi/2)*sqrt(D/rho_s)*[(m/Lx)^2+(n/Ly)^2]` | Chladni patterns as diagnostics. |
| 5o | Orthotropic plate (grain) | `D_x u_xxxx + 2H u_xxyy + D_y u_yyyy` | `f_{mn} = (pi/2)*sqrt([D_x(m/Lx)^4 + 2H(m/Lx)^2(n/Ly)^2 + D_y(n/Ly)^4]/rho_s)` | Wood, not metal. Supported branch only; sine stays an *exact* eigenvector so the oracle is closed-form. `docs/dev/orthotropic-plate-plan.md`. |
| 5of | Orthotropic **free** plate | the same energy with `D_1` and `D_xy` **separate** (`H = D_1 + 2 D_xy` is not enough at a free edge) | no closed form — four probes, one per constant: free-beam reduction (exact at `D_1 = 0`), twist bound `24 sqrt(D_xy/rho_s)/(ab)`, `(x²,y²)` coupling form | A soundboard before it is glued in. Same `H`, two splits = the *same* supported plate and a **6.5x** different free one; the grain **reorders** the modes here. `docs/dev/orthotropic-free-plate-plan.md`. |
| 5g | Non-rectangular **outline** | none — the same operator on a *mask* | derived free-**circular**-plate frequency equation (self-checked 3 ways), and a zero-valued degenerate-pair split | The plate stops being a rectangle: a guitar top, with bouts and a waist. Free branch only — a supported curved plate is the membrane's spectrum *squared*, so it is refused rather than shipped. `docs/dev/guitar-plate-plan.md`. |
| 6 | Nonlinear plate | von Karman coupling | energy conservation (no analytic modes) | Gongs/cymbals. The deep end. |

Steps 1–3 are one resonator family deepening in physics. Breadth (modal percussion, bowed string,
wind/bore + reed) comes after the string family and the test harness are solid, reusing the same
exciter/resonator interfaces.

---

## 6. Validation & testing strategy (the heart of the AI workflow)

These become the CI suite. Each is a numeric assertion against closed-form physics — no ears needed.

1. **Energy conservation (lossless).** Run with `sigma = 0`. Assert `max|E^n - E^0| / E^0 < 1e-10`
   over the whole run. Drift = bug (wrong operator, boundary, or indexing). This is the strongest
   single correctness test.
2. **Passivity (lossy).** With `sigma > 0`, assert `E^{n+1} <= E^n` for all `n` (within tolerance),
   and that the decay rate matches the analytic value.
3. **Modal frequency match.** Excite, take the spectrum, compare detected partials to the analytic
   oracle for that model (table in §5). Assert per-partial error below a tolerance in cents.
4. **Convergence order.** Refine the grid (`h -> h/2`); error vs the analytic solution should shrink
   at the scheme's theoretical rate. If it doesn't, the scheme isn't what you think it is.
5. **Dispersion relation.** Measure phase velocity vs frequency; compare to theory. Confirms the
   `lambda = 1` exactness and quantifies dispersion for `lambda < 1`.
6. **A/B against recordings (later).** Spectral + per-partial decay comparison to real instruments,
   once analytic checks pass.

**Rule:** the energy report (`resonator.energy()`) and tests 1–4 must exist before model #2 is started.

### 6.1 Tolerance policy — why the bounds look loose

Closes §11 #5. Every numeric bound in the suite is chosen rather than defaulted, and most carry the
observed value beside them (`CONSERVE_TOL = 1e-10  # observed ~1e-12`). There are three tiers, and
they are not interchangeable.

| Tier | Bound | What it is for |
|---|---|---|
| **1 — acceptance** | `1e-10` | The lossless energy-drift bar of test 1 above. The *same* for every resonator: `DRIFT_TOL` appears in ~15 test modules, several of them commenting "the same bar as every other resonator". |
| **2 — machine-exact** | `1e-12` … `1e-15` | Quantities that are *exact* rather than approximate: a discrete mode that is an exact eigenvector, `radiated == injected`, a bit-identity between two code paths. Held to what the arithmetic can actually deliver. |
| **3 — physical** | per test, in cents or % | Where the discrete model legitimately differs from a continuum oracle (staircased boundaries, dispersion, a nonlinear limit). No global number is possible; each bound is measured first, then justified in its own assertion message. |

**The gap between tier 1's `1e-10` and the ~`1e-15` typically observed is deliberate headroom, not
slack.** `docs/dev/portability-contract.md` makes this harness the acceptance contract for the
eventual native port: the ported kernel is correct *iff* it reproduces these numbers under a
different language, compiler and BLAS. Tightening the acceptance bar toward what this machine
happens to observe would make the port fail for reasons that are not physics.

⇒ **Do not tighten tier 1.** Tightening tier 2 is fine where the quantity really is exact — that is
what the tier is for. Tier 3 is re-measured per configuration, never inherited (§12H batch 3's
lesson: a bound measured where the effect is hidden is worse than no bound).

---

## 7. Visualization plan

- **Phase 1 (now):** diagnostics *are* the visuals — energy-over-time traces, detected-vs-analytic
  partial plots, convergence plots, dispersion curves, mode shapes / Chladni patterns, spectrograms
  over a recording. These are both correctness tools and genuinely striking.
- **Later:** animated real-time model state (string displacement, membrane ripple, plate modes),
  moving to web/WASM for interactivity. Render reads state via lock-free snapshot (see §3.3).
- Visualization code lives outside the core and may import plotting freely.

---

## 8. Known problems / pitfalls

- **Numerical stability / CFL.** Explicit schemes blow up if `lambda > 1`; energy test catches it.
- **Boundary energy leaks.** The usual source of conservation drift. Check SBP.
- **Aliasing in nonlinear elements.** Bow, reed, nonlinear plate fold HF down as garbage —
  oversample around nonlinearities.
- **Parameter mapping.** Raw physics (Young's modulus, tension, mode damping) is not musician-friendly.
  Budget real work for mapping ugly physical params to a few intuitive macros, with smoothing.
  Started 2026-10-18 for the damped string (`docs/dev/parameter-mapping-plan.md`,
  `docs/dev/scientific-hurdles.md` §12), and the same day for the three linear plates — material,
  size, thickness or pitch, two ring times (`docs/dev/plate-mapping-plan.md`), which also gave the
  plate a frequency-dependent loss `σ₁`. The drum followed the same day — a cited head, pitch or
  tension, two ring times, exact on both shapes (`docs/dev/membrane-mapping-plan.md`) — with a
  drum-in-a-room page that shows how far the air moves a drum tuned in vacuo. The gong and the
  cymbal followed on 2026-10-19 — a metal, the settled pitch or the thickness, two ring times, a
  hard strike's start and settle read out, and the page guarded where the coupled solve cannot
  settle (`docs/dev/vk-mapping-plan.md`). The other strings followed the same day — the bow, the
  tension string from a cited material and gauge, the ideal string (sample rate following the
  pitch), the three barrier pages and the stiff string (`docs/dev/string-mapping-plan.md`), and
  on 2026-10-20 the strings on a body or a bridge, tuned through the coupling. The geometric
  string stays raw by the human's choice — its page plays no note. Smoothing stays a
  real-time-stage concern.
- **CPU budget x polyphony.** A single FDTD plate can saturate a core. *Which* models are polyphonic
  is settled in §11.3a (field models per instance, strings per voice); what remains here is the
  budget — voice counts and stealing — which is a real-time-stage concern, not one for now.
- **Real-time safety.** No alloc/lock/block in the callback. (Real-time stage.)
- **Visualization/audio thread coordination.** Lock-free snapshot only. (Real-time stage.)
- **Testing without ears.** Mitigated by §6 — keep it first-class.
- **Plugin build/distribution.** Codesigning/notarization (macOS), installers, format wrappers.
  (Real-time/ship stage.)

---

## 9. Phases

- **Phase 0 — Scaffolding.** Repo, package layout, test runner, CI, the exciter/resonator/coupling/
  body interfaces with a null/no-op core, and the empty validation harness wired to CI.
- **Phase 1 — MVP (see §10).** Ideal string FDTD + analytic modal solver + energy/modal/convergence
  tests + diagnostic plots.
- **Phase 2 — Stiffness + frequency-dependent damping.** Models #2–3.
- **Phase 3 — 2D membrane + plate.** Models #4–5; mode-shape visualization.
- **Phase 4 — Nonlinear plate.** Model #6; energy-method stability for gongs/cymbals.
- **Phase 5 — Real-time port + plugin.** Port validated DSP to C++ (JUCE) or Rust (nih-plug/CLAP);
  standalone + VST3/AU. Verify current framework/format support at this point.

---

## 10. First milestone — concrete spec (START HERE)

**Goal:** an ideal-string solver plus a validation harness that proves it correct. The deliverable
is not "a string" — it is "a string *and* a rig that measures exactly how its partials deviate from
theory." This sets the project's culture.

**Inputs / parameters:**
- `L` (length, m), `T` (tension, N), `rho` (linear density, kg/m), `fs` (sample rate, Hz),
  `N` (spatial grid points), boundary type (`fixed` | `free`), excitation (pluck position + shape),
  `sigma` (loss; 0 for the lossless tests).
- Derive `c = sqrt(T/rho)`, `h = L/N`, `k = 1/fs`, `lambda = c*k/h`. Assert `lambda <= 1`.

**Solver:**
- Implement the explicit scheme in §4.2 first (simplest; exact at `lambda = 1`).
- Expose `step()`, `state` (displacement array, for plotting), and `energy()` returning `E^n` from §4.2.
- Provide an analytic modal reference: `f_n = n*c/(2L)` and (optionally) a modal-synthesis solver to
  cross-check the FDTD output.

**Acceptance criteria (the milestone is done when all pass):**
1. **Energy conserved:** lossless run, `max|E^n - E^0|/E^0 < 1e-10` over >= 2 seconds of output.
2. **Partials correct:** detected spectral peaks match `n*c/(2L)` within ~1 cent for the first
   ~10 partials at `lambda` near 1.
3. **Convergence:** halving `h` reduces partial error at the expected rate.
4. **No NaN / no blow-up** across a sweep of valid `lambda` in `(0, 1]`; and a deliberate `lambda > 1`
   case is rejected at construction time.
5. Diagnostic notebook/script renders: energy-vs-time, detected-vs-analytic partials, and the string
   displacement animation.

**Suggested layout (Python):**
```
physsynth/
  core/
    operators.py        # difference operators (Appendix A)
    string_ideal.py     # IdealString resonator: step(), state, energy()
    exciter.py          # pluck/strike
    engine.py           # timestep loop
  analysis/
    modal.py            # analytic oracles (harmonics, later Bessel/plate)
    spectrum.py         # partial detection
  viz/
    plots.py            # energy, partials, convergence, dispersion
    animate.py          # displacement animation
tests/
  test_energy.py        # criteria 1, 2
  test_convergence.py   # criterion 3
  test_stability.py     # criterion 4
notebooks/
  01_ideal_string.ipynb # criterion 5
CLAUDE.md
HANDOFF.md
```

The layout above is the milestone as first specified. The Python it names is gone; the ideal
string's acceptance harness is now `crates/physsynth-core/tests/string_ideal.rs`, with its
oracle-only claims in `crates/physsynth-analysis/tests/oracles.rs` (retirement plan §31).

---

## 11. Open decisions — CLOSED (kept as a decision record)

**All five are closed as of 2026-08-10.** Three were answered by what the project actually did; #3
and #5 were decided by the human at the post-Phase-D fork. This section is kept rather than deleted
because the *reasoning* is the reusable part — and because those three had drifted into being
"open" long after practice had settled them.

1. **Python vs Julia** — **Python.** Settled at milestone 1, never revisited. The port to a systems
   language is a Phase-5 decision (C++/JUCE vs Rust, deliberately not made now); until then
   `docs/dev/portability-contract.md` is what keeps `core/` portable.
2. **Explicit vs implicit reference solver** — **both, exactly as this item's own recommendation
   proposed.** Explicit at `lambda = 1` for the ideal string (exact, dispersionless); the implicit
   `theta`-scheme arrives with the stiff string and carries every stiff and nonlinear model after it
   (`core/string_stiff.py`, `core/plate.py`).
3. **Which models are polyphonic** — answered structurally in §11.3a; the CPU-budget half stays
   deferred to Phase 5.
4. **First interactive visualization target** — **the web view, sooner.** Notebook-only plots were
   skipped in favour of the Phase-3.5 interactive viewer (`web/`, `physsynth/viz/`), which ran to 17
   batches and is what surfaced most of the models.
5. **Test tolerances** — **the existing bars stand; what was missing was the reason.** The policy is
   now written down in §6.1, including why the acceptance bar must *not* be tightened.

### 11.3a Polyphony — per-instance vs per-voice

*(Numbered `11.3a`, not `11.1`: `§11.N` already means "decision item N" in four plan docs, so a
subsection expanding item #3 has to say so. Same reason §6.1 is safe — §6's tests are cited as
"acceptance criterion N", never as `§6.N`.)*

"Which models are polyphonic" is two questions, and only one of them needs an engine that does not
exist yet.

**The structural half — physics, not CPU — is answered:**

- **Field models are polyphonic *per instance*.** A membrane (#4), a plate (#5/#5b/#6) or the air box
  (§12H) carries arbitrarily many simultaneous excitations on **one** instance: the excitations
  superpose on a single state array and the DOF count does not grow with the note count. Striking a
  drum twice is not two voices, it is one drum with two strikes. Already wired this way: `AirBox`
  takes N disjoint ports (§12H batch 2) and `SurfacePort` couples an entire node *set* (batch 3).
  Not yet wired: more than one simultaneous mallet on one membrane or plate — `MalletMembrane` and
  `MalletPlate` are each a single mallet. That is a gap in the *exciter* layer, not a limit of the
  model, and on the plate it is a small one: two mallets' influence columns superpose, so the
  extension is a 2x2 contact solve rather than a redesign (`docs/dev/mallet-plate-plan.md` §6).
- **1-D string models are polyphonic *per voice*.** Each sounding note is its own instance with its
  own state, and cost grows linearly with the voice count. Already wired this way:
  `SympatheticStrings` is N `IdealString` objects sharing one bridge point on a common body.

⇒ The answer to "which models are polyphonic" is **all of them, by two different mechanisms**, and
the engine must eventually express both: a scene of N resonator instances, some of which internally
accept many excitations. Note that the scene half already exists ad hoc — `AirBox` with N ports,
`SympatheticStrings` — while `engine.simulate()` still drives exactly one resonator.

**The budget half stays deferred to Phase 5**, which is what §8 already says: voice counts,
per-method budgets and voice stealing are real-time concerns and there is no real-time engine yet.
Measuring cost-per-second in offline NumPy would not transfer to a C++/Rust real-time budget — at
best the *relative* ranking across models would survive, and this project's own repeated lesson is
that a ratio survives a change of conditions where a magnitude does not (§12H batch 2). Pick it up
with §12F's voice-management bullet when Phase 5 starts.

---

## 12. Expansion horizon (future directions)

This is a map of where the project can grow, not a commitment. It is deliberately beyond current
scope. The two foundational decisions — **energy/passivity** and a **headless, interface-driven
core** — were chosen precisely because they keep most of these reachable: a new resonator, exciter,
or coupling drops in behind the existing interfaces, and energy bookkeeping keeps it stable. Pick
threads from here as the project matures; each bullet is a seed, not a spec.

### A. More methods (breadth)

- **Modal synthesis from data:** resonator banks driven by modal frequencies/dampings extracted
  from FEM meshes or measured impulse responses — lets *any* object become an instrument.
- **(Banded) digital waveguides:** bars, bowed bars, glass harmonica, singing bowls.
- **2D/3D waveguide meshes** for membranes, plates, rooms.
- **Mass–spring / mass-interaction networks** (CORDIS-ANIMA / ACROE paradigm): build arbitrary
  topologies of masses and springs — the natural substrate for a "build-your-own-instrument" UX.
- **Finite element method (FEM)** for arbitrary, non-analytic geometries.
- **Wind/brass:** full bore + reed/lip nonlinearity, toneholes, jet models; vocal-tract coupling
  (didgeridoo, beatbox, talking instruments).
- **Vocal synthesis:** articulatory vocal tract as a waveguide with a glottal-flow exciter (speech, singing).
- **Friction/contact/foley:** scraping, rolling, rubbing, rattles — environmental and sound-design use.

### B. Deeper physics (depth)

- **Full instrument chains:** string → bridge → body → radiated air, with realistic coupling.
- **Nonlinearities everywhere:** tension modulation, geometric (von Kármán) nonlinearity, and
  **collisions/contact** — string–fret, hammer/mallet, beating reeds, snares, prepared-piano rattles,
  bottleneck-slide friction.
- **Sympathetic resonance / coupled systems:** piano soundboard with all strings, sitar jawari,
  sympathetic strings, multi-string coupling.
- **Material realism:** anisotropy, layered/composite materials, inhomogeneity/aging, and
  temperature/humidity dependence. **Anisotropy is done for the simply-supported plate** (model #5o,
  2026-08-17): three bending stiffnesses instead of one, with a closed-form orthotropic Navier
  oracle because the sine survives as an *exact* discrete eigenvector. Two things it settled that
  are worth carrying forward. First, **the cross term changes tuning, not ordering**: it is a
  genuinely independent axis — real spruce sits at 0.567 of the value a "stretched isotropic" plate
  would be forced to — yet across the whole range between solid wood and no grain at all the mode
  *ordering* never moves. What it does instead is detune selectively, by 1.3% to 29% depending on
  the mode, with the leverage largest exactly where the direct stiffness is weakest. Second, and the
  part a coupled chain has to know: **the grain lives in the partial series and not in the level**.
  Against an isotropic plate matched on the fundamental, the mode ratios move 37% while the RMS at a
  single node straddles 1 across five pluck/pickup geometries — so a body judged by how loud its
  terminus rings is indistinguishable from metal.

  **The free boundary is now done too** (model #5of, 2026-08-17,
  `docs/dev/orthotropic-free-plate-plan.md`): a grained plate with a *free* edge, which is the
  boundary a soundboard actually has before it is glued in. It needs **four** bending constants where
  the supported branch needed three, and the reason is worth carrying: merging the coupling and
  torsional rigidities into one cross term `H` takes two integrations by parts whose boundary terms
  vanish only on a pinned rim, and a free rim keeps them — its corner force is *pure* torsion. The
  consequence is measured on both sides in one file: **two splits of the same `H` are the same
  supported plate bit-identically (a printed `0.0`) and different free plates by 6.5x in the
  fundamental.** So the two boundaries do not ask the same question of a material, and a free plate
  is an *instrument* for measuring wood — which is why the luthiery literature reads the shear
  modulus off a tapped plate.

  Three results generalise past this model. First, **the grain reorders the free plate's modes**,
  which #5o found it never does on the supported branch: the low spectrum is a race between a twist
  mode governed by the torsional rigidity *alone* (`omega_1 <= 24 sqrt(D_xy/rho_s)/(ab)`, a Rayleigh
  bound whose 5.3–5.6% overshoot turns out to be nearly material-independent) and a cross-grain
  bender governed by `D_y`; the crossing sits at `g_y/g_xy = 1.025` and real spruce is only 12.6%
  above it. Second, **the validation had to be assembled from four independent probes with one
  detector per constant** — no closed-form spectrum exists and no citable orthotropic table is
  freely available, so the batch derived its own: an exact reduction to the shipped 1-D free beam
  (which holds *only* at zero coupling), the twist quotient (provably blind to the other three), and
  an `(x², y²)` bilinear probe with an exact discrete closed form, which is the **only** one of the
  four that responds to the coupling rigidity at all. Third, the negative result: **the energy ledger
  cannot referee any of it** — three visibly different plates (spruce, its split swapped, all of `H`
  taken as torsion) conserve at 1.5–2.1e-13 with fundamentals of 5.68, 3.79 and 5.99. Two smaller
  scars: an argument that is *superseded* but still validated is still a live constraint (the
  isotropic `nu in (-1, 1/2)` check rejected a legitimate orthotropic plate whose implied `nu_yx` was
  0.70), and "exact in exact arithmetic" is not exact in doubles when the terms are products of `h²`
  with `1/h⁴` — two closed forms landed at 2.5e-14 rather than machine precision.

  The remaining anisotropy work is **orthotropic von Kármán** (needs a four-constant in-plane
  compliance tensor, and has no closed-form oracle) — deliberately refused again, with this batch as
  its prerequisite since it shares the strain-energy assembly. The **non-rectangular (guitar-shaped)
  outline is now done** (model #5g, 2026-08-26, `docs/dev/guitar-plate-plan.md`): it was indeed the
  membrane's staircasing problem in a 4th-order operator, and four results are worth carrying.

  First, **the mask is not the outline.** A curved rim staircases into one-node spikes that touch no
  complete quadrature cell, so their trapezoidal area weight is exactly `0` and the free plate's
  *mass* matrix is singular — the time-step factorisation fails outright, and two such nodes are
  enough. The fix (keep only nodes carrying area, to a fixed point) is a **silent geometry change**,
  which is the second result: the rule is purely topological, so on a coarse grid with a deep waist
  it can fire in the *middle* of the plate, and energy, nullspace and spectrum all survive that
  intact. It is asserted geometrically instead — every dropped node within one `h` of the rim, which
  the default outline meets at a measured 0.70–0.75 `h`. The measured depth is *exposed* and
  asserted rather than only compared: a bar that raises only when violated is never observed on a
  grid that passes, so a sign error in it would leave every test green.

  Third, and the part that generalises past plates: **the staircase error is largely a domain-size
  error rather than an operator error.** The frequency error tracks the mask's *area deficit*
  mode-independently, so a staircased plate behaves like a well-modelled slightly *smaller* plate;
  dividing the deficit out lifts O(h) toward O(h^1.5). That reading was measured on a disk, where it
  is worth 6–15×, and it **survives on the guitar at only 3.7–7.4× and without the monotonicity** —
  a uniformly convex boundary cannot distinguish "area deficit" from "distance from the rim", and a
  concave waist beside convex bouts can. The plate reports its deficit and applies nothing.

  Fourth, the **simply-supported branch is a negative result**: `B = L @ L` already accepted any
  mask, and `eig(L²) = eig(L)²` makes a supported curved plate's spectrum exactly the membrane's
  squared on the same outline. It is refused at construction rather than offered as a model surface
  with no content. The oracle for the free branch had to be **derived** (a free *circular* plate,
  self-checked three ways) because no closed form exists for the guitar itself — the same position
  #5of was in.
- **Tube acoustics:** thermoviscous wall losses and the radiation of a plain open end are **done**
  (2026-12-29, `docs/dev/wind-loss-plan.md`): both as passive branches with exact books, against
  Kirchhoff's and Levine & Schwinger's exact theory, and on both wind pages. **Cones and flares are done
  in the core** (2026-12-29, `docs/dev/cone-bore-plan.md`): any shape, stable to `λ = 1`, a cone's
  interior exact there. Both wind pages offer a cone with its mouthpiece and a cylinder with a bell; the bell's page says up to
  what frequency one pressure per cross-section holds, against the whole sound field
  (`physsynth_analysis::flare`). Not modelled: a flanged or flared mouth's radiation, and the
  higher modes of a wide tube. **Tone holes are done in the core** (2026-12-29, `docs/dev/tone-hole-plan.md`): open or
  under a finger, passive at `λ = 1`, first notes within 0.3 cents of transfer-matrix theory. The reed
  page has six under the fingers, on a cylinder or a cone, placed so that the played notes make a scale. Fingers can move during a note, with their work on the air booked: the reed page
  slurs, trills and plays the scale or a melody in one breath, a tongue on the reed (§12 there) parts notes and makes rests, and the reed can beat on its mouthpiece (§13), curling onto it first (§14). Holes do not hear each other through the air outside.

### C. Numerical-methods frontier

- **Port-Hamiltonian formulation (high leverage):** model every subsystem as an energy-exchanging
  set of ports. It generalizes the energy/passivity philosophy already chosen and lets heterogeneous
  subsystems (string + nonlinear bridge + air) be coupled while *provably* preserving passivity.
  This is the structural way to scale §3's coupling without each new junction risking instability.
- **Implicit/energy schemes throughout**, higher-order and spectral methods for accuracy.
- **Model-order reduction** (POD, balanced truncation): FEM-level accuracy at modal-synthesis cost.
- **Differentiable physical models (high leverage):** make the solver differentiable so physical
  parameters can be fit by gradient descent — see §D.
- **ML surrogates:** neural operators / DeepONet / PINNs that approximate an expensive solver for
  real-time playability while keeping physically meaningful controls.

### D. Inverse problems — calibration & sound matching

- **Auto-calibration:** given a recording of a real instrument, fit the model's physical parameters
  to reproduce it (leans on differentiable simulation from §C).
- **Automatic perceptual mapping:** learn the map from raw physics (tension, stiffness, damping) to a
  few intuitive macros — directly attacks the parameter-mapping pitfall in §8.

### E. Performance, real-time, platforms

- **GPU acceleration:** FDTD grids and meshes map naturally to GPU (CUDA / Metal / compute shaders /
  WebGPU); the bridge from accuracy-first offline to interactive real-time.
- **WASM + WebGPU + SIMD** for a browser-native interactive build.
- **Embedded / hardware:** Bela, Daisy, eurorack module, or FPGA for ultra-low-latency playable
  instruments; mobile.
- **Voice management:** polyphony, voice stealing, and per-method polyphony budgets.

### F. Expressive control & haptics

- **Expressive controllers:** MPE, MIDI 2.0, breath/wind controllers, pressure/force sensors —
  mapping real gesture (bow speed/pressure/position, breath, embouchure) to the exciter.
- **Haptic / force-feedback** controllers that let the player *feel* the model — closes the loop with
  the mass-interaction paradigm (§A).
- **Native microtonality / alternate tunings:** physical models tune continuously — a built-in strength.

### G. Visualization, UX, and the instrument sandbox

- **Real-time 3D** rendering of the vibrating object with modal/Chladni overlays, slow-motion, and
  synchronized spectrograms.
- **"Build-your-own-instrument" sandbox:** draw a shape, assign materials, hear it — the dream UX,
  built on FEM (§A) + mass-interaction (§A) + the headless core.
- **Educational mode:** expose the live physics and math, extending the diagnostics-as-visuals
  philosophy already in §7.
- **VR/AR:** walk around and play a giant resonating object in spatial audio.

### H. Spatial audio, radiation & room

- **The 3-D air box** — *four batches shipped* as `core/airbox.py`. Batch 1 (`AirBox`): a
  rigid/absorbing rectangular room on a Yee grid, energy-exact, with the tensor-cosine room modes as
  a machine-precision oracle and the free field reproducing radiation batch 1's monopole law —
  deliberately **read-out only**. Batch 2 (`RoomPort`, `RoomLoadedBody`): the **two-way port**, and
  it is to batch 1 what `RadiatedBody` was to `AirRadiation`. The room is linear in the injected
  volume velocity with a *diagonal* instantaneous response (an injection changes its own nodes and
  nowhere else within a step), so it presents a Thévenin equivalent `p̄ = p̄_free + R_room·q` and
  the body's rank-1 solve closes in one division, unconditionally passively. **N instruments share
  one room** provided their ports are disjoint — which is exactly the condition making each scalar
  solve exact, hence the refusal of overlap. The port does **not** step the room; the caller does,
  once, after every port has solved, which is what keeps `StringBodyBridge` composition working.
  Batch 3 (`SurfacePort`, `RoomLoadedPlate`): the **distributed area coupling** — a plate flush in a
  wall radiating from *every node* rather than through one lumped terminal. The room's instantaneous
  response over a node *set* is **diagonal** (measured exactly `0.00e+00` off-diagonal), so the load
  is `TᵀRT` — constant, symmetric, PSD, sparse — and it folds into the plate's own `splu` with
  nothing new solved; batch 2 is its rank-1 case. What that buys is a claim no one-port can even
  state: a surface radiates by the **shape** of its motion, not by its net volume displacement, so
  an even-index supported mode whose net volume velocity is *identically* zero — and which every
  lumped tier in this repo therefore calls silent — radiates **5.6×** the (1,1) mode's energy.
  Its finding is a warning about this project's own primary bug detector: **the conserved total is
  structurally blind to a wrong coupling constant**, because each side's ledger telescopes against
  whatever pressure *it* used, so the money test is `radiated == injected` plus a differential
  per-node `R_j`, never the total. Batch 4 (`AirBox.add_cut`, `InteriorSurfacePort`,
  `RoomSuspendedPlate`): the **interior two-sided (dipole) plate** — the plate stops being a source
  and becomes an **object**. It hangs *in* the room, radiates from both faces, is driven by the
  pressure *jump* across it, and blocks a path through the room **even at rest**. The
  implementation news was better than the area-coupling plan feared: prescribing a face velocity and
  injecting a `∓q` pair on the two node planes straddling it are the *same arithmetic*
  (`A_face·w_z = W` identically), so the port protocol, the injection weights and the `injected`
  ledger are all batch 3's, and **the only new machinery is the cut** — zeroing `u` on a set of
  faces, which the energy identity absorbs for free because a cut face's contribution to the
  kinetic sum is identically zero. The cut brings a *new* machine-precision oracle rather than a
  restriction of batch 1's: a full cut makes two rooms of length `(m+½)h` and `(N−m−½)h`, the cut
  end is **face-centered**, and the exact eigenvector is `cos(nπi/(m+½))`. Its finding **outranks
  batch 3's and corrects it**: batch 4 has a coefficient batch 3 did not — the **2** of the two
  loaded faces — and **the money test is blind to half the ways to get it wrong** (a `1×` inside the
  factorization only leaves `|radiated − injected|` at rounding; a consistent `1×` leaves the scene
  total at rounding). So the money test is *not sufficient either*, and the guard that catches both
  is the **coupled residual at two timesteps** against the room's own post-closure pressure jump.
  The headline is that the blockage is not a refinement of the source: drop the cut, keep the `∓q`
  pair, and the resulting legal dipole *source* — the "phantom" — has a `t50` **diverging** from the
  real plate's under refinement (5.2, 19.3, 40.8 at 1×/2×/3×), which is what proves the cut is
  load-bearing. What the object buys that no `R(ω)` can state: the radiation resistance ratio
  dipole/baffled **crosses 1** — spanning 0.28 to 2.31 over a sweep from `ka = 0.8` to `2.8`, with
  the crossing bracketed to the one sweep interval `ka ∈ [1.0, 1.3]`, which is all a sweep ever
  claims — and the far field has a **direction**, an 85× null in the plate's own plane, where every
  lumped one-port here is a monopole. Still deferred, in rough order of appetite: **PML** or higher-order absorbing
  boundaries, since a locally-reacting impedance wall is matched at normal incidence only;
  **scattering objects and non-rectangular rooms** (staircasing in 3-D — the membrane batch's lesson
  again); a plate **not aligned with a grid plane**, and one of finite thickness; **moving ports**;
  and **viscothermal air absorption**.
- **Batch 5 — the drumhead in the room — is SHIPPED** (`docs/dev/air-box-membrane-plan.md`).
  `RoomLoadedMembrane` and `RoomSuspendedMembrane` put model #4 in the air box on both tiers and in
  both domains, over a seam (`_PlateSurface` / `_MembraneSurface`) extracted first in its own
  bit-identical commit. §12H's "the port needs no change for either" was **measured wrong**:
  `_check_footprint` built its required set as a bounding **box**, so a *circular* membrane — a
  drumhead — was refused at every resolution and refining made it worse. The required set is now
  span-wise (rows ∪ columns), which reduces to the box for a rectangle by construction. The
  headline is that a membrane has **no coincidence frequency** — `c = √(T/ρ)` has no `ω`, so
  `k₀/β = c/c₀` at *every* mode — and the batch's own correction to it is that the sharp threshold
  at `k₀/β = 1` is a **large-surface** statement: at `ka = 8` the knee is exact and each arm saturates
  at its plane-wave asymptote (1 baffled, 2 suspended), with a **70×** rise across the knee measured
  over the band that stays resolved (≥5 air cells per structural wave — the full sweep's 3773× has an
  under-resolved bottom point and is an upper bound, batch 4's "the crossing is the claim, the
  magnitudes are not" arriving again); and **no knee at all** at
  `ka = 1.2`, where a real head's first modes live. A drumhead is quiet because it is *compact*, not
  because it is subsonic. And a third methodological finding: the lagged-explicit load drifts the
  scene total by 3.8e-2 while `radiated == injected` stays at 1.6e-16 — so batch 3's blind spot was
  the total, batch 4's was the money test, and batch 5's is the money test again *for the opposite
  reason*. **The von Kármán plate (#6) is batch 6**, with its extension point named in the plan's §3.
- **Batch 6 — the gong in the room — is SHIPPED** (`docs/dev/air-box-vk-plate-plan.md`).
  `RoomLoadedVKPlate` and `RoomSuspendedVKPlate` put model #6 in the air box on both tiers and both
  boundary branches (`supported` = gong, `free` = cymbal), which **completes §12H's model list**:
  every resonator in `physsynth/core/` that can be a surface now can be one *in* the room. Batch 5's
  extension point was right and is the only part of its handover that survived contact — the load is
  linear in `w^{n+1}` and independent of the Airy stress `F`, so it folds into `A` once, and what the
  seam needed was a **loop hook** (`solve(lu, rhs_fixed) -> (w^{n+1}, F^{n+1})`) rather than a second
  `rhs()`, because the loaded back-substitution sits *inside* the Picard iteration. The one
  substitution, `rho -> rho_s`, is the batch's silent-failure trap (model #6 has no `rho`; `rho_v`
  and `rho_s` differ by 1000× at `e = 1 mm`, and every ledger stays green either way), so the
  `nonlinear=False` bit-identical regression was **falsified deliberately** — the slip fails 8/8
  cases two ways, and a pure *reassociation* of the `f_ext` term still fails 5/8.
  The headline: **a loud plate's radiation is time-varying at fixed geometry, and a quiet one's is
  not.** Same plate, same room, same strike position, one flag apart — the shape-radiation
  functional moves 1.4% at `w/e = 0.05` and 46.0% at `w/e = 3` (33× the control; 39× suspended),
  with modal-share drift 0.029 against 0.362 behind it. This is the first radiating object here
  whose acoustic character is a function of **how hard it was hit**, and no `R(ω)` can state it: a
  scalar-per-frequency load has one pattern per frequency. The **separation** survives batch 5's
  resolution restriction (20× and 18× over the modes that keep ≥5 air cells per structural wave)
  but the **multiplier does not** — the cascade's destination modes are exactly the ones the air
  grid resolves worst, so only the separation is claimed. The compact limit does not merely
  under-read: the monopole is 3e-7…3e-6 of the true figure and, for the suspended cymbal, moves the
  **wrong way** (rising 1.38× while the true efficiency falls). Five more claims died on
  measurement, two of them the plan's own: the ledger is the wrong observable (the room's own
  build-up moves the *control* 1.79× while the effect moves the claim 3.64×); §7.7's directivity is
  refused on a **costed contradiction**, not cost — a 120 ms window needs a 41 m room; the cost
  model was 8× optimistic; and the money test is blind for a **third distinct reason** (it is
  arithmetic on whatever `w^{n+1}` came out of the solve, so an under-converged one is ported
  self-consistently). The finding a later batch most needs: **the air grid cannot be coarsened to
  buy affordability, because coarsening the ROOM breaks the PLATE's fixed point** — 72 Picard
  sweeps at 57.9 kHz, NaN at 33.0 kHz — a second, independent reason this family's cost runs the
  wrong way on top of the 3-D CFL's `h⁻⁴`. **Newton reaches this one as of 2026-09-06**, and it did not
  before: `_VKPlateSurface.solve` used to run its *own* Picard loop against the room-loaded
  factorization and never consult the flag, so the scene was wrapper-blocked rather than
  iteration-bound. It now drives the plate's own kernel against that factorization and honours
  `couple_method`; the wall moves from `w = 4e` to `6e` at N=20 and from `4.5e` to
  `10e` at N=8 — **both ends move with the grid**, so the gain is a fixture's number and not the
  family's — at 1.0-1.5x the back-substitutions (`docs/dev/air-box-vk-newton-plan.md` §7). **The
  default moved 2026-09-07** and it is a fallback rather than a flip: `couple_method="auto"` runs
  the sweeps and re-solves with Newton only where they fail, so a step that converged before is
  bit-identical to what it was and only the failures changed (`docs/dev/vk-newton-plan.md` §15). What Newton does **not** fix is the
  coarsening argument above: the fixed point it rescues is the plate's, and the reason coarsening
  the room breaks it is the strain the coarser room lets through. **The viewer batch is SHIPPED** (`vkroom`, viewer batch 19,
  2026-08-17), and it did not merely surface this one — it corrected it. The headline's
  **separation** survives everywhere (17-102x across every rig measured), but its
  **magnitude is not grid-converged**: refining the air cell 12% takes the struck arm's
  resolved spread 7.04% -> 1.99% while the linear control holds at 0.05-0.12%, and a 0.1%
  change in `h` alone moves it 7.04% -> 2.78%. So batch 5's "quote the resolved band"
  doctrine is **necessary and not sufficient** — a resolution-restricted observable can
  still be a function of the resolution — and part of the sensitivity is the *statistic*
  rather than the physics, since a max/min of four near-equal numbers amplifies whatever
  moves either end (two rigs agreeing to ~1% per window differ 33% in the ratio). The
  viewer batch also sharpened this bullet's own cost finding: coarsening breaks the fixed
  point **along the CFL line**, where `h` and `fs` are tied. Hold `fs` fixed and lower the
  Courant fraction and the fixed point is **untouched** (identical 72/5 sweeps at
  0.90/0.60/0.45) while the node count falls as `(L*lambda)^3` — what breaks then is the
  claim, since the resolved mode count collapses 17 -> 8 -> 6 of 289. A stability limit and
  a validity limit are not interchangeable, and only the first announces itself.
- **`StringVKPlateBridge` — the gong on a string — is SHIPPED**
  (`docs/dev/string-vk-plate-bridge-plan.md`). The last thing this section left out. All three of
  its named blockers resolved, and only one the way it was framed: `VKPlate.step()` gains `f_ext`
  (the bridge force is **sweep-invariant**, so it is added to the RHS once *outside* the Picard
  loop — strictly simpler than batch 6's room load, which is linear in the unknown `w^{n+1}` and had
  to fold into `A`, which is why this batch needs no `solve()` hook); `plate.rho` becomes `rho_s`,
  and the per-node force mass is now a shared `VKPlate.force_denominator` that `_VKPlateSurface`
  reads, so one wrong expression turns **46** tests red across both consumers instead of one;
  and `pressure()` is **refused** rather than supplied, because batch 6 measured the compact
  monopole at 3e-7 of the truth and pointing the wrong way for a cymbal — the absence is asserted by
  a test. This section's phrasing of the physics question was itself stale: the *2-DOF* estimate is
  `StringBodyBridge`'s footgun, while `StringPlateBridge` has used the **exact** Sherman–Morrison
  margin for two batches. Answering the sharper question: the exact linear margin **stays
  sufficient**, because the conserved total is `E_lin + H_mem + E_conn` and `H_mem` is a sum of two
  squared norms with *no cross-time term* — unlike the θ-weighted bending potential, which has an
  indefinite one — so it cannot subtract and a PD linear form stays coercive at any amplitude
  (verified at 95% of the ceiling under a strongly nonlinear run). But it is sufficient, **not
  tight**, and no longer the whole safety story: the failure mode **migrates** to Picard
  non-convergence, which a statement about a quadratic form is structurally blind to — under the
  **sweeps**; under Newton this scene's pluck ceiling is ≥4.3× the best-effort Picard one
  and the migration target is gone (`vk-newton-plan.md` §14.2). Since 2026-09-07 the default is
  `"auto"`, which re-solves a failed sweep with Newton, so the migration target is gone on the
  default path too — reaching it now takes an explicit `couple_method="picard"`, which is what the
  test that documents this blindness had to be pinned to (§15.7). The headline
  is the string's departure from the *same plate's* linear self, which is identically `0.0` for a
  linear body — doubling the pluck doubles a leapfrog and an LU back-substitution *exactly* — and
  grows at second order in the pluck **once normalised by the linear response** (1.99/1.94
  supported, 1.97/1.87 free; the *absolute* departure is third order, since the von Kármán force is
  cubic in `w` and the denominator carries one power of the amplitude), saturating near 0.81 once
  the trajectories decorrelate. The plan's own energy-share headline died on the shipping rig: peak
  share is a **bounded** observable, so at 82% it has no headroom, goes non-monotone and changes
  **sign** — its control half survives (a linear body's share is amplitude-invariant to machine
  precision) and neither its size nor its sign is claimed. And the batch's cost finding inverts §8's:
  wall-clock runs the right way (no room, no 3-D CFL), but the coupling's difficulty goes like
  `k²` times the **strain**, so **shrinking the plate breaks the fixed point** — 40 cm converges to
  `w = 9e`, 8 cm caps out by `w = 6e` at the default 50-sweep cap — which means audio-band,
  string-drivable and Picard-convergent do not all hold here. *(The `1/h⁴` this bullet used to name
  was **falsified 2026-09-06**: grid refinement is nearly free and the driver is curvature, not `h`;
  a third of the wall was the sweep cap rather than divergence; and Newton, built behind
  `couple_method`, moves the amplitude boundary 2–4× across a mapped grid and takes **this scene**
  to a pluck ≥300 mm, deflecting the plate to 150–550× its thickness in four to six iterations —
  which puts von Kármán's moderate-rotation range, not the solver, in the way. The trilemma above
  is about the **audio band** and is untouched by any of that. `docs/dev/vk-newton-plan.md` §2.2,
  §2.3, §13.2, §14.2, §14.5.)* A batch wanting the gong *impression* still needs a mallet,
  not a budget. ~~And there is no mallet-on-a-plate composition to reach for.~~ **Half of that is
  now on the shelf (2026-09-06, model #7p, `docs/dev/mallet-plate-plan.md`):** `MalletPlate` strikes
  a **linear** `Plate` — supported soundboard or free-edge cymbal, on any of the three outlines —
  with the membrane mallet's contact solve unchanged and the explicit resonator's local nodal mass
  replaced by a precomputed **driving-point influence column** `(k²/force_den) A⁻¹ e_node`, which is
  what an implicit resonator offers instead. It **refuses a `VKPlate`**, and the other half of
  this bullet is now shipped too — **model #7g, `MalletVKPlate` (2026-09-06,
  `docs/dev/mallet-gong-plan.md`)**, the gong. The premise still holds: the von Kármán step is
  nonlinear, so it is not affine in `f_ext`, the influence column does not exist, and superposition
  — the whole basis of the scalar collapse — is unavailable. What replaces it is an **outer
  iteration on the contact force wrapped around a full plate solve per evaluation**, whose frozen
  tangent is the *linear* plate's own drive-point admittance `g_s`. That choice is what makes the
  model degenerate **exactly** to #7p when the coupling is off — the outer loop then exits at one
  iteration, always, which is the anchor a sign error cannot survive — and it lets model #7's
  contact root-find be reused unchanged rather than re-derived inside a nonlinear solver.
  **Two of this bullet's own numbers were wrong, and the batch is mostly about why.** It priced the
  gong at *"~10–100× the cost per step"*: measured against a bare `VKPlate` step taken from the
  identical state, it is **1.9–2.3×** over a whole strike-and-ring run and 2.4–2.9× during contact,
  because the outer loop converges in a mean of **1.9 iterations and a maximum of 2**. And it said
  there is *"no closed-form derivative for the outer iteration"*: there is one, and it is this
  project's own Jacobian-vector product — differentiating the fixed point gives
  `dη/df = −([J⁻¹ influence]_node + g_h)` for exactly the `J` the Newton batch asserted against a
  finite difference. It is not used to step (a GMRES per iteration would cost more than the chord
  it replaces) but it is what *explains* the iteration count: the contraction is bounded by
  `|1 − g_exact/g|`, measured at 2e-6 to 1e-2. Within that bound the mallet appears **only in the
  denominator** — `|g − g_exact|` is bitwise identical across a 200× mass range — so a heavier
  mallet does converge more slowly, by a bounded factor (1.6× across that range) rather than by an
  amount that grows. `StringVKPlateBridge` is still the precedent for what does *not*
  transfer: its spring force `F = K η^n` is sweep-invariant and enters the RHS outside the Picard
  loop, which is exactly the property a discrete-gradient contact force (implicit in `η^{n+1}`, and
  implicit is what makes it conserve) does not have — which is why the force here has to sit in an
  outer loop rather than in `rhs_fixed`.
  The physics payoff is one measurement against a control that is twelve orders of magnitude
  quieter. At `alpha = 1` every part of the exciter's *physics* is homogeneous of degree one, so on
  a **linear** plate a four-times-harder strike gives a four-times-larger response and nothing
  else — departure **0.0** on Windows, **3.52e-13** on a Linux runner, held under the tier-1
  `1e-10` bar. It was first asserted as an exact `0.0`; the *solver* is not homogeneous (a 0/0
  Taylor-branch threshold and a bracketed root find both carry absolute scales), so that was a
  claim about one fixture on one machine — see `docs/dev/mallet-gong-plan.md`. On the gong, with
  the felt thus contributing nothing by construction, the departure is **2.12**. Model #7p's *"the felt exponent is the only source of dynamic timbre"*
  is a statement about a linear resonator; on a gong the felt can be removed from the question and
  the timbre still moves. A power-weighted spectral centroid splits the same pair of causes very
  differently — 0.16% for the felt against 74% for the plate across a 16× dynamic range, a factor
  of 450 — which is the air-box family's "no single detector is sufficient" rule arriving on a
  contact model.
  Three things do *not* carry over from #7p: **rectangles only** (`VkParams` hardcodes the outline,
  so "the outline is free" was a property of the linear mallet), **no `pressure()`** (`VKPlate`
  carries no acceleration field), and the free branch's read-out error — which is still quadratic
  in the rigid drift, but was **invisible until the outer tolerance was tightened**, because the
  nested solve's own error was larger than the cancellation error it was supposed to expose.
- **The three-way chain — `string → bridge → room-loaded gong → room` — is SHIPPED**
  (`docs/dev/string-vk-plate-room-plan.md`). The thing the air-box family and the bridge batch each
  deferred to the other. Two of its results arrived before any claim did: it composes with **zero
  core edits** (the wrappers' `__getattr__` already reaches every name the guard assembles from,
  and the guard comes out bit-identical to the bare plate's on all four combinations, because the
  air load is *dissipative* — it enters `A`, never `G0`), and the bridge plan's **"third fixed
  point" does not exist**. There is one: `F = K η^n` is sweep-invariant and enters the RHS outside
  the Picard loop, the room's terms go into `rhs_fixed`, and `TᵀRT` folds into `A` once, so bare
  and loaded bridges take the *same* sweep count at the same pluck (4/4 loud, 3/3 quiet). Say "the
  room adds no outer iteration", never "the room does not affect convergence" — batch 6's finding
  that *coarsening* the room breaks the plate's fixed point stands beside it, not against it. The
  obvious headline then died against a shipped batch's own numbers: batch 6's `sigma_shape` with a
  string in place of its strike, on batch 6's rig, at the **same** peak `w/e = 3`, is **flat to
  four digits** — 0.27% against a 0.28% control, where the strike gives 46.0% against 1.4% — and
  the loud arm's spread lands *below its own quiet control*, which is what makes it a null result
  rather than a small one. Radiated fraction over the 120 ms window: **0.0042%** of the scene, so
  the room here is a read-out and not a variable. The reason is that **`w/e` is not an amplitude
  when the drive is a point force**: a point force on a free plate feeds the `{1, x, y}` rigid
  nullspace, rigid motion stretches nothing, and the von Kármán coupling is a functional of
  *stretching* — so at matched peak displacement the string-driven plate carries ~190× less energy
  than a struck one (158× raw, 190× normalised by `(w/e)²`; the un-normalised 781× compared two
  different displacements — its struck arm was started at `w/e = 3` and *rang up* to 5.213, so it
  was not a matched peak at all — batch 6's own warning landing inside the batch that cites it),
  with
  95.5% of its motion rigid. Note the struck arm's 0.00% rigid share is an **identity, not a
  measurement**: a displacement start gives the nullspace no velocity. The two boundaries are then
  out of reach by *opposite* mechanisms — the free cymbal reaches `w/e = 3` and 95.5% of it is
  bounce, while the supported gong has no nullspace to hide in and reaches only `w/e = 0.121` at
  the same pluck. **The claim that replaced it: whether a string can play a gong nonlinearly is
  decided by band overlap, not by how hard you pluck.** Hold the plate and move the *string's*
  fundamental across the plate's first flexural mode (by length, so the wave impedance is fixed) at
  constant pluck energy, and the rigid share collapses 95.5% → 4.5% while the departure from the
  plate's own linear self spans **5894×** between the worst and best overlap — all at peak
  displacements well inside where the model is faithful, and reproduced **across two rigs seven
  times apart in sample rate**. That converts this section's own closing line above from an
  assertion into a mechanism, and sharpens it: it is **not a budget question** — a string cannot
  deliver the *shape* at any budget unless its band reaches the plate's. Two negative controls
  matter as much: a **10× change in bridge stiffness** moves the rigid share by less than one point
  (the coupling saturates in `K`, and the guard refuses beyond it anyway), and the rigid share is
  **amplitude-invariant** to three figures across plucks 188× apart in energy. Its contribution to
  the family's "no single detector is sufficient" rule is a new *kind* of blind spot: a wrong
  string reaction is caught by the scene total (2.8e-15 → 8.8e-2) and invisible to the money test,
  but a `drive_index` that merely **differs between two runs** moves the comparison 1.7× with
  *every* detector at machine precision — because each run is internally consistent, so there is
  nothing inconsistent to detect. **The three detectors are jointly insufficient against a
  comparison, not only against a coefficient.**
- **3D radiation modeling** with directivity, plus HRTF / ambisonics output — the box produces a
  pressure field; turning that into a binaural or B-format signal is a separate, non-physics batch.
- **Room coupling:** place the modeled instrument inside a modeled acoustic space. Done for the
  lumped-port body: `string → bridge → RoomLoadedBody → AirBox` runs with the room loading the body
  back, and two instruments in one room hear each other at `c₀` with the arrival index measured.
  Done for the *distributed* body too, as of batch 3: `RoomLoadedPlate` couples a plate to the air
  over its whole surface and `StringPlateBridge` accepts it as a body unchanged, so
  `string → bridge → RoomLoadedPlate → AirBox` is a running chain. And as of batch 4 the room can
  reach the plate from **both** sides: `string → bridge → RoomSuspendedPlate → AirBox` runs with the
  same `connection.py`, and the stability guard comes out bit-identical to the bare plate's —
  retiring batch 3's own prediction that the face cut would break it. And as of the three-way chain
  the body may be **nonlinear** as well as distributed: `string → bridge → RoomLoadedVKPlate |
  RoomSuspendedVKPlate → AirBox` runs on both tiers and both boundaries, again with no edit to
  `connection.py`. Every combination this section can name is now a running chain.

### I. Ecosystem & product

- **Instrument/preset library** of calibrated real instruments, with a shareable format.
- **Multi-format plugin** (VST3 / AU / AAX / CLAP) + standalone + a reusable DSP **SDK/library**.
- **Patching / scripting language** for defining models (a physical-modeling DSL; or integrate with
  Faust, which already has a physical-modeling library).
- **Open-source core** with a commercial plugin on top, if that fits the goals.

### J. Research / novel territory

- **Hyperreal instruments:** physics beyond real materials — negative stiffness, time-varying or
  morphing geometry (a string becoming a tube mid-note), non-Euclidean or fractal resonators.
- **Mega-instruments:** many objects coupled into one playable physical system.

---

## 13. References

- S. Bilbao, *Numerical Sound Synthesis: Finite Difference Schemes and Simulation in Musical
  Acoustics*, Wiley, 2009. **Primary reference** — strings, bars, membranes, plates, nonlinear
  plates, all with stability analysis.
- J. O. Smith, *Physical Audio Signal Processing*, CCRMA (free online) — digital waveguides,
  Karplus-Strong, scattering junctions.
- A. Chaigne & J. Kergomard, *Acoustics of Musical Instruments* — ground-truth instrument physics.
- K. Karplus & A. Strong, "Digital Synthesis of Plucked-String and Drum Timbres," CMJ, 1983 — the
  simplest entry point if a quick breadth demo is ever wanted.

> Verify any framework/format/version specifics (JUCE, CLAP, nih-plug, plugin formats) at the
> real-time/ship stage — that tooling moves and is outside this document's scope.

---

## Appendix A — Difference operators (notation)

Time step `k`, grid spacing `h`.

```
Forward time:     delta_t+  u[n] = (u[n+1] - u[n]) / k
Backward time:    delta_t-  u[n] = (u[n]   - u[n-1]) / k
Centered time:    delta_t.  u[n] = (u[n+1] - u[n-1]) / (2k)
Second time:      delta_tt  u[n] = (u[n+1] - 2u[n] + u[n-1]) / k^2   = delta_t+ delta_t-
Time averages:    mu_t+, mu_t-, mu_t.   (analogous; used for implicit schemes)

Spatial operators delta_x+, delta_x-, delta_xx, mu_x*  are defined identically over l.
Fourth-order (stiffness): delta_xxxx = delta_xx delta_xx   (for the -kappa^2 u_xxxx term).
```

Inner product over interior grid points: `<f,g> = h * sum_l f[l]*g[l]`; norm `||f||^2 = <f,f>`.
