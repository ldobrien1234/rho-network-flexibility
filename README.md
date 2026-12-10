# Flexibility vs. inflexibility of patterning in the Cdc42–Rac–Rho network

A three-node reaction–diffusion model of Cdc42, Rac and Rho on `x ∈ [0, π]` with
no-flux boundaries.  The theory partitions cycle space `(C₂, C₃)`,

```
C₂ = f_Cρ f_ρC          (Cdc42 ↔ Rho 2-cycle)
C₃ = f_RC f_ρR f_Cρ     (Cdc42 → Rac → Rho ⊣ Cdc42 3-cycle)
```

into regions where a given band of modes `k₁..k₂` is unstable: through a real
eigenvalue (steady-state regions), a complex pair (Hopf regions), or both
(mixed regions).  The code checks the linear predictions and then asks what the
nonlinear PDE actually does.

## Running

Julia 1.10+ (tested on 1.12).  Packages: `NonlinearSolve`, `DifferentialEquations`,
`LazySets`, `Plots`, `ForwardDiff`.

```
julia -t auto check_regions.jl
```

Figures are saved in `output/<set_name>/`, next to the script.

## Files

| file | contents |
|---|---|
| `cdc42_rac_rho.jl` | the model: Hill kinetics with bounded autocatalysis, diffusion coefficients `d`, the PDE solver |
| `cycle_atlas.jl` | the diagonal `f_ii`, the regions in `(C₂, C₃)`, `lift` from `(C₂, C₃)` to model rates, the checks at `u*`, the PDE runs and their plots |
| `onset_sweeps.jl` | slow forward/backward sweeps across the onset line of each mode; includes `cycle_atlas.jl` |
| `check_regions.jl` | the runs for the paper; includes `onset_sweeps.jl` |

## Parameter sets

Two sets are used.  Set `d` in `cdc42_rac_rho.jl`, `f` in `cycle_atlas.jl`, and
`set_name` in `check_regions.jl` to match.  Write `f` as floats (`-5.0`, not
`-5`).  Both use Hill order `n_hill = 3`.

| `set_name` | `d = (d_C, d_R, d_ρ)` | `f = (f_CC, f_RR, f_ρρ)` | regions |
|---|---|---|---|
| `steady_state` | `(0.05, 0.5, 0.05)` | `(−5.0, −1.0, −5.0)` | 7 steady-state; no autocatalysis (every `a_ii = 0`) |
| `Hopf` | `(1.8, 0.1, 0.15)` | `(−4.0, 1.4, 0.5)` | 3 Hopf, 1 steady-state, 4 mixed; with autocatalysis |

**The lift.**  Each point `(C₂, C₃)` is lifted to model rates so that
`u* = (1, 1, 1)` is a homogeneous steady state with that Jacobian.  `C₂` is
split evenly between the two edges, `f_Cρ = −√|C₂|` and `f_ρC = C₂ / f_Cρ`, and
the decay rates are the smallest that keep concentrations positive.  Without
autocatalysis, steady-state regions need `n_hill ≥ 3`.  With `n_hill = 1` every
species' decay must outweigh its regulation, so `J − k²D` is diagonally dominant
and no mode can go unstable (Gershgorin).

## What `check_regions.jl` does

1. **Linear theory** (`regions.png`).  Plots the regions, then samples 20 points
   per region and checks that the unstable modes at `u*` are exactly the ones
   the theorem predicts, for `k = 0..12`.
2. **PDE runs** (`dominant_modes.png`, `patterns.png`, `kymographs.png`).  From
   `u*` plus noise at 20 points per region, plots the dominant mode of the final
   state, an example profile for each steady pattern, and an example kymograph
   for each oscillating mode.
3. **Onset sweeps** (`onset_sweeps.png`).  Crosses the onset line of each mode
   slowly, forward then backward, starting from `u*` on the stable side.  Each
   step starts from the final state of the step before.  Each sweep covers a
   narrow window around onset (steady state: to `s = 0.5` past onset; Hopf:
   the inner tenth of their own Hopf region `k..k`), with small steps (81
   each way).  Forward steps are dots,
   backward steps are rings, so hysteresis shows as a dot and a ring that
   disagree.

### Reading the markers

The same markers are used in `dominant_modes.png` and `onset_sweeps.png`.  The
colour gives the mode `k` (black for a uniform state).  In `dominant_modes.png`
a hollow circle marks a steady pattern with a runner-up mode of similar size;
in `onset_sweeps.png` the rings are the backward steps instead.

| marker | meaning |
|---|---|
| black circle, `u*` | the run settled back to `u*` |
| coloured circle, `mode k` | the run settled to a steady pattern dominated by mode `k` |
| black square, `uniform, not u*` | the run settled to a uniform state other than `u*` |
| coloured star, `mode k, oscillating` | the run did not settle, and its largest Fourier mode `k` oscillates with a regular period |
| grey cross, `neither` | the run did not settle, but no regular oscillation was found: a slow transient (common right next to onset), an irregular or multi-mode oscillation, a period that the snapshots (5 time units apart) cannot resolve, or a solver failure or blow-up |

On the sweep plots the height is the amplitude `A_k`: of the final state for a
steady pattern, the largest over the last half of the run for an oscillation,
and `|mean − u*|` for a uniform state.

## Current results

**`steady_state`**
* The unstable modes at `u*` match the theorem at all 140 points.
* Mode 2 wins in most bands.  Modes 1 and 3 appear near the edges of the region,
  and a few runs reach a uniform state other than `u*`.
* Onset sweeps (`zoom = 0.1`, 81 steps, `s` from −0.5 to 0.5).  In every
  sweep the step at `s = 0.0125` is still growing (`neither`): near onset the
  growth rate is about proportional to `s`, too slow to settle by `t_max`.
  * Mode 1: from `s = 0.025` a mode-1 pattern with `A₁ ≈ 0.20`, almost flat
    up to `s ≈ 0.29` (0.196 to 0.212), not `√s`.  At `s ≈ 0.31` the run falls
    into a uniform state other than `u*`, which persists on the way back to
    `s ≈ −0.09`.  The backward sweep never returns to the mode-1 pattern, so
    it does not show whether that pattern persists below onset.
  * Mode 2: subcritical.  Jumps to a mode-2 pattern with `A₂ ≈ 0.28` at
    `s = 0.025`; backward, the pattern persists to `s ≈ −0.24`.
  * Mode 3: the mode-3 pattern never appears.  Past onset the run goes
    straight to a mode-2 pattern (`A ≈ 0.39`), which persists on the way back
    to `s ≈ −0.49`, the last step before the start of the sweep.

**`Hopf`**
* The unstable modes at `u*` match the theorem at all 160 points.
* Hopf region `1..1` oscillates at mode 1, and the narrow part of `1..2` and
  `2..2` at mode 2.  Much of the rest goes to a uniform state far from `u*`.
* Onset sweeps (`zoom = 0.1`, 81 steps).
  * Hopf mode 1 (`s` from −0.028 to 0.028): supercritical.  The oscillation
    grows like `√s` (`A = 0.025` at `s = 0.0069`, `0.048` at `s = 0.026`),
    and the backward sweep retraces it, back to `u*` by `s ≈ −0.004`.
  * Hopf mode 2 (`s` from −0.022 to 0.022): subcritical.  Forward, the
    oscillation is still small at `s = 0.005` (`A ≈ 0.003`, slowly growing),
    then jumps to `A ≈ 0.29` at `s ≈ 0.007`.  Backward, it persists to the
    start of the sweep at `s = −0.022`, so the hysteresis extends past the
    window (in the earlier, wider sweep it persisted to `s ≈ −0.18`).
  * Steady-state mode 3 (`s` from −0.10 to 0.5): a small mode-3 pattern,
    `A₃ ≈ 0.055` from `s ≈ 0.03`, nearly flat.  Backward, it decays slowly
    and is gone by `s ≈ −0.03` (those steps did not settle).  Further on the
    path becomes irregular, then mode 2 from `s ≈ 0.29`.
  * On the stable side, many Hopf steps are classed as oscillating with
    `A ~ 1e-4`.  These are the noise kicks decaying slowly as damped
    oscillations, not true oscillations.
* The mode-3 kymograph row comes from a slowly drifting run, not a true
  oscillation.  Oscillations are detected from snapshots 5 time units apart,
  coarser than the periods of about 4–11.

## Implementation notes

* **PDE solver.**  The PDE is solved by the method of lines.  Space is
  discretised with second-order finite differences on an equally spaced grid,
  and the resulting ODEs are integrated in time with `FBDF`, an implicit
  solver from Julia's `DifferentialEquations` (`simulate` in `cdc42_rac_rho.jl`).
* **Has the run settled?**  Each run stops when the solution stops changing
  (`|du/dt|` below the tolerance `1e-8`) and is recorded as `:steady_state`.  A
  run that reaches `t_max = 2000` first is recorded as `:not_settled`.
* **Mode of a steady pattern** (`dominant_mode`).  The final state is projected
  onto the cosine modes `cos(kx)`, `k = 0..12`, which are the eigenfunctions of
  the Laplacian with no-flux boundaries.  Each mode has one coefficient `a_k`
  per species, and its amplitude `A_k` is the length of the difference between
  these three coefficients and those of `u*`.  The dominant mode is the `k ≥ 1`
  with the largest `A_k`.
  * Since `u*` is uniform, its coefficients are zero for `k ≥ 1`, and the
    difference only matters for `k = 0`, where `A_0 = |mean − u*|`.
  * Mode 0 is not ranked with the others, because a pattern nearly always moves
    the mean too.  It is used only when every `A_k`, `k ≥ 1`, is below `1e-4`:
    the final state is then uniform, and `A_0` tells `u*` from another uniform
    state.
  * A second mode with at least half the largest amplitude is reported as the
    runner-up.
* **Mode of an oscillation** (`oscillating_mode`).  For a run that did not
  settle, every saved snapshot (5 time units apart) is projected onto the same
  cosine modes, which gives a time series of coefficients for each mode.  The
  dominant mode is the `k ≥ 1` whose amplitude, averaged over all snapshots, is
  largest.
* **Is it a true oscillation?** (`oscillation_period`).  The test uses the
  dominant mode's coefficient for the species that varies most, over the last
  half of the run.  The times at which this coefficient crosses its mean
  upwards mark successive periods.  The run is called oscillating if the
  coefficient varies by more than `1e-4`, there are at least 3 periods, and
  their standard deviation is at most 10% of their mean.  This is evidence of
  an oscillation, not proof: a slowly damped oscillation passes too, and
  periods shorter than about 10 time units are not resolved by the snapshots.
  The docstring of `oscillation_period` lists the known cases of failure.
* **Saved snapshots.**  The solver chooses its own time steps, and `simulate`
  keeps only snapshots at fixed intervals (`saveat`): every 5 time units by
  default, plus the time the run stopped.  A full run to `t_max = 2000` is
  then 401 snapshots of the 257 × 3 solution.  All mode detection above uses
  these snapshots.
* **Kymographs** (`plot_kymograph`).  Snapshots 5 time units apart are too
  coarse to draw oscillations with periods of about 4–11.  The saved snapshots
  are not interpolated.  Instead the run is continued from its final state
  with snapshots every 0.1 time units, and that continuation is plotted, with
  * The continuation lasts 3 times the period measured on the original run
    (`oscillation_period`), and at least 50 time units, so slow cycles show
    whole periods and fast ones are not cut short.
  * The measured period comes from the coarse snapshots, so it may be an alias
    of a faster one.  This only affects the length of the window and the
    period quoted in the title, not the picture.
  * `kymographs.png` shows one example per oscillating mode: the first run in
    which that mode oscillates.
* **Onset sweeps: the path** (`onset_path`).  The sweep for mode `k` follows a
  straight line through `(C₂, C₃)`.  It crosses the onset line of mode `k` at
  the midpoint of the edge that the region `k..k` has on that line, at right
  angles to the line.  `s` is the signed distance from the line, with mode `k`
  stable for `s < 0` and unstable for `s > 0`.
* **Onset sweeps: start and stop** (`sweep_range`).  On the stable side, let
  `to_instability` be the distance along the path to the nearest line where
  some mode `k = 0..6` becomes unstable.
  * Steady-state sweeps start at `s = −min(to_instability / 2, 5)` and run to
    `s = 5`, on through whatever regions lie beyond the region `k..k`.
  * Hopf sweeps stop at the far edge of the Hopf region `k..k`, so they stay
    where only mode `k` oscillates.  Past that edge the path soon crosses
    `Q(0) = 0` and the run escapes to another uniform state.  They start at
    `s = −min(s_max, to_instability / 2)`, so the stable side is no longer
    than the unstable side.
  * Both ends are then multiplied by `zoom = 0.1`, so every sweep covers a
    tenth of that range around the onset `s = 0` (steady state: up to
    `s = 0.5`; Hopf: the inner tenth of the region `k..k`).
* **Onset sweeps: step size** (`all_sweeps`).  The steps are equally spaced in
  `s`: 81 each way for every sweep.  With
  `zoom = 0.1` the steps are 10 times smaller than over the full range, so the
  parameters change quasistatically.  The backward sweep revisits the same values of `s` in reverse.
* **Onset sweeps: saved data** (`save_sweeps`, `load_sweeps`).  Every step of
  every sweep is saved to `output/<set>/onset_sweeps.csv` (s, (C₂, C₃),
  outcome and amplitude; not the final states).  To restyle the figure
  without rerunning, pass `load_sweeps(file)` to `plot_sweeps`.  The current
  files were rebuilt from the run logs: amplitudes have 3 significant
  figures, and `status` is known only for steps that reached a steady state.
* **Onset sweeps: perturbation** (`sweep`).  Each step starts from the final
  state of the step before, with every grid value of every species multiplied
  by `1 + 1e-4 ξ`, where `ξ` is an independent standard normal.  The first
  step starts from `u*` with the same noise.  At each step the rates are lifted 
  again, so `u*` stays at `(1, 1, 1)`, and the run is a full `simulate` to 
  `t_max = 2000`. The same perturbation applies to the final state in the Hopf
  sweeps, even though the solution may not be at equilibrium.
