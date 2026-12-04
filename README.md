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
   slowly, forward then backward, starting from `u*` on the stable side.  Forward
   steps are dots, backward steps are rings, so hysteresis shows as a dot and a
   ring that disagree.

## Current results

**`steady_state`**
* The unstable modes at `u*` match the theorem at all 140 points.
* Mode 2 wins in most bands.  Modes 1 and 3 appear near the edges of the region,
  and a few runs reach a uniform state other than `u*`.
* The mode-3 sweep retraces itself.  The mode-2 sweep jumps to another uniform
  state past `g(0) = 0`, and that state persists on the way back to `s ≈ 0.8`.

**`Hopf`**
* The unstable modes at `u*` match the theorem at all 160 points.
* Hopf region `1..1` oscillates at mode 1, and the narrow part of `1..2` and
  `2..2` at mode 2.  Much of the rest goes to a uniform state far from `u*`.
* In the sweeps, that distant uniform state takes over just past onset and
  persists across the whole backward sweep.
* The mode-3 kymograph row comes from a slowly drifting run, not a true
  oscillation.  Oscillations are detected from snapshots 5 time units apart,
  coarser than the periods of about 4–11.
