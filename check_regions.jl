# =====================================================================
#  check_regions.jl
#
#  The runs for the paper, for the parameter set that is currently set:
#  d in cdc42_rac_rho.jl and f in cycle_atlas.jl.
#
#    (1) Linear theory.  Plot the regions in (C_2, C_3).  At points
#        sampled in every region, check that the unstable modes at u*
#        are the ones the theorem predicts.
#    (2) PDE runs.  From u* plus noise at points sampled in every
#        region, plot the dominant mode of the final state, an example
#        pattern for each mode that appears, and an example kymograph
#        for each mode that oscillates.
#    (3) Onset sweeps.  Sweep slowly across the onset of each mode,
#        forward and back, to show the branching behind (2).
#
#  Run from this folder:   julia check_regions.jl
#  Figures are saved in output/<set_name>/.
# =====================================================================

include("onset_sweeps.jl")      # includes cycle_atlas.jl

using Printf

# Points sampled per region, for (1) and (2)
const n_points = 20

# Name of the parameter set that is currently set; change it with the set
# so that the figures of different sets are kept apart
const set_name = "Hopf"

# Figures go in output/<set_name>/, next to this script
const output_folder = joinpath(@__DIR__, "output", set_name)
mkpath(output_folder)

## -------------------------- (1) linear theory -----------------------
regions = all_regions()

plt = plot_regions()
savefig(plt, joinpath(output_folder, "regions.png"))

linear_results = check_regions(n_points)
n_matching     = count(result -> result.matches, linear_results)

@printf("(1) Linear theory: the unstable modes at u* match the theorem at %d of %d points (%d per region, %d regions).\n",
        n_matching, length(linear_results), n_points, length(regions))

# any point that does not match, with the modes that were unstable there
for result in linear_results
    result.matches && continue
    @printf("    no match in %s region (band_g = %s, band_Q = %s) at (C_2, C_3) = (%.4g, %.4g): unstable modes %s\n",
            result.kind, result.band_g, result.band_Q, result.C_2, result.C_3,
            [mode.k for mode in result.modes])
end

## -------------------------- (2) PDE runs ----------------------------
pde_results = simulate_regions(n_points)

plt = plot_dominant_modes(pde_results)
savefig(plt, joinpath(output_folder, "dominant_modes.png"))

# example steady patterns, if any run ended in one
plt = plot_patterns(pde_results)
plt === nothing || savefig(plt, joinpath(output_folder, "patterns.png"))

# example oscillations, if any run oscillates
plt = plot_kymographs(pde_results)
plt === nothing || savefig(plt, joinpath(output_folder, "kymographs.png"))

println("(2) PDE runs: $(length(pde_results)) runs, figures saved.")

## -------------------------- (3) onset sweeps ------------------------
sweeps = all_sweeps()
save_sweeps(sweeps, joinpath(output_folder, "onset_sweeps.csv"))

# to change only the look of the figure, without running the sweeps again:
#   sweeps = load_sweeps(joinpath(output_folder, "onset_sweeps.csv"))
plt = plot_sweeps(sweeps)
savefig(plt, joinpath(output_folder, "onset_sweeps.png"))

println("(3) Onset sweeps: $(length(sweeps)) sweeps, figure saved.")
