# =====================================================================
#  onset_sweeps.jl
#
#  Slow sweeps across the onset of instability in cycle space (C_2, C_3).
#
#  A sweep follows a straight path through (C_2, C_3) that crosses the
#  line where mode k becomes unstable.  At each step along the path the
#  rates are lifted again (u* stays at (1, 1, 1)), and the PDE starts from
#  the final state of the previous step.  Sweeping forward (stable to
#  unstable) and then backward shows whether the onset is
#
#    supercritical   the amplitude grows from zero, and forward and
#                    backward agree;
#    subcritical     the amplitude jumps to a finite value, and on the way
#                    back the pattern persists past the onset (hysteresis).
#
#  Two kinds of sweep:
#    steady state    across g(-k^2) = 0 into the steady-state region k..k
#    Hopf            across Q(-k^2) = 0 into the Hopf region k..k
# =====================================================================

include("cycle_atlas.jl")

## -------------------------- onset lines -----------------------------
"""
    g(mu, C_2, C_3)

g(mu) = det L(mu) at the point (C_2, C_3), with L(mu) = J + mu D:

    g(mu) = (f_CC + mu d_C)(f_RR + mu d_R)(f_rhorho + mu d_rho) - (f_RR + mu d_R) C_2 + C_3.

Mode k (mu = -k^2) has a real eigenvalue crossing zero where g(-k^2) = 0,
and is unstable on the side g(-k^2) > 0.
"""
function g(mu, C_2, C_3)
    return (f_CC + mu * d_C) * (f_RR + mu * d_R) * (f_rhorho + mu * d_rho) - (f_RR + mu * d_R) * C_2 + C_3
end

"""
    Q(mu, C_2, C_3)

Q(mu) = a_1 a_2 - a_3 at the point (C_2, C_3).  With p_ij = d_i + d_j and
A_ij(mu) = f_ii + f_jj + mu p_ij, the trace of the (i, j) block of L(mu),

    Q(mu) = -A_CR(mu) A_Crho(mu) A_Rrho(mu) + A_Crho(mu) C_2 + C_3.

Mode k (mu = -k^2) has a complex pair crossing the imaginary axis where
Q(-k^2) = 0, and is unstable on the side Q(-k^2) < 0.
"""
function Q(mu, C_2, C_3)
    A_CR   = f_CC + f_RR     + mu * (d_C + d_R)
    A_Crho = f_CC + f_rhorho + mu * (d_C + d_rho)
    A_Rrho = f_RR + f_rhorho + mu * (d_R + d_rho)
    return -A_CR * A_Crho * A_Rrho + A_Crho * C_2 + C_3
end

## -------------------------- onset paths -----------------------------
"""
    onset_region(kind, k)

The region k..k of the classification in which only mode k is unstable:
`steady_state_region((k, k))` for kind :steady_state, and
`hopf_region((k, k))` for kind :hopf.  `nothing` if it is empty.
"""
function onset_region(kind, k)
    kind == :steady_state && return steady_state_region((k, k))
    kind == :hopf         && return hopf_region((k, k))
    error("kind must be :steady_state or :hopf, not $kind")
end

"""
    onset_path(kind, k; t = 0.5)

The straight path of a sweep for mode k:

    (C_2, C_3)(s) = foot + s * normal.

The region k..k of the given kind (`onset_region`) has an edge on the
onset line of mode k:

    :steady_state   g(-k^2) = 0, with mode k unstable where g(-k^2) > 0
    :hopf           Q(-k^2) = 0, with mode k unstable where Q(-k^2) < 0

`foot` is the point a fraction `t` of the way along that edge, from its
end with the smaller C_2 (t = 0.5 is the midpoint).  `normal` is the unit
normal to the line, pointing to the side where mode k is unstable, i.e.
into the region.  Since |normal| = 1, s is the signed distance from the
line: mode k is stable for s < 0 and unstable for s > 0.

The normal comes from the gradient in (C_2, C_3) of the function that
vanishes on the line:

    grad g(-k^2) = (-(f_RR - k^2 d_R), 1)         normal along +grad g
    grad Q(-k^2) = (A_Crho(-k^2), 1)              normal along -grad Q

Returns a named tuple (foot, normal), or `nothing` if the region k..k is
empty or has no edge on the line.
"""
function onset_path(kind, k; t = 0.5)
    region = onset_region(kind, k)
    region === nothing && return nothing

    # the function that vanishes on the onset line, and the direction in
    # which mode k becomes unstable
    if kind == :steady_state
        on_onset_line = (C_2, C_3) -> g(-k^2, C_2, C_3)
        direction     = [-(f_RR - k^2 * d_R), 1.0]                       # +grad g
    else
        on_onset_line = (C_2, C_3) -> Q(-k^2, C_2, C_3)
        A_Crho        = f_CC + f_rhorho - k^2 * (d_C + d_rho) 
        direction     = -[A_Crho, 1.0]                                   # -grad Q
    end

    # vertices of the region on the onset line, up to rounding
    vertices = vertices_list(region) #built-in function from LazySets.jl
    scale    = maximum(abs(v[2]) for v in vertices)
    on_line  = filter(v -> abs(on_onset_line(v[1], v[2])) < 1e-8 * scale, vertices) # keep vertices on the line g or Q = 0
    length(on_line) >= 2 || return nothing

    # the two ends of the edge, ordered by C_2
    start  = on_line[argmin([v[1] for v in on_line])]
    finish = on_line[argmax([v[1] for v in on_line])]
    foot   = start + t * (finish - start) # t = 0.5, so going to the midpoint between vertices

    normal = direction / norm(direction) # since the edge is a level set of g or Q

    # starting point and normal direction
    return (foot = foot, normal = normal)
end

"""
    onset_paths(kind; t = 0.5)

The paths (`onset_path`) of the sweeps of the given kind (:steady_state or
:hopf) for every mode k = κ_min..κ_max (set in cycle_atlas.jl) that has
one.  Modes whose region k..k is empty, or has no edge on the onset line,
are left out.

Returns a vector with one named tuple (kind, k, foot, normal) per mode.
"""
function onset_paths(kind; t = 0.5)
    paths = []
    for k in κ_min:κ_max
        path = onset_path(kind, k; t = t)
        path === nothing && continue
        push!(paths, (kind = kind, k = k, foot = path.foot, normal = path.normal))
    end
    return paths
end

## -------------------------- how far a sweep goes ---------------------
"""
    distance_to_boundary(point, direction, halfplanes)

How far one can go from `point` along the unit vector `direction` before
leaving the set {a . x <= b for every HalfSpace(a, b) in `halfplanes`}.
`point` must be in the set or on its boundary.

Along x = point + s * direction,

    a . x = a . point + s (a . direction),

so a half-plane with a . direction > 0 is left at

    s = (b - a . point) / (a . direction),

(since a points outside of the half-plane) and one with 
a . direction <= 0 is never left in that direction.  The
distance is the smallest such s, or Inf if no half-plane is ever left.
"""
function distance_to_boundary(point, direction, halfplanes)
    distance = Inf
    for halfplane in halfplanes
        a, b  = halfplane.a, halfplane.b
        slope = dot(a, direction)
        slope > 0 || continue
        # distance parameterized by s
        distance = min(distance, (b - dot(a, point)) / slope)
    end
    return distance
end

"""
    stable_halfplanes()

The half-planes whose intersection is the set where every mode
k = 0..κ_max is stable: the wedge g(0) < 0, Q(0) > 0 (`g0_negative`,
`Q0_positive`) and g(-k^2) < 0, Q(-k^2) > 0 for k = κ_min..κ_max
(`g_negative`, `Q_positive`).
"""
function stable_halfplanes()
    halfplanes = [g0_negative, Q0_positive]
    for k in κ_min:κ_max
        push!(halfplanes, g_negative(k))
        push!(halfplanes, Q_positive(k))
    end
    return halfplanes
end

"""
    sweep_range(path; fraction = 0.5, s_limit = 5.0, zoom = 0.1)

The range s_min <= s <= s_max of a sweep along `path` (from
`onset_paths`).  On the stable side (s < 0), every mode stays stable
until the path reaches one of the lines of `stable_halfplanes`; call
that distance `to_instability`.

Steady-state sweeps:
  - s_max = s_limit: the path crosses the onset line of mode k into the
    region k..k and keeps going, through whatever regions lie beyond it,
    for the full distance s_limit.
  - s_min = -(`fraction` of `to_instability`, half by default), and at
    most s_limit, so the sweep starts well short of the next instability.

Hopf sweeps:
  - s_max: the distance to the far edge of the Hopf region k..k, so the
    sweep stays where only mode k oscillates.  Past it the path soon
    crosses Q(0) = 0, where u* oscillates as a whole and the run escapes
    to another uniform state.
  - s_min = -s_max, or less if `fraction` of `to_instability` is
    smaller, so the stable side gets as many steps as the unstable side.

Both ends are then multiplied by `zoom`, which narrows the sweep around
the onset s = 0.  The number of steps (`sweep`) does not change, so the
steps are `zoom` times smaller and the parameters vary more slowly.

Returns a named tuple (s_min, s_max).
"""
function sweep_range(path; fraction = 0.5, s_limit = 5.0, zoom = 0.1)
    # stable side: the lines where some mode becomes unstable
    to_instability = distance_to_boundary(path.foot, -path.normal, stable_halfplanes())

    if path.kind == :steady_state
        s_max = s_limit
        s_min = -min(fraction * to_instability, s_limit)
    else
        # unstable side: the edges of the Hopf region k..k (half-planes from LazySets)
        region_halfplanes = constraints_list(onset_region(path.kind, path.k))
        s_max = distance_to_boundary(path.foot, path.normal, region_halfplanes)
        s_min = -min(s_max, fraction * to_instability)
    end
    return (s_min = zoom * s_min, s_max = zoom * s_max)
end

## -------------------------- size of a step --------------------------
# u* = (1, 1, 1) at every s, by the choice of rates in `lift`
const u_star = [1.0, 1.0, 1.0]

"""
    step_amplitude(result, dominant, oscillating; window = 0.5)

The size of the outcome of one step of a sweep, `result` being in the form
of a result from `simulate_regions`, and `dominant` and `oscillating` its
`dominant_mode` and `oscillating_mode`:

  - steady state   A_k of the final state (`mode_amplitude`), with k the
                   dominant mode; for k = 0 this is |mean - u*|
  - oscillating    the largest A_k(t) over the last `window` fraction of
                   the run (the window of `is_oscillating`), with k the
                   oscillating mode from `largest_mode_time_series`
  - neither        the largest A_k of the final state over k = 0..2 κ_max
"""
function step_amplitude(result, dominant, oscillating; window = 0.5)
    if dominant !== nothing
        return mode_amplitude(result.u_final, dominant.k, result.u_star)
    elseif oscillating !== nothing
        series = largest_mode_time_series(result)
        t_start = series.times[end] - window * (series.times[end] - series.times[1])
        A_k = [sqrt(series.C[n]^2 + series.R[n]^2 + series.rho[n]^2)
               for n in eachindex(series.times) if series.times[n] >= t_start]
        return maximum(A_k)
    else
        return maximum(mode_amplitude(result.u_final, k, result.u_star) for k in 0:2 * κ_max)
    end
end

## -------------------------- the sweep -------------------------------
"""
    sweep(path; n_steps = 81, N = 257, kick = 1e-4, seed = 1)

Forward then backward sweep along `path` (from `onset_paths`, of either
kind) over `n_steps` equally spaced values of s from `sweep_range`.

The first step starts from u* = (1, 1, 1).  Every later step starts from
the final state of the step before, with independent relative noise of
size `kick` at every point, u_i(x) (1 + kick * xi), as in
`noisy_initial_value`.  At each s the rates are lifted (`lift`, so u* stays
at (1, 1, 1)) and the PDE is integrated with `simulate`.

Each step is classified with the functions used for the atlas:
`dominant_mode` if the run reached a steady state, and `oscillating_mode`
if it did not settle.

Returns a vector with one named tuple per step:
    direction    :forward (s increasing) or :backward (s decreasing)
    s            signed distance from the onset line of mode k
    C_2, C_3     the point foot + s * normal
    status       how the integration ended (see `simulate`)
    dominant     `dominant_mode`: (k, runner_up, uniform), or `nothing` if no steady state
    oscillating  `oscillating_mode`: the oscillating mode, or `nothing`
    amplitude    the size of the outcome (`step_amplitude`)
    u_final      the final state, an N x 3 matrix with columns C, R, rho
"""
function sweep(path; n_steps = 81, N = 257, kick = 1e-4, seed = 1)
    rng = Xoshiro(seed)
    s_min, s_max = sweep_range(path)
    s_values = range(s_min, s_max; length = n_steps)

    u     = repeat(u_star', N)     # every grid point at u*: an N x 3 matrix
    steps = []
    for (direction, s_path) in ((:forward, s_values), (:backward, reverse(s_values)))
        for s in s_path
            C_2, C_3 = path.foot + s * path.normal
            p        = lift(C_2, C_3)

            # previous final state, with relative noise
            u_init = u .* (1 .+ kick .* randn(rng, N, 3))
            run    = simulate(u_init, p)

            # in the form of a result from `simulate_regions`, for `dominant_mode`
            # and `oscillating_mode`
            result = (status = run.status, times = run.times, snapshots = run.snapshots,
                      u_final = run.snapshots[end], u_star = u_star)

            dominant    = dominant_mode(result)
            oscillating = oscillating_mode(result)

            push!(steps, (direction = direction, s = s, C_2 = C_2, C_3 = C_3,
                          status = result.status,
                          dominant = dominant, oscillating = oscillating,
                          amplitude = step_amplitude(result, dominant, oscillating),
                          u_final = result.u_final))

            u = result.u_final
        end
    end
    return steps
end

"""
    all_sweeps(; n_steps = 81)

A sweep (`sweep`) along every path from `onset_paths`, steady-state paths
first, then Hopf paths, each taking `n_steps` steps each way.  Returns a
vector with one named tuple (path, steps) per sweep.
"""
function all_sweeps(; n_steps = 81)
    sweeps = []
    for kind in (:steady_state, :hopf)
        for path in onset_paths(kind)
            push!(sweeps, (path = path, steps = sweep(path; n_steps = n_steps)))
        end
    end
    return sweeps
end

## -------------------------- plots -----------------------------------
"""
    step_style(step)

Marker shape, colour and legend label of one step of a sweep:

  - circle        steady state, coloured by its dominant mode (black: u*)
  - square        steady state that is uniform but not u* (black)
  - star          oscillating, coloured by the oscillating mode
  - grey cross    neither a steady state nor an oscillation
"""
function step_style(step)
    if step.dominant !== nothing && step.dominant.uniform == :other
        k, marker, label = 0, :rect, "uniform, not u*"
    elseif step.dominant !== nothing
        k      = step.dominant.k
        marker = :circle
        label  = (k == 0) ? "u*" : "mode $k"
    elseif step.oscillating !== nothing
        k, marker, label = step.oscillating, :star5, "mode $(step.oscillating), oscillating"
    else
        k, marker, label = nothing, :xcross, "neither"
    end
    colour = (k === nothing) ? :grey : (k == 0) ? :black : mode_colour[mod1(k, length(mode_colour))]
    return (marker = marker, colour = colour, label = label)
end

"""
    plot_sweep(path, steps)

Amplitude (`step_amplitude`) against s for one sweep, with the linear
onset s = 0 as a dashed line.  Forward steps are small filled markers
and backward steps larger rings around them, joined by a solid and a
dotted grey line.  Where the two directions agree, the dot sits inside a
ring of the same colour; where they differ (hysteresis), the colours or
heights differ.  Shapes and colours are from `step_style`; a uniform
state other than u* is plotted at its amplitude A_0 = |mean - u*|.
"""
function plot_sweep(path, steps)
    kind_text = (path.kind == :steady_state) ? "steady-state" : "Hopf"
    plt = plot(xlabel = "s  (signed distance past the onset of mode $(path.k))",
               ylabel = "amplitude A_k", legend = :outerright,
               title = "$kind_text sweep, mode $(path.k):  forward dot, backward ring",
               titlefontsize = 10)
    vline!(plt, [0.0]; color = :black, linestyle = :dash, label = "linear onset")

    forward  = filter(step -> step.direction == :forward,  steps)
    backward = filter(step -> step.direction == :backward, steps)
    plot!(plt, [step.s for step in forward],  [step.amplitude for step in forward];
          color = :grey, linestyle = :solid, label = "")
    plot!(plt, [step.s for step in backward], [step.amplitude for step in backward];
          color = :grey, linestyle = :dot, label = "")

    # backward steps first, as larger white-filled rings; the forward dots
    # drawn after them sit on top, so both stay visible
    for step in vcat(backward, forward)
        style  = step_style(step)
        filled = step.direction == :forward
        scatter!(plt, [step.s], [step.amplitude]; marker = style.marker,
                 markersize        = filled ? 4 : 9,
                 markercolor       = filled ? style.colour : :white,
                 markerstrokecolor = style.colour,
                 markerstrokewidth = filled ? 0 : 1.5,
                 label = "")
    end

    # legend: one entry per outcome, then one per direction
    for style in unique(step_style.(steps))
        scatter!(plt, [NaN], [NaN]; marker = style.marker, markercolor = style.colour,
                 markerstrokewidth = 0, label = style.label)
    end
    scatter!(plt, [NaN], [NaN]; marker = :circle, markersize = 4, markercolor = :grey,
             markerstrokewidth = 0, label = "forward")
    scatter!(plt, [NaN], [NaN]; marker = :circle, markersize = 9, markercolor = :white,
             markerstrokecolor = :grey, markerstrokewidth = 1.5, label = "backward")
    return plt
end

"""
    plot_sweeps(sweeps)

One panel per sweep from `all_sweeps` (`plot_sweep`), stacked.
"""
function plot_sweeps(sweeps)
    panels = [plot_sweep(sweep.path, sweep.steps) for sweep in sweeps]
    return plot(panels...; layout = (length(panels), 1), size = (900, 300 * length(panels)),
                left_margin = 5Plots.mm)
end

## -------------------------- saving and loading ----------------------
# The columns of a saved sweep file, one row per step.  Enough to redraw
# `plot_sweeps` without running the sweeps again; the final states are
# not kept.
const sweep_columns = ["kind", "k", "direction", "s", "C_2", "C_3", "status",
                       "dominant_k", "uniform", "oscillating", "amplitude"]

"""
    save_sweeps(sweeps, file)

Write the sweeps from `all_sweeps` to `file` as CSV, one row per step
(`sweep_columns`).  `dominant_k` and `uniform` are empty when the step
has no steady state, `uniform` is also empty for a pattern (k >= 1), and
`oscillating` is empty when the step does not oscillate.
"""
function save_sweeps(sweeps, file)
    text(x) = (x === nothing) ? "" : string(x)
    open(file, "w") do io
        println(io, join(sweep_columns, ","))
        for sweep in sweeps, step in sweep.steps
            dominant_k = (step.dominant === nothing) ? nothing : step.dominant.k
            uniform    = (step.dominant === nothing) ? nothing : step.dominant.uniform
            row = [sweep.path.kind, sweep.path.k, step.direction, step.s, step.C_2, step.C_3,
                   step.status, dominant_k, uniform, step.oscillating, step.amplitude]
            println(io, join(text.(row), ","))
        end
    end
end

"""
    load_sweeps(file)

Read a file written by `save_sweeps` back into the form returned by
`all_sweeps`, so it can be passed to `plot_sweeps`.  Each path has only
`kind` and `k`, and each step has every field of `sweep` except `u_final`.
"""
function load_sweeps(file)
    symbol_or_nothing(x) = isempty(x) ? nothing : Symbol(x)
    int_or_nothing(x)    = isempty(x) ? nothing : parse(Int, x)

    lines = readlines(file)
    lines[1] == join(sweep_columns, ",") || error("$file is not a file written by save_sweeps")

    sweeps = []
    for line in lines[2:end]
        kind, k, direction, s, C_2, C_3, status, dominant_k, uniform, oscillating, amplitude =
            split(line, ","; keepempty = true)
        path = (kind = Symbol(kind), k = parse(Int, k))

        dominant = isempty(dominant_k) ? nothing :
                   (k = parse(Int, dominant_k), runner_up = nothing, uniform = symbol_or_nothing(uniform))
        step = (direction = Symbol(direction), s = parse(Float64, s),
                C_2 = parse(Float64, C_2), C_3 = parse(Float64, C_3),
                status = symbol_or_nothing(status), dominant = dominant,
                oscillating = int_or_nothing(oscillating), amplitude = parse(Float64, amplitude))

        # a new sweep starts wherever the path changes
        if isempty(sweeps) || sweeps[end].path != path
            push!(sweeps, (path = path, steps = []))
        end
        push!(sweeps[end].steps, step)
    end
    return sweeps
end
