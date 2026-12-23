# plot_data.jl -- plot-ready DATA for the covariance-table plots of gllvmTMB.
#
# R's `plot_Sigma_table()`, `plot_Sigma_heatmap()` and `plot_correlations()`
# (R/plot-covariance-tables.R, pinned gllvmTMB c6a2bce) return ggplot objects
# carrying the data behind the plot in `attr(p, "gllvmTMB_data")` and a small
# `gllvmTMB_meta` list. GLLVModels.jl has no plotting dependency (see
# `ordiplot`), so these twins return that data layer, not a figure:
#
#     (data = Vector{NamedTuple}, meta = NamedTuple)
#
# `data` holds the rows R puts in `gllvmTMB_data`, in R's row order. R's
# dot-prefixed helper columns lose the dot (`.facet` -> `facet`, `.y` -> `y`);
# `.estimate`/`.lower`/`.upper`, which only copy `estimate`/`lower`/`upper`,
# are not repeated. Style, eye, title and label-drawing arguments are omitted
# because they do not change the data.

import Printf

const _PLOT_LEVEL_CANONICAL = Dict("B" => "unit", "B_slope" => "unit_slope", "W" => "unit_obs",
                                   "spde" => "spatial", "total" => "Omega")
_plot_pretty_level(x) = get(_PLOT_LEVEL_CANONICAL, String(x), String(x))

function _plot_choice(fname::AbstractString, arg::Symbol, value, choices::Tuple)
    v = value isa AbstractString ? Symbol(value) : value
    v isa Symbol && v in choices && return v
    throw(ArgumentError("$fname: `$arg` must be one of " *
                        join((":" * String(c) for c in choices), ", ") * "; got $(repr(value))"))
end

function _plot_flag(fname::AbstractString, arg::Symbol, value)
    value isa Bool || throw(ArgumentError("$fname: `$arg` must be true or false; got $(repr(value))"))
    return value
end

_plot_num(v) = ismissing(v) || v === nothing ? NaN : Float64(v)

_plot_sign(x::Real) = x < 0 ? "negative" : x > 0 ? "positive" : "zero"

# Tables.jl input -> Vector{NamedTuple}, with the required columns checked and
# missing/nothing numeric entries turned into NaN (R's NA).
function _plot_input_rows(x, required::Tuple, fname::AbstractString, numeric::Tuple)
    Tables.istable(x) || throw(ArgumentError(
        "$fname: `x` must be a fit or a Tables.jl table (for example a Vector of NamedTuples " *
        "with the columns of the matching extractor output); got $(typeof(x))"))
    cols = Tables.columntable(x)  # materialise once: a one-pass source is exhausted by a second read
    have = Tuple(Tables.columnnames(cols))
    miss = [c for c in required if !(c in have)]
    isempty(miss) || throw(ArgumentError(
        "$fname: `x` is missing required column(s): " * join(string.(miss), ", ") *
        ". Supply a table with the same columns as the R data frame."))
    rows = NamedTuple[]
    for r in Tables.rows(cols)
        vals = map(have) do c
            v = Tables.getcolumn(r, c)
            c in numeric ? _plot_num(v) : v
        end
        push!(rows, NamedTuple{have}(vals))
    end
    return rows
end

# R: order(.facet, key, .pair_label) with facet-first stable ordering.
function _plot_order(facet::Vector{String}, key::Vector{Float64}, label::Vector{String}, sort::Symbol)
    n = length(facet)
    by = if sort === :estimate
        k -> (facet[k], key[k], label[k])
    elseif sort === :magnitude
        k -> (facet[k], abs(key[k]), label[k])
    else  # :trait and :level both order by facet then pair label in R
        k -> (facet[k], label[k])
    end
    return sortperm(1:n; by = by, alg = MergeSort)
end

# Shared by plot_Sigma_table and plot_correlations: R's `.gtmb_prepare_pair_plot_rows`
# plus the per-row columns both functions add before it.
function _plot_pair_rows(rows::Vector{<:NamedTuple}, est::Vector{Float64}, facet_raw,
                         label::Vector{String}; facet::Symbol, sort::Symbol, show_intervals)
    n = length(rows)
    lo = Float64[r.lower for r in rows]
    hi = Float64[r.upper for r in rows]
    has_interval = isfinite.(lo) .& isfinite.(hi)
    draw_line = show_intervals === nothing ? true : show_intervals
    facets = [_plot_pretty_level(f) for f in facet_raw]
    lab = copy(label)
    nlevels = length(unique(facets))
    if facet === :none
        nlevels > 1 && (lab = [string(l, " | ", f) for (l, f) in zip(lab, facets)])
        facets = fill("All rows", n)
    end
    ord = _plot_order(facets, est, lab, sort)
    out = NamedTuple[]
    for (rank, k) in enumerate(ord)
        push!(out, merge(rows[k], (
            has_interval = has_interval[k],
            draw_interval = draw_line && has_interval[k],
            facet = facets[k],
            pair_label = lab[k],
            sign = _plot_sign(est[k]),
            row_key = string(rank, "__", lab[k]),
            y = n - rank + 1,
            has_confidence_eye = false,
            has_uncertainty_display = draw_line && has_interval[k])))
    end
    return out
end

_plot_interval_state(v::AbstractVector{Bool}) = !any(v) ? "none" : all(v) ? "provided" : "partial"

_plot_trait_names(trait_names, p::Int) =
    trait_names === nothing ? ["trait_$i" for i in 1:p] :
    (length(trait_names) == p ? collect(String, trait_names) :
     throw(ArgumentError("`trait_names` must have one name per trait ($p); got $(length(trait_names))")))

_plot_levels(level) = level isa AbstractVector ? collect(level) : [level]

# Rows of R's extract_Sigma_table() for a Julia fit (R column set, R row order:
# which(..., arr.ind = TRUE) is column-major).
function _plot_sigma_rows(fit, fname; level, part::Symbol, measure::Symbol, entries::Symbol, trait_names)
    measure === :correlation && part !== :total && throw(ArgumentError(
        "$fname: `measure = :correlation` is only available with `part = :total`; " *
        "use `measure = :covariance` for :shared or :unique"))
    rows = NamedTuple[]
    for lv in _plot_levels(level)
        lv isa Union{Symbol, AbstractString} || throw(ArgumentError("$fname: `level` must be a Symbol or String; got $(repr(lv))"))
        out = _extract_sigma_split(fit; level = Symbol(lv), part = part)
        lvl_label = String(out.level)
        if part === :unique
            mat = Matrix(diagm(out.s)); mlabel = "Psi"; ents = :diag; scale = "latent"
        elseif measure === :correlation
            mat = out.R; mlabel = "R"; ents = entries; scale = "correlation"
        else
            mat = out.Sigma; mlabel = "Sigma"; ents = entries; scale = "latent"
        end
        p = size(mat, 1)
        tn = _plot_trait_names(trait_names, p)
        suffix = mlabel == "Sigma" && part !== :total ? "_" * String(part) : ""
        for j in 1:p, i in 1:p
            keep = ents === :unique ? i <= j : ents === :all ? true : ents === :upper ? i < j :
                   ents === :lower ? i > j : ents === :offdiag ? i != j : i == j
            keep || continue
            push!(rows, (estimand = string(mlabel, "_", lvl_label, suffix, "[", tn[i], ",", tn[j], "]"),
                         trait_i = tn[i], trait_j = tn[j], i = i, j = j, level = lvl_label,
                         component = String(part), matrix = mlabel, estimate = Float64(mat[i, j]),
                         lower = NaN, upper = NaN, interval_method = "none", interval_status = "none",
                         scale = scale, validation_row = "Sigma/Psi summary table (point estimates only)",
                         diagonal = i == j, triangle = i == j ? "diagonal" : i < j ? "upper" : "lower"))
        end
    end
    return rows
end

const _SIGMA_PLOT_COLUMNS = (:level, :trait_i, :trait_j, :estimate, :lower, :upper,
                             :matrix, :component, :diagonal, :triangle)

function _plot_sigma_source(x, fname; level, part, measure, entries, trait_names, required)
    if x isa Union{GllvmFit, TwoLevelFit}
        return _plot_sigma_rows(x, fname; level = level, part = part, measure = measure,
                                entries = entries, trait_names = trait_names)
    end
    return _plot_input_rows(x, required, fname, (:estimate, :lower, :upper))
end

_plot_is_correlation(rows) = any(r -> r.matrix == "R", rows) ||
    (!isempty(rows) && hasproperty(rows[1], :scale) && any(r -> r.scale == "correlation", rows))

function _plot_drop_diagonal(rows, include_diagonal::Bool, fname)
    include_diagonal || (rows = filter(r -> r.diagonal !== true, rows))
    isempty(rows) && throw(ArgumentError(
        "$fname: no Sigma table rows to plot. If only diagonal rows were supplied, set `include_diagonal = true`."))
    return rows
end

"""
    plot_Sigma_table(x; level = :unit, part = :total, measure = :covariance,
                     entries = :upper, include_diagonal = false, facet = :level,
                     sort = :estimate, show_intervals = nothing, trait_names = nothing)
        -> (data, meta)

Plot-ready DATA twin of `gllvmTMB::plot_Sigma_table()` (the rows R keeps in
`attr(p, "gllvmTMB_data")`), with no plotting dependency, in the manner of
[`ordiplot`](@ref). `x` is a `GllvmFit`/`TwoLevelFit`, or a Tables.jl table
(for example a `Vector{NamedTuple}`) with the columns `level, trait_i,
trait_j, estimate, lower, upper, matrix, component, diagonal, triangle` (the
columns of R's `extract_Sigma_table()`; `missing` bounds count as `NaN`).

Choices (Symbol or String; anything else throws a named `ArgumentError`):
`part` in `:total, :shared, :unique`; `measure` in `:covariance, :correlation`
(`:correlation` needs `part = :total`); `entries` in `:upper, :unique, :all,
:offdiag, :lower, :diag`; `facet` in `:level, :none`; `sort` in `:estimate,
:magnitude, :trait, :level`. `level` is a Symbol/String or a vector of them
(fit input only). The three choice arguments, `include_diagonal`, `facet`, and
`sort` act as in R, including R's defaults (`entries = :upper`,
`include_diagonal = false`). `trait_names` (fit input only) names the traits;
the default is `"trait_1"`, `"trait_2"`, ... as in R when the matrix has no
dimnames.

`data` is a `Vector{NamedTuple}`: the input columns, then `has_interval`,
`draw_interval`, `facet`, `pair_label`, `sign`, `row_key`, `y`,
`has_confidence_eye` (always `false`, no eye style) and `has_uncertainty_display`
(R's dot-prefixed columns of the same names), sorted as R sorts them. `meta` mirrors `gllvmTMB_meta`
(`type`, `source`, `level`, `interval_status`, `rotation_status`, `notes`).

Not carried over: `link_residual` (the Julia `extract_Sigma` has no link
residual option), `style`/`eye_level`/`raindrop_level` (drawing only, no
confidence-eye data). Ties in `sort` are broken by byte order of the pair
label; R breaks them in the locale collation order. Intervals are never
computed here: a fit gives point estimates and `NaN` bounds.
"""
function plot_Sigma_table(x; level = :unit, part = :total, measure = :covariance,
                          entries = :upper, include_diagonal::Bool = false, facet = :level,
                          sort = :estimate, show_intervals = nothing, trait_names = nothing)
    fname = "plot_Sigma_table"
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:upper, :unique, :all, :offdiag, :lower, :diag))
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    sort = _plot_choice(fname, :sort, sort, (:estimate, :magnitude, :trait, :level))
    show_intervals === nothing || _plot_flag(fname, :show_intervals, show_intervals)
    rows = _plot_sigma_source(x, fname; level = level, part = part, measure = measure,
                              entries = entries, trait_names = trait_names, required = _SIGMA_PLOT_COLUMNS)
    rows = _plot_drop_diagonal(rows, include_diagonal, fname)
    est = Float64[r.estimate for r in rows]
    labels = [r.diagonal === true ? string(r.trait_i, " variance") : string(r.trait_i, " - ", r.trait_j) for r in rows]
    data = _plot_pair_rows(rows, est, [r.level for r in rows], labels;
                           facet = facet, sort = sort, show_intervals = show_intervals)
    meta = (type = "sigma_table_forest", source = "extract_Sigma_table",
            level = unique(r.facet for r in data), interval_status = _plot_interval_state([r.draw_interval for r in data]),
            rotation_status = "rotation_invariant", notes = String[], is_correlation = _plot_is_correlation(rows))
    return (data = data, meta = meta)
end

"""
    plot_Sigma_heatmap(x; level = :unit, part = :total, measure = :correlation,
                       entries = :all, include_diagonal = true, facet = :level,
                       label_digits = 2, trait_names = nothing) -> (data, meta)

Plot-ready DATA twin of `gllvmTMB::plot_Sigma_heatmap()`, with the same input
rules, choices and R defaults as [`plot_Sigma_table`](@ref) (here
`measure = :correlation`, `entries = :all`, `include_diagonal = true`).

`data` keeps the input rows in their input order and appends `facet`,
`trait_x` (= `trait_j`), `trait_y` (= `trait_i`), `fill_estimate` (correlations
clamped to `[-1, 1]`), `label` (the estimate formatted with `label_digits`
decimals, empty if not finite) and `label_colour` (`"light"` or `"dark"`) (R's
`.facet`, `.trait_x`, `.trait_y`, `.fill_estimate`, `.label`, `.label_colour`).
`meta` carries `type`, `source`, `level`, `interval_status = "not_displayed"`,
`notes`, plus what R fixes in the figure: `trait_levels` (x order; the y axis
runs in reverse), `fill_limits`, `fill_name` and `is_correlation`.

Omitted because they only change the drawing: `label`, `title`, `subtitle`,
`caption`. `link_residual` is not available (see `plot_Sigma_table`).
"""
function plot_Sigma_heatmap(x; level = :unit, part = :total, measure = :correlation,
                            entries = :all, include_diagonal::Bool = true, facet = :level,
                            label_digits::Integer = 2, trait_names = nothing)
    fname = "plot_Sigma_heatmap"
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:all, :unique, :upper, :lower, :offdiag, :diag))
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    label_digits >= 0 || throw(ArgumentError("$fname: `label_digits` must be a non-negative whole number; got $label_digits"))
    req = (:level, :trait_i, :trait_j, :estimate, :matrix, :component, :diagonal, :triangle)
    rows = _plot_sigma_source(x, fname; level = level, part = part, measure = measure,
                              entries = entries, trait_names = trait_names, required = req)
    rows = _plot_drop_diagonal(rows, include_diagonal, fname)
    est = Float64[_plot_num(r.estimate) for r in rows]
    pretty = [_plot_pretty_level(r.level) for r in rows]
    facets = facet === :none ? fill("All rows", length(rows)) : pretty
    is_corr = _plot_is_correlation(rows)
    fill_limits = if is_corr
        (-1.0, 1.0)
    else
        fin = filter(isfinite, est)
        m = isempty(fin) ? 1.0 : maximum(abs, fin)
        m = (isfinite(m) && m > 0) ? m : 1.0
        (-m, m)
    end
    fillv = is_corr ? clamp.(est, -1.0, 1.0) : est
    finite_fill = filter(isfinite, fillv)
    limit = is_corr ? 1.0 : (isempty(finite_fill) ? 1.0 : maximum(abs, finite_fill))
    (isfinite(limit) && limit > 0) || (limit = 1.0)
    fmt = Printf.Format("%." * string(label_digits) * "f")
    data = NamedTuple[]
    for (k, r) in enumerate(rows)
        colour = isempty(finite_fill) ? "dark" : (abs(fillv[k]) / limit >= 0.55 ? "light" : "dark")
        push!(data, merge(r, (facet = facets[k], trait_x = String(r.trait_j), trait_y = String(r.trait_i),
                              fill_estimate = fillv[k],
                              label = isfinite(est[k]) ? Printf.format(fmt, est[k]) : "",
                              label_colour = colour)))
    end
    tl = [String(r.trait_i) for r in rows]; tj = [String(r.trait_j) for r in rows]
    trait = vcat(tl, tj)
    if all(c -> hasproperty(rows[1], c), (:i, :j))
        idx = vcat([r.i for r in rows], [r.j for r in rows])
        trait = trait[sortperm(1:length(trait); by = k -> (idx[k], trait[k]), alg = MergeSort)]
    end
    meta = (type = "sigma_heatmap", source = "extract_Sigma_table",
            level = unique(r.facet for r in data), interval_status = "not_displayed", notes = String[],
            trait_levels = unique(trait), fill_limits = fill_limits,
            fill_name = is_corr ? "Correlation" : "Estimate", is_correlation = is_corr)
    return (data = data, meta = meta)
end

const _CORR_PLOT_COLUMNS = (:tier, :trait_i, :trait_j, :correlation, :lower, :upper, :method)

function _plot_correlation_rows(fit, fname; tier, pair, trait_names)
    rows = NamedTuple[]
    for t in _plot_levels(tier)
        t isa Union{Symbol, AbstractString} || throw(ArgumentError("$fname: `tier` must be a Symbol or String; got $(repr(t))"))
        lvl = _canonical_level(Symbol(t))
        lvl === :site && throw(ArgumentError("$fname: `tier` must be :unit or :unit_obs; got :site"))
        R = extract_correlations(fit; level = lvl)
        p = size(R, 1)
        tn = _plot_trait_names(trait_names, p)
        for j in 1:p, i in 1:(j - 1)
            push!(rows, (tier = String(lvl), trait_i = tn[i], trait_j = tn[j], correlation = Float64(R[i, j]),
                         lower = NaN, upper = NaN, method = "none", interval_status = "none"))
        end
    end
    if pair !== nothing
        (pair isa Union{Tuple, AbstractVector} && length(pair) == 2) || throw(ArgumentError(
            "$fname: `pair` must be two trait names; got $(repr(pair))"))
        a, b = String(pair[1]), String(pair[2])
        rows = filter(r -> (r.trait_i == a && r.trait_j == b) || (r.trait_i == b && r.trait_j == a), rows)
    end
    return rows
end

"""
    plot_correlations(x; tier = :unit, pair = nothing, facet = :level,
                      sort = :estimate, show_intervals = nothing, trait_names = nothing)
        -> (data, meta)

Plot-ready DATA twin of `gllvmTMB::plot_correlations()` for the forest
(`style = "interval"`) display. `x` is a `GllvmFit`/`TwoLevelFit`, or a
Tables.jl table with the columns `tier, trait_i, trait_j, correlation, lower,
upper, method` (R's `extract_correlations()` output; used as given, `tier` and
`pair` do not filter a table, as in R). From a fit, rows are the upper-triangle
pairs of [`extract_correlations`](@ref) at each `tier` (`:unit`, `:unit_obs`,
or a vector of them), with `NaN` bounds and `method = "none"`.

`pair = ("a", "b")` keeps one trait pair (either order). `facet` and `sort` as
in [`plot_Sigma_table`](@ref). `data` is the input columns plus `estimate`
(= `correlation`), `has_interval`, `draw_interval`, `facet`, `pair_label`,
`sign`, `row_key`, `y`, `has_confidence_eye`, `has_uncertainty_display` (as in
[`plot_Sigma_table`](@ref)); `meta` mirrors `gllvmTMB_meta`.

Deviations from R: the default `tier` is `:unit` (R's `"all"` needs R's tier
discovery), and `level`, `method`, `n_eff`, `nsim`, `seed` (interval
computation), `style`, `eye_level`, `triangle`, `label*` and the matrix styles
are not available. Fit input is therefore point-only.
"""
function plot_correlations(x; tier = :unit, pair = nothing, facet = :level, sort = :estimate,
                           show_intervals = nothing, trait_names = nothing)
    fname = "plot_correlations"
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    sort = _plot_choice(fname, :sort, sort, (:estimate, :magnitude, :trait, :level))
    show_intervals === nothing || _plot_flag(fname, :show_intervals, show_intervals)
    rows = if x isa Union{GllvmFit, TwoLevelFit}
        _plot_correlation_rows(x, fname; tier = tier, pair = pair, trait_names = trait_names)
    else
        _plot_input_rows(x, _CORR_PLOT_COLUMNS, fname, (:correlation, :lower, :upper))
    end
    isempty(rows) && throw(ArgumentError("$fname: no correlation rows to plot"))
    est = Float64[r.correlation for r in rows]
    labels = [string(r.trait_i, " - ", r.trait_j) for r in rows]
    data = _plot_pair_rows(rows, est, [r.tier for r in rows], labels;
                           facet = facet, sort = sort, show_intervals = show_intervals)
    data = [merge(merge((estimate = r.correlation,), r), (estimate = r.correlation,)) for r in data]  # `estimate` is the correlation even if the input table has its own column
    meta = (type = "correlations_forest", source = "extract_correlations",
            level = unique(r.facet for r in data), interval_status = _plot_interval_state([r.draw_interval for r in data]),
            rotation_status = "rotation_invariant", notes = String[])
    return (data = data, meta = meta)
end
