# Prepare the covariance plot rows and metadata before drawing.
# The pinned R reference is R/plot-covariance-tables.R at 217a2e6b.
#
# `data` holds the rows R puts in `gllvmTMB_data`, in R's row order. R's
# dot-prefixed helper columns lose the dot (`.facet` -> `facet`, `.y` -> `y`);
# `.estimate`/`.lower`/`.upper`, which only copy `estimate`/`lower`/`upper`,
# are not repeated.

import Printf

const _PLOT_LEVEL_CANONICAL = Dict("B" => "unit", "B_slope" => "unit_slope", "W" => "unit_obs",
                                   "spde" => "spatial", "total" => "Omega")
const _PlotName = Union{Symbol, AbstractString}
_plot_pretty_level(x::_PlotName) = get(_PLOT_LEVEL_CANONICAL, String(x), String(x))
_plot_pretty_level(x) = throw(ArgumentError("plot level or tier must be a Symbol or String"))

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

function _plot_num(v)
    (ismissing(v) || v === nothing) && return NaN
    v isa Real || throw(ArgumentError("expected a numeric estimate or interval bound"))
    return Float64(v)
end

function _plot_probability(fname, arg, v)
    v isa Real && isfinite(v) && 0 < v < 1 ||
        throw(ArgumentError("$fname: `$arg` must be a number between 0 and 1"))
    return Float64(v)
end

function _plot_display(fname, label, digits, title, subtitle, caption)
    _plot_flag(fname, :label, label)
    digits isa Real && !(digits isa Bool) && isinteger(digits) && 0 <= digits < typemax(Int) ||
        throw(ArgumentError("$fname: `label_digits` must be a non-negative whole number"))
    for (key, value) in pairs((; title, subtitle, caption))
        value === nothing || value isa AbstractString ||
            throw(ArgumentError("$fname: `$key` must be a string or nothing"))
    end
    return (; label, label_digits=Int(digits), title, subtitle, caption)
end

function _plot_eye_level(fname, eye, rain)
    return rain === nothing ? _plot_probability(fname, :eye_level, eye) :
                              _plot_probability(fname, :raindrop_level, rain)
end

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
                         label::Vector{String}; facet::Symbol, sort::Symbol, show_intervals, eye, correlation)
    n = length(rows)
    lo = Float64[r.lower for r in rows]
    hi = Float64[r.upper for r in rows]
    has_interval = isfinite.(lo) .& isfinite.(hi)
    draw_line = show_intervals === nothing ? !eye : show_intervals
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
        has_eye = eye && has_interval[k] && lo[k] < hi[k] && isfinite(est[k]) &&
                  (!correlation || maximum(abs, (lo[k], hi[k], est[k])) < 1)
        push!(out, merge(rows[k], (
            has_interval = has_interval[k],
            draw_interval = draw_line && has_interval[k],
            facet = facets[k],
            pair_label = lab[k],
            sign = _plot_sign(est[k]),
            row_key = string(rank, "__", lab[k]),
            y = n - rank + 1,
            has_confidence_eye = has_eye,
            has_uncertainty_display = eye ? has_eye : draw_line && has_interval[k])))
    end
    return out
end

_plot_interval_state(v::AbstractVector{Bool}) = !any(v) ? "none" : all(v) ? "provided" : "partial"

function _plot_trait_names(names, p::Int)
    names === nothing && return ["trait_$i" for i in 1:p]
    names isa Union{Tuple, AbstractVector} && length(names) == p && all(x -> x isa _PlotName, names) ||
        throw(ArgumentError("`trait_names` must have one name per trait ($p)"))
    return String[String(x) for x in names]
end

_is_covariance_plot_fit(x) = x isa Union{GllvmFit,TwoLevelFit,WideGaussianFit,_FormulaTwoLevelFit}

function _covariance_plot_traits(fit, names, p)
    if names === nothing
        fit isa WideGaussianFit && return copy(fit.traits)
        fit isa _FormulaTwoLevelFit && return copy(fit.response_names)
        if fit isa GllvmFit
            training = get(fit.pars, :training_frame, nothing)
            comparison = training === nothing ? nothing : get(training, :comparison, nothing)
            if comparison !== nothing
                return string.(comparison.responses)
            end
        end
    end
    return _plot_trait_names(names, p)
end

function _covariance_plot_extract(fit, level, part)
    if fit isa Union{WideGaussianFit,_FormulaTwoLevelFit}
        covariance = extract_Sigma(fit; level, part)
        covariance === nothing && throw(ArgumentError("The fit has no covariance at level $level."))
        return covariance
    end
    return _extract_sigma_split(fit; level, part)
end

function _plot_levels(fit, fname, arg, level)
    levels = level isa AbstractVector ? level : [level]
    if length(levels) == 1 && first(levels) isa _PlotName && Symbol(first(levels)) === :all
        both = fit isa Union{TwoLevelFit,_FormulaTwoLevelFit} ||
               (fit isa GllvmFit && (fit.model.K_W > 0 || fit.model.has_diag))
        return both ? [:unit, :unit_obs] : [:unit]
    end
    choices = arg === :tier ? (:unit, :unit_obs, :B, :W) : (:unit, :unit_obs, :B, :W, :site)
    return unique([_canonical_level(_plot_choice(fname, arg, x, choices)) for x in levels])
end

# Rows of R's extract_Sigma_table() for a Julia fit (R column set, R row order:
# which(..., arr.ind = TRUE) is column-major).
function _plot_sigma_rows(fit, fname; level, part::Symbol, measure::Symbol, entries::Symbol, trait_names)
    measure === :correlation && part !== :total && throw(ArgumentError(
        "$fname: `measure = :correlation` is only available with `part = :total`; " *
        "use `measure = :covariance` for :shared or :unique"))
    rows = NamedTuple[]
    for lv in _plot_levels(fit, fname, :level, level)
        out = _covariance_plot_extract(fit, lv, part)
        lvl_label = String(out.level)
        if part === :unique
            mat = Matrix(diagm(out.s)); mlabel = "Psi"; ents = :diag; scale = "latent"
        elseif measure === :correlation
            mat = out.R; mlabel = "R"; ents = entries; scale = "correlation"
        else
            mat = out.Sigma; mlabel = "Sigma"; ents = entries; scale = "latent"
        end
        p = size(mat, 1)
        tn = _covariance_plot_traits(fit, trait_names, p)
        suffix = mlabel == "Sigma" && part !== :total ? "_" * String(part) : ""
        for j in 1:p, i in 1:p
            keep = ents === :unique ? i <= j : ents === :all ? !isnan(mat[i, j]) : ents === :upper ? i < j :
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
    if _is_covariance_plot_fit(x)
        return _plot_sigma_rows(x, fname; level = level, part = part, measure = measure,
                                entries = entries, trait_names = trait_names)
    end
    return _plot_input_rows(x, required, fname, (:estimate, :lower, :upper))
end

_plot_is_correlation(rows) = any(r -> r.matrix isa _PlotName && String(r.matrix) == "R", rows) ||
    (!isempty(rows) && hasproperty(rows[1], :scale) && any(r -> r.scale isa _PlotName && String(r.scale) == "correlation", rows))

function _plot_drop_diagonal(rows, include_diagonal::Bool, fname)
    include_diagonal || (rows = filter(r -> r.diagonal !== true, rows))
    isempty(rows) && throw(ArgumentError(
        "$fname: no Sigma table rows to plot. If only diagonal rows were supplied, set `include_diagonal = true`."))
    return rows
end

"""
    plot_Sigma_table(x; level = :unit, part = :total, measure = :covariance,
                     entries = :upper, link_residual = :auto, include_diagonal = false, facet = :level,
                     sort = :estimate, show_intervals = nothing, style = :interval,
                          eye_level = 0.95, raindrop_level = nothing, trait_names = nothing,
                          format = :figure)
        -> figure

Draw the Julia counterpart of `gllvmTMB::plot_Sigma_table()` (the rows R keeps in
`attr(p, "gllvmTMB_data")`), with no plotting dependency, in the manner of
[`ordiplot`](@ref). `x` is a Gaussian fit with a fitted covariance tier, or a Tables.jl table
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
`has_confidence_eye` and `has_uncertainty_display`
(R's dot-prefixed columns of the same names), sorted as R sorts them. `meta` mirrors `gllvmTMB_meta`
(`type`, `source`, `level`, `interval_status`, `rotation_status`, `notes`).
Use `format=:data` for the named tuple without SVG display.

`level = :all` selects available unit and observation tiers. Gaussian fits
have no link residual adjustment, so `:auto` and `:none` agree. The `:eye`
style (alias `:raindrop`) draws confidence eyes for eligible rows.
`raindrop_level` overrides `eye_level`. Ties in `sort` are broken by byte order of the pair
label; R breaks them in the locale collation order. Intervals are never
computed here: a fit gives point estimates and `NaN` bounds.
"""
function plot_Sigma_table(x; level = :unit, part = :total, measure = :covariance,
                          entries = :upper, link_residual = :auto, include_diagonal = false, facet = :level,
                          sort = :estimate, show_intervals = nothing, style = :interval,
                          eye_level = 0.95, raindrop_level = nothing, trait_names = nothing,
                          format = :figure)
    fname = "plot_Sigma_table"
    _plot_choice(fname, :link_residual, link_residual, (:auto, :none))
    _plot_flag(fname, :include_diagonal, include_diagonal)
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:upper, :unique, :all, :offdiag, :lower, :diag))
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    sort = _plot_choice(fname, :sort, sort, (:estimate, :magnitude, :trait, :level))
    show_intervals === nothing || _plot_flag(fname, :show_intervals, show_intervals)
    eye = _plot_choice(fname, :style, style, (:interval, :eye, :raindrop)) !== :interval
    eye_level = _plot_eye_level(fname, eye_level, raindrop_level)
    rows = _plot_sigma_source(x, fname; level = level, part = part, measure = measure,
                              entries = entries, trait_names = trait_names, required = _SIGMA_PLOT_COLUMNS)
    rows = _plot_drop_diagonal(rows, include_diagonal, fname)
    est = Float64[r.estimate for r in rows]
    labels = [r.diagonal === true ? string(r.trait_i, " variance") : string(r.trait_i, " - ", r.trait_j) for r in rows]
    correlation = _plot_is_correlation(rows)
    data = _plot_pair_rows(rows, est, [r.level for r in rows], labels;
                           facet = facet, sort = sort, show_intervals = show_intervals, eye = eye, correlation = correlation)
    meta = (type = eye ? "sigma_table_confidence_eye" : "sigma_table_forest", source = "extract_Sigma_table",
            level = unique(r.facet for r in data), interval_status = _plot_interval_state(Bool[r.has_uncertainty_display for r in data]),
            rotation_status = "rotation_invariant", notes = String[], is_correlation = correlation,
            eye_level = eye ? eye_level : nothing)
    return _covariance_plot_view(data, meta, format)
end

"""
    plot_Sigma_heatmap(x; level = :unit, part = :total, measure = :correlation,
                       entries = :all, link_residual = :auto, include_diagonal = true, facet = :level,
                       label = true, label_digits = 2, title = nothing, subtitle = nothing,
                       caption = nothing, trait_names = nothing,
                            format = :figure) -> figure

Draw the Julia counterpart of `gllvmTMB::plot_Sigma_heatmap()`, with the same input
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

`meta` records `label`, `label_digits`, `title`, `subtitle` and `caption`.
As in R, `label=false` hides labels without removing the formatted strings.
Use `format=:data` for the named tuple without SVG display.
"""
function plot_Sigma_heatmap(x; level = :unit, part = :total, measure = :correlation,
                            entries = :all, link_residual = :auto, include_diagonal = true, facet = :level,
                            label = true, label_digits = 2, title = nothing, subtitle = nothing,
                            caption = nothing, trait_names = nothing,
                            format = :figure)
    fname = "plot_Sigma_heatmap"
    _plot_choice(fname, :link_residual, link_residual, (:auto, :none))
    _plot_flag(fname, :include_diagonal, include_diagonal)
    part = _plot_choice(fname, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(fname, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(fname, :entries, entries, (:all, :unique, :upper, :lower, :offdiag, :diag))
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    display = _plot_display(fname, label, label_digits, title, subtitle, caption)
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
    fmt = Printf.Format("%." * string(display.label_digits) * "f")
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
    return _covariance_plot_view(data, merge(meta, display, (rotation_status = "rotation_invariant",)), format)
end

const _CORR_PLOT_COLUMNS = (:tier, :trait_i, :trait_j, :correlation, :lower, :upper, :method)

function _plot_pair_indices(pair, names, fname)
    pair === nothing && return nothing
    pair isa Union{Tuple, AbstractVector} && length(pair) == 2 ||
        throw(ArgumentError("$fname: `pair` must contain two trait names or indices"))
    if all(x -> x isa _PlotName, pair)
        i, j = map(x -> findfirst(==(String(x)), names), pair)
        (i === nothing || j === nothing) &&
            throw(ArgumentError("$fname: `pair` entries not found in trait names"))
    else
        all(x -> x isa Real && !(x isa Bool) && isinteger(x) && 1 <= x <= length(names), pair) ||
            throw(ArgumentError("$fname: `pair` must contain integer indices between 1 and $(length(names))"))
        i, j = Int.(pair)
    end
    i != j || throw(ArgumentError("$fname: `pair` must give two distinct traits"))
    return minmax(i, j)
end

function _plot_correlation_rows(fit, fname; tier, pair, trait_names, method, level, n_eff)
    method in (:profile, :bootstrap) && throw(ArgumentError(
        "$fname: `method = $method` is unavailable for fits. Supply a table with interval bounds."))
    if n_eff !== nothing
        n_eff isa Real && isfinite(n_eff) && n_eff >= 4 ||
            throw(ArgumentError("$fname: `n_eff` must be at least 4"))
        n_eff = floor(n_eff)
    end
    fisher = method !== :none
    z = fisher ? quantile(Normal(), (1 + _plot_probability(fname, :level, level)) / 2) : NaN
    rows = NamedTuple[]
    for lvl in _plot_levels(fit, fname, :tier, tier)
        # Only TwoLevelFit stores the number of independent units.
        core = fit isa _FormulaTwoLevelFit ? fit.fit : fit
        n = n_eff === nothing && core isa TwoLevelFit && lvl === :unit ? core.nindiv : n_eff
        available = n !== nothing && n >= 4
        delta = fisher && available ? z / sqrt(n - 3) : NaN
        method_label = fisher && !available ? "(unavailable)" : String(method)
        R = _covariance_plot_extract(fit, lvl, :total).R
        p = size(R, 1)
        tn = _covariance_plot_traits(fit, trait_names, p)
        selected = _plot_pair_indices(pair, tn, fname)
        for j in 1:p, i in 1:(j - 1)
            selected === nothing || selected == (i, j) || continue
            rho = Float64(R[i, j])
            centre = fisher && abs(rho) < 1 ? atanh(rho) : NaN
            push!(rows, (tier = String(lvl), trait_i = tn[i], trait_j = tn[j], correlation = rho,
                         lower = tanh(centre - delta), upper = tanh(centre + delta), method = method_label,
                         interval_status = fisher ? "heuristic_unvalidated" : "none"))
        end
    end
    return rows
end

# Preserve the input pair direction. Only the matrix coordinates are flipped.
function _plot_corr_matrix(rows, style, facet, triangle, diagonal, layout, label_type, display)
    traits = unique(vcat([String(r.trait_i) for r in rows], [String(r.trait_j) for r in rows]))
    index = Dict(t => k for (k, t) in enumerate(traits))
    levels = unique(_plot_pretty_level(r.tier) for r in rows)
    if layout === :levels
        length(levels) == 2 || throw(ArgumentError("matrix_layout = :levels needs exactly two correlation levels"))
        levels = union(intersect(["unit", "unit_obs", "phy", "spatial"], levels), levels)
    elseif facet === :none && length(levels) > 1
        throw(ArgumentError("facet = :none requires a single correlation level for matrix plots"))
    end
    layout === :by_level || (triangle = :full)
    sides = triangle === :full ? (:upper, :lower) : (triangle,)
    cells = NamedTuple[]
    seen = Dict{Tuple{String,Int,Int},NamedTuple}()
    for side in sides, r in rows
        lv = _plot_pretty_level(r.tier)
        layout === :levels && lv != levels[side === :upper ? 1 : 2] && continue
        panel = layout === :levels || facet === :none ? "All rows" : lv
        i, j = minmax(index[String(r.trait_i)], index[String(r.trait_j)])
        side === :lower && ((i, j) = (j, i))
        key = (panel, i, j)
        if haskey(seen, key)
            prev = seen[key]
            for k in keys(r)
                k in (:trait_i, :trait_j, :i, :j, :triangle) && continue
                isequal(prev[k], r[k]) || throw(ArgumentError(
                    "Conflicting duplicate correlation rows for $(r.trait_i) and $(r.trait_j) at $lv ($k)"))
            end
            continue
        end
        seen[key] = r
        i == j && continue
        push!(cells, merge(r, (tier=String(r.tier), trait_i=String(r.trait_i), trait_j=String(r.trait_j),
                               method=string(r.method), facet=panel, display_level=layout === :levels ? lv : panel,
                               row_index=i, col_index=j, triangle=String(side), diagonal=false)))
    end
    if diagonal
        panels = layout === :levels || facet === :none ? ["All rows"] : levels
        blank = map(_ -> missing, first(rows))
        for panel in panels, (i, trait) in enumerate(traits)
            push!(cells, merge(blank, (tier=panel, trait_i=trait, trait_j=trait, correlation=1.0,
                lower=NaN, upper=NaN, method="fixed", facet=panel, display_level="diagonal",
                row_index=i, col_index=i, triangle="diagonal", diagonal=true)))
        end
    end
    isempty(cells) && throw(ArgumentError("No correlation matrix cells to plot"))
    fmt = Printf.Format("%.$(display.label_digits)f")
    formatted(x) = isfinite(x) ? Printf.format(fmt, x) : ""
    for (k, r) in enumerate(cells)
        has = isfinite(r.lower) && isfinite(r.upper)
        significant = has && r.lower * r.upper > 0
        kind = label_type === :auto ?
            (layout === :estimate_ci && r.triangle == "lower" ? :ci : :estimate) : label_type
        estimate = r.diagonal ? "1" : formatted(r.correlation)
        ci = has ? "[$(formatted(r.lower)), $(formatted(r.upper))]" : ""
        label = kind === :none ? "" : kind === :ci ? ci :
                kind === :estimate_ci && has ? estimate * "\n" * ci : estimate
        fill = r.diagonal ? NaN : clamp(r.correlation, -1.0, 1.0)
        colour = r.diagonal ? "#6B6B6B" : abs(fill) >= 0.55 ? "white" : "#2B2B2B"
        x, y = traits[r.col_index], traits[r.row_index]
        cells[k] = merge(r, (estimate=r.correlation, has_interval=has, significant=significant,
            row_trait=y, col_trait=x, trait_x=x, trait_y=y, x_num=r.col_index,
            y_num=length(traits) + 1 - r.row_index, fill_estimate=fill, label=label,
            label_colour=colour, cell_border=significant ? "#2B2B2B" : "white", cell_id=k,
            matrix_layout=String(layout), label_type=String(kind)))
    end
    meta = (type="correlations_$(style)", source="extract_correlations", level=unique(r.facet for r in cells),
            interval_status=_plot_interval_state(Bool[r.has_interval for r in cells]),
            rotation_status="rotation_invariant", notes=String[], trait_levels=traits,
            matrix_layout=String(layout), triangle=String(triangle), layout_levels=layout === :levels ? levels : nothing)
    return (data=cells, meta=merge(meta, display))
end

"""
    plot_correlations(x; tier=:unit, pair=nothing, level=0.95, method=:none,
                      n_eff=nothing, nsim=500, seed=nothing, link_residual=:auto,
                      facet=:level, sort=:estimate, show_intervals=nothing,
                      style=:interval, eye_level=level, raindrop_level=nothing,
                      triangle=:full, include_diagonal=true, label=true, label_type=:auto,
                      label_digits=2, matrix_layout=:by_level, title=nothing,
                      subtitle=nothing, caption=nothing, trait_names=nothing,
                           format=:figure) -> figure

Prepare correlation rows for a Gaussian fit or a Tables.jl table with columns
`tier, trait_i, trait_j, correlation, lower, upper, method`. Extraction options
do not filter or recompute a table. Fits default to the unit tier. Use `tier=:all` to request all available tiers,
or select a tier or vector of tiers with `:unit` and `:unit_obs`
(aliases `:B` and `:W`). A pair of distinct trait names or one-based indices matches either direction.

Fits give point estimates by default. For approximate Fisher intervals use
`method="fisher-z"` (alias `:wald`) with an effective sample size `n_eff >= 4`.
Only the unit tier of a TwoLevelFit supplies its own count. Bounds are unavailable
without a count or at an absolute correlation of one. Profile and bootstrap
fitting are unavailable here. Supply existing bounds as a table instead.
`nsim` and `seed` are accepted for call compatibility only.

Forest styles are `:interval` and `:eye` (alias `:raindrop`), as in
[`plot_Sigma_table`](@ref). Matrix styles are `:heatmap` and `:ellipse`
(alias `:oval`). Choose `triangle=:full`, `:upper` or `:lower` for the default
`:by_level` layout. The `:estimate_ci` and `:levels` layouts use both triangles
for estimates and intervals or for two different tiers. Label types are
`:auto`, `:estimate`, `:ci`, `:estimate_ci` and `:none`. The result supports
SVG display and exposes `data` and `meta`. Use `format=:data` for the named
tuple without a drawing.
"""
function plot_correlations(x; tier=:unit, pair=nothing, level=0.95, method=:none,
                           n_eff=nothing, nsim=500, seed=nothing, link_residual=:auto,
                           facet=:level, sort=:estimate, show_intervals=nothing,
                           style=:interval, eye_level=level, raindrop_level=nothing,
                           triangle=:full, include_diagonal=true, label=true, label_type=:auto,
                           label_digits=2, matrix_layout=:by_level, title=nothing,
                           subtitle=nothing, caption=nothing, trait_names=nothing,
                           format=:figure)
    fname = "plot_correlations"
    facet = _plot_choice(fname, :facet, facet, (:level, :none))
    sort = _plot_choice(fname, :sort, sort, (:estimate, :magnitude, :trait, :level))
    _plot_choice(fname, :link_residual, link_residual, (:auto, :none))
    method = _plot_choice(fname, :method, method, (:none, Symbol("fisher-z"), :profile, :wald, :bootstrap))
    style = _plot_choice(fname, :style, style, (:interval, :eye, :raindrop, :heatmap, :ellipse, :oval))
    style === :oval && (style = :ellipse)
    eye = style in (:eye, :raindrop)
    eye_level = eye ? _plot_eye_level(fname, eye_level, raindrop_level) : nothing
    show_intervals === nothing || _plot_flag(fname, :show_intervals, show_intervals)
    _plot_flag(fname, :include_diagonal, include_diagonal)
    display = _plot_display(fname, label, label_digits, title, subtitle, caption)
    triangle = _plot_choice(fname, :triangle, triangle, (:full, :lower, :upper))
    layout = _plot_choice(fname, :matrix_layout, matrix_layout, (:by_level, :estimate_ci, :levels))
    label_type = _plot_choice(fname, :label_type, label_type, (:auto, :estimate, :ci, :estimate_ci, :none))
    rows = if _is_covariance_plot_fit(x)
        _plot_correlation_rows(x, fname; tier, pair, trait_names, method, level, n_eff)
    else
        _plot_input_rows(x, _CORR_PLOT_COLUMNS, fname, (:correlation, :lower, :upper))
    end
    isempty(rows) && throw(ArgumentError("$fname: no correlation rows to plot"))
    if style in (:heatmap, :ellipse)
        prepared = _plot_corr_matrix(rows, style, facet, triangle, include_diagonal, layout, label_type, display)
        return _covariance_plot_view(prepared.data, prepared.meta, format)
    end
    est = Float64[r.correlation for r in rows]
    labels = [string(r.trait_i, " - ", r.trait_j) for r in rows]
    data = _plot_pair_rows(rows, est, [r.tier for r in rows], labels;
                           facet, sort, show_intervals, eye, correlation=true)
    data = [merge(merge((estimate = r.correlation,), r), (estimate = r.correlation,)) for r in data]
    meta = (type = eye ? "correlations_confidence_eye" : "correlations_forest", source = "extract_correlations",
            level = unique(r.facet for r in data), interval_status = _plot_interval_state(Bool[r.has_uncertainty_display for r in data]),
            rotation_status = "rotation_invariant", notes = String[], eye_level = eye_level)
    return _covariance_plot_view(data, merge(meta, display), format)
end

include("plot_covariance_svg.jl")
