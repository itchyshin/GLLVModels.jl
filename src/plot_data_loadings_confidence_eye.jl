# plot_data_loadings_confidence_eye.jl -- plot-ready DATA twin of
# gllvmTMB::plot_loadings_confidence_eye() (R/plot-loadings-confidence-eye.R).
#
# R returns a ggplot object displaying per-species loading estimates with
# confidence-eye intervals. GLLVModels.jl has no plotting dependency (see
# `src/plot_data.jl` and `ordiplot`), so this twin returns the prepared data
# layer and metadata instead of a figure:
#
#     (data = Vector{NamedTuple}, meta = NamedTuple)
#
# R's dot-prefixed `.reliability` column drops its leading dot (`reliability`),
# matching the convention of `plot_Sigma_table`, `plot_Sigma_heatmap`, and
# `plot_correlations`.

const _LCE_REQUIRED_COLUMNS = (
    :trait, :axis, :estimate, :se, :lower, :upper, :pinned, :loading_scale
)
const _LCE_NUMERIC_COLUMNS = (:estimate, :se, :lower, :upper)

function _lce_validate_pair(fname::AbstractString, arg::Symbol, val; ordered::Bool = false)
    val === nothing && return nothing
    if !(val isa Union{Tuple, AbstractVector}) || length(val) != 2
        throw(ArgumentError(
            "$fname: `$arg` must be a length-2 finite numeric Tuple or Vector; got $(repr(val))"))
    end
    a, b = val[1], val[2]
    if !(a isa Real) || a isa Bool || !(b isa Real) || b isa Bool || !isfinite(a) || !isfinite(b)
        throw(ArgumentError(
            "$fname: `$arg` must be a length-2 finite numeric Tuple or Vector; got $(repr(val))"))
    end
    af, bf = Float64(a), Float64(b)
    if ordered && !(af < bf)
        throw(ArgumentError(
            "$fname: `$arg` must have `$arg[1] < $arg[2]`; got $(repr(val))"))
    end
    return (af, bf)
end

function _lce_validate_conf_level(fname::AbstractString, conf_level)
    if !(conf_level isa Real) || conf_level isa Bool || !isfinite(conf_level) || !(0 < conf_level < 1)
        throw(ArgumentError(
            "$fname: `conf_level` must be a finite number in (0, 1); got $(repr(conf_level))"))
    end
    return Float64(conf_level)
end

function _lce_resolve_scale(fname::AbstractString, rows::AbstractVector{<:NamedTuple},
                            req_scale::Union{Nothing, Symbol})
    scales = String[]
    for r in rows
        s = r.loading_scale
        if ismissing(s) || s === nothing
            continue
        elseif s isa Union{Symbol, AbstractString}
            push!(scales, String(s))
        else
            throw(ArgumentError(
                "$fname: `loading_scale` column values must be Symbol or String; got $(repr(s))"))
        end
    end
    uniq = unique(scales)
    if req_scale !== nothing
        if length(uniq) != 1 || uniq[1] != String(req_scale)
            throw(ArgumentError(
                "$fname: `loading_scale` ($(repr(req_scale))) must match the single unambiguous " *
                "scale recorded in the table; got $(repr(uniq))"))
        end
    end
    if length(uniq) != 1 || !(uniq[1] in ("raw", "standardized"))
        throw(ArgumentError(
            "$fname: loading intervals must carry one unambiguous `loading_scale` " *
            "(:raw or :standardized); got $(repr(uniq))"))
    end
    return Symbol(uniq[1])
end

function _lce_axis_sort_keys(rows::AbstractVector{<:NamedTuple})
    if all(r -> r.axis isa Real && !(r.axis isa Bool), rows)
        return Float64[Float64(r.axis) for r in rows]
    elseif all(r -> r.axis isa AbstractString, rows)
        return String[String(r.axis) for r in rows]
    elseif all(r -> r.axis isa Symbol, rows)
        return Symbol[r.axis for r in rows]
    else
        return String[string(r.axis) for r in rows]
    end
end

function _plot_loadings_confidence_eye_table(rows::AbstractVector{<:NamedTuple};
                                             fname::AbstractString,
                                             null_region::Union{Nothing, Tuple{Float64, Float64}},
                                             sort_by::Symbol,
                                             ylim::Union{Nothing, Tuple{Float64, Float64}},
                                             req_scale::Union{Nothing, Symbol},
                                             conf_level::Float64)
    isempty(rows) && throw(ArgumentError("$fname: no loading rows to plot"))
    for r in rows
        r.pinned isa Bool || throw(ArgumentError(
            "$fname: `pinned` column must contain Bool values; got $(repr(r.pinned))"))
        (ismissing(r.trait) || r.trait === nothing) && throw(ArgumentError(
            "$fname: `trait` column must not contain missing or nothing"))
        (ismissing(r.axis) || r.axis === nothing) && throw(ArgumentError(
            "$fname: `axis` column must not contain missing or nothing"))
    end

    displayed_scale = _lce_resolve_scale(fname, rows, req_scale)

    # When a table input has no `unreliable` column yet and `null_region` is supplied,
    # annotate reliability post-hoc via `flag_unreliable_loadings`, matching R.
    has_unrel = hasproperty(rows[1], :unreliable) && !all(r -> r.unreliable === nothing, rows)
    if null_region !== nothing && !has_unrel
        rows = flag_unreliable_loadings(rows; null_region = null_region)
        has_unrel = true
    end

    # CI-availability gate: drive the non-PD fallback from the data rather than
    # a fit flag, matching R (`free_rows <- !df$pinned`).
    has_any_ci = any(r -> !r.pinned && isfinite(r.lower) && isfinite(r.upper), rows)
    pd_failure = !has_any_ci

    # Sorting: when `sort_by === :magnitude`, sort rows stably by `(axis, -abs(estimate))`
    # and record global `trait_order` matching R's `unique(df$trait[order(-abs(df$estimate))])`.
    if sort_by === :magnitude
        ax_keys = _lce_axis_sort_keys(rows)
        ord = sortperm(1:length(rows);
                       by = k -> (ax_keys[k], -abs(rows[k].estimate)),
                       alg = MergeSort)
        rows = rows[ord]
        ord_mag = sortperm(1:length(rows);
                           by = k -> -abs(rows[k].estimate),
                           alg = MergeSort)
        trait_order = unique([rows[k].trait for k in ord_mag])
    else
        trait_order = unique([r.trait for r in rows])
    end

    # Reliability class (R's `.reliability`, without the leading dot).
    # `pinned` wins last so pinned rows with missing or flagged `unreliable` stay "pinned".
    data = Vector{NamedTuple}(undef, length(rows))
    for (i, r) in enumerate(rows)
        rel = if r.pinned
            "pinned"
        elseif has_unrel
            u = r.unreliable
            u === true ? "CI overlaps null" : u === false ? "CI excludes null" : "estimated"
        else
            "estimated"
        end
        data[i] = merge(r, (loading_scale = displayed_scale, reliability = rel))
    end

    axes = unique([r.axis for r in data])
    title = displayed_scale === :standardized ?
        "Standardized loading estimates with confidence eyes" :
        "Raw loading estimates with confidence eyes"
    y_label = displayed_scale === :standardized ? "ρ̂" : "Λ̂"
    subtitle = if pd_failure
        "Hessian non-PD; CIs unavailable (`?loading_ci`). Hollow points only."
    elseif null_region !== nothing
        Printf.@sprintf(
            "Eye: pale lens = %.0f%% CI; hollow point = estimate. Band (%.2f, %.2f) = biologically negligible.",
            100.0 * conf_level, null_region[1], null_region[2]
        )
    else
        nothing
    end

    meta = (
        type = "loadings_confidence_eye",
        loading_scale = displayed_scale,
        sort_by = sort_by,
        null_region = null_region,
        ylim = ylim,
        pd_failure = pd_failure,
        has_any_ci = has_any_ci,
        trait_order = trait_order,
        axes = axes,
        title = title,
        subtitle = subtitle,
        y_label = y_label,
        caption = nothing,
    )
    return (data = data, meta = meta)
end

"""
    plot_loadings_confidence_eye(rows; null_region = nothing,
                                 sort_by = :trait_order, ylim = nothing,
                                 loading_scale = nothing, conf_level = 0.95)
        -> (data, meta)
    plot_loadings_confidence_eye(fit::GllvmFit, y::AbstractMatrix;
                                 level = :unit, method = :wald,
                                 conf_level = 0.95, null_region = nothing,
                                 sort_by = :trait_order, ylim = nothing,
                                 loading_scale = nothing, X = nothing,
                                 Σ_phy = nothing)
        -> (data, meta)

Plot-ready DATA twin of `gllvmTMB::plot_loadings_confidence_eye()`, with no
plotting dependency, in the manner of [`plot_Sigma_table`](@ref) and
[`ordiplot`](@ref).

The first method accepts any `Tables.jl` table (such as the `Vector{NamedTuple}`
returned by [`loading_ci`](@ref) or by [`flag_unreliable_loadings`](@ref) on a
loading-interval table) carrying the columns `trait`, `axis`, `estimate`, `se`,
`lower`, `upper`, `pinned`, and `loading_scale` (`missing` or `nothing` numeric
entries become `NaN`). `loading_scale` and `sort_by` accept either `Symbol` or
`String` values; `trait` and `axis` may be integers, strings, or symbols. If
`loading_scale` is supplied for a table input, it must match the single
unambiguous scale (`:raw` or `:standardized`) recorded in the table. When
`null_region = (a, b)` (`a < b`, finite) is supplied and the table has no
`unreliable` column yet, rows are annotated via [`flag_unreliable_loadings`](@ref).

The second method computes the loading intervals from a fitted [`GllvmFit`](@ref)
and its response matrix `y` via [`loading_ci`](@ref) (forwarding `level`,
`method`, `conf_level`, `loading_scale`, `X`, and `Σ_phy`) and, when
`null_region` is supplied, flags intervals via [`flag_unreliable_loadings`](@ref).

`sort_by` is `:trait_order` (default; preserves input row order and records
`trait_order = unique(trait)`) or `:magnitude` (sorts rows stably by
`(axis, -abs(estimate))` and records the global trait order
`unique(trait[order(-abs(estimate))])`, matching R). `ylim`, when provided, is
validated as a length-2 finite numeric pair and stored in `meta.ylim`.

`data` is a `Vector{NamedTuple}` keeping the input columns (with
`loading_scale` normalised to `:raw` or `:standardized`, and `unreliable`
included when present or computed) plus `reliability` (R's `.reliability`),
taking values `"pinned"` (always winning when `pinned == true`),
`"CI overlaps null"`, `"CI excludes null"`, or `"estimated"`.

`meta` is a `NamedTuple` carrying `type = "loadings_confidence_eye"`,
`loading_scale`, `sort_by`, `null_region`, `ylim`, `pd_failure`, `has_any_ci`,
`trait_order`, `axes`, `title`, `subtitle`, `y_label` (`"Λ̂"` for `:raw`, `"ρ̂"`
for `:standardized`), and `caption` (`nothing`). `has_any_ci` is `true` iff at
least one non-pinned row has finite `(lower, upper)` bounds, and
`pd_failure = !has_any_ci`.
"""
function plot_loadings_confidence_eye(rows;
                                      null_region = nothing,
                                      sort_by = :trait_order,
                                      ylim = nothing,
                                      loading_scale = nothing,
                                      conf_level = 0.95)
    fname = "plot_loadings_confidence_eye"
    rows isa GllvmFit && throw(ArgumentError(
        "$fname: fit input requires the response matrix `y`: call " *
        "`plot_loadings_confidence_eye(fit, y; ...)`"))
    sb = _plot_choice(fname, :sort_by, sort_by, (:trait_order, :magnitude))
    nr = _lce_validate_pair(fname, :null_region, null_region; ordered = true)
    yl = _lce_validate_pair(fname, :ylim, ylim; ordered = false)
    req_scale = loading_scale === nothing ? nothing :
        _plot_choice(fname, :loading_scale, loading_scale, (:raw, :standardized))
    cl = _lce_validate_conf_level(fname, conf_level)
    tbl = _plot_input_rows(rows, _LCE_REQUIRED_COLUMNS, fname, _LCE_NUMERIC_COLUMNS)
    return _plot_loadings_confidence_eye_table(
        tbl;
        fname = fname,
        null_region = nr,
        sort_by = sb,
        ylim = yl,
        req_scale = req_scale,
        conf_level = cl,
    )
end

function plot_loadings_confidence_eye(fit::GllvmFit, y::AbstractMatrix;
                                      level = :unit,
                                      method = :wald,
                                      conf_level = 0.95,
                                      null_region = nothing,
                                      sort_by = :trait_order,
                                      ylim = nothing,
                                      loading_scale = nothing,
                                      X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                                      Σ_phy::Union{Nothing, AbstractMatrix} = nothing)
    fname = "plot_loadings_confidence_eye"
    lvl = _plot_choice(fname, :level, level, (:unit, :unit_obs))
    meth = _plot_choice(fname, :method, method, (:wald, :wald_asym, :profile))
    cl = _lce_validate_conf_level(fname, conf_level)
    nr = _lce_validate_pair(fname, :null_region, null_region; ordered = true)
    sb = _plot_choice(fname, :sort_by, sort_by, (:trait_order, :magnitude))
    yl = _lce_validate_pair(fname, :ylim, ylim; ordered = false)
    req_scale = loading_scale === nothing ? nothing :
        _plot_choice(fname, :loading_scale, loading_scale, (:raw, :standardized))

    rows = loading_ci(fit, y;
                      level = lvl,
                      method = meth,
                      conf_level = cl,
                      loading_scale = req_scale,
                      X = X,
                      Σ_phy = Σ_phy)
    if nr !== nothing
        rows = flag_unreliable_loadings(rows; null_region = nr)
    end
    return _plot_loadings_confidence_eye_table(
        rows;
        fname = fname,
        null_region = nr,
        sort_by = sb,
        ylim = yl,
        req_scale = req_scale,
        conf_level = cl,
    )
end
