# plot_data_rotated_loadings.jl -- plot-ready DATA for gllvmTMB's
# `plot_rotated_loadings()` (R/plot-rotated-loadings.R).
#
# R returns a ggplot object carrying the data behind the tile matrix in
# `attr(p, "gllvmTMB_data")` and a `gllvmTMB_meta` list. GLLVModels.jl has no
# plotting dependency (see `ordiplot`), so this twin returns that data layer:
#
#     (data = Vector{NamedTuple}, meta = NamedTuple)
#
# `data` keeps R's row order (the incoming table order). R's dot-prefixed helper
# columns lose the dot (`.trait_label` -> `trait_label`). R encodes trait and
# axis display order as factor levels; here they are `meta.trait_levels` and
# `meta.axis_levels`.

import Printf

const _ROTPLOT_COLUMNS = (:level, :trait, :axis, :loading, :abs_loading, :axis_share,
                          :rotation, :order_axes, :sign_anchor, :anchor_trait,
                          :loading_scale)
const _ROTPLOT_INK = "#2B2B2B"
const _ROTPLOT_LEVEL_CANONICAL = Dict("B" => "unit", "W" => "unit_obs")

_rotplot_level(x) = (s = String(Symbol(x)); get(_ROTPLOT_LEVEL_CANONICAL, s, s))

_rotplot_num(v) = ismissing(v) || v === nothing ? NaN : Float64(v)

function _rotplot_choice(arg::Symbol, value, choices::Tuple)
    v = value isa AbstractString ? Symbol(value) : value
    v isa Symbol && v in choices && return v
    throw(ArgumentError("plot_rotated_loadings: `$arg` must be one of " *
                        join((":" * String(c) for c in choices), ", ") * "; got $(repr(value))"))
end

function _rotplot_table_rows(x)
    Tables.istable(x) || throw(ArgumentError(
        "plot_rotated_loadings: `x` must be a `GllvmFit` (with its `Y`) or a Tables.jl " *
        "table with the columns of `extract_rotated_loadings_table`; got $(typeof(x))"))
    cols = Tables.columntable(x)
    have = Tuple(Tables.columnnames(cols))
    miss = [c for c in _ROTPLOT_COLUMNS if !(c in have)]
    isempty(miss) || throw(ArgumentError(
        "plot_rotated_loadings: `x` is missing required column(s): " * join(string.(miss), ", ") *
        ". Supply a table with the columns of `extract_rotated_loadings_table`."))
    rows = NamedTuple[]
    for r in Tables.rows(cols)
        vals = map(have) do c
            v = Tables.getcolumn(r, c)
            c in (:loading, :abs_loading, :axis_share, :axis_variance) ? _rotplot_num(v) : v
        end
        push!(rows, NamedTuple{have}(vals))
    end
    return rows
end

_rotplot_trait_names(trait_names, p::Int) =
    trait_names === nothing ? ["trait_$i" for i in 1:p] :
    (length(trait_names) == p ? String[string(t) for t in trait_names] :
     throw(ArgumentError("plot_rotated_loadings: `trait_names` must have one name per trait ($p); " *
                         "got $(length(trait_names))")))

# Julia's positional extract_rotated_loadings_table -> R's data-frame columns
# (trait and anchor names, "LV<k>" axes, String labels). R reports
# order_axes = FALSE and sign_anchor = "none" when method = "none".
function _rotplot_rows_from_fit_table(tbl, tn::Vector{String})
    rows = NamedTuple[]
    for k in eachindex(tbl.loading)
        rot = String(tbl.rotation[k])
        none = rot == "none"
        at = tbl.anchor_trait[k]
        push!(rows, (level = _rotplot_level(tbl.level[k]), trait = tn[tbl.trait[k]],
                     axis = "LV$(tbl.axis[k])", loading = Float64(tbl.loading[k]),
                     abs_loading = Float64(tbl.abs_loading[k]),
                     axis_variance = Float64(tbl.axis_variance[k]),
                     axis_share = Float64(tbl.axis_share[k]), rotation = rot,
                     order_axes = !none && tbl.order_axes[k],
                     sign_anchor = none ? "none" : String(tbl.sign_anchor[k]),
                     anchor_trait = (none || ismissing(at)) ? missing : tn[at],
                     loading_scale = String(tbl.loading_scale[k])))
    end
    return rows
end

# R: .gtmb_rotated_loadings_trait_order.
function _rotplot_trait_order(traits::Vector{String}, axes_all::Vector{String},
                              loading::Vector{Float64}, absl::Vector{Float64}, sort::Symbol)
    uniq = unique(traits)
    sort === :trait && return uniq
    axes = unique(axes_all)
    dom_axis = Int[]; dom_abs = Float64[]
    for t in uniq
        idx = findall(==(t), traits)
        a = absl[idx]
        hit = all(isnan, a) ? 1 : argmax(map(v -> isnan(v) ? -Inf : v, a))
        push!(dom_axis, something(findfirst(==(axes_all[idx[hit]]), axes), 0))
        push!(dom_abs, a[hit])
    end
    ord = sort === :dominant ?
        sortperm(eachindex(uniq); by = i -> (dom_axis[i], -dom_abs[i], uniq[i]), alg = MergeSort) :
        sortperm(eachindex(uniq); by = i -> (-dom_abs[i], uniq[i]), alg = MergeSort)
    return uniq[ord]
end

# R: .gtmb_tile_label_colour(x, threshold = 0.62, relative = TRUE).
function _rotplot_label_colour(x::Vector{Float64}; threshold::Real = 0.62)
    out = fill(_ROTPLOT_INK, length(x))
    fin = isfinite.(x)
    any(fin) || return out
    lim = maximum(abs.(x[fin]))
    (isfinite(lim) && lim != 0) || return out
    cutoff = threshold * lim
    for i in eachindex(x)
        fin[i] && abs(x[i]) >= cutoff && (out[i] = "white")
    end
    return out
end

# R: .gtmb_rotated_loadings_rotation_status.
function _rotplot_rotation_status(rows)
    rot = unique(String[string(r.rotation) for r in rows if !ismissing(r.rotation)])
    (isempty(rot) || rot == ["none"]) && return "rotation_ambiguous_loadings"
    oa = [r.order_axes for r in rows if !ismissing(r.order_axes)]
    sa = unique(String[string(r.sign_anchor) for r in rows if !ismissing(r.sign_anchor)])
    return join(rot, "_") * (!isempty(oa) && all(oa) ? "_ordered" : "_raw_order") *
           (!isempty(sa) && all(==("auto"), sa) ? "_sign_anchored" : "_unanchored")
end

function _rotplot_build(rows::Vector{NamedTuple}, source::String; sort, show_values, digits,
                        limits, facet)
    sort = _rotplot_choice(:sort, sort, (:dominant, :abs_loading, :trait))
    facet = _rotplot_choice(:facet, facet, (:level, :none))
    show_values === nothing || show_values isa Bool || throw(ArgumentError(
        "plot_rotated_loadings: `show_values` must be true, false, or nothing; got $(repr(show_values))"))
    (digits isa Integer && digits >= 0) || throw(ArgumentError(
        "plot_rotated_loadings: `digits` must be a non-negative integer; got $(repr(digits))"))
    if limits !== nothing
        (length(limits) == 2 && all(isfinite, limits) && limits[1] < limits[2]) || throw(ArgumentError(
            "plot_rotated_loadings: `limits` must be two finite increasing numbers; got $(repr(limits))"))
    end
    isempty(rows) && throw(ArgumentError("plot_rotated_loadings: no rotated loading rows to plot."))

    level = String[string(r.level) for r in rows]
    trait = String[string(r.trait) for r in rows]
    axis = String[string(r.axis) for r in rows]
    loading = Float64[_rotplot_num(r.loading) for r in rows]
    absl = abs.(loading)
    share = Float64[_rotplot_num(r.axis_share) for r in rows]
    level_label = _rotplot_level.(level)

    trait_levels = reverse(_rotplot_trait_order(trait, axis, loading, absl, sort))
    axis_order = unique(axis)
    axis_lab = Dict(a => a for a in axis_order)
    if length(unique(level)) == 1
        for a in axis_order
            s = [share[i] for i in eachindex(axis) if axis[i] == a && isfinite(share[i])]
            isempty(s) || (axis_lab[a] = string(a, " (", Printf.format(Printf.Format("%.0f"), 100 * s[1]), "%)"))
        end
    end
    fmt = Printf.Format("%.$(digits)f")
    colour = _rotplot_label_colour(loading)

    data = NamedTuple[]
    for i in eachindex(rows)
        push!(data, merge(rows[i], (abs_loading = absl[i], level_label = level_label[i],
                                    trait_label = trait[i], axis_label = axis_lab[axis[i]],
                                    label = Printf.format(fmt, loading[i]),
                                    label_colour = colour[i])))
    end
    counts = [count(==(l), level_label) for l in unique(level_label)]
    shown = show_values === nothing ? maximum(counts) <= 80 : show_values
    lim = if limits !== nothing
        (Float64(limits[1]), Float64(limits[2]))
    else
        fin = filter(!isnan, absl)
        m = isempty(fin) ? NaN : maximum(fin)
        (isfinite(m) && m != 0) ? (-m, m) : nothing
    end
    meta = (type = "rotated_loadings", source = source, level = unique(level),
            interval_status = "none", rotation_status = _rotplot_rotation_status(rows),
            notes = String[], trait_levels = trait_levels,
            axis_levels = [axis_lab[a] for a in axis_order], show_values = shown, digits = digits,
            limits = lim, faceted = facet === :level && length(unique(level_label)) > 1)
    return (data = data, meta = meta)
end

"""
    plot_rotated_loadings(fit::GllvmFit, Y; level = :unit, method = :varimax,
        order_axes = true, sign_anchor = :auto, anchor_traits = nothing,
        loading_scale = :standardized, trait_names = nothing, sort = :dominant,
        show_values = nothing, digits = 2, limits = nothing, facet = :level)
        -> (data, meta)
    plot_rotated_loadings(x; sort = :dominant, show_values = nothing, digits = 2,
        limits = nothing, facet = :level) -> (data, meta)

!!! warning "Experimental"
    This export is experimental.

Plot-ready data for a rotated loading matrix, the Julia twin of gllvmTMB's
`plot_rotated_loadings()`. No figure is drawn (the package has no plotting
dependency; see [`ordiplot`](@ref)). Returns `(data, meta)`:

- `data` -- a `Vector{NamedTuple}`, one row per `(trait, axis)`, in the order of
  the incoming table. It has the columns of R's `extract_rotated_loadings_table()`
  plus R's plot helper columns without their leading dot: `level_label`,
  `trait_label`, `axis_label` (`"LV1 (69%)"` when the table has one level),
  `label` (the loading with `digits` decimals) and `label_colour` (`"white"` for
  tiles at or above 0.62 of the largest absolute loading, otherwise `"#2B2B2B"`).
- `meta` -- R's `gllvmTMB_meta` fields (`type`, `source`, `level`,
  `interval_status = "none"`, `rotation_status`, `notes`) plus the display
  choices R stores elsewhere: `trait_levels` and `axis_levels` (R's factor
  levels, bottom-to-top and left-to-right), `show_values`, `digits`, the colour `limits`
  (symmetric about zero unless supplied; `nothing` when every loading is zero),
  and `faceted`.

With a fit, the rows come from [`extract_rotated_loadings_table`](@ref) with
trait names `trait_names` (default `"trait_1"`, ...) and axes `"LV1"`, ....
`anchor_traits` takes trait indices or names. `loading_scale` defaults to
`:standardized`, as in R's plot. `method = :none` passes `order_axes = false`
and `sign_anchor = :none`, because R's `rotate_loadings(method = "none")`
neither reorders nor sign-anchors the axes.

`x` can also be any Tables.jl table with the columns `level, trait, axis,
loading, abs_loading, axis_share, rotation, order_axes, sign_anchor,
anchor_trait, loading_scale` (R's `extract_rotated_loadings_table()` output).
`sort` orders traits as R does: `:dominant` (by the axis of each trait's largest
absolute loading, then by that loading, decreasing), `:abs_loading`, or
`:trait` (incoming order). Ties break by byte order of the trait name; R uses
the locale.

Not covered: drawing, and loading uncertainty (R's plot shows point estimates
only as well).
"""
function plot_rotated_loadings(fit::GllvmFit, Y::AbstractMatrix; level = :unit,
                               method = :varimax, order_axes::Bool = true,
                               sign_anchor = :auto, anchor_traits = nothing,
                               loading_scale = :standardized, trait_names = nothing,
                               sort = :dominant, show_values = nothing, digits = 2,
                               limits = nothing, facet = :level)
    method = _rotplot_choice(:method, method, (:varimax, :promax, :none))
    sign_anchor = _rotplot_choice(:sign_anchor, sign_anchor, (:auto, :none))
    loading_scale = _rotplot_choice(:loading_scale, loading_scale, (:standardized, :raw))
    level = _rotplot_choice(:level, level, (:unit, :unit_obs, :B, :W))
    level = Symbol(_rotplot_level(level))
    tn = _rotplot_trait_names(trait_names, size(fit.pars.Λ, 1))
    anchors = anchor_traits
    if anchor_traits !== nothing && eltype(anchor_traits) <: AbstractString
        anchors = map(anchor_traits) do a
            i = findfirst(==(a), tn)
            i === nothing && throw(ArgumentError(
                "plot_rotated_loadings: anchor trait $(repr(a)) is not in `trait_names`"))
            i
        end
    end
    none = method === :none
    tbl = extract_rotated_loadings_table(fit, Y; level = level, method = method,
                                         order_axes = none ? false : order_axes,
                                         sign_anchor = none ? :none : sign_anchor,
                                         anchor_traits = none ? nothing : anchors,
                                         loading_scale = loading_scale)
    return _rotplot_build(_rotplot_rows_from_fit_table(tbl, tn), "extract_rotated_loadings_table";
                          sort = sort, show_values = show_values, digits = digits,
                          limits = limits, facet = facet)
end

function plot_rotated_loadings(x; sort = :dominant, show_values = nothing, digits = 2,
                               limits = nothing, facet = :level)
    x isa GllvmFit && throw(ArgumentError(
        "plot_rotated_loadings: pass the response matrix too, `plot_rotated_loadings(fit, Y)`; " *
        "the fit does not store its data."))
    return _rotplot_build(_rotplot_table_rows(x), "data"; sort = sort,
                          show_values = show_values, digits = digits, limits = limits,
                          facet = facet)
end
