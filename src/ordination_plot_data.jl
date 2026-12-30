# ordination_plot_data.jl -- plot-ready DATA for latent scores, loadings and the
# ordination biplot, plus empty figure functions that the Makie extension
# (ext/GLLVMMakieExt.jl) fills in (#168). No plotting dependency here.
#
# All three preparers go through `ordiplot`, so scores and loadings share one
# rotation and can be drawn on the same axes.

_axis_label(k::Integer) = "LV$k"

# Share of the centred site-score sum of squares in each COLUMN of `S`, so that entry k
# belongs to the axis it is printed on. With `rotate=true` this equals `ordiplot`'s
# `axis_prop`; with `rotate=false` that one (sorted singular values) does not.
function _column_share(S::AbstractMatrix)
    ss = vec(sum(abs2, S .- sum(S; dims = 1) ./ size(S, 1); dims = 1))
    tot = sum(ss)
    return tot > 0 ? ss ./ tot : fill(1.0 / length(ss), length(ss))
end

function _ordination_plot_base(fname::AbstractString, fit, Y; rotate, site_labels,
                               species_labels, kwargs...)
    haskey(kwargs, :biplot) && throw(ArgumentError(
        "$fname: `biplot` is not a keyword here; the loadings are always computed"))
    o = ordiplot(fit, Y; rotate = rotate, site_labels = site_labels,
                 species_labels = species_labels, kwargs...)
    n, p = size(o.sites, 1), size(o.species, 1)
    length(o.site_labels) == n || throw(ArgumentError(
        "$fname: expected $n site labels; got $(length(o.site_labels))"))
    length(o.species_labels) == p || throw(ArgumentError(
        "$fname: expected $p species (trait) labels; got $(length(o.species_labels))"))
    return o
end

"""
    latent_scores_plot_data(fit, Y; rotate=true, site_labels=nothing, kwargs...)
        -> (data, meta)

Latent site scores of a fitted GLLVM in long form, for plotting. `data` is a
`Vector` of rows `(site, axis, axis_label, score)`, one per site and latent axis.
`meta` holds `n_sites`, `n_axes`, `axis_labels`, `axis_prop` and `rotate`.
`axis_prop[k]` is axis `k`'s share of the centred sum of squares of the returned
scores. With `rotate=true` it equals that of [`ordiplot`](@ref); with
`rotate=false` it can differ, and the axes need not be in decreasing order.

`Y`, `rotate` and the other keywords (`X`, `N`, ...) are as in [`ordiplot`](@ref).
See also [`latent_scores_figure`](@ref).
"""
function latent_scores_plot_data(fit, Y; rotate::Bool = true, site_labels = nothing,
                                 kwargs...)
    o = _ordination_plot_base("latent_scores_plot_data", fit, Y; rotate = rotate,
                              site_labels = site_labels, species_labels = nothing,
                              kwargs...)
    n, K = size(o.sites)
    data = [(site = o.site_labels[i], axis = k, axis_label = _axis_label(k),
             score = Float64(o.sites[i, k])) for k in 1:K for i in 1:n]
    meta = (n_sites = n, n_axes = K, axis_labels = _axis_label.(1:K),
            axis_prop = _column_share(o.sites), rotate = rotate)
    return (data = data, meta = meta)
end

"""
    loadings_plot_data(fit, Y; rotate=true, trait_names=nothing, kwargs...)
        -> (data, meta)

Species (trait) loadings of a fitted GLLVM in long form, for plotting. `data` is a
`Vector` of rows `(trait, axis, axis_label, loading)`, one per trait and latent
axis. `meta` holds `n_traits`, `n_axes`, `axis_labels` and `rotate`.

The loadings are those of [`ordiplot`](@ref), so they match
[`latent_scores_plot_data`](@ref) and [`biplot_plot_data`](@ref). With
`rotate=true` this is the principal site-score rotation, which differs from
[`getLoadings`](@ref); that is why `Y` is needed. See also
[`loadings_figure`](@ref).
"""
function loadings_plot_data(fit, Y; rotate::Bool = true, trait_names = nothing, kwargs...)
    haskey(kwargs, :species_labels) && throw(ArgumentError(
        "loadings_plot_data: name the traits with `trait_names`, not `species_labels`"))
    o = _ordination_plot_base("loadings_plot_data", fit, Y; rotate = rotate,
                              site_labels = nothing, species_labels = trait_names,
                              kwargs...)
    p, K = size(o.species)
    data = [(trait = o.species_labels[t], axis = k, axis_label = _axis_label(k),
             loading = Float64(o.species[t, k])) for k in 1:K for t in 1:p]
    meta = (n_traits = p, n_axes = K, axis_labels = _axis_label.(1:K), rotate = rotate)
    return (data = data, meta = meta)
end

"""
    biplot_plot_data(fit, Y; axes=(1, 2), rotate=true, site_labels=nothing,
                     species_labels=nothing, kwargs...) -> (data, meta)

Coordinates for an ordination biplot on two latent axes. `data.sites` and
`data.species` are `Vector`s of rows `(label, x, y)`; both are unscaled. `meta`
holds `axes`, `axis_labels`, `axis_prop` (for the two chosen axes, defined as in
[`latent_scores_plot_data`](@ref)), `rotate` and
`arrow_scale`, a display factor for the loading arrows
(`0.9 * maximum(abs, scores) / maximum(abs, loadings)` over the chosen axes, or 1
if that is not a positive finite number). Needs a fit with at least two latent
axes.

`Y`, `rotate` and the other keywords (`X`, `N`, ...) are as in [`ordiplot`](@ref).
See also [`biplot_figure`](@ref).
"""
function biplot_plot_data(fit, Y; axes::Tuple{Integer, Integer} = (1, 2), rotate::Bool = true,
                          site_labels = nothing, species_labels = nothing, kwargs...)
    haskey(kwargs, :trait_names) && throw(ArgumentError(
        "biplot_plot_data: name the traits with `species_labels`, not `trait_names`"))
    o = _ordination_plot_base("biplot_plot_data", fit, Y; rotate = rotate,
                              site_labels = site_labels, species_labels = species_labels,
                              kwargs...)
    K = size(o.sites, 2)
    i, j = axes
    (i != j && 1 <= i <= K && 1 <= j <= K) || throw(ArgumentError(
        "biplot_plot_data: `axes` must be two different latent axes in 1:$K; got $axes"))
    rows(M, labels) = [(label = labels[r], x = Float64(M[r, i]), y = Float64(M[r, j]))
                       for r in 1:size(M, 1)]
    share = _column_share(o.sites)
    scale = 0.9 * maximum(abs, view(o.sites, :, [i, j])) /
            maximum(abs, view(o.species, :, [i, j]))
    meta = (axes = (Int(i), Int(j)), axis_labels = (_axis_label(i), _axis_label(j)),
            axis_prop = (share[i], share[j]), rotate = rotate,
            arrow_scale = isfinite(scale) && scale > 0 ? scale : 1.0)
    data = (sites = rows(o.sites, o.site_labels),
            species = rows(o.species, o.species_labels))
    return (data = data, meta = meta)
end

"""
    biplot_figure(d; size=(560, 520)) -> Makie.Figure

Draw the biplot described by `d = biplot_plot_data(fit, Y)`. The method is defined
by a package extension: load a Makie backend first, for example `using CairoMakie`.
"""
function biplot_figure end

"""
    latent_scores_figure(d; size=nothing) -> Makie.Figure

Draw `d = latent_scores_plot_data(fit, Y)`, one panel per latent axis. The method is
defined by a package extension: load a Makie backend first, for example
`using CairoMakie`.
"""
function latent_scores_figure end

"""
    loadings_figure(d; size=nothing) -> Makie.Figure

Draw `d = loadings_plot_data(fit, Y)`, one panel per latent axis. The method is
defined by a package extension: load a Makie backend first, for example
`using CairoMakie`.
"""
function loadings_figure end
