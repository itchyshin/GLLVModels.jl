# Makie methods for the ordination figure functions (#168). Loaded when Makie
# (for example through CairoMakie or GLMakie) is loaded next to GLLVModels.
module GLLVMMakieExt

using GLLVModels
using Makie

function GLLVModels.biplot_figure(d; size = (560, 520))
    sites, species, meta = d.data.sites, d.data.species, d.meta
    pct = round.(100 .* meta.axis_prop; digits = 1)
    fig = Figure(; size = size)
    ax = Axis(fig[1, 1]; xlabel = "$(meta.axis_labels[1]) ($(pct[1])%)",
              ylabel = "$(meta.axis_labels[2]) ($(pct[2])%)",
              xgridvisible = false, ygridvisible = false)
    hlines!(ax, [0.0]; color = (:grey, 0.3), linewidth = 0.5)
    vlines!(ax, [0.0]; color = (:grey, 0.3), linewidth = 0.5)
    scatter!(ax, [r.x for r in sites], [r.y for r in sites];
             color = (:grey55, 0.5), markersize = 6)
    s = meta.arrow_scale
    for r in species
        x, y = s * r.x, s * r.y
        lines!(ax, [0.0, x], [0.0, y]; color = :steelblue, linewidth = 1.5)
        text!(ax, x, y; text = r.label, fontsize = 11, color = :steelblue,
              align = (:center, :center))
    end
    return fig
end

# One panel per latent axis, items on the y axis (first item at the top).
function _axis_panels(rows, meta, labels, values, xlabel; size)
    K = meta.n_axes
    n = length(labels)
    size === nothing && (size = (260 * K, max(320, min(18 * n + 90, 1200))))
    fig = Figure(; size = size)
    panels = Axis[]
    for k in 1:K
        ax = Axis(fig[1, k]; title = meta.axis_labels[k], xlabel = xlabel,
                  yreversed = true, ygridvisible = false)
        # Item labels only where they stay readable.
        n <= 60 && (ax.yticks = (1:n, labels))
        k > 1 && hideydecorations!(ax; grid = false)
        vlines!(ax, [0.0]; color = (:grey, 0.5), linewidth = 0.8)
        scatter!(ax, [values(r) for r in rows if r.axis == k], collect(1:n);
                 color = :steelblue, markersize = 8)
        push!(panels, ax)
    end
    linkxaxes!(panels...)  # one scale, so panels compare
    return fig
end

function GLLVModels.latent_scores_figure(d; size = nothing)
    labels = [r.site for r in d.data if r.axis == 1]
    return _axis_panels(d.data, d.meta, labels, r -> r.score, "score"; size = size)
end

function GLLVModels.loadings_figure(d; size = nothing)
    labels = [r.trait for r in d.data if r.axis == 1]
    return _axis_panels(d.data, d.meta, labels, r -> r.loading, "loading"; size = size)
end

end # module
