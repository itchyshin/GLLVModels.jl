export plot

struct _FitCorrelationPlot{D,M}
    data::D
    meta::M
    response_names::Vector{String}
end

const _FIT_PLOT_LEVEL_COLOURS = (unit="#0072B2", unit_obs="#E69F00", diagonal="#D9D9D9")
const _FIT_PLOT_INK = "#2B2B2B"
const _FIT_PLOT_ELLIPSE_POINTS = 80

_fit_plot_covariance(fit::WideGaussianFit, level) =
    extract_Sigma(fit; level, rule=:gllvmtmb, _skip_info=true)

_fit_plot_covariance(fit::_FormulaTwoLevelFit, level) = extract_Sigma(fit; level)

function _fit_plot_triangle(covariance, indices, labels)
    matrix = covariance.R
    p = length(labels)
    rows = NamedTuple[]
    for j in 1:p, i in indices(j, p)
        value = matrix[i,j]
        isfinite(value) || continue
        row = _sigma_report_row(labels, i, j, value, "total", "R", "correlation",
                                "Sigma/Psi summary table (point estimates only)", covariance.level)
        diagonal = i == j
        push!(rows, merge(row, (;
            level=diagonal ? "diagonal" : row.level,
            estimate=diagonal ? 1.0 : value,
            row=labels[i], col=labels[j], value=diagonal ? 1.0 : value,
            display_value=diagonal ? missing : value,
            label=diagonal ? "" : @sprintf("%.2f", value),
            label_colour=!diagonal && abs(value) >= 0.65 ? "white" : _FIT_PLOT_INK,
        )))
    end
    return rows
end

function _fit_plot_ellipses(cells, p)
    result = NamedTuple[]
    θs = range(0, 2π; length=_FIT_PLOT_ELLIPSE_POINTS)
    for (group, cell) in enumerate(filter(c -> !c.diagonal, cells))
        ρ = clamp(cell.estimate, -1, 1)
        a, b = 0.45 * sqrt(1 + abs(ρ)), 0.45 * sqrt(1 - abs(ρ))
        sine, cosine = sincos(ρ >= 0 ? π / 4 : -π / 4)
        x0, y0 = cell.j, p + 1 - cell.i
        for θ in θs
            v, u = sincos(θ)
            x = x0 + a * u * cosine - b * v * sine
            y = y0 + a * u * sine + b * v * cosine
            push!(result, (; group, cell.trait_i, cell.trait_j, x, y, cell_x=x0, cell_y=y0,
                           cell.estimate, cell.value, cell.level, cell.triangle,
                           cell.interval_method, cell.interval_status,
                           significant=false, border_colour="#BDBDBD"))
        end
    end
    isempty(result) && throw(ArgumentError("No off-diagonal correlations available for an ellipse plot."))
    return result
end

"""
    plot(fit; type=:correlation, level=missing, boot=nothing)
    plot(fit; type=:integration, boot=nothing)
    plot(fit; type=:ordination, level=missing, axes=(1, 2),
         rotation=:varimax, order_axes=true, sign_anchor=:auto,
         anchor_traits=nothing, standardize_loadings=false)

Draw a response-correlation matrix for a wide Gaussian fit or a replicated
Gaussian formula fit. With both fitted tiers, the upper triangle shows
between-unit correlations and the lower triangle shows within-unit
correlations. With one tier, that tier fills both triangles. The diagonal
has muted fill and no text label.

Use `type=:correlation_ellipse` for the same correlations as ellipses.
Both views use the fitted tiers regardless of the supplied `level`
selector. These correlation views draw point estimates with `boot=nothing`.
The returned figure supports SVG display and exposes its coordinates
and fitted-tier metadata as `data` and `meta`.

Use `type=:integration` for repeatability and communality points,
`type=:communality` for stacked shared and unique shares within each
latent tier, or `type=:variance` for a partition of all fitted variance,
including observation variance. For integration and communality,
`boot` may supply named interval tables keyed by fitted response.

Use `type=:loadings` for the raw fitted loadings, including markers for
explicit loading pins. The default includes all fitted tiers. Use
`type=:ordination` for the latent scores and display-scaled loadings.
Ordination defaults to the unit tier and varimax, with shared-variance
axis ordering and automatic sign anchors. A rank-one fit draws one axis.
Select two axes for a biplot or three for a pair grid. A rank-three fit
uses the pair grid when `axes=(1, 2)`, following the pinned R rule.
"""
function plot(fit::Union{WideGaussianFit,_FormulaTwoLevelFit}; type=:correlation,
              level=missing, boot=nothing, axes=(1, 2), rotation=:varimax,
              order_axes=true, sign_anchor=:auto, anchor_traits=nothing,
              standardize_loadings=false)
    kind = _sigma_choice(type, "type", ("correlation", "correlation_ellipse", "loadings", "ordination",
        "integration", "communality", "variance"))
    kind in ("integration", "communality", "variance") &&
        return _fit_variance_plot(fit, kind, boot)
    kind == "loadings" && return _fit_plot_loadings(fit, level)
    if kind == "ordination"
        return _fit_plot_ordination(fit, level, axes; rotation, order_axes, sign_anchor,
                                    anchor_traits, standardize_loadings)
    end
    boot === nothing || throw(ArgumentError("Use boot=nothing for the fitted point correlation plots."))
    between = _fit_plot_covariance(fit, :unit)
    within = _fit_plot_covariance(fit, :unit_obs)
    upper = between === nothing ? within : between
    upper === nothing && throw(ArgumentError("No correlation matrix available for this fit."))
    lower = within === nothing ? upper : within
    labels = copy(upper.R.rownames)
    diagonal = _fit_plot_triangle(upper, (j, p) -> j:j, labels)
    isempty(diagonal) && throw(ArgumentError("No correlation is available to plot."))
    cells = vcat(_fit_plot_triangle(upper, (j, p) -> 1:(j-1), labels),
                 _fit_plot_triangle(lower, (j, p) -> (j+1):p, labels), diagonal)
    data = kind == "correlation_ellipse" ? _fit_plot_ellipses(cells, length(labels)) : cells
    levels = [t for t in ("unit", "unit_obs") if any(row -> row.level == t, data)]
    isempty(levels) && (levels = [upper.level])
    meta = (; type=kind, source="extract_Sigma_table", level=levels, interval_status="none",
            rotation_status="rotation_invariant", notes=unique(vcat(upper.note, lower.note)))
    return _FitCorrelationPlot(data, meta, labels)
end

function Base.show(io::IO, ::MIME"text/plain", figure::_FitCorrelationPlot)
    print(io, figure.meta.type == "correlation" ? "Correlation matrix" : "Correlation ellipses",
          " for ", length(figure.response_names), " fitted responses")
end

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_FitCorrelationPlot)
    p = length(figure.response_names)
    ellipses = figure.meta.type == "correlation_ellipse"
    title = ellipses ? "Response correlations (ellipses)" : "Response correlation matrix"
    subtitle = length(figure.meta.level) == 2 ?
        "Upper triangle: between-unit  |  Lower triangle: within-unit" :
        (only(figure.meta.level) == "unit" ? "Between-unit only" : "Within-unit only")
    longest = maximum(textwidth, figure.response_names)
    left, top, tile = max(80, 8longest + 20), 76, clamp(370 ÷ p, 25, 105)
    bottom = top + p * tile
    legend = bottom + max(54, 8longest + 36)
    width, height = max(490, left + p * tile + 28), legend + 112
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title">
      <title>$title</title><rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="13" fill="#2B2B2B">
      <text x="20" y="27" font-size="19" font-weight="bold">$title</text>
      <text x="20" y="49">$subtitle</text>""")
    if ellipses
        for vertices in Iterators.partition(figure.data, _FIT_PLOT_ELLIPSE_POINTS)
            row = first(vertices)
            points = join(("$(round(left+(v.x-0.5)*tile; digits=5)),$(round(top+(p+0.5-v.y)*tile; digits=5))"
                           for v in vertices), " ")
            println(io, """<polygon class="correlation-ellipse" data-group="$(row.group)" points="$points" fill="$(_rotated_loading_fill(clamp(row.estimate,-1,1)))" stroke="$(row.border_colour)"/>""")
        end
    else
        for row in figure.data
            x, y = left + (row.j-1)*tile, top + (row.i-1)*tile
            fill = _rotated_loading_fill(ismissing(row.display_value) ? NaN : clamp(row.display_value,-1,1))
            stroke = _FIT_PLOT_LEVEL_COLOURS[Symbol(row.level)]
            println(io, """<rect class="correlation-tile" data-row="$(row.i)" data-col="$(row.j)" x="$x" y="$y" width="$tile" height="$tile" fill="$fill" stroke="$stroke" stroke-width="1.4"/>""")
            if !row.diagonal
                println(io, """<text class="correlation-value" x="$(x+tile/2)" y="$(y+tile/2)" text-anchor="middle" dominant-baseline="middle" fill="$(row.label_colour)">$(row.label)</text>""")
            end
        end
    end
    for (i, label) in enumerate(figure.response_names)
        x, y = left + (i-0.5)*tile, top + (i-0.5)*tile
        println(io, """<text class="response-label-y" x="$(left-10)" y="$y" text-anchor="end" dominant-baseline="middle">$(_xml_label(label))</text>
          <text class="response-label-x" transform="translate($x $(bottom+11)) rotate(42)" text-anchor="start">$(_xml_label(label))</text>""")
    end
    _fit_plot_key(io, figure, legend)
    println(io, "</g></svg>")
end

function _fit_plot_key(io, figure, y)
    println(io, """<text x="20" y="$y">Correlation</text>""")
    for (i, ρ) in enumerate(range(-1, 1; length=41))
        println(io, """<rect x="$(112+6(i-1))" y="$(y-12)" width="6.2" height="15" fill="$(_rotated_loading_fill(ρ))"/>""")
    end
    for (k, label) in enumerate(("-1", "-0.5", "0", "0.5", "1"))
        println(io, """<text x="$(115+60(k-1))" y="$(y+20)" text-anchor="middle">$label</text>""")
    end
    if figure.meta.type == "correlation"
        shown = [figure.meta.level; "diagonal"]
        names = (unit="Between-unit", unit_obs="Within-unit", diagonal="Diagonal")
        for (i, key) in enumerate(shown)
            x, color = 20 + 134(i-1), _FIT_PLOT_LEVEL_COLOURS[Symbol(key)]
            println(io, """<rect x="$x" y="$(y+35)" width="12" height="12" fill="white" stroke="$color" stroke-width="2"/>
              <text x="$(x+18)" y="$(y+46)">$(names[Symbol(key)])</text>""")
        end
        caption = ("Cells show total correlations of the fitted tiers.",
                   "The diagonal is muted because self-correlation is fixed at one.")
    else
        caption = ("Ellipse shape shows the sign and strength of correlation.",
                   "The figure displays fitted point estimates.")
    end
    for (i, line) in enumerate(caption)
        println(io, """<text class="plot-caption" x="20" y="$(y+56+16i)" fill="#555555">$line</text>""")
    end
end

include("r_api_fit_ordination.jl")
include("r_api_fit_variance_plot.jl")
include("r_api_mesh_plot.jl")
