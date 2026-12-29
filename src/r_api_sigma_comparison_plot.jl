export plot_Sigma_comparison

struct _SigmaComparisonPlot{D, M}
    data::D
    meta::M
end

"""
    plot_Sigma_comparison(x, [truth]; level=:unit, part=:total, measure=:covariance,
                          entries=:upper, link_residual=:auto, include_diagonal=false,
                          facet=:level, sort=:abs_error, style=:difference,
                          truth_names=nothing)

Draw a fitted covariance comparison with an SVG-capable display. Pass a fit
or covariance table and a square reference matrix, or pass the result of
[`compare_Sigma_table`](@ref) directly. Use `truth_names` to give an unnamed
matrix its response order. `style=:difference` draws errors from zero.
`style=:scatter` plots estimates against truth on equal scales.

The figure's `data` field retains all selected comparison rows, including
rows with unavailable estimates or truth. Its `meta` field identifies the
source, panels and comparison status. Segments represent differences
from truth. To save the figure, use
`open(io -> show(io, MIME"image/svg+xml"(), figure), "sigma-comparison.svg", "w")`.
"""
function plot_Sigma_comparison(x, truth::Union{Nothing, AbstractMatrix}=nothing;
                               level=:unit, part=:total, measure=:covariance,
                               entries=:upper, link_residual=:auto, include_diagonal::Bool=false,
                               facet=:level, sort=:abs_error, style=:difference, truth_names=nothing)
    name = "plot_Sigma_comparison"
    part = _plot_choice(name, :part, part, (:total, :shared, :unique))
    measure = _plot_choice(name, :measure, measure, (:covariance, :correlation))
    entries = _plot_choice(name, :entries, entries, (:upper, :unique, :all, :offdiag, :lower, :diag))
    link_residual = _plot_choice(name, :link_residual, link_residual, (:auto, :none))
    facet = _plot_choice(name, :facet, facet, (:level, :comparison, :none))
    sort = _plot_choice(name, :sort, sort, (:abs_error, :error, :estimate, :truth, :trait, :level))
    style = _plot_choice(name, :style, style, (:difference, :scatter))
    comparison = if truth === nothing
        x
    elseif x isa AbstractVector{<:NamedTuple}
        compare_Sigma_table(x, truth; measure, truth_names)
    else
        compare_Sigma_table(x, truth; level, part, measure, entries, link_residual, truth_names)
    end
    numeric = (:estimate, :truth, :error, :abs_error)
    required = (:trait_i, :trait_j, numeric..., :comparison_status)
    facet === :comparison && (required = (required..., :comparison))
    input = _plot_input_rows(comparison, required, name, numeric)
    rows = map(input) do row
        level_name = get(row, :level, level isa AbstractVector ? first(level) : level)
        diagonal = get(row, :diagonal, row.trait_i == row.trait_j) === true
        matrix = get(row, :matrix, measure === :correlation ? "R" : "Sigma")
        panel = facet === :comparison ? string(row.comparison) : _plot_pretty_level(level_name)
        label = diagonal ? string(row.trait_i, " variance") : string(row.trait_i, " - ", row.trait_j)
        can_compare = all(isfinite, (row.estimate, row.truth, row.error))
        error_sign = _plot_sign(isfinite(row.error) ? row.error : 0.0)
        merge(row, (level=level_name, diagonal=diagonal, matrix=matrix, facet=panel,
                    pair_label=label, can_compare=can_compare, error_sign=error_sign))
    end
    rows = _plot_drop_diagonal(rows, include_diagonal, name)
    any(row -> row.can_compare, rows) ||
        throw(ArgumentError("$name: no finite comparison rows to plot."))
    if facet === :none
        multi = !allequal(row.facet for row in rows)
        rows = [merge(row, (facet="All rows", pair_label=multi ?
                            string(row.pair_label, " | ", row.facet) : row.pair_label)) for row in rows]
    end
    key(row) = sort in numeric ? (row.facet, getproperty(row, sort), row.pair_label) :
                                 (row.facet, row.pair_label)
    ordered = Base.sort(rows; by=key, alg=MergeSort)
    data = [merge(row, (row_key=string(i, "__", row.pair_label), y=length(ordered)+1-i))
            for (i, row) in enumerate(ordered)]
    meta = (type="sigma_comparison_$style", source="compare_Sigma_table",
            level=unique(row.facet for row in data), interval_status="not_applicable",
            comparison_status=all(row -> row.can_compare, data) ? "compared" : "partial",
            is_correlation=_plot_is_correlation(rows))
    return _SigmaComparisonPlot(data, meta)
end

_comparison_colour(sign) = sign == "negative" ? "#0072b2" : sign == "positive" ? "#d55e00" : "#777777"

function _comparison_mark(io, key, colour, x1, y1, x, y)
    println(io, """<g class="comparison" data-row="$key">
      <line x1="$x1" y1="$y1" x2="$x" y2="$y" stroke="$colour" stroke-width="2"/>
      <circle cx="$x" cy="$y" r="4" fill="$colour" stroke="#20313c"/></g>""")
end

function _comparison_difference(io, plot, left, right)
    bound = maximum(abs(row.error) for row in plot.data if row.can_compare)
    x(value) = iszero(bound) ? (left+right)/2 : (left+right)/2 + 0.46*(right-left)*(value/bound)
    top = 48
    for panel in plot.meta.level
        rows = filter(row -> row.facet == panel, plot.data)
        println(io, """<text x="18" y="$top" font-weight="bold">$(_xml_label(panel))</text>""")
        bottom = top + 24 * length(rows) + 10
        println(io, """<line x1="$(x(0))" y1="$(top+8)" x2="$(x(0))" y2="$bottom" stroke="#9baab3"/>""")
        for (i, row) in enumerate(rows)
            y = top + 24i
            label = _xml_label(row.pair_label)
            println(io, """<text x="$(left-12)" y="$(y+4)" text-anchor="end">$label</text>""")
            row.can_compare || continue
            _comparison_mark(io, row.y, _comparison_colour(row.error_sign), x(0), y, x(row.error), y)
        end
        top = bottom + 29
    end
    ticks = iszero(bound) ? (0.0,) : (-bound, 0.0, bound)
    for value in ticks
        println(io, """<text x="$(x(value))" y="$(top-8)" text-anchor="middle">$(round(value; sigdigits=4))</text>""")
    end
    println(io, """<text x="$((left+right)/2)" y="$(top+14)" text-anchor="middle">Estimate − truth</text>""")
end

function _comparison_scatter(io, plot)
    finite_rows = filter(row -> row.can_compare, plot.data)
    lo, hi = plot.meta.is_correlation ? (-1.0, 1.0) :
             extrema(Iterators.flatten((row.truth, row.estimate) for row in finite_rows))
    if lo == hi
        pad = max(0.1, 0.1 * abs(lo))
        lo, hi = lo - pad, hi + pad
    end
    span = max(abs(lo), abs(hi))
    fraction(value) = (value / span - lo / span) / (hi / span - lo / span)
    x(value) = 78 + 304 * fraction(value)
    for (i, panel) in enumerate(unique(row.facet for row in finite_rows))
        top = 61 + 401(i-1)
        y(value) = top + 304 * (1 - fraction(value))
        println(io, """<text x="16" y="$(top-12)" font-weight="bold">$(_xml_label(panel))</text>
          <path d="M78 $top V$(top+304) H382" fill="none" stroke="#617381"/>
          <line x1="78" y1="$(top+304)" x2="382" y2="$top" stroke="#9baab3"/>""")
        for value in (lo, hi)
            tick = round(value; sigdigits=4)
            println(io, """<text x="$(x(value))" y="$(top+323)" text-anchor="middle">$tick</text>
                <text x="70" y="$(y(value)+4)" text-anchor="end">$tick</text>""")
        end
        println(io, """<text x="230" y="$(top+344)" text-anchor="middle">Truth</text>
            <text x="14" y="$(top+152)" transform="rotate(-90 14 $(top+152))" text-anchor="middle">Estimate</text>""")
        println(io, """<svg x="73" y="$(top-5)" width="314" height="314"
          viewBox="73 $(top-5) 314 314" overflow="hidden">""")
        for row in finite_rows
            row.facet == panel || continue
            _comparison_mark(io, row.y, _comparison_colour(row.error_sign),
                             x(row.truth), y(row.truth), x(row.truth), y(row.estimate))
        end
        println(io, "</svg>")
    end
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_SigmaComparisonPlot)
    scatter = plot.meta.type == "sigma_comparison_scatter"
    left = max(145, 9 * maximum(length(row.pair_label) for row in plot.data) + 20)
    width = scatter ? 425 : left + 410
    height = scatter ? 23 + 401 * length(unique(row.facet for row in plot.data if row.can_compare)) :
             92 + 24 * length(plot.data) + 39 * length(plot.meta.level)
    title = scatter ? "Estimates against truth" : "Estimate differences from truth"
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title">
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="12" fill="#20313c">
      <text x="16" y="24" font-size="16" font-weight="bold">$title</text>""")
    scatter ? _comparison_scatter(io, plot) : _comparison_difference(io, plot, left, width-28)
    println(io, "</g></svg>")
end
