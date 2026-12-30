struct _CovariancePlot{D,M}
    data::D
    meta::M
end

# Keep field access and tuple destructuring for callers consuming plot rows.
Base.length(::_CovariancePlot) = 2
Base.iterate(figure::_CovariancePlot, state=1) = iterate((figure.data, figure.meta), state)
Base.getindex(figure::_CovariancePlot, index::Integer) = (figure.data, figure.meta)[index]
Base.getindex(figure::_CovariancePlot, key::Symbol) = getproperty(figure, key)
Base.keys(::_CovariancePlot) = (:data, :meta)

function _covariance_plot_view(data, meta, format)
    layout = _plot_choice("covariance plot", :format, format, (:figure, :data))
    return layout === :data ? (; data, meta) : _CovariancePlot(data, meta)
end

_covariance_plot_sign_colour(sign) =
    sign == "negative" ? "#0072B2" : sign == "positive" ? "#D55E00" : "#F4F4F4"

function _covariance_plot_title(meta)
    title = get(meta, :title, nothing)
    title === nothing || return title
    if hasproperty(meta, :trait_levels)
        return meta.type == "correlations_ellipse" ? "Response correlation ellipses" :
               "Response $(lowercase(get(meta, :fill_name, "correlation"))) matrix"
    end
    return get(meta, :is_correlation, true) ? "Response correlations" : "Response covariances"
end

function Base.show(io::IO, ::MIME"text/plain", figure::_CovariancePlot)
    print(io, _covariance_plot_title(figure.meta), " (", length(figure.data), " rows)")
end

function _covariance_svg_start(io, meta, width, height)
    title = _xml_label(_covariance_plot_title(meta))
    println(io, """
    <svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" role="img" aria-label="Covariance summary">
      <title>$title</title><rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="12" fill="#2B2B2B">
      <text x="22" y="29" font-size="20" font-weight="bold">$title</text>
    """)
    subtitle = get(meta, :subtitle, nothing)
    subtitle === nothing || println(io, """<text x="22" y="52">$(_xml_label(subtitle))</text>""")
end

function _covariance_svg_end(io, caption, height)
    caption === nothing || println(io, """<text x="22" y="$(height-15)" fill="#555555">$(_xml_label(caption))</text>""")
    println(io, "</g></svg>")
end

function _covariance_eye_points(row, correlation)
    centre = correlation ? atanh(row.estimate) : row.estimate
    lower = correlation ? atanh(row.lower) : row.lower
    upper = correlation ? atanh(row.upper) : row.upper
    # The chi-square cutoff with 1 df is the square of the matching normal
    # quantile. In the R eye the two cancel when calculating its width.
    return map(range(-1, 1; length=200)) do t
        location = centre + t * (upper - lower) / 2
        height = 0.26 * (1 - t^2)
        (; x = correlation ? tanh(location) : location, lo = row.y - height, hi = row.y + height)
    end
end

function _covariance_forest_limits(data, eyes, correlation)
    correlation && return (-1.0, 1.0)
    values = [0.0; [r.estimate for r in data if isfinite(r.estimate)]]
    for r in data
        r.draw_interval && append!(values, (r.lower, r.upper))
    end
    for ribbon in Base.values(eyes)
        append!(values, (first(ribbon).x, last(ribbon).x))
    end
    lo, hi = extrema(values)
    lo == hi && return (-1.0, 1.0)
    padding = 0.05 * (hi - lo)
    return lo - padding, hi + padding
end

function _covariance_svg_forest(io, figure)
    data, meta = figure
    correlation = get(meta, :is_correlation, true)
    is_eye = endswith(meta.type, "_eye")
    eyes = Dict(r.row_key => _covariance_eye_points(r, correlation)
                for r in data if r.has_confidence_eye)
    lo, hi = _covariance_forest_limits(data, eyes, correlation)
    left = max(152, 8 * maximum(r -> textwidth(r.pair_label), data) + 20)
    span, step = 410, 30
    scale = span / (hi - lo)
    xzero = left - lo * scale
    xcoord(x) = xzero + scale * x
    panels = [filter(r -> r.facet == level, data) for level in meta.level]
    width = left + span + 35
    height = 122 + length(data) * step + 61 * length(panels)
    _covariance_svg_start(io, meta, width, height)
    top = 73
    for (panel, rows) in enumerate(panels)
        heading = first(rows).facet
        yzero = top + 28 + step * first(rows).y
        ycoord(y) = yzero - step * y
        bottom = ycoord(last(rows).y) + 16
        println(io, """<g class="covariance-panel" data-panel="$panel" data-zero-x="$xzero" data-zero-y="$yzero" data-x-scale="$scale" data-y-scale="$step">
          <text x="22" y="$top" font-weight="bold">$(_xml_label(heading))</text>
          <line x1="$xzero" x2="$xzero" y1="$(top+12)" y2="$bottom" stroke="#D9D9D9"/>
          <line x1="$left" x2="$(left+span)" y1="$bottom" y2="$bottom" stroke="#D9D9D9"/>""")
        for r in rows
            y = ycoord(r.y)
            println(io, """<text x="$(left-12)" y="$y" text-anchor="end" dominant-baseline="middle">$(_xml_label(r.pair_label))</text>""")
            if haskey(eyes, r.row_key)
                ribbon = eyes[r.row_key]
                top_edge = ("$(xcoord(v.x)),$(ycoord(v.hi))" for v in ribbon)
                bottom_edge = ("$(xcoord(v.x)),$(ycoord(v.lo))" for v in Iterators.reverse(ribbon))
                points = join(Iterators.flatten((top_edge, bottom_edge)), " ")
                colour = _covariance_plot_sign_colour(r.sign)
                centre = xcoord(r.estimate)
                println(io, """<polygon class="covariance-eye" points="$points" fill="$colour" fill-opacity="0.14" stroke="$colour" stroke-width="0.7"/>
                  <line x1="$centre" x2="$centre" y1="$(y-6)" y2="$(y+6)" stroke="$colour" stroke-width="1.1"/>""")
            end
            if r.draw_interval
                println(io, """<line class="covariance-interval" x1="$(xcoord(r.lower))" x2="$(xcoord(r.upper))" y1="$y" y2="$y" stroke="#6B6B6B" stroke-width="2" stroke-linecap="round"/>""")
            end
            if isfinite(r.estimate)
                colour = _covariance_plot_sign_colour(r.sign)
                fill = r.has_uncertainty_display && !is_eye ? colour : "white"
                stroke = r.has_uncertainty_display ? (is_eye ? colour : "#2B2B2B") : "#6B6B6B"
                println(io, """<circle class="covariance-point" cx="$(xcoord(r.estimate))" cy="$y" r="4.1" fill="$fill" stroke="$stroke" stroke-width="1.4"/>""")
            end
        end
        for tick in range(lo, hi; length=5)
            println(io, """<text x="$(xcoord(tick))" y="$(bottom+17)" text-anchor="middle">$(Printf.@sprintf("%.3g", tick))</text>""")
        end
        println(io, "</g>")
        top = bottom + 54
    end
    caption = get(meta, :caption, nothing)
    if caption === nothing && meta.interval_status != "provided"
        caption = "Gray open points have no displayed interval."
    end
    _covariance_svg_end(io, caption, height)
end

function _covariance_svg_matrix_label(io, row, x, y)
    isempty(row.label) && return
    colour = row.label_colour in ("white", "light") ? "white" : "#2B2B2B"
    labels = split(row.label, '\n')
    for (index, label) in enumerate(labels)
        offset = 13 * (index - (length(labels) + 1) / 2)
        println(io, """<text class="covariance-cell-label" x="$x" y="$(y+offset)" fill="$colour" text-anchor="middle" dominant-baseline="middle">$(_xml_label(label))</text>""")
    end
end

function _covariance_svg_ellipse(io, row, x, y, tile, colour)
    rho = clamp(row.estimate, -1.0, 1.0)
    major, minor = 0.45tile * sqrt(1 + abs(rho)), 0.45tile * sqrt(1 - abs(rho))
    sine, cosine = sincos(rho >= 0 ? π / 4 : -π / 4)
    points = map(range(0, 2π; length=80)) do angle
        b, a = sincos(angle)
        px = x + major * a * cosine - minor * b * sine
        py = y - major * a * sine - minor * b * cosine
        "$px,$py"
    end
    println(io, """<polygon class="covariance-ellipse" points="$(join(points, " "))" fill="$colour" stroke="$(row.cell_border)" stroke-width="1.3"/>""")
end

function _covariance_svg_matrix(io, figure)
    data, meta = figure
    levels = meta.trait_levels
    sigma_heatmap = meta.type == "sigma_heatmap"
    xlevels = sigma_heatmap ? filter(in(Set(r.trait_x for r in data)), levels) : levels
    ylevels = sigma_heatmap ? filter(in(Set(r.trait_y for r in data)), levels) : levels
    xindices = Dict(label => i for (i, label) in enumerate(xlevels))
    yindices = Dict(label => i for (i, label) in enumerate(ylevels))
    tile = clamp(420 ÷ max(length(xlevels), length(ylevels)), 32, 78)
    left = max(92, 8 * maximum(textwidth, levels) + 18)
    panel_height = length(ylevels) * tile + max(88, 45 + 7 * maximum(textwidth, levels))
    width = max(450, left + length(xlevels) * tile + 32)
    height = 175 + panel_height * length(meta.level)
    ellipse = meta.type == "correlations_ellipse"
    fill_limit = last(get(meta, :fill_limits, (-1., 1.)))
    _covariance_svg_start(io, meta, width, height)
    for (panel, level) in enumerate(meta.level)
        top = 99 + (panel - 1) * panel_height
        bottom = top + length(ylevels) * tile
        xzero, yzero = left - tile / 2, bottom + tile / 2
        println(io, """<g class="covariance-panel" data-panel="$panel" data-zero-x="$xzero" data-zero-y="$yzero" data-x-scale="$tile" data-y-scale="$tile">
          <text x="22" y="$(top-13)" font-weight="bold">$(_xml_label(level))</text>""")
        for r in data
            r.facet == level || continue
            i, j = yindices[r.trait_y], xindices[r.trait_x]
            x, y = xzero + j * tile, top + (i - 0.5) * tile
            colour = _rotated_loading_fill(clamp(r.fill_estimate / fill_limit, -1, 1))
            fill = ellipse ? "#FBFBFB" : colour
            border = ellipse ? "#F4F4F4" : get(r, :cell_border, "white")
            println(io, """<rect class="covariance-tile" x="$(x-tile/2)" y="$(y-tile/2)" width="$tile" height="$tile" fill="$fill" stroke="$border"/>""")
            if ellipse && !r.diagonal && isfinite(r.estimate)
                _covariance_svg_ellipse(io, r, x, y, tile, colour)
            end
            meta.label && _covariance_svg_matrix_label(io, r, x, y)
            if ellipse && r.significant && !r.diagonal
                println(io, """<text class="covariance-star" x="$x" y="$(y-tile*.30)" text-anchor="middle" font-weight="bold" font-size="15">*</text>""")
            end
        end
        for (i, label) in enumerate(ylevels)
            y = top + (i - 0.5) * tile
            println(io, """<text x="$(left-10)" y="$y" text-anchor="end" dominant-baseline="middle">$(_xml_label(label))</text>""")
        end
        for (i, label) in enumerate(xlevels)
            x = xzero + tile * i
            println(io, """<text transform="translate($x $(bottom+12)) rotate(38)">$(_xml_label(label))</text>""")
        end
        println(io, "</g>")
    end
    y = height - 67
    legend = get(meta, :fill_name, "Correlation")
    println(io, """<text x="22" y="$y">$legend</text>""")
    start = 118
    for (i, fraction) in enumerate(range(-1, 1; length=40))
        println(io, """<rect x="$(start+6(i-1))" y="$(y-10)" width="6.2" height="12" fill="$(_rotated_loading_fill(fraction))"/>""")
    end
    for (x, label) in zip((start, start+120, start+240), (-fill_limit, 0, fill_limit))
        println(io, """<text x="$x" y="$(y+17)" text-anchor="middle">$(Printf.@sprintf("%.3g", label))</text>""")
    end
    caption = meta.caption
    if caption === nothing && ellipse && meta.interval_status != "none"
        caption = "An asterisk marks a supplied interval that excludes zero."
    end
    _covariance_svg_end(io, caption, height)
end

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_CovariancePlot)
    return hasproperty(figure.meta, :trait_levels) ? _covariance_svg_matrix(io, figure) :
                                                   _covariance_svg_forest(io, figure)
end
