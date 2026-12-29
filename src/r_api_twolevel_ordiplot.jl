struct _ReplicatedOrdiplot
    points::Matrix{Float64}
    arrows::Matrix{Float64}
    labels::Vector{String}
    ellipses::Vector{Matrix{Float64}}
    xlabel::String
    ylabel::String
    title::String
    two_axes::Bool
end

function _replicated_plot_axes(axes, rank)
    selected = if axes === nothing
        1:min(2, rank)
    elseif axes isa Real
        (axes,)
    elseif axes isa Union{Tuple,AbstractVector}
        axes
    else
        ()
    end
    length(selected) in (1, 2) && allunique(selected) &&
        all(a -> a isa Real && !(a isa Bool) && isinteger(a) && 1 <= a <= rank, selected) ||
        throw(ArgumentError("Use one or two distinct latent-axis indices in the fitted rank."))
    return collect(Int, selected)
end

function _replicated_ellipse_xy(center, covariance, confidence)
    values, vectors = eigen(Symmetric(covariance))
    radius = sqrt.(max.(values, 0) .* quantile(Chisq(2), confidence))
    angles = range(0, 2π; length=72)
    circle = permutedims(hcat(cos.(angles), sin.(angles)))
    return permutedims(center .+ vectors * (radius .* circle))
end

"""
    ordiplot(fit::_FormulaTwoLevelFit; level=:unit, axes=nothing, biplot=true,
             rotate=:none, ellipse=false, ellipse_level=0.95,
             level_order=nothing, loading_signs=nothing, xlab=nothing,
             ylab=nothing, main=nothing)

Draw the fitted latent scores of a replicated Gaussian formula fit as an
SVG figure. Choose the unit or observation-record tier with `level`. The
default displays the first two axes, or the only axis in a rank-one fit.
Show response loadings with `biplot=true`. Use `ellipse=true` on two
unrotated axes for score covariance ellipses, including fitted-parameter
uncertainty. Scores without available covariance keep their points.

Display the figure in a notebook or save it with
`open(io -> show(io, MIME"image/svg+xml"(), figure), "ordination.svg", "w")`.
See [the paired ordination example](@ref replicated-gaussian-ordiplot).
"""
function ordiplot(fit::_FormulaTwoLevelFit; level=:unit, axes=nothing,
                  biplot::Bool=true, rotate=:none, ellipse::Bool=false,
                  ellipse_level::Real=0.95, level_order=nothing,
                  loading_signs=nothing, xlab=nothing, ylab=nothing, main=nothing)
    method = _sigma_choice(rotate, "rotate", ("none", "varimax", "promax"))
    ellipse && method != "none" &&
        throw(ArgumentError("Use rotate = :none for score covariance ellipses."))
    ord = _replicated_ordination(fit, level, :native, :total, level_order, loading_signs)
    selected = _replicated_plot_axes(axes, size(ord.score, 2))
    two_axes = length(selected) == 2
    ellipse && !two_axes && throw(ArgumentError("Score covariance ellipses require two axes."))
    ellipse && !(0 < ellipse_level < 1) &&
        throw(ArgumentError("ellipse_level must be between zero and one."))

    result = _replicated_rotation(ord, method)
    project(M) = hcat(M[:, first(selected)], two_axes ? M[:, last(selected)] : zeros(size(M, 1)))
    points = project(result.scores)
    arrows = zeros(0, 2)
    labels = String[]
    if biplot
        arrows = project(result.Lambda)
        arrows .*= 0.7 * maximum(abs, points) / max(maximum(abs, arrows), 1e-9)
        labels = copy(fit.response_names)
    end

    ellipses = Matrix{Float64}[]
    if ellipse
        cov = _replicated_score_covariance(fit, ord)
        for (i, index) in enumerate(ord.order)
            block = cov[selected, selected, index]
            all(isfinite, block) || continue
            push!(ellipses, _replicated_ellipse_xy(points[i, :], block, ellipse_level))
        end
    end
    xlabel = string(something(xlab, "LV$(first(selected))"))
    ylabel = string(something(ylab, two_axes ? "LV$(last(selected))" : ""))
    return _ReplicatedOrdiplot(points, arrows, labels, ellipses, xlabel, ylabel,
                              string(something(main, "")), two_axes)
end

function _ordination_ticks(lo, hi)
    raw_step = (hi - lo) / 5
    power = 10.0^floor(log10(raw_step))
    ratio = raw_step / power
    step = (ratio <= 1 ? 1 : ratio <= 2 ? 2 : ratio <= 5 ? 5 : 10) * power
    return step .* (ceil(Int, lo / step):floor(Int, hi / step))
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_ReplicatedOrdiplot)
    width, height = 660, 620
    left, right, top, bottom = 78, 624, 54, 542
    xcenter, ycenter = (left + right) / 2, (top + bottom) / 2
    xmin, xmax = extrema(view(plot.points, :, 1))
    ymin, ymax = extrema(view(plot.points, :, 2))
    xmin, xmax = min(xmin, 0.0), max(xmax, 0.0)
    ymin, ymax = min(ymin, 0.0), max(ymax, 0.0)
    for layer in Iterators.flatten(((plot.arrows .* 1.1,), plot.ellipses))
        isempty(layer) && continue
        xmin, xmax = min(xmin, minimum(view(layer, :, 1))), max(xmax, maximum(view(layer, :, 1)))
        ymin, ymax = min(ymin, minimum(view(layer, :, 2))), max(ymax, maximum(view(layer, :, 2)))
    end
    xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
    xspan = xmin == xmax ? 2.0 : xmax - xmin
    yspan = ymin == ymax ? xspan : ymax - ymin
    xscale = 0.82 * (right - left) / xspan
    yscale = 0.82 * (bottom - top) / yspan
    plot.two_axes && (xscale = yscale = min(xscale, yscale))
    x(u) = xcenter + xscale * (u - xmid)
    y(v) = ycenter - yscale * (v - ymid)
    title = _xml_label(plot.title)
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" role="img">
      <title>$(isempty(title) ? "Replicated Gaussian ordination" : title)</title>
      <rect width="$width" height="$height" fill="white"/>
      <rect x="$left" y="$top" width="$(right-left)" height="$(bottom-top)" fill="#f8fafb" stroke="#617381"/>
      <path d="M $left $(y(0)) H $right M $(x(0)) $top V $bottom" fill="none"
            stroke="#9aa6b0" stroke-dasharray="4 4"/>""")
    for vertices in plot.ellipses
        xy = join(("$(round(x(u); digits=3)),$(round(y(v); digits=3))"
                   for (u, v) in eachrow(vertices)), " ")
        println(io, """<polyline class="score-ellipse" points="$xy" fill="none" stroke="#607f95" stroke-opacity=".42"/>""")
    end
    for (u, v) in eachrow(plot.points)
        println(io, """<circle class="score-point" cx="$(x(u))" cy="$(y(v))" r="2.5" fill="#233c53"/>""")
    end
    x0, y0 = x(0), y(0)
    for ((u, v), label) in zip(eachrow(plot.arrows), plot.labels)
        ax, ay = x(u), y(v)
        dx, dy = ax - x0, ay - y0
        length_px = hypot(dx, dy)
        println(io, """<line class="loading-arrow" x1="$x0" y1="$y0" x2="$ax" y2="$ay" stroke="#a44038"/>""")
        if length_px > 0
            head = min(8, length_px / 2)
            ex, ey = dx / length_px, dy / length_px
            bx, by = ax - head * ex, ay - head * ey
            wing = 0.42 * head
            println(io, """<polygon points="$ax,$ay $(bx-wing*ey),$(by+wing*ex) $(bx+wing*ey),$(by-wing*ex)" fill="#a44038"/>""")
        end
        println(io, """<text class="loading-label" x="$(x(1.1u))" y="$(y(1.1v))" fill="#8b352c" font-family="sans-serif" font-size="13" text-anchor="middle">$(_xml_label(label))</text>""")
    end
    for tick in _ordination_ticks(xmid + (left - xcenter) / xscale, xmid + (right - xcenter) / xscale)
        xt = x(tick)
        println(io, """<path d="M $xt $bottom v 5" stroke="#617381"/>
          <text class="x-tick" x="$xt" y="$(bottom+20)" fill="#20313c" font-family="sans-serif" font-size="12" text-anchor="middle">$(round(tick; sigdigits=4))</text>""")
    end
    if plot.two_axes
        for tick in _ordination_ticks(ymid + (ycenter - bottom) / yscale, ymid + (ycenter - top) / yscale)
            yt = y(tick)
            println(io, """<path d="M $left $yt h -5" stroke="#617381"/>
              <text class="y-tick" x="$(left-9)" y="$(yt+4)" fill="#20313c" font-family="sans-serif" font-size="12" text-anchor="end">$(round(tick; sigdigits=4))</text>""")
        end
    end
    println(io, """<g fill="#20313c" font-family="sans-serif" font-size="14" text-anchor="middle">
      <text x="$xcenter" y="32" font-size="17">$title</text>
      <text x="$xcenter" y="589">$(_xml_label(plot.xlabel))</text>
      <text transform="translate(24 $ycenter) rotate(-90)">$(_xml_label(plot.ylabel))</text>
      </g></svg>""")
end
