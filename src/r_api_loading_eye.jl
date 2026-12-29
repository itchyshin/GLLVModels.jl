struct _LoadingConfidenceEye{D,M}
    data::D
    meta::M
end

function _loading_eye_range(value, name)
    value === nothing && return nothing
    value isa Union{Tuple,AbstractVector} && length(value) == 2 &&
        all(v -> v isa Real && !(v isa Bool) && isfinite(Float64(v)), value) &&
        value[1] < value[2] || throw(ArgumentError("$name must be two increasing finite numbers."))
    return (Float64(value[1]), Float64(value[2]))
end

function _loading_eye_coordinates(row, x, draw_lenses)
    if !draw_lenses || !all(isfinite, (row.estimate, row.lower, row.upper)) ||
       row.upper - row.lower < 10eps(Float64)
        return (; x=Float64[], y=Float64[])
    end
    scale = row.se > 0 ? row.se : (row.upper - row.lower) / (2 * 1.96)
    heights = collect(range(row.lower, row.upper; length=60))
    halfwidth = 0.35 .* exp.(-0.5 .* ((heights .- row.estimate) ./ scale).^2)
    return (; x=[x .- halfwidth; x .+ reverse(halfwidth)], y=[heights; reverse(heights)])
end

"""
    plot_loadings_confidence_eye(fit; level=:unit, method=:wald, conf_level=0.95,
                                 null_region=nothing, sort_by=:response_order,
                                 ylim=nothing, loading_scale=nothing)

Draw loading estimates and confidence intervals from an ordinary confirmatory
Gaussian formula fit or a table from [`loading_ci`](@ref). Each latent axis has
its own panel. A hollow circle marks the estimate. A lens spans the available
finite interval and uses the supplied standard error for its width. When
the standard error is missing, its width comes from the interval itself.
Zero-width intervals appear as points. On the standardized scale, a pinned
raw loading can still have uncertainty from its fitted denominator.

`null_region=(lo, hi)` adds a shaded band and colors the estimates by whether
their intervals overlap it. The R spelling `sort_by=:trait_order` is an alias
for `sort_by=:response_order`. Use `sort_by=:magnitude` to order by absolute
loading. `ylim` controls the displayed range while retaining the interval data.
Save the figure with `show(io, MIME"image/svg+xml"(), figure)`.
"""
function plot_loadings_confidence_eye(fit; level=:unit, method=:wald, conf_level=0.95,
                                     null_region=nothing, sort_by=:response_order,
                                     ylim=nothing, loading_scale=nothing)
    name = "plot_loadings_confidence_eye"
    sort_by = _plot_choice(name, :sort_by, sort_by, (:response_order, :trait_order, :magnitude))
    null_region = _loading_eye_range(null_region, :null_region)
    ylim = _loading_eye_range(ylim, :ylim)
    fitted = fit isa WideGaussianFit
    if fitted
        table = loading_ci(fit; level, method, conf_level, loading_scale)
    else
        Tables.istable(fit) || throw(ArgumentError("$name requires a fitted model or a loading interval table."))
        table = Tables.columntable(fit)
    end
    numeric = (:estimate, :se, :lower, :upper)
    required = (:trait, :axis, numeric..., :pinned, :loading_scale)
    rows = _plot_input_rows(table, required, name, numeric)
    isempty(rows) && throw(ArgumentError("$name: no loading intervals to plot."))
    scales = unique(string(r.loading_scale) for r in rows if !ismissing(r.loading_scale))
    length(scales) == 1 && only(scales) in ("raw", "standardized") ||
        throw(ArgumentError("Loading intervals must carry one unambiguous loading scale."))
    scale = only(scales)
    loading_scale === nothing || string(loading_scale) == scale ||
        throw(ArgumentError("loading_scale must match the scale recorded in the table."))
    all(r -> r.pinned isa Bool && !ismissing(r.axis) && !ismissing(r.trait), rows) ||
        throw(ArgumentError("Every loading must have a response, axis and Boolean pinned flag."))
    if null_region !== nothing && !hasproperty(table, :unreliable)
        # Reuse the interval flag, including its three-valued handling of missing bounds.
        flags = flag_unreliable_loadings(table; null_region).unreliable
        rows = [merge(row, (; unreliable)) for (row, unreliable) in zip(rows, flags)]
    end
    observed_axes = unique(string(row.axis) for row in rows)
    axes = filter(in(observed_axes), string.(StatsModels.levels(table.axis)))
    magnitudes(row) = isnan(row.estimate) ? Inf : -abs(row.estimate)
    responses = if sort_by === :magnitude
        order = sort(rows; by=r -> (findfirst(==(string(r.axis)), axes), magnitudes(r)))
        rows = order
        unique(string(r.trait) for r in sort(order; by=magnitudes))
    elseif fitted
        unique(string.(table.trait))
    else
        string.(StatsModels.levels(table.trait))
    end
    draw_lenses = any(r -> !r.pinned && isfinite(r.lower) && isfinite(r.upper), rows)
    data = map(rows) do row
        axis = string(row.axis)
        response = string(row.trait)
        x = findfirst(==(response), responses)
        panel = findfirst(==(axis), axes)
        flag = get(row, :unreliable, missing)
        label = row.pinned ? "Pinned" : flag === true ? "CI overlaps null" :
                flag === false ? "CI excludes null" : "Estimated"
        colour = row.pinned ? "#808080" : flag === true ? "#d6604d" :
                 flag === false ? "#1b7837" : "#377eb8"
        merge(row, (; x, panel, response, lens=_loading_eye_coordinates(row, x, draw_lenses), label, colour))
    end
    limits = if ylim === nothing
        yvalues = [0.0]
        null_region === nothing || append!(yvalues, null_region)
        for row in data
            isfinite(row.estimate) && push!(yvalues, row.estimate)
            isempty(row.lens.y) || append!(yvalues, (row.lower, row.upper))
        end
        lo, hi = extrema(yvalues)
        pad = hi > lo ? 0.05 * (hi - lo) : 1.0
        (lo - pad, hi + pad)
    else
        ylim
    end
    meta = (; axes, responses, scale, null_region, limits,
             level=fitted ? Float64(conf_level) : nothing,
             show_eyes=any(r -> !isempty(r.lens.x), data))
    return _LoadingConfidenceEye(data, meta)
end

Base.show(io::IO, ::_LoadingConfidenceEye) = print(io, "Loading confidence eyes (SVG)")

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_LoadingConfidenceEye)
    meta = figure.meta
    dx = max(48, 8maximum(length, meta.responses) + 10)
    width = max(420, 56 + length(meta.responses) * dx)
    panel_height = 261
    legend = unique((r.label, r.colour) for r in figure.data)
    band_rows = meta.null_region === nothing ? 0 : 1
    height = 75 + panel_height * length(meta.axes) + 18(length(legend) + band_rows)
    lo, hi = meta.limits
    title = uppercasefirst(meta.scale) * " loading estimates with confidence eyes"
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title">
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="12" fill="#28323a">
      <text x="17" y="24" font-weight="bold" font-size="16">$title</text>""")
    interval = meta.level === nothing ? "confidence interval" :
               @sprintf("%.3g%% confidence interval", 100meta.level)
    guide = meta.show_eyes ? "Lens: $interval. Hollow point: estimate." :
                             "Hollow points show estimates. No nonzero-width intervals are available."
    println(io, """<text x="17" y="43">$guide</text>""")
    left = 55
    right = left + dx * length(meta.responses)
    x(value) = left + dx * (value - 0.5)
    for (panel, axis) in enumerate(meta.axes)
        top = 70 + panel_height * (panel - 1)
        bottom = top + 188
        y(value) = top + (bottom - top) * ((hi - value) / (hi - lo))
        println(io, """<g class="eye-panel" data-panel="$panel">
          <text class="axis-title" x="$left" y="$(top-9)" font-weight="bold">$(_xml_label(axis))</text>
          <svg class="eye-viewport" x="$left" y="$top" width="$(right-left)" height="$(bottom-top)"
            viewBox="$left $top $(right-left) $(bottom-top)" overflow="hidden">""")
        if meta.null_region !== nothing
            a, b = meta.null_region
            println(io, """<rect class="null-band" x="$left" y="$(y(b))" width="$(right-left)"
              height="$(y(a)-y(b))" fill="#dfdfdf" fill-opacity="0.55"/>""")
        end
        println(io, """<line class="zero-line" x1="$left" x2="$right" y1="$(y(0))" y2="$(y(0))" stroke="#666"/>""")
        for row in figure.data
            row.panel == panel || continue
            if !isempty(row.lens.x)
                vertices = join(("$(x(u)),$(y(v))" for (u, v) in zip(row.lens.x, row.lens.y)), " ")
                println(io, """<polygon class="confidence-lens" data-response-index="$(row.x)"
                  points="$vertices" fill="$(row.colour)" fill-opacity="0.35" stroke="$(row.colour)" stroke-width="1"/>""")
            end
            isfinite(row.estimate) || continue
            println(io, """<circle class="loading-estimate" data-response-index="$(row.x)"
              cx="$(x(row.x))" cy="$(y(row.estimate))" r="3.6" fill="white" stroke="$(row.colour)" stroke-width="1.7"/>""")
        end
        println(io, "</svg>")
        for value in _ordination_ticks(lo, hi)
            println(io, """<text class="loading-y-tick" x="$(left-7)" y="$(y(value)+4)"
              text-anchor="end">$(@sprintf("%.3g", value))</text>""")
        end
        for (i, response) in enumerate(meta.responses)
            any(r -> r.panel == panel && r.x == i, figure.data) || continue
            println(io, """<text class="response-tick" x="$(x(i))" y="$(bottom+18)"
              text-anchor="middle">$(_xml_label(response))</text>""")
        end
        println(io, "</g>")
    end
    legend_top = 60 + panel_height * length(meta.axes)
    for (i, (label, colour)) in enumerate(legend)
        y = legend_top + 18i
        println(io, """<circle cx="22" cy="$(y-4)" r="3.6" fill="white" stroke="$colour" stroke-width="1.7"/>
          <text x="34" y="$y">$label</text>""")
    end
    if meta.null_region !== nothing
        a, b = meta.null_region
        y = legend_top + 18(length(legend) + 1)
        label = @sprintf("Null region [%.3g, %.3g]", a, b)
        println(io, """<rect x="17" y="$(y-11)" width="10" height="8" fill="#dfdfdf" stroke="#888"/>
          <text x="34" y="$y">$label</text>""")
    end
    println(io, "</g></svg>")
end
