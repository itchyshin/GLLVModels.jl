struct _RotatedLoadingPlot{D,M}
    data::D
    meta::M
end

# ggplot2's diverging fill interpolates the three sRGB stops in CIE Lab.
const _ROTATED_LOADING_RGB_XYZ = [
    0.4124564 0.3575761 0.1804375
    0.2126729 0.7151522 0.0721750
    0.0193339 0.1191920 0.9503041
]
const _ROTATED_LOADING_WHITE = [0.95047, 1.0, 1.08883]
const _ROTATED_LOADING_XYZ_RGB = inv(_ROTATED_LOADING_RGB_XYZ)

function _rotated_loading_lab(rgb)
    linear = map(x -> x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055)^2.4, rgb ./ 255)
    delta = 6 / 29
    x, y, z = map(v -> v > delta^3 ? cbrt(v) : v / (3delta^2) + 4 / 29,
                  (_ROTATED_LOADING_RGB_XYZ * linear) ./ _ROTATED_LOADING_WHITE)
    return [116y - 16, 500(x - y), 200(y - z)]
end

const _ROTATED_LOADING_STOPS = map(_rotated_loading_lab, ([0,114,178], [247,247,247], [213,94,0]))

function _rotated_loading_fill(fraction)
    isfinite(fraction) || return "#F4F4F4"
    low, mid, high = _ROTATED_LOADING_STOPS
    lab = fraction < 0 ? mid + abs(fraction) * (low - mid) : mid + fraction * (high - mid)
    l, a, b = lab
    y = (l + 16) / 116
    delta = 6 / 29
    xyz = map(v -> v > delta ? v^3 : 3delta^2 * (v - 4 / 29), [y + a / 500, y, y - b / 200])
    rgb = _ROTATED_LOADING_XYZ_RGB * (xyz .* _ROTATED_LOADING_WHITE)
    encode(v) = v <= 0.0031308 ? 12.92v : 1.055v^(1 / 2.4) - 0.055
    bytes = round.(Int, 255 .* clamp.(encode.(rgb), 0, 1))
    return @sprintf("#%02X%02X%02X", bytes[1], bytes[2], bytes[3])
end

"""
    plot_rotated_loadings(x; level=:unit, method=:varimax, order_axes=true,
                          sign_anchor=:auto, anchor_traits=nothing,
                          loading_scale=:standardized, sort=:dominant,
                          show_values=nothing, digits=2, limits=nothing,
                          facet=:level)

Draw a heatmap from a wide Gaussian fit with a unit latent tier or a table
from [`extract_rotated_loadings_table`](@ref). Fits use standardized loadings
by default. A supplied table uses the loading scale already recorded in it.
Use `sort=:response` to keep the supplied response order, or `sort=:abs_loading`
to order responses by their largest absolute loading. The R spelling
`sort=:trait` selects the same response order.

Value labels appear by default when each level has at most 80 tiles.
The SVG figure's `data` field contains the drawn tile coordinates and
`meta` holds the scale and panel labels. Display it in an SVG-capable
viewer or save it with
`open(io -> show(io, MIME"image/svg+xml"(), figure), "loadings.svg", "w")`.
"""
function plot_rotated_loadings(x; level=:unit, method=:varimax, order_axes=true,
                               sign_anchor=:auto, anchor_traits=nothing, loading_scale=:standardized,
                               sort=:dominant, show_values=nothing, digits=2, limits=nothing,
                               facet=:level)
    name = "plot_rotated_loadings"
    method = _plot_choice(name, :method, method, (:varimax, :promax, :none))
    sign_anchor = _plot_choice(name, :sign_anchor, sign_anchor, (:auto, :none))
    loading_scale = _plot_choice(name, :loading_scale, loading_scale, (:standardized, :raw))
    sort = _plot_choice(name, :sort, sort, (:dominant, :abs_loading, :response, :trait))
    sort === :trait && (sort = :response)
    facet = _plot_choice(name, :facet, facet, (:level, :none))
    show_values === nothing || _plot_flag(name, :show_values, show_values)
    digits isa Real && !(digits isa Bool) && isfinite(digits) && 0 <= digits < typemax(Int) ||
        throw(ArgumentError("$name: digits must be a non-negative finite number."))
    format = Printf.Format("%.$(trunc(Int, digits))f")
    if limits !== nothing
        (limits isa Tuple || limits isa AbstractVector) && length(limits) == 2 &&
            all(v -> v isa Real && !(v isa Bool) && isfinite(Float64(v)), limits) &&
            limits[1] < limits[2] || throw(ArgumentError("$name: limits must be two increasing finite numbers."))
    end
    fit = x isa WideGaussianFit
    table = fit ? extract_rotated_loadings_table(x; level, method, order_axes, sign_anchor,
                                                anchor_traits, loading_scale) : x
    columns = (:level, :trait, :axis, :loading, :abs_loading, :axis_share, :rotation,
               :order_axes, :sign_anchor, :anchor_trait, :loading_scale)
    input = _plot_input_rows(table, columns, name, (:loading, :axis_share))
    isempty(input) && throw(ArgumentError("$name: no rotated loading rows to plot."))
    rows = [merge(r, (level=string(r.level), trait=string(r.trait), axis=string(r.axis),
                     abs_loading=abs(r.loading), level_label=_plot_pretty_level(r.level))) for r in input]
    levels = unique(r.level for r in rows)
    axes = unique(r.axis for r in rows)
    responses = unique(r.trait for r in rows)
    if sort !== :response
        dominant = Dict{String,eltype(rows)}()
        for row in rows
            previous = get(dominant, row.trait, row)
            if !haskey(dominant, row.trait) ||
               (!isnan(row.loading) && (isnan(previous.loading) || row.abs_loading > previous.abs_loading))
                dominant[row.trait] = row
            end
        end
        function response_key(response)
            row = dominant[response]
            axis = sort === :dominant ? findfirst(==(row.axis), axes) : 0
            loading = isnan(row.loading) ? Inf : -row.abs_loading
            return (axis, loading, response)
        end
        sort!(responses; by=response_key)
    end
    shares = Dict{String,Float64}()
    if length(levels) == 1
        for row in rows
            isfinite(row.axis_share) && get!(shares, row.axis, row.axis_share)
        end
    end
    xlabels = [haskey(shares, axis) ? @sprintf("%s (%.0f%%)", axis, 100shares[axis]) : axis
               for axis in axes]
    level_counts = Dict{String,Int}()
    for row in rows
        level_counts[row.level_label] = get(level_counts, row.level_label, 0) + 1
    end
    panel_labels = sort!(collect(keys(level_counts)))
    panels = facet === :level && length(panel_labels) > 1 ? panel_labels : [""]
    draw_values = show_values === nothing ? maximum(values(level_counts)) <= 80 : show_values
    bound = maximum((r.abs_loading for r in rows if isfinite(r.loading)); init=0.0)
    lo, hi = limits === nothing ? (iszero(bound) ? (-1.0, 1.0) : (-bound, bound)) : Float64.(limits)
    span = max(abs(lo), abs(hi))
    coords = Dict(response => i for (i, response) in enumerate(reverse(responses)))
    axis_coords = Dict(axis => i for (i, axis) in enumerate(axes))
    data = map(rows) do row
        v = row.loading
        fraction = lo <= v <= hi ? v / span : NaN
        label = isnan(v) ? "NA" : isinf(v) ? (v < 0 ? "-Inf" : "Inf") : Printf.format(format, v)
        text_colour = isfinite(v) && bound > 0 && abs(v) >= 0.62bound ? "white" : "#2B2B2B"
        merge(row, (x=axis_coords[row.axis], y=coords[row.trait], fill=_rotated_loading_fill(fraction),
                    panel=length(panels) == 1 ? 1 : findfirst(==(row.level_label), panels),
                    label, text_colour))
    end
    rotations = unique(string(r.rotation) for r in rows if !ismissing(r.rotation))
    scales = unique(string(r.loading_scale) for r in rows if !ismissing(r.loading_scale))
    anchors = unique(string(r.sign_anchor) for r in rows if !ismissing(r.sign_anchor))
    ordered = any(!ismissing(r.order_axes) for r in rows) &&
              all(r.order_axes === true || r.order_axes == "TRUE" for r in rows if !ismissing(r.order_axes))
    rotation_status = isempty(rotations) || rotations == ["none"] ? "rotation_ambiguous_loadings" :
        string(join(rotations, "_"), ordered ? "_ordered" : "_raw_order",
               anchors == ["auto"] ? "_sign_anchored" : "_unanchored")
    caption = (isempty(scales) ? "Unknown scale" : join(scales, ", ") * " loadings") *
              " · " * (isempty(rotations) ? "unknown rotation" : join(rotations, ", ") * " rotation")
    meta = (; type="rotated_loadings", source=fit ? "extract_rotated_loadings_table" : "data",
            level=levels, interval_status="none", rotation_status, caption, panels, xlabels, ylabels=reverse(responses), limits=(lo,hi),
            show_values=draw_values)
    return _RotatedLoadingPlot(data, meta)
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_RotatedLoadingPlot)
    meta = plot.meta
    nx, ny = length(meta.xlabels), length(meta.ylabels)
    label_width = meta.show_values ? 7maximum(length(row.label) for row in plot.data) + 10 : 0
    dx = max(60, label_width, 8maximum(length, meta.xlabels) + 12)
    dy = 27
    left = max(70, 8maximum(length, meta.ylabels) + 18)
    right = left + nx * dx
    panel_height = ny * dy + 61
    width = max(410, right + 116, 8length(meta.caption) + 32)
    raw_loadings = meta.type == "loadings"
    first_top = raw_loadings || length(meta.panels) != 1 ? 64 : 56
    height = first_top + 7 + panel_height * length(meta.panels)
    title = meta.type == "loadings" ? "Factor loadings" : "Rotated loading matrix"
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title">
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="12" fill="#2B2B2B">
      <text x="16" y="24" font-size="16" font-weight="bold">$title</text>
      <text x="16" y="40">$(_xml_label(meta.caption))</text>""")
    for (p, panel) in enumerate(meta.panels)
        top = first_top + panel_height * (p - 1)
        isempty(panel) || println(io, """<text x="$left" y="$(top-6)" font-weight="bold">$(_xml_label(panel))</text>""")
        println(io, """<g class="loading-panel" data-panel="$p">""")
        for (i, label) in enumerate(meta.ylabels)
            y = top + (ny - i + 0.5) * dy
            println(io, """<text class="response-label" x="$(left-8)" y="$(y+4)" text-anchor="end">$(_xml_label(label))</text>""")
        end
        for (i, label) in enumerate(meta.xlabels)
            x = left + (i - 0.5) * dx
            println(io, """<text class="axis-label" x="$x" y="$(top+ny*dy+17)" text-anchor="middle">$(_xml_label(label))</text>""")
        end
        for row in plot.data
            row.panel == p || continue
            x = left + (row.x - 1) * dx
            y = top + (ny - row.y) * dy
            println(io, """<rect class="loading-tile" x="$x" y="$y" width="$dx" height="$dy"
              fill="$(row.fill)" stroke="white" stroke-width="1"/>""")
            if raw_loadings && row.pinned
                cx = meta.show_values ? x + dx - 8 : x + dx / 2
                cy = meta.show_values ? y + 8 : y + dy / 2
                println(io, """<rect class="fixed-loading-border" x="$x" y="$y" width="$dx" height="$dy" fill="none" stroke="black" stroke-width="1.5"/>
                  <path class="fixed-loading-marker" d="M $(cx-4) $(cy-4) l 8 8 m -8 0 l 8 -8" fill="none" stroke="black"/>""")
            end
            meta.show_values || continue
            outline = row.fill == "#F4F4F4" && row.text_colour == "white" ?
                " stroke=\"#2B2B2B\" stroke-width=\"1.5\" paint-order=\"stroke\"" : ""
            println(io, """<text class="loading-value" x="$(x+dx/2)" y="$(y+dy/2+4)"
              text-anchor="middle" fill="$(row.text_colour)"$outline>$(row.label)</text>""")
        end
        println(io, """<text x="$((left+right)/2)" y="$(top+ny*dy+37)" text-anchor="middle">Latent axis</text></g>""")
    end
    lo, hi = meta.limits
    span = max(abs(lo), abs(hi))
    legend_left = right + 22
    legend_offset = raw_loadings ? 10 : 0
    println(io, """<text x="$legend_left" y="$(47+legend_offset)" font-weight="bold">Loading</text>""")
    for i in 0:63
        fraction = (hi/span) * (1-i/63) + (lo/span) * (i/63)
        println(io, """<rect x="$legend_left" y="$(53+legend_offset+i)" width="12" height="1" fill="$(_rotated_loading_fill(fraction))"/>""")
    end
    for (v, y) in ((hi,60), (lo,118))
        println(io, """<text x="$(legend_left+17)" y="$(y+legend_offset)">$(@sprintf("%.3g", v))</text>""")
    end
    println(io, "</g></svg>")
end
