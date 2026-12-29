_fit_plot_tiers(::WideGaussianFit) = ("unit",)
_fit_plot_tiers(::_FormulaTwoLevelFit) = ("unit", "unit_obs")
_fit_plot_response_names(fit::WideGaussianFit) = fit.traits
_fit_plot_response_names(fit::_FormulaTwoLevelFit) = fit.response_names
_fit_plot_raw_loadings(fit::WideGaussianFit, tier) =
    tier == "unit" ? _loadings(fit.fit) : nothing
_fit_plot_raw_loadings(fit::_FormulaTwoLevelFit, tier) =
    getLoadings(fit; level=tier, format=:native)

function _fit_plot_loading_tiers(fit, level)
    if ismissing(level) || level === nothing
        return _fit_plot_tiers(fit)
    end
    values = level isa Union{Tuple,AbstractVector} ? level : (level,)
    tiers = unique(_sigma_tier.(values))
    all(t -> t in ("unit", "unit_obs"), tiers) ||
        throw(ArgumentError("Use level=:unit or :unit_obs for loadings."))
    length(tiers) == 2 && return _fit_plot_tiers(fit)
    length(tiers) == 1 || throw(ArgumentError("Choose a fitted loading tier."))
    return tiers
end

_fit_plot_loading_pins(fit::_FormulaTwoLevelFit, tier, L) = falses(size(L))
function _fit_plot_loading_pins(fit::WideGaussianFit, tier, L)
    pins = fit.fit isa GllvmFit ? get(fit.fit.pars, :lambda_constraint, nothing) : nothing
    pins === nothing && return falses(size(L))
    return map(v -> !ismissing(v) && isfinite(v), pins)
end

function _fit_plot_loadings(fit, level)
    labels = _fit_plot_response_names(fit)
    rows = NamedTuple[]
    for tier in _fit_plot_loading_tiers(fit, level)
        L = _fit_plot_raw_loadings(fit, tier)
        L === nothing && continue
        pins = _fit_plot_loading_pins(fit, tier, L)
        for j in axes(L, 2), i in axes(L, 1)
            v = L[i,j]
            push!(rows, (; level=tier, trait=labels[i], axis="LV$j", loading=v,
                         abs_loading=abs(v), axis_share=missing, rotation="none",
                         order_axes=false, sign_anchor="none", anchor_trait=missing,
                         loading_scale="raw", pinned=pins[i,j]))
        end
    end
    isempty(rows) && throw(ArgumentError("No latent loadings to plot at the requested level."))
    tiles = plot_rotated_loadings(rows; sort=:response, show_values=length(rows) <= 60)
    bound = maximum(row.abs_loading for row in rows)
    data = map(tiles.data) do row
        text_colour = isfinite(row.loading) && abs(row.loading) >= (bound == 0 ? 0.65 : 0.65bound) ?
            "white" : "#2B2B2B"
        merge(row, (; factor=row.axis, level="Level " * row.level, text_colour, label_colour=text_colour))
    end
    meta = merge(tiles.meta, (; type="loadings", source="getLoadings",
        panels=["Level " * tier for tier in tiles.meta.level],
        caption="Raw fitted loadings. Use covariance for rotation-invariant comparisons."))
    return _RotatedLoadingPlot(data, meta)
end

function _fit_ordination_rotation(fit::WideGaussianFit, tier, method, ordered, anchoring, anchors)
    return rotate_loadings(fit; level=tier, method, order_axes=ordered,
                           sign_anchor=anchoring, anchor_traits=anchors)
end

function _fit_ordination_rotation(fit::_FormulaTwoLevelFit, tier, method, ordered, anchoring, anchors)
    ord = _replicated_ordination(fit, tier, :native, :total, nothing, nothing)
    labels = fit.response_names
    rank = size(ord.Λ,2)
    rank > 0 || throw(ArgumentError("No fitted latent axes at the requested level."))
    indices = if anchors === nothing
        nothing
    else
        anchors isa AbstractVector && length(anchors) <= rank ||
            throw(ArgumentError("anchor_traits must contain at most one response label per axis."))
        names = Vector{Union{Int,Missing}}(missing,rank)
        for (j, anchor) in pairs(anchors)
            ismissing(anchor) && continue
            at = findfirst(==(anchor),labels)
            at === nothing && throw(ArgumentError("Unknown response name in anchor_traits: $(repr(anchor))."))
            names[j] = at
        end
        names
    end
    rotated = _rotate_loading_axes(ord.Λ, ord.score; method,
        order_axes=method !== :none && ordered,
        sign_anchor=method === :none ? :none : anchoring, anchor_traits=indices)
    resolved = rotated.anchor_traits === nothing ? fill(missing,rank) : labels[rotated.anchor_traits]
    scores = _GaussianNamedMatrix(rotated.scores,copy(ord.row_id),ord.axes_names)
    return merge(rotated,(; scores, anchor_traits=resolved))
end

function _fit_ordination_axes(axes, rank)
    rank == 1 && return [1]
    values = axes isa Union{Tuple,AbstractVector} ? collect(axes) : []
    rank == 3 && values == [1,2] && return [1,2,3]
    length(values) in (2,3) && allunique(values) &&
        all(a -> a isa Real && !(a isa Bool) && isinteger(a) && 1 <= a <= rank, values) ||
        throw(ArgumentError("Use two or three distinct latent-axis indices in the fitted rank."))
    return Int.(values)
end

struct _FitOrdinationPlot{D,M}
    data::D
    meta::M
end

function _fit_ordination_labels(rows, span)
    x, y = [r.x for r in rows], [r.y for r in rows]
    span = span > 0 ? span : 1.0
    pad = 0.045span
    radius = hypot.(x,y)
    ux = [r > 0 ? u/r : 0.0 for (u,r) in zip(x,radius)]
    uy = [r > 0 ? v/r : 1.0 for (v,r) in zip(y,radius)]
    lx, ly = x .+ pad .* ux, y .+ pad .* uy
    bins = round.(Int, atan.(uy,ux) ./ (π/8))
    for bin in unique(bins)
        ids = sort!(findall(==(bin),bins); by=i -> radius[i], rev=true)
        mid = (length(ids)+1)/2
        for (j,i) in enumerate(ids)
            offset = (j-mid)*pad*1.4
            lx[i] -= offset*uy[i]
            ly[i] += offset*ux[i]
        end
    end
    for _ in 1:3, i in eachindex(rows), j in (i+1):length(rows)
        dx, dy = abs(lx[i]-lx[j]), abs(ly[i]-ly[j])
        dx < 0.24span && dy < 0.16span || continue
        move = 0.5*(0.16span-dy) + 0.015span
        direction = ly[i] <= ly[j] ? -1 : 1
        ly[i] += direction*move
        ly[j] -= direction*move
    end
    align(u) = u > 0.2 ? 0.0 : u < -0.2 ? 1.0 : 0.5
    return [merge(row,(;label_x=lx[i],label_y=ly[i],label_hjust=align(ux[i]),
                         label_vjust=align(uy[i]))) for (i,row) in pairs(rows)]
end

function _fit_plot_ordination(fit, level, axes; rotation, order_axes, sign_anchor,
                              anchor_traits, standardize_loadings)
    tier = ismissing(level) ? "unit" : _sigma_tier(level)
    tier in _fit_plot_tiers(fit) || throw(ArgumentError("Select one fitted ordination tier."))
    method = Symbol(_sigma_choice(rotation,"rotation",("varimax","none","promax")))
    anchoring = Symbol(_sigma_choice(sign_anchor,"sign_anchor",("auto","none")))
    ordered = _plot_flag("plot",:order_axes,order_axes)
    standardize = _plot_flag("plot",:standardize_loadings,standardize_loadings)
    ord = _fit_ordination_rotation(fit,tier,method,ordered,anchoring,anchor_traits)
    L, S = Matrix(ord.Lambda), Matrix(ord.scores)
    if standardize
        scales = sqrt.(diag(_fit_plot_covariance(fit,tier).Sigma))
        all(x -> isfinite(x) && x > 0, scales) ||
            throw(ArgumentError("Standardized ordination loadings need positive total variances."))
        L ./= scales
    end
    names = _fit_plot_response_names(fit)
    ids = ord.scores.rownames
    selected = _fit_ordination_axes(axes,size(L,2))
    scale_name = standardize ? "standardized" : "raw"
    metadata = (; method=string(method), order_axes=method !== :none && ordered,
                sign_anchor=method === :none ? "none" : string(anchoring),
                axis_variance=ord.axis_variance, axis_order=ord.axis_order, axis_sign=ord.axis_sign,
                anchor_traits=ord.anchor_traits, loading_scale=scale_name)
    status = method === :none ? "rotation_ambiguous_loadings" :
        string(method, ordered ? "_ordered" : "_raw_order",
               anchoring === :auto ? "_sign_anchored" : "_unanchored")
    if length(selected) == 1
        scores = [(; row_id=ids[i], x=S[i,1], y=0.0, pair="LV1") for i in eachindex(ids)]
        loads = [(; trait=names[i], loading=L[i,1], x=L[i,1],
                    y=iszero(L[i,1]) ? 0.3 : 0.5sign(L[i,1]),
                    display_scale=1.0,pair="LV1") for i in eachindex(names)]
        panels = [("LV1","")]
    else
        span = maximum(abs,S[:,selected]; init=0.0)
        span = isfinite(span) && span > 0 ? span : 1.0
        scale = 0.7span / max(maximum(abs,L[:,selected]),1e-9)
        label_span = maximum(abs,L[:,selected]) * scale
        panels = Tuple{String,String}[]
        scores, loads = NamedTuple[], NamedTuple[]
        for (k,a) in pairs(selected), b in selected[(k+1):end]
            xaxis, yaxis = "LV$a", "LV$b"
            pair = "$xaxis vs $yaxis"
            push!(panels,(xaxis,yaxis))
            append!(scores, [(; row_id=ids[i], x=S[i,a], y=S[i,b], axis_x=xaxis,
                               axis_y=yaxis, pair) for i in eachindex(ids)])
            rows = [(; trait=names[i], loading_x=L[i,a], loading_y=L[i,b],
                      x=scale*L[i,a], y=scale*L[i,b], display_scale=scale,
                      axis_x=xaxis, axis_y=yaxis, pair) for i in eachindex(names)]
            append!(loads,_fit_ordination_labels(rows,label_span))
        end
    end
    meta = (; type="ordination", source=method === :none ? "extract_ordination" : "rotate_loadings",
            level=[tier], rotation_status=status, interval_status="none", panels,
            loading_scale=scale_name)
    return _FitOrdinationPlot((;scores,loadings=loads,rotation=metadata),meta)
end

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_FitOrdinationPlot)
    one_axis = length(figure.meta.panels) == 1 && isempty(last(only(figure.meta.panels)))
    span = maximum((max(abs(r.x), abs(r.y)) for r in figure.data.scores); init=1.0)
    limits = maximum((one_axis ? abs(r.x) : max(abs(r.label_x),abs(r.label_y))
                      for r in figure.data.loadings); init=span)
    side = length(figure.meta.panels) == 1 ? 400 : 306
    width, top = length(figure.meta.panels)*(side+72)+32, 54
    height = top + side + 105
    title = "Level $(only(figure.meta.level)): " *
        (one_axis ? "1D ordination" : length(figure.meta.panels) == 1 ? "ordination biplot" : "ordination pair grid")
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title"><title>$title</title>
      <rect width="$width" height="$height" fill="white"/>
      <defs><marker id="fit-ordination-arrowhead" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
        <path d="M0 0 L6 3 L0 6 Z" fill="#D55E00"/></marker></defs>
      <g font-family="sans-serif" font-size="13" fill="#2B2B2B">
      <text x="18" y="27" font-size="19" font-weight="bold">$title</text>""")
    for (panel,(ax,ay)) in pairs(figure.meta.panels)
        left = 56 + (panel-1)*(side+72)
        scale = 0.42side/limits
        x(v) = left + side/2 + scale*v
        y(v) = top + side/2 - (one_axis ? 0.6side : scale)*v
        pair = one_axis ? ax : "$ax vs $ay"
        println(io, """<g class="ordination-panel" data-panel="$panel">
          <rect x="$left" y="$top" width="$side" height="$side" fill="none" stroke="#C2C2C2"/>
          <path d="M $left $(y(0)) h $side" stroke="#B0B0B0" stroke-dasharray="4 4"/>""")
        if !one_axis
            println(io, """<path d="M $(x(0)) $top v $side" stroke="#B0B0B0" stroke-dasharray="4 4"/>""")
        end
        for s in figure.data.scores
            s.pair == pair || continue
            println(io, """<circle class="ordination-score" cx="$(x(s.x))" cy="$(y(s.y))" r="2.6" fill="#666666" fill-opacity=".55"/>""")
        end
        for r in figure.data.loadings
            r.pair == pair || continue
            ox = one_axis ? x(r.x) : x(0)
            arrow = one_axis ? "" : " marker-end=\"url(#fit-ordination-arrowhead)\""
            println(io, """<line class="ordination-loading" x1="$ox" y1="$(y(0))" x2="$(x(r.x))" y2="$(y(r.y))" stroke="#D55E00" stroke-width="1.4"$arrow/>""")
            lx, ly = one_axis ? (r.x, r.y + 0.035) : (r.label_x,r.label_y)
            anchor = one_axis ? "middle" : r.label_hjust == 0 ? "start" : r.label_hjust == 1 ? "end" : "middle"
            println(io, """<text class="ordination-response" x="$(x(lx))" y="$(y(ly))" text-anchor="$anchor" fill="#A54316">$(_xml_label(r.trait))</text>""")
        end
        println(io, """<text class="ordination-axis-x" x="$(x(0))" y="$(top+side+23)" text-anchor="middle">$ax</text>""")
        isempty(ay) || println(io, """<text class="ordination-axis-y" transform="translate($(left-20) $(y(0))) rotate(-90)" text-anchor="middle">$ay</text>""")
        println(io,"</g>")
    end
    caption = one_axis ? "Response positions show $(figure.meta.loading_scale) loadings." :
        "Grey points are latent scores. Arrows show display-scaled $(figure.meta.loading_scale) loadings."
    println(io, """<text class="plot-caption" x="18" y="$(height-15)">$caption</text></g></svg>""")
end
