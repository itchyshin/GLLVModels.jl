const _FitWideVariance = Union{WideGaussianFit{GllvmFit},WideGaussianFit{GaussianPerVarFit}}

function _fit_wide_variance(fit::_FitWideVariance)
    shared = vec(sum(abs2, _loadings(fit.fit); dims=2))
    if fit.fit isa GaussianPerVarFit
        unique = fit.fit.ψ²
        residual = fill(abs2(fit.fit.fixed_residual_sd), length(shared))
    else
        unique = zeros(length(shared))
        residual = fill(abs2(fit.fit.pars.σ_eps), length(shared))
    end
    return (; shared_unit=shared, unique_unit=unique, residual)
end

"""
    extract_proportions(fit::WideGaussianFit; link_residual=:auto, format=:long)

Report the between-unit loading and diagonal variances and Gaussian
observation variance as proportions of the response variance. Zero
components are omitted when they are zero for every response.
"""
function extract_proportions(fit::_FitWideVariance; link_residual=:auto, format=:long)
    _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    layout = _sigma_choice(format, "format", ("long", "wide"))
    components = _fit_wide_variance(fit)
    names = filter(k -> any(>(0), components[k]), keys(components))
    isempty(names) && throw(ArgumentError("No identifiable variance components in this fit."))
    total = sum(components)
    shares = map(k -> _safe_ratio.(components[k], total), names)
    labels = _fit_plot_response_names(fit)
    layout == "wide" && return (; trait=copy(labels), NamedTuple{names}(shares)..., total_variance=total)
    return (; trait=repeat(labels, length(names)),
             component=repeat(collect(string.(names)); inner=length(labels)),
             variance=vcat(map(k -> components[k], names)...), proportion=vcat(shares...))
end

_fit_variance_icc(::_FitWideVariance) = nothing
_fit_variance_icc(fit::_FormulaTwoLevelFit) = extract_ICC_site(fit)

function _fit_variance_communality(fit::_FitWideVariance, tier)
    tier == :unit && size(_loadings(fit.fit), 2) > 0 || return nothing
    v = _fit_wide_variance(fit)
    return _safe_ratio.(v.shared_unit, v.shared_unit .+ v.unique_unit)
end

function _fit_variance_communality(fit::_FormulaTwoLevelFit, tier)
    L = getLoadings(fit; level=tier, format=:native)
    (L === nothing || size(L, 2) == 0) && return nothing
    return extract_communality(fit; level=tier)
end

const _FIT_INTEGRATION_NAMES = ("Repeatability", "Communality (B)", "Communality (W)")
const _FIT_INTEGRATION_KEYS = (:repeatability, :communality_B, :communality_W)
const _FIT_INTEGRATION_COLORS = ("#0072B2", "#009E73", "#E69F00")
const _FIT_VARIANCE_LABELS = (
    shared_unit=("Shared between-unit", "#0072B2"), unique_unit=("Unique between-unit", "#56B4E9"),
    shared_unit_obs=("Shared within-unit", "#D55E00"), unique_unit_obs=("Unique within-unit", "#E69F00"),
    residual=("Residual", "#6B6B6B"),
)
const _FIT_COMMUNALITY_LABELS = (("Shared latent (c^2)", "#009E73"),
                                ("Trait-specific uniqueness", "#D0D0D0"))

struct _FittedVariancePlot{D,M,P,K}
    data::D
    meta::M
    panels::P
    key::K
end

function _fit_variance_bounds(boot, key, label)
    boot === nothing && return (; lower=missing, upper=missing, has_interval=false,
                                interval_method="none", interval_status="none")
    table = get(boot, key, nothing)
    if table !== nothing
        hasproperty(table, :trait) && hasproperty(table, :lower) && hasproperty(table, :upper) ||
            throw(ArgumentError("Supply boot.$key with trait, lower and upper columns."))
        i = findfirst(==(label), table.trait)
        if i !== nothing
            lo, hi = table.lower[i], table.upper[i]
            has_interval = lo isa Real && hi isa Real && isfinite(lo) && isfinite(hi)
            return (; lower=lo, upper=hi, has_interval,
                     interval_method=has_interval ? "bootstrap" : "none",
                     interval_status=has_interval ? "provided" : "missing")
        end
    end
    return (; lower=missing, upper=missing, has_interval=false,
             interval_method="none", interval_status="missing")
end

function _fit_variance_meta(kind, source, levels, rows)
    states = unique(r.interval_status for r in rows if hasproperty(r, :interval_status))
    status = isempty(states) ? "none" : length(states) == 1 ? only(states) : "partial"
    return (; type=kind, source, level=levels, interval_status=status,
             rotation_status="rotation_invariant", notes=String[])
end

function _fit_integration_plot(fit, boot)
    labels = _fit_plot_response_names(fit)
    icc = _fit_variance_icc(fit)
    values = (icc, _fit_variance_communality(fit, :unit), _fit_variance_communality(fit, :unit_obs))
    indices = findall(!isnothing, values)
    isempty(indices) && throw(ArgumentError("No integration indices are available for this fit."))
    ordered = icc === nothing ? labels : labels[sortperm(eachindex(icc);
        by=i -> isfinite(icc[i]) ? -icc[i] : Inf)]
    positions = Dict(name => i for (i, name) in enumerate(reverse(ordered)))
    rows = NamedTuple[]
    for (j, index) in enumerate(indices), (i, trait) in pairs(labels)
        dodge = 0.5 * ((j - 0.5) / length(indices) - 0.5)
        bounds = _fit_variance_bounds(boot, _FIT_INTEGRATION_KEYS[index], trait)
        push!(rows, (; trait, index=_FIT_INTEGRATION_NAMES[index], estimate=values[index][i],
                      bounds..., y=positions[trait]+dodge, panel=1, shape=(16,17,15)[index],
                      colour=_FIT_INTEGRATION_COLORS[index]))
    end
    rows = map(rows) do row
        base = positions[row.trait]
        provided = filter(r -> r.trait == row.trait && r.has_interval, rows)
        at = findfirst(r -> r.index == row.index, provided)
        interval_y = at === nothing ? missing : base + 0.5 * ((at-0.5)/length(provided)-0.5)
        merge(row, (; interval_y, missing_y=base))
    end
    meta = _fit_variance_meta("integration", "extract_ICC_site + extract_communality",
                              ["unit", "unit_obs"], rows)
    key = [(_FIT_INTEGRATION_NAMES[i], _FIT_INTEGRATION_COLORS[i]) for i in indices]
    return _FittedVariancePlot(rows, meta, [(; title="", labels=ordered)], key)
end

function _fit_variance_stacks(rows)
    totals = Dict{Tuple{Int,Int},Float64}()
    starts = Dict{Tuple{Int,Int},Float64}()
    cleaned = [isfinite(row.proportion) && abs(row.proportion) < 1e-7 ? 0.0 : row.proportion
               for row in rows]
    for (row, value) in zip(rows, cleaned)
        key = (row.panel, row.y)
        totals[key] = get(totals, key, 0.0) + value
    end
    result = map(reverse(rows), reverse(cleaned)) do row, value
        key = (row.panel, row.y)
        total = totals[key]
        share = isfinite(total) && total > 0 ? value / total : value
        lo = get(starts, key, 0.0)
        hi = lo + share
        starts[key] = hi
        merge(row, (; plot_proportion=share, xmin=lo, xmax=hi))
    end
    return reverse!(result)
end

function _fit_communality_plot(fit, boot)
    labels = _fit_plot_response_names(fit)
    panels = NamedTuple[]
    shared, unique = NamedTuple[], NamedTuple[]
    levels = String[]
    for (tier, key) in zip((:unit, :unit_obs), _FIT_INTEGRATION_KEYS[2:3])
        v = _fit_variance_communality(fit, tier)
        v === nothing && continue
        level = string(tier)
        push!(levels, level)
        push!(panels, (; title=level, labels))
        for (i, trait) in pairs(labels)
            bounds = _fit_variance_bounds(boot, key, trait)
            common = (; trait, level, communality=v[i], panel=length(panels), y=length(labels)+1-i)
            component, fill = _FIT_COMMUNALITY_LABELS[1]
            push!(shared, (; common..., component, fill, proportion=v[i], bounds...))
            component, fill = _FIT_COMMUNALITY_LABELS[2]
            lo = bounds.has_interval ? max(0, 1 - bounds.upper) : missing
            hi = bounds.has_interval ? min(1, 1 - bounds.lower) : missing
            push!(unique, (; common..., component, fill, proportion=max(0, 1-v[i]),
                            merge(bounds, (; lower=lo, upper=hi))...))
        end
    end
    isempty(panels) && throw(ArgumentError("No communality is available. Fit a latent term first."))
    rows = _fit_variance_stacks(vcat(shared, unique))
    meta = _fit_variance_meta("communality", "extract_communality", levels, rows)
    return _FittedVariancePlot(rows, meta, panels, _FIT_COMMUNALITY_LABELS)
end

function _fit_partition_plot(fit)
    table = extract_proportions(fit; format=:long)
    labels = _fit_plot_response_names(fit)
    positions = Dict(name => i for (i, name) in enumerate(labels))
    rows = map(eachindex(table.trait)) do i
        component = table.component[i]
        trait = table.trait[i]
        component_label, fill = _FIT_VARIANCE_LABELS[Symbol(component)]
        (; trait, component, component_label, fill, variance=table.variance[i],
           proportion=table.proportion[i], y=positions[trait], panel=1)
    end
    keys = [_FIT_VARIANCE_LABELS[Symbol(c)] for c in unique(table.component)]
    meta = _fit_variance_meta("variance", "extract_proportions", ["unit", "unit_obs"], rows)
    return _FittedVariancePlot(_fit_variance_stacks(rows), meta, [(; title="", labels=reverse(labels))], keys)
end

function _fit_variance_plot(fit, kind, boot)
    fit isa Union{_FitWideVariance,_FormulaTwoLevelFit} ||
        throw(ArgumentError("This fitted variance view requires an ordinary Gaussian fit."))
    boot === nothing || boot isa NamedTuple || kind == "variance" ||
        throw(ArgumentError("Supply a named tuple of response-keyed bootstrap interval tables."))
    kind == "integration" && return _fit_integration_plot(fit, boot)
    kind == "communality" && return _fit_communality_plot(fit, boot)
    return _fit_partition_plot(fit)
end

const _FIT_VARIANCE_TITLES = (integration="Integration indices by response",
    communality="Communality and uniqueness by response", variance="Variance partition by response")

function Base.show(io::IO, ::MIME"text/plain", figure::_FittedVariancePlot)
    return print(io, _FIT_VARIANCE_TITLES[Symbol(figure.meta.type)])
end

function _fit_variance_whisker(io, x, y, lo, hi, color)
    println(io, """<path class="variance-whisker" d="M $(x(lo)) $(y-4) v 8 M $(x(lo)) $y H $(x(hi)) M $(x(hi)) $(y-4) v 8" fill="none" stroke="$color"/>""")
end

function _fit_integration_mark(io, row, x, y)
    value = row.estimate
    isfinite(value) || return
    cx, cy = x(value), y(row.y)
    color = row.colour
    row.has_interval && _fit_variance_whisker(io, x, y(row.interval_y), row.lower, row.upper, color)
    println(io, """<g class="integration-point" transform="translate($cx $cy)" fill="$color">""")
    if row.shape == 16
        println(io, """<circle r="4.5"/>""")
    elseif row.shape == 17
        println(io, """<path d="M 0 -5 L 5 4 H -5 Z"/>""")
    else
        println(io, """<rect x="-4" y="-4" width="8" height="8"/>""")
    end
    println(io, "</g>")
    if row.interval_status == "missing"
        println(io, """<circle class="integration-missing" cx="$cx" cy="$(y(row.missing_y))" r="7" fill="none" stroke="#2B2B2B"/>""")
    end
end

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_FittedVariancePlot)
    kind = Symbol(figure.meta.type)
    title = _FIT_VARIANCE_TITLES[kind]
    panels = figure.panels
    label_width = maximum(textwidth(label) for p in panels for label in p.labels)
    left, pitch, xwidth, top = max(75, 8label_width + 15), 36, 330, 86
    gap = left + xwidth + 30
    width = max(550, length(panels) * gap)
    bottom = top + pitch * length(first(panels).labels)
    height = bottom + 94 + 19length(figure.key)
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height"
      viewBox="0 0 $width $height" role="img" aria-label="$title"><title>$title</title>
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" font-size="13" fill="#2B2B2B">
      <text x="20" y="28" font-size="19" font-weight="bold">$title</text>""")
    for (i, panel) in enumerate(panels)
        offset = left + (i-1)*gap
        x(value) = offset + xwidth * value
        y(value) = bottom - pitch * (value-0.5)
        if !isempty(panel.title)
            heading = panel.title == "unit" ? "Between-unit" : "Within-unit"
            println(io, """<text x="$(x(0.5))" y="61" text-anchor="middle" font-weight="bold">$heading</text>""")
        end
        for value in range(0, 1; length=5)
            px = x(value)
            tick = kind == :integration ? string(value) : "$(round(Int,100value))%"
            println(io, """<line x1="$px" x2="$px" y1="$top" y2="$bottom" stroke="#E5E5E5"/>
              <text x="$px" y="$(bottom+21)" text-anchor="middle">$tick</text>""")
        end
        for (j, label) in pairs(panel.labels)
            println(io, """<text class="variance-response" x="$(offset-9)" y="$(top+pitch*(j-0.5))" text-anchor="end" dominant-baseline="middle">$(_xml_label(label))</text>""")
        end
        for row in figure.data
            row.panel == i || continue
            if kind == :integration
                _fit_integration_mark(io, row, x, y)
            elseif isfinite(row.plot_proportion)
                cx, cy = x(row.xmin), y(row.y) - 0.36pitch
                println(io, """<rect class="variance-segment" x="$cx" y="$cy" width="$(xwidth*row.plot_proportion)" height="$(0.72pitch)" fill="$(row.fill)" stroke="white" stroke-width="0.5"/>""")
            end
        end
        if kind == :communality
            for row in figure.data
                row.panel == i && row.component == _FIT_COMMUNALITY_LABELS[1][1] || continue
                cy = y(row.y)
                lo, hi = row.lower, row.upper
                row.has_interval && _fit_variance_whisker(io, x, cy, lo, hi, "#2B2B2B")
                if row.has_interval || row.interval_status == "missing"
                    isfinite(row.communality) || continue
                    fill = row.has_interval ? "#2B2B2B" : "white"
                    println(io, """<circle class="communality-boundary" cx="$(x(row.communality))" cy="$cy" r="4" fill="$fill" stroke="#2B2B2B"/>""")
                end
            end
        end
    end
    for (i, (label, colour)) in enumerate(figure.key)
        ypos = bottom + 24 + 19i
        display_label = label == "Trait-specific uniqueness" ? "Response-specific uniqueness" : label
        println(io, """<rect x="20" y="$ypos" width="12" height="12" fill="$colour"/>
          <text x="39" y="$(ypos+10)">$(_xml_label(display_label))</text>""")
    end
    caption = if kind == :variance
        "Proportions use total fitted variance, including observation variance."
    elseif figure.meta.interval_status == "none"
        "Fitted point estimates."
    else
        "Whiskers show supplied bootstrap intervals. Open rings mark missing intervals."
    end
    println(io, """<text x="20" y="$(height-14)">$caption</text></g></svg>""")
end
