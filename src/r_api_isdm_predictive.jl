function _isdm_diagnostic_rows(tab, selector)
    labels = tab.trait_levels[tab.trait_id]
    selected = selector isa Union{Symbol,AbstractString,Number} ? (selector,) : selector
    rows = selected === nothing ? collect(eachindex(labels)) :
        findall(in(string.(selected)), labels)
    isempty(rows) && throw(ArgumentError("No rows matched the requested response filter."))
    ids = tab.fid[rows]
    return (; var".row" = rows, trait = labels[rows], trait_id = tab.trait_id[rows],
            family_id = ids, family = [id == 1 ? "binomial" : "poisson" for id in ids],
            link_id = tab.lid[rows], observed = tab.y[rows])
end

"""
    predictive_check(fit::IsdmFit; type=:rq_qq, response=nothing, seed=nothing,
                     nsim=nothing, ndraws=nothing, condition_on_RE=true,
                     max_count=nothing, group=nothing, stat=:mean,
                     residual_type=:randomized_quantile)

Plot fitted-model checks for an integrated-source fit. The default `:rq_qq`
draws a panel per response and observation family. Set
`residual_type = :simulation_rank` to base the Q–Q plot on fitted-model draws.

Choose `:rootogram` for observed and simulated Poisson count frequencies.
Counts above `max_count` share a tail bin. Choose `:stat_grouped` for the
observed statistic and its simulated median and central 95% interval.
Group by response by default, or select a diagnostic row field such as
`:family`. Supported statistics are `:mean`, `:median`, and
`:zero_fraction`. Choose `:dens_overlay` to compare observed and pooled
simulated densities within each response.

The simulation plots hold the fitted unit effects fixed by default.
Use [`diagnostic_table`](@ref) to read the data behind the plot.
"""
function predictive_check(fit::IsdmFit; type=:rq_qq, residual_type=:randomized_quantile,
                          response=nothing, trait=nothing, seed=nothing, nsim=nothing,
                          ndraws=nothing, condition_on_RE::Bool=true,
                          max_count=nothing, group=nothing, stat=:mean)
    kind = Symbol(type)
    nsim = _diagnostic_draw_count(nsim, ndraws)
    if kind === :rq_qq
        report = residuals(fit; type=residual_type, response, trait, seed, nsim, condition_on_RE)
        return _diagnostic_qq(report; by_family=true)
    end
    kind in (:rootogram, :stat_grouped, :dens_overlay) || throw(ArgumentError(
        "Integrated sources support :rq_qq, :rootogram, :stat_grouped and :dens_overlay."))
    _, selector = _gaussian_rq_options(:normal, nothing, response, trait)
    metadata = _isdm_diagnostic_rows(fit.table, selector)
    draws = simulate(fit; nsim, seed, condition_on_RE)[metadata.var".row", :]
    kind === :rootogram && return _isdm_rootogram(fit, metadata, draws, max_count)
    kind === :stat_grouped && return _isdm_grouped_plot(fit, metadata, draws, group, Symbol(stat))
    return _isdm_density_plot(fit, metadata, draws)
end

function _isdm_rootogram(fit, metadata, draws, max_count)
    cells = findall(i -> metadata.family_id[i] == 2 && isfinite(metadata.observed[i]) &&
                         isinteger(metadata.observed[i]) && metadata.observed[i] >= 0,
                    eachindex(metadata.observed))
    isempty(cells) && throw(ArgumentError("The rootogram requires observed Poisson counts."))
    if max_count === nothing
        seen = maximum(metadata.observed[cells])
        for j in axes(draws, 2), i in cells
            k = draws[i, j]
            isfinite(k) && (seen = max(seen, k))
        end
        seen > 100 && @warn "Auto max_count capped at 100. Larger counts are pooled."
        max_count = min(100, seen)
    end
    max_count isa Real && !(max_count isa Bool) && isinteger(max_count) &&
        0 <= max_count < typemax(Int) - 2 || throw(ArgumentError("max_count must be a nonnegative integer."))
    limit = Int(max_count)
    bins = limit + 2
    labels = unique(metadata.trait[cells])
    labels_to_group = Dict(label => index for (index, label) in pairs(labels))
    observed = zeros(Int, bins, length(labels))
    simulated = zeros(Int, bins, length(labels))
    bin(k) = Int(min(k, limit + 1)) + 1
    for i in cells
        group = labels_to_group[metadata.trait[i]]
        observed[bin(metadata.observed[i]), group] += 1
        for draw in view(draws, i, :)
            isfinite(draw) || continue
            simulated[bin(draw), group] += 1
        end
    end
    nsim = size(draws, 2)
    expected = vec(simulated ./ nsim)
    rows = (; trait = repeat(labels; inner=bins), family=fill("poisson", length(observed)),
            count_label=repeat([string.(0:limit); ">$limit"]; outer=length(labels)),
            count=repeat(0:(bins - 1); outer=length(labels)),
            observed=vec(observed), expected, root_diff=sqrt.(vec(observed)) .- sqrt.(expected),
            nsim=fill(nsim, length(observed)))
    return _DiagnosticRootogram(rows, fit)
end

struct _DiagnosticGroupedPlot{R,F}
    rows::R
    fit::F
    group::Symbol
end

struct _DiagnosticDensityPlot{R,F,C}
    rows::R
    fit::F
    curves::C
end

function diagnostic_table(plot::Union{_DiagnosticGroupedPlot,_DiagnosticDensityPlot}; table=:data)
    kind = Symbol(table)
    kind === :data && return map(copy, plot.rows)
    kind === :row_status && return (; status=["not_recorded"], n=[length(first(plot.rows))])
    health = _diagnostic_health(plot.fit)
    kind === :check_gllvmTMB && return health
    kind === :fit_health_status && return _diagnostic_status_table(health.status)
    throw(ArgumentError("unknown diagnostic table: $table"))
end

function _isdm_grouped_plot(fit, metadata, draws, group, stat)
    stat in (:mean, :median, :zero_fraction) ||
        throw(ArgumentError("stat must be :mean, :median or :zero_fraction."))
    group = isnothing(group) ? :trait : Symbol(group)
    key = group === :response ? :trait : group
    keys = Base.structdiff(metadata, NamedTuple{(:observed,)})
    haskey(keys, key) || throw(ArgumentError("group must name a diagnostic row column."))
    labels = getproperty(keys, key)
    groups = sort(unique(labels))
    statistic = stat === :mean ? mean : stat === :median ? median : x -> count(iszero, x) / length(x)
    function estimate(values)
        finite = filter(isfinite, values)
        return isempty(finite) ? NaN : statistic(finite)
    end
    observed = Float64[]
    intervals = NTuple{3,Float64}[]
    for label in groups
        cells = findall(==(label), labels)
        push!(observed, estimate(metadata.observed[cells]))
        estimates = filter(isfinite, [estimate(view(draws, cells, j)) for j in axes(draws, 2)])
        interval = isempty(estimates) ? (NaN, NaN, NaN) :
            (quantile(estimates, 0.025), median(estimates), quantile(estimates, 0.975))
        push!(intervals, interval)
    end
    rows = (; group=string.(groups), observed, sim_median=getindex.(intervals, 2),
            sim_low=getindex.(intervals, 1), sim_high=getindex.(intervals, 3),
            stat=fill(string(stat), length(groups)))
    return _DiagnosticGroupedPlot(rows, fit, group)
end

function _isdm_density_plot(fit, metadata, draws)
    keys = Base.structdiff(metadata, NamedTuple{(:observed,)})
    nsim = size(draws, 2)
    n = length(metadata.observed)
    rows = (; map(col -> repeat(col; outer=nsim + 1), keys)...,
            draw=repeat(0:nsim; inner=n), value=[metadata.observed; vec(draws)],
            source=[fill("observed", n); fill("simulated", nsim * n)])
    curves = map(sort(unique(metadata.trait))) do label
        cells = findall(==(label), metadata.trait)
        observed = [value for value in skipmissing(metadata.observed[cells]) if isfinite(value)]
        simulated = [value for value in skipmissing(vec(draws[cells, :])) if isfinite(value)]
        values = [observed; simulated]
        lo, hi = isempty(values) ? (0.0, 1.0) : extrema(values)
        return (; label, observed=_isdm_density_curve(observed, lo, hi),
                simulated=_isdm_density_curve(simulated, lo, hi))
    end
    return _DiagnosticDensityPlot(rows, fit, curves)
end

# stats::density uses a linearly binned Gaussian convolution and interpolates
# onto the plotted range. Direct convolution avoids adding an FFT dependency.
function _isdm_density_curve(values, lo, hi)
    n = length(values)
    n < 2 && return (; x=Float64[], y=Float64[])
    offsets = values .- lo
    σ = std(offsets)
    spread = min(σ, (quantile(offsets, 0.75) - quantile(offsets, 0.25)) / 1.34)
    if iszero(spread)
        spread = σ > 0 ? σ : iszero(first(values)) ? 1.0 : abs(first(values))
    end
    bw = 1.1 * 0.9 * spread * n^(-0.2)
    # Work relative to the lower bound so the padding survives large offsets.
    grid = range(-4bw, (hi - lo) + 4bw; length=512)
    step = Base.step(grid)
    weights = zeros(Float64, length(grid))
    for offset in offsets
        coord = (offset - first(grid)) / step
        left = floor(Int, coord) + 1
        fraction = coord - (left - 1)
        weights[left] += (1 - fraction) / n
        weights[left + 1] += fraction / n
    end
    kernel = [pdf(Normal(0, bw), (i - 1) * step) for i in eachindex(grid)]
    density = [sum(weights[j] * kernel[abs(i - j) + 1] for j in eachindex(grid))
               for i in eachindex(grid)]
    x = collect(range(lo, hi; length=512))
    y = map(x) do value
        coord = ((value - lo) - first(grid)) / step
        left = floor(Int, coord) + 1
        fraction = coord - (left - 1)
        return (1 - fraction) * density[left] + fraction * density[left + 1]
    end
    return (; x, y)
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_DiagnosticGroupedPlot)
    rows = plot.rows
    width = max(450, 85 + 46 * length(rows.group))
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width 300"
      width="$width" height="300" role="img" aria-label="Grouped predictive check">
      <rect width="$width" height="300" fill="white"/>
      <g font-family="sans-serif" fill="#20313c">
      <text x="16" y="23" font-size="16">Grouped predictive check · $(_xml_label(replace(first(rows.stat), '_' => ' ')))</text>
      <text x="16" y="42" font-size="11">Observed: open circle · Simulated: median and central 95% interval</text>""")
    values = filter(isfinite, [rows.observed; rows.sim_low; rows.sim_high])
    lo, hi = isempty(values) ? (0.0, 1.0) : extrema(values)
    y(value) = lo == hi ? 142.0 : 228 - 166 * (value - lo) / (hi - lo)
    positions = range(80, width - 40; length=length(rows.group) + 1)
    println(io, """<path d="M54 61 V228 H$(width-22)" fill="none" stroke="#617381"/>""")
    for value in unique((lo, (lo + hi) / 2, hi))
        println(io, """<text x="48" y="$(y(value)+4)" text-anchor="end" font-size="10">$(round(value; sigdigits=3))</text>""")
    end
    for i in eachindex(rows.group)
        x = (positions[i] + positions[i+1]) / 2
        if isfinite(rows.sim_low[i])
            println(io, """<line class="simulation-interval" x1="$x" x2="$x" y1="$(y(rows.sim_low[i]))"
                y2="$(y(rows.sim_high[i]))" stroke="#647382" stroke-width="2"/>
                <circle cx="$x" cy="$(y(rows.sim_median[i]))" r="3" fill="#647382"/>""")
        end
        if isfinite(rows.observed[i])
            println(io, """<circle class="observed-statistic" cx="$x" cy="$(y(rows.observed[i]))"
                r="4" fill="none" stroke="#0072b2" stroke-width="1.5"/>""")
        end
        println(io, """<text x="$x" y="249" text-anchor="middle" font-size="11">$(_xml_label(rows.group[i]))</text>""")
    end
    group = plot.group === :trait ? "response" : string(plot.group)
    println(io, """<text x="$(width/2)" y="280" text-anchor="middle" font-size="11">$(_xml_label(group))</text></g></svg>""")
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_DiagnosticDensityPlot)
    columns = min(2, length(plot.curves))
    width = 55 + 260 * columns
    height = 55 + 220 * cld(length(plot.curves), columns)
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height"
      width="$width" height="$height" role="img" aria-label="Predictive density overlay">
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" fill="#20313c">
      <text x="16" y="23" font-size="16">Predictive density overlay</text>
      <text x="16" y="42" font-size="11">Observed: solid · Pooled simulations: dashed</text>
      <text x="12" y="145" transform="rotate(-90 12 145)" text-anchor="middle" font-size="10">Density</text>""")
    for (j, panel) in pairs(plot.curves)
        left = 45 + 260 * mod(j - 1, columns)
        top = 75 + 220 * div(j - 1, columns)
        allx = [panel.observed.x; panel.simulated.x]
        lo, hi = isempty(allx) ? (0.0, 1.0) : extrema(allx)
        ymax = maximum([panel.observed.y; panel.simulated.y]; init=eps())
        xf(x) = lo == hi ? left + 105 : left + 210 * (x - lo) / (hi - lo)
        yf(y) = top + 135 - 135 * y / ymax
        println(io, """<text x="$(left+105)" y="$(top-8)" text-anchor="middle" font-size="12">$(_xml_label(panel.label))</text>
            <rect x="$left" y="$top" width="210" height="135" fill="#f5f7f9" stroke="#617381"/>""")
        for (value, x) in ((lo, left), (hi, left + 210))
            println(io, """<text x="$x" y="$(top+151)" text-anchor="middle" font-size="10">$(round(value; sigdigits=3))</text>""")
        end
        for (value, y) in ((0.0, top + 135), (ymax, top))
            println(io, """<text x="$(left-5)" y="$(y+4)" text-anchor="end" font-size="10">$(round(value; sigdigits=2))</text>""")
        end
        println(io, """<text x="$(left+105)" y="$(top+171)" text-anchor="middle" font-size="11">Response value</text>""")
        for (name, color) in ((:simulated, "#647382"), (:observed, "#0072b2"))
            curve = getproperty(panel, name)
            isempty(curve.x) && continue
            points = join(("$(round(xf(x); digits=3)),$(round(yf(y); digits=3))" for (x, y) in zip(curve.x, curve.y)), " ")
            line_style = name === :simulated ? " stroke-dasharray=\"4 3\"" : ""
            println(io, """<polyline class="$name-density" points="$points" fill="none" stroke="$color" stroke-width="1.5"$line_style/>""")
        end
    end
    println(io, "</g></svg>")
end
