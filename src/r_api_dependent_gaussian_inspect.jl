struct _KnownScaleProfileInspection{C,B,P,D}
    curve::C
    bounds::B
    plot::P
    diagnostics::Vector{String}
    call::D
end

struct _KnownScaleProfileFigure{C,B}
    curve::C
    bounds::B
    cutoff::Float64
    level::Float64
end

function _inspect_profile_side(distance, estimate, direction, window, step, budget, limit)
    offsets = [0.0]
    deviances = [0.0]
    stride = direction * 1e-4
    for _ in 1:limit
        coordinate = estimate + (last(offsets) + stride)
        isfinite(coordinate) && window[1] <= coordinate <= window[2] || break
        if coordinate == estimate + last(offsets)
            stride *= 2
            continue
        end
        offset = coordinate - estimate
        deviance = distance(offset)
        isfinite(deviance) || throw(DomainError(deviance, "Nonfinite profile deviance."))
        change = abs(deviance - last(deviances)) / 2
        push!(offsets, offset)
        push!(deviances, deviance)
        abs(deviance) / 2 > budget && break
        if change > step
            stride /= 2
        elseif change < step / (deviance >= 0 ? 4 : 8)
            stride *= 2
        end
    end
    return offsets, deviances
end

function _inspect_profile_bound(offsets, deviances, cutoff)
    # The stored profile must bracket the cutoff outside the center.
    for i in 3:length(offsets)
        deviances[i - 1] <= cutoff < deviances[i] || continue
        inside, outside = sqrt(max(0, deviances[i - 1])), sqrt(deviances[i])
        fraction = (sqrt(cutoff) - inside) / (outside - inside)
        return offsets[i - 1] + fraction * (offsets[i] - offsets[i - 1])
    end
    return missing
end

"""
    confint_inspect(fit::WideGaussianFit{_KnownScaleGaussianDepFit}, parm;
                    level=0.95, ystep=0.5, ytol=nothing, parm_range=(-Inf,Inf), se=true)

Inspect one ready fixed-mean target, for example `"b_fix[2]"`. The report
contains the sampled curve, interpolated profile bounds, Wald comparison,
and diagnostics. Display `result.plot` to draw the SVG. `parm_range` limits
the sampled coordinates and `ytol` sets the negative-log-likelihood budget.
Use `se=false` to omit Wald comparison. On the same fit, `confint` solves
the likelihood cutoff directly.
"""
function confint_inspect(object::WideGaussianFit{_KnownScaleGaussianDepFit}, parm::AbstractString;
                         level::Real=0.95, ystep::Real=0.5, ytol=nothing,
                         parm_range=(-Inf, Inf), se::Bool=true)
    !(level isa Bool) && 0 < level < 1 ||
        throw(ArgumentError("level must be strictly between zero and one."))
    isfinite(ystep) && ystep > 0 || throw(ArgumentError("ystep must be positive and finite."))
    cutoff = quantile(Chisq(1), level)
    budget = ytol === nothing ? cutoff / 2 + 1 : ytol
    budget isa Real && isfinite(budget) && budget > 0 ||
        throw(ArgumentError("ytol must be positive and finite."))
    limit = ceil(Int, 5 * (budget / ystep))
    length(parm_range) == 2 && all(x -> x isa Real, parm_range) &&
        parm_range[1] < parm_range[2] ||
        throw(ArgumentError("parm_range must be an increasing pair."))
    ready = profile_targets(object; ready_only=true)
    index = findfirst(==(parm), ready.parm)
    if index === nothing
        startswith(parm, "Lambda_B_packed[") &&
            throw(ArgumentError("Packed unit loadings are not profile-ready because of rotation ambiguity."))
        throw(ArgumentError("Choose one of the ready targets from profile_targets(fit)."))
    end
    estimate = ready.estimate[index]
    fit = object.fit
    p, n = size(object.responses)
    ses = _known_scale_dep_fixed_se(fit, n)
    trace = try
        distance = if _known_scale_dep_profile_interior(fit, p)
            marginal_sd = ses[index] * sqrt(n)
            function (offset)
                ratio = abs(offset) / marginal_sd
                return n * (ratio <= 1 ? log1p(abs2(ratio)) :
                    2 * (log(abs(offset)) - log(marginal_sd)) + log1p(abs2(inv(ratio))))
            end
        else
            scale, kernel = _known_scale_dep_floor_profile(object, ses)
            offset -> kernel(index, offset / scale)
        end
        lower = _inspect_profile_side(distance, estimate, -1, parm_range, ystep, budget, limit)
        upper = _inspect_profile_side(distance, estimate, 1, parm_range, ystep, budget, limit)
        (lower, upper)
    catch err
        err isa Union{ArgumentError,DomainError,LinearAlgebra.LAPACKException} || rethrow()
        @warn "Could not evaluate the fixed-mean profile." target=parm reason=sprint(showerror, err)
        ((Float64[], Float64[]), (Float64[], Float64[]))
    end
    (lower_x, lower_d), (upper_x, upper_d) = trace
    x = estimate .+ [reverse(lower_x); upper_x]
    deviance = [reverse(lower_d); upper_d]
    available = length(x) >= 3
    lower = available ? _inspect_profile_bound(lower_x, lower_d, cutoff) + estimate : missing
    upper = available ? _inspect_profile_bound(upper_x, upper_d, cutoff) + estimate : missing
    halfwidth = (-quantile(Normal(), (1 - level) / 2)) * ses[index]
    wald_lower = available && se ? estimate - halfwidth : missing
    wald_upper = available && se ? estimate + halfwidth : missing
    lower_flag = abs(lower - wald_lower) > 0.25 * halfwidth
    upper_flag = abs(upper - wald_upper) > 0.25 * halfwidth
    if !available
        empty!(x)
        empty!(deviance)
    end
    labels = fill(String(parm), length(x))
    curve = (; parm=labels, parm_value_natural=x, parm_value_link=copy(x),
             nll=-fit.loglik .+ deviance ./ 2, deviance_drop=deviance,
             excess_over_threshold=deviance .- cutoff, in_ci=deviance .<= cutoff)
    bounds = (; parm=[String(parm)], estimate_natural=[estimate], lower_natural=[lower],
              upper_natural=[upper], wald_lower_natural=[wald_lower],
              wald_upper_natural=[wald_upper], wald_profile_disagree_lower=[lower_flag],
              wald_profile_disagree_upper=[upper_flag])
    flags = String[]
    if available
        ismissing(lower) && push!(flags, "no_lower_crossing")
        ismissing(upper) && push!(flags, "no_upper_crossing")
        (coalesce(lower_flag, false) || coalesce(upper_flag, false)) && push!(flags, "asymmetric")
        maximum(deviance) < 1 && push!(flags, "flat_at_mle")
        isempty(flags) && push!(flags, "no_heuristic_warning")
    else
        push!(flags, "profile_failed")
    end
    figure = available ? _KnownScaleProfileFigure(curve, bounds, cutoff, Float64(level)) : nothing
    call = (; parm=String(parm), level, ystep, ytol, parm_range, se)
    return _KnownScaleProfileInspection(curve, bounds, figure, flags, call)
end

function confint_inspect(object::WideGaussianFit{_KnownScaleGaussianDepFit}; parm, kwargs...)
    return confint_inspect(object, parm; kwargs...)
end

Base.show(io::IO, report::_KnownScaleProfileInspection) = show(io, MIME"text/plain"(), report)

function Base.show(io::IO, ::MIME"text/plain", report::_KnownScaleProfileInspection)
    b = report.bounds
    println(io, "GLLVModels confint_inspect for ", only(b.parm))
    println(io, "Estimate: ", only(b.estimate_natural))
    println(io, "Profile interval: ", only(b.lower_natural), " to ", only(b.upper_natural))
    println(io, "Wald interval: ", only(b.wald_lower_natural), " to ", only(b.wald_upper_natural))
    print(io, "Diagnostics: ", join(report.diagnostics, ", "))
    report.plot === nothing || print(io, "\nDisplay result.plot to draw the profile.")
end

Base.show(io::IO, plot::_KnownScaleProfileFigure) =
    print(io, "Profile likelihood for ", first(plot.curve.parm), " (SVG)")

function _inspect_vertical_lines(plot::_KnownScaleProfileFigure; profile_dash="")
    b = plot.bounds
    return (("estimate", only(b.estimate_natural), "#276C91", ""),
            ("profile-lower", only(b.lower_natural), "#23583B", profile_dash),
            ("profile-upper", only(b.upper_natural), "#23583B", profile_dash),
            ("wald-lower", only(b.wald_lower_natural), "#A45100", "5 4"),
            ("wald-upper", only(b.wald_upper_natural), "#A45100", "5 4"))
end

Base.show(io::IO, ::MIME"image/svg+xml", plot::_KnownScaleProfileFigure) =
    _show_likelihood_profile(io, plot)

function _show_likelihood_profile(io, plot::_KnownScaleProfileFigure; position=nothing,
                                  ylimits=nothing, coordinate_label=nothing, xpadding=0.0, profile_dash="")
    curve = plot.curve
    markers = _inspect_vertical_lines(plot; profile_dash)
    outlined = [value for (_,value,_,_) in markers if !ismissing(value) && isfinite(value)]
    xmin, xmax = extrema([curve.parm_value_natural; outlined])
    xmin == xmax && ((xmin, xmax) = (prevfloat(xmin), nextfloat(xmax)))
    xmargin = xpadding * (xmax - xmin)
    xmin, xmax = xmin - xmargin, xmax + xmargin
    ymin, ymax = if ylimits === nothing
        finite = filter(isfinite, curve.deviance_drop)
        (minimum(finite; init=0.), 1.08 * maximum(finite; init=plot.cutoff))
    else
        ylimits
    end
    sx(x) = 70 + 490 * (x - xmin) / (xmax - xmin)
    sy(y) = 295 - 207 * (y - ymin) / (ymax - ymin)
    placement = position === nothing ? "" :
        """ x="$(position[1])" y="$(position[2])" width="600" height="360" """
    label = _xml_label(first(curve.parm))
    xlabel = coordinate_label === nothing ? "$label (natural scale)" : _xml_label(coordinate_label)
    legend = "Blue: estimate · Red: $(round(100 * plot.level; sigdigits=4))% cutoff"
    any(isfinite, skipmissing((only(plot.bounds.lower_natural), only(plot.bounds.upper_natural)))) &&
        (legend *= " · Green: profile bounds")
    any(isfinite, skipmissing((only(plot.bounds.wald_lower_natural), only(plot.bounds.wald_upper_natural)))) &&
        (legend *= " · Orange: Wald bounds")
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 360"$placement role="img" aria-label="Profile likelihood for $label">
      <rect width="600" height="360" fill="white"/>
      <g font-family="sans-serif" fill="#172632">
      <text x="70" y="34" font-size="20">Profile likelihood for $label</text>
      <text x="70" y="57" font-size="11">$legend</text>
      <path d="M70 88 V295 H560" fill="none" stroke="#435461"/>
      <text x="315" y="346" text-anchor="middle" font-size="12">$xlabel</text>
      <text x="19" y="192" text-anchor="middle" transform="rotate(-90 19 192)" font-size="12">Likelihood-ratio distance</text>
      <line class="cutoff" data-value="$(plot.cutoff)" x1="70" x2="560" y1="$(sy(plot.cutoff))" y2="$(sy(plot.cutoff))" stroke="#962D3E" stroke-dasharray="4 4"/>
""")
    for tick in range(xmin, xmax; length=5)
        println(io, """<text x="$(sx(tick))" y="316" text-anchor="middle" font-size="11">$(round(tick; sigdigits=4))</text>""")
    end
    for tick in (0.0, plot.cutoff, ymax)
        println(io, """<text x="64" y="$(sy(tick)+3)" text-anchor="end" font-size="10">$(round(tick; sigdigits=3))</text>""")
    end
    for (name,value,color,dash) in markers
        ismissing(value) || !isfinite(value) || println(io,
            """<line class="$name" data-value="$value" x1="$(sx(value))" x2="$(sx(value))" y1="88" y2="295" stroke="$color" stroke-dasharray="$dash"/>""")
    end
    points = String[]
    function draw_segment()
        isempty(points) || println(io, """<polyline class="profile-curve" points="$(join(points, ' '))" fill="none" stroke="#182C3D" stroke-width="1.6"/>""")
        return empty!(points)
    end
    for (x,y) in zip(curve.parm_value_natural,curve.deviance_drop)
        if isfinite(x) && isfinite(y)
            push!(points, "$(sx(x)),$(sy(y))")
            println(io, """<circle class="sampled-point" cx="$(sx(x))" cy="$(sy(y))" r="2" fill="#182C3D"/>""")
        else
            draw_segment()
        end
    end
    draw_segment()
    println(io, "</g></svg>")
end
