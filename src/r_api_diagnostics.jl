const _GaussianDiagnosticFit = Union{GllvmFit,WideGaussianFit{GllvmFit}}

struct _DiagnosticResidualReport{R,H}
    rows::R
    health::H
end

struct _DiagnosticQQPlot{R,P}
    report::R
    panels::P
end

function _diagnostic_training(fit::GllvmFit)
    saved = get(fit.pars, :training_frame, nothing)
    if saved === nothing || !hasproperty(saved, :row_order) || saved.comparison === nothing
        throw(ArgumentError("long-form diagnostics require a fit made with keep_data = true"))
    end
    info = saved.comparison
    info.ordinary || throw(ArgumentError("these diagnostics require an ordinary Gaussian formula fit"))
    return (; fit, labels = string.(info.responses), order = invperm(saved.row_order),
            _gaussian_report_data(fit)...)
end

function _diagnostic_training(fit::WideGaussianFit{GllvmFit})
    return (; fit = fit.fit, labels = string.(fit.traits), order = Base.OneTo(length(fit.responses)),
            _gaussian_report_data(fit)...)
end

function _gaussian_health_table(fit::GllvmFit, Y; X = nothing,
                                gradient_thresh::Real = 0.01,
                                se_thresh::Real = 100, sigma_eps_thresh::Real = 1e-4)
    all(t -> isfinite(t) && t >= 0, (gradient_thresh, se_thresh, sigma_eps_thresh)) ||
        throw(ArgumentError("health thresholds must be finite and nonnegative"))
    (_has_lv_predictor(fit) || haskey(fit.pars, :prior_resolution)) &&
        throw(ArgumentError("format = :table requires an unpenalized Gaussian fit without latent predictors"))
    convergence = fit.convergence
    gradient = convergence === nothing ? missing :
        convergence.relative_gradient * max(1, abs(convergence.objective))
    wald = standard_errors(fit, Y; X)
    fixed = [se for (term, se) in zip(wald.term, wald.se)
             if startswith(term, "beta[") && !isnan(se)]
    se = isempty(fixed) ? NaN : maximum(fixed)
    verdict = convergence === nothing ? (fit.converged ? "converged" : "not_converged") :
        string(convergence.status)
    sigma = fit.pars.σ_eps
    status(test) = ismissing(test) ? "INFO" : test ? "PASS" : "WARN"
    return (;
        component = ["convergence_status", "max_gradient", "pd_hessian", "max_fixed_se",
                     "boundary_sigma_eps"],
        status = collect(status.((verdict == "converged", gradient < gradient_thresh,
                                  wald.pd_hessian, se < se_thresh, sigma >= sigma_eps_thresh))),
        value = [verdict, string(gradient),
                 wald.pd_hessian ? "TRUE" : "FALSE", string(se), string(sigma)],
        threshold = ["converged", string(gradient_thresh), "TRUE", string(se_thresh),
                     string(sigma_eps_thresh)],
        message = ["Fitted convergence verdict", "Maximum absolute projected objective gradient",
                   "Positive-definite Hessian", "Largest fitted coefficient standard error",
                   "Fitted Gaussian residual scale"],
        action = ["Inspect the optimizer result", "Check predictor scaling and gradient",
                  "Check model rank and boundary estimates", "Check collinearity and scaling",
                  "Check residual-scale identifiability"])
end

function check_gllvmTMB(fit::GllvmFit; format::Symbol = :native, y = nothing,
                       X = nothing, Σ_phy = nothing, kwargs...)
    format === :native &&
        return invoke(check_gllvmTMB, Tuple{Any}, fit; y, X, Σ_phy, kwargs...)
    format === :table || throw(ArgumentError("format must be :native or :table"))
    Σ_phy === nothing || throw(ArgumentError("format = :table requires an ordinary Gaussian fit"))
    data = y === nothing ? _gaussian_report_data(fit) : (; Y = y, X)
    return _gaussian_health_table(fit, data.Y; X = data.X, kwargs...)
end

function check_gllvmTMB(fit::WideGaussianFit{GllvmFit}; format::Symbol = :native, kwargs...)
    format === :table && return _gaussian_health_table(fit.fit, fit.responses; X = fit.design, kwargs...)
    format === :native || throw(ArgumentError("format must be :native or :table"))
    return invoke(check_gllvmTMB, Tuple{Any}, fit; kwargs...)
end

function _diagnostic_response_ids(selector, labels)
    isnothing(selector) && return eachindex(labels)
    selectors = selector isa Union{AbstractString,Symbol,Integer} ? (selector,) : selector
    return map(collect(selectors)) do label
        id = label isa Integer ? label : findfirst(==(string(label)), labels)
        id in eachindex(labels) || throw(ArgumentError("unknown response: $label"))
        Int(id)
    end
end

function _gaussian_rq_options(scale, seed, response, trait)
    scale = Symbol(scale)
    scale in (:normal, :uniform) || throw(ArgumentError("scale must be :normal or :uniform"))
    isnothing(seed) || seed isa Integer || throw(ArgumentError("seed must be an integer"))
    isnothing(response) || isnothing(trait) ||
        throw(ArgumentError("supply only one of response and trait"))
    return scale, isnothing(response) ? trait : response
end

function _gaussian_rq_report(fit, row_ids, labels, ids, measured, mask, z; scale, seed)
    normal = Normal()
    observed = [mask[i] ? Float64(measured[i]) : 0.0 for i in eachindex(row_ids)]
    limits = [mask[i] ? cdf(normal, z[i]) : missing for i in eachindex(row_ids)]
    u = [ismissing(v) ? missing : clamp(v, eps(Float64), 1 - eps(Float64)) for v in limits]
    value = scale === :uniform ? copy(u) :
        [ismissing(v) ? missing : quantile(normal, v) for v in u]
    n = length(row_ids)
    rows = (; var".row" = row_ids, trait = labels[ids], trait_id = ids,
            family_id = zeros(Int, n), family = fill("gaussian", n), link_id = zeros(Int, n),
            observed, cdf_lower = limits, cdf_upper = copy(limits), u, residual = value,
            status = [present ? "ok" : "missing_response" for present in mask],
            scale = fill(string(scale), n), method = fill("exact_family_cdf", n),
            seed = fill(isnothing(seed) ? missing : seed, n))
    return _DiagnosticResidualReport(rows, fit)
end

function _gaussian_diagnostic_residuals(object::_GaussianDiagnosticFit;
                                        scale = :normal, seed = nothing,
                                        response = nothing, trait = nothing)
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    data = _diagnostic_training(object)
    p = length(data.labels)
    ids = _diagnostic_response_ids(selector, data.labels)
    indices = filter(i -> mod1(i, p) in ids, data.order)
    mask = _training_gaussian_mask(data.fit, data.Y)
    mask === nothing && (mask = .!ismissing.(data.Y))
    z = residuals(data.fit, data.Y; type = :dunnsmyth, X = data.X)
    row_ids = invperm(data.order)[indices]
    return _gaussian_rq_report(object, row_ids, data.labels, mod1.(indices, p),
                               data.Y[indices], mask[indices], z[indices]; scale, seed)
end

"""
    residuals(fit::GllvmFit; type=:randomized_quantile, scale=:normal,
              response=nothing, seed=nothing)

Return a rowwise Gaussian residual report for a retained long formula fit.
Extract its rows with `diagnostic_table(report)`. Wide Gaussian fits also accept
this explicit type and continue to return a matrix by default.
"""
function residuals(fit::GllvmFit; type = :randomized_quantile, kwargs...)
    Symbol(type) === :simulation_rank && return _ordinary_gaussian_rank(fit; kwargs...)
    Symbol(type) === :randomized_quantile ||
        throw(ArgumentError("supply the response matrix for native residual types"))
    return _gaussian_diagnostic_residuals(fit; kwargs...)
end

"""
    residuals(fit::GaussianSourcesFit; type=:randomized_quantile,
              scale=:normal, response=nothing, trait=nothing, seed=nothing,
              nsim=nothing, ndraws=nothing, condition_on_RE=true)

Report exact Gaussian CDF residuals on the training rows of a quoted
relationship or kernel fit. The residuals use the conditional training
mean and observation SD. Use `diagnostic_table(report)` for the fitted
row numbers and response labels, or `scale = :uniform` for the CDF
values. Select responses with `response` or `trait`.

The Gaussian CDF has no randomized interval. For simulation ranks use
`type = :simulation_rank` with `nsim` or `ndraws`. The default holds
the source effects fixed. With a seed, rank randomization uses a separate
stream beginning at `seed + 1`. Simulation arguments have no effect on
exact residuals.
"""
function residuals(fit::GaussianSourcesFit; type=:randomized_quantile, scale=:normal,
                   response=nothing, trait=nothing, seed=nothing, nsim=nothing,
                   ndraws=nothing, condition_on_RE::Bool=true)
    mode = _twolevel_residual_option(type, ("randomized_quantile", "simulation_rank"), "type")
    scale = _twolevel_residual_option(scale, ("normal", "uniform"), "scale")
    r_seed = _coefficient_seed(seed)
    scale, selector = _gaussian_rq_options(scale, r_seed, response, trait)
    frame, y = fit.prediction_frame, fit.observed_response
    frame !== nothing && y !== nothing ||
        throw(ArgumentError("Gaussian source residuals require a quoted fit with retained responses."))

    labels = frame.responses
    ids = mod1.(frame.order, length(labels))
    rows = eachindex(frame.order)
    if selector !== nothing
        keys = selector isa Union{AbstractString,Symbol,Real,Missing} ? (selector,) : selector
        selected = Set(string(key) for key in keys if !ismissing(key))
        rows = findall(i -> labels[i] in selected, ids)
        isempty(rows) && throw(ArgumentError("No fitted rows matched the requested response names."))
    end
    cells = frame.order[rows]
    observed = y[cells]
    if mode == "simulation_rank"
        draws = _diagnostic_draw_count(nsim, ndraws)
        rank_seed = r_seed === nothing ? nothing : _coefficient_seed(r_seed + 1)
        samples = simulate(fit; nsim=draws, seed=r_seed, condition_on_RE)
        measured = ifelse.(isfinite.(observed), observed, missing)
        return _gaussian_rank_report(fit, rows, labels, ids[rows], measured, samples;
                                     scale, seed, rank_seed, condition_on_RE)
    end
    fit.sigma_eps > 0 || throw(ArgumentError("Gaussian source residuals require a positive observation SD."))
    mean = _source_conditional_mean(fit, fit.mean_design * fit.beta)
    z = (observed - mean[cells]) / fit.sigma_eps
    return _gaussian_rq_report(fit, rows, labels, ids[rows], observed, isfinite.(observed), z;
                               scale, seed)
end

_diagnostic_health(fit::GaussianSourcesFit) = _point_diagnostic_health(fit)

"""
    predictive_check(fit::GaussianSourcesFit; type=:rq_qq, response=nothing, seed=nothing)

Draw a normal Q–Q panel for each selected Gaussian response. The fitted
conditional residuals are available through `diagnostic_table(plot)`.
"""
function predictive_check(fit::GaussianSourcesFit; type=:rq_qq,
                          residual_type=:randomized_quantile, response=nothing,
                          trait=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                          condition_on_RE::Bool=true)
    _twolevel_residual_option(type, ("rq_qq",), "type")
    report = residuals(fit; type=residual_type, response, trait, seed,
                       nsim, ndraws, condition_on_RE)
    return _diagnostic_qq(report)
end

function _diagnostic_status_table(status)
    labels = sort!(unique(status))
    return (; status = labels, n = [count(==(label), status) for label in labels])
end

_diagnostic_health(fit::_GaussianDiagnosticFit) = check_gllvmTMB(fit; format = :table)

"""
    diagnostic_table(report; table=:data)

Extract rows, row-status counts, or Julia fit-health checks from a
residual report or predictive plot. Use `:row_status`, `:fit_health_status`, or
`:check_gllvmTMB` to select a summary.
"""
function diagnostic_table(report::_DiagnosticResidualReport; table = :data)
    kind = Symbol(table)
    kind === :data && return map(copy, report.rows)
    kind === :row_status && return _diagnostic_status_table(report.rows.status)
    if kind in (:check_gllvmTMB, :fit_health_status)
        health = _diagnostic_health(report.health)
        return kind === :check_gllvmTMB ? health : _diagnostic_status_table(health.status)
    end
    throw(ArgumentError("unknown diagnostic table: $table"))
end

diagnostic_table(plot::_DiagnosticQQPlot; kwargs...) = diagnostic_table(plot.report; kwargs...)

"""
    predictive_check(fit; type=:rq_qq, response=nothing, seed=nothing)

Draw a normal Q–Q plot of the fitted Gaussian diagnostic residuals by response.
Extract the original diagnostic rows with `diagnostic_table(plot)`. A retained
long fit is required. A wide Gaussian fit already retains the response matrix.
"""
function predictive_check(fit::_GaussianDiagnosticFit; type = :rq_qq,
                          residual_type = :randomized_quantile,
                          response = nothing, trait = nothing, seed = nothing, kwargs...)
    Symbol(type) === :rq_qq || throw(ArgumentError("the retained Gaussian plot supports type = :rq_qq"))
    return _diagnostic_qq(residuals(fit; type=residual_type, response, trait, seed, kwargs...))
end

function _diagnostic_qq(report::_DiagnosticResidualReport; by_family::Bool = false)
    rows = report.rows
    groups = by_family ? collect(zip(rows.trait_id, rows.family)) : rows.trait_id
    panels = map(sort!(unique(groups))) do group
        selected = findall(==(group), groups)
        sample = sort!(collect(skipmissing(rows.residual[selected])))
        n = length(sample)
        a = n <= 10 ? 3 / 8 : 1 / 2
        theoretical = [quantile(Normal(), (i - a) / (n + 1 - 2a)) for i in 1:n]
        i = first(selected)
        label = by_family ? "$(rows.trait[i]) · $(rows.family[i])" : rows.trait[i]
        (; label, sample, theoretical)
    end
    return _DiagnosticQQPlot(report, panels)
end

_xml_label(label) = replace(label, '&' => "&amp;", '<' => "&lt;", '>' => "&gt;")

_diagnostic_qq_title(fit) = fit isa PoissonFit ? "Poisson" : "Gaussian"
_diagnostic_qq_title(::IsdmFit) = "Integrated-source"
_diagnostic_qq_columns(fit, panels) = panels
_diagnostic_qq_columns(::IsdmFit, panels) = min(2, panels)
_diagnostic_qq_caption(fit, status) = "Missing responses omitted: $(count(==("missing_response"), status))"
_diagnostic_qq_caption(::IsdmFit, status) = "Retained fitted measurements: $(length(status))"

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_DiagnosticQQPlot)
    fit = plot.report.health
    panel_count = length(plot.panels)
    columns = max(1, _diagnostic_qq_columns(fit, panel_count))
    width = max(320, 260 * columns)
    height = 305 + 225 * max(0, cld(panel_count, columns) - 1)
    family = _diagnostic_qq_title(fit)
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height"
        width="$width" height="$height" role="img" aria-labelledby="title">
      <title id="title">$family residual Q–Q plot by response</title>
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" fill="#20313c">
      <text x="16" y="24" font-size="17">$family residual Q–Q plot</text>""")
    caption = _diagnostic_qq_caption(fit, plot.report.rows.status)
    axis_y = (height + 19) ÷ 2
    println(io, """<text x="16" y="43" font-size="12">$caption</text>
      <text transform="translate(13 $axis_y) rotate(-90)" text-anchor="middle" font-size="10">Diagnostic residual</text>""")
    for (i, panel) in pairs(plot.panels)
        left = 65 + 260 * mod(i - 1, columns)
        yshift = 225 * div(i - 1, columns)
        right = left + 172
        top, bottom = 76 + yshift, 245 + yshift
        midpoint = (left + right) ÷ 2
        label = _xml_label(panel.label)
        println(io, """<text x="$midpoint" y="$(68 + yshift)" text-anchor="middle" font-size="13">$label</text>
          <rect x="$left" y="$top" width="172" height="169" fill="#f5f7f9" stroke="#617381"/>
          <text x="$midpoint" y="$(280 + yshift)" text-anchor="middle" font-size="11">Normal quantile</text>""")
        if isempty(panel.sample)
            println(io, """<text x="$midpoint" y="$(160 + yshift)" text-anchor="middle" font-size="10">No observed responses</text>""")
            continue
        end
        xlim = max(1.0, maximum(abs, panel.theoretical))
        ylim = max(1.0, maximum(abs, panel.sample))
        xf(x) = round(left + (x + xlim) * (right - left) / (2xlim); digits = 2)
        yf(y) = round(bottom - (y + ylim) * (bottom - top) / (2ylim); digits = 2)
        for x in (-xlim, 0.0, xlim)
            xx = xf(x)
            tick = round(x; digits = 1)
            println(io, """<text x="$xx" y="$(261 + yshift)" text-anchor="middle" font-size="10">$tick</text>""")
        end
        for y in (-ylim, 0.0, ylim)
            yy = yf(y) + 3
            tick = round(y; digits = 1)
            println(io, """<text x="$(left-5)" y="$yy" text-anchor="end" font-size="10">$tick</text>""")
        end
        if length(panel.sample) >= 2
            xlo, xhi = quantile.(Ref(Normal()), (0.25, 0.75))
            ylo, yhi = Statistics.quantile(panel.sample, [0.25, 0.75])
            slope = (yhi - ylo) / (xhi - xlo)
            intercept = ylo - slope * xlo
            start = slope > 0 ? max(-xlim, (-ylim - intercept) / slope) : -xlim
            stop = slope > 0 ? min(xlim, (ylim - intercept) / slope) : xlim
            if start <= stop
                println(io, """<line x1="$(xf(start))" y1="$(yf(intercept + slope * start))"
                    x2="$(xf(stop))" y2="$(yf(intercept + slope * stop))" stroke="#8b5362"/>""")
            end
        end
        for (x, y) in zip(panel.theoretical, panel.sample)
            println(io, """<circle cx="$(xf(x))" cy="$(yf(y))" r="2.1" fill="#286879"/>""")
        end
    end
    println(io, "</g></svg>")
end

struct _DiagnosticRootogram{R,F}
    rows::R
    fit::F
end

function _diagnostic_interval_draw(lo, hi, stream)
    # A point interval does not advance R's random stream.
    u = lo == hi ? lo :
        lo + (hi - lo) * (stream === nothing ? rand(default_rng()) : _r_uniform!(stream))
    return clamp(u, eps(Float64), 1 - eps(Float64))
end

function _isdm_rq_bounds(y, eta, family, link, trials)
    isfinite(y) || return (missing, missing, "nonfinite_observed")
    y >= 0 && isinteger(y) || return (missing, missing, "invalid_observed")
    isnan(eta) && return (missing, missing, "nonfinite_residual")
    if family == 1
        trials > 0 || return (missing, missing, "missing_trials")
        y <= trials || return (missing, missing, "invalid_observed")
        link == 2 || return (missing, missing, "unknown_link")
        p = clamp(-expm1(-exp(eta)), eps(Float64), 1 - eps(Float64))
        law = Binomial(trials, p)
    elseif family == 2
        mu = exp(eta)
        isinf(mu) && return (0.0, 0.0, "ok")
        law = Poisson(mu)
    else
        return (missing, missing, "unsupported_family")
    end
    return (iszero(y) ? 0.0 : cdf(law, y - 1), cdf(law, y), "ok")
end

"""
    residuals(fit::IsdmFit; type=:randomized_quantile, scale=:normal,
              response=nothing, trait=nothing, seed=nothing, nsim=nothing,
              ndraws=nothing, condition_on_RE=true)

Return exact randomized quantile residuals for the fitted Poisson count
and Bernoulli detection rows. Read the CDF bounds, residuals and fitted-row
labels with [`diagnostic_table`](@ref). Select labels with `response` or
`trait`. An explicit seed uses the pinned R uniform stream after selecting
rows. The residuals condition on the fitted unit modes. `nsim`, `ndraws`
and `condition_on_RE` have no effect for exact residuals.

Use `type = :simulation_rank` to rank each observation against `nsim`
simulations (default 50), with the fitted modes held fixed by default.
Set `condition_on_RE = false` to redraw the unit effects. For a seeded
call, ties use a separate R uniform stream initialized with `seed + 1`.
"""
function residuals(fit::IsdmFit; type=:randomized_quantile, scale=:normal,
                   response=nothing, trait=nothing, seed=nothing, nsim=nothing,
                   ndraws=nothing, condition_on_RE::Bool=true)
    type isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("Supply an integrated-source residual type name."))
    kind = Symbol(type)
    kind in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("Use type = :randomized_quantile or :simulation_rank."))
    scale, selector = _gaussian_rq_options(scale, nothing, response, trait)
    rseed = _coefficient_seed(seed)
    tab = fit.table
    metadata = _isdm_diagnostic_rows(tab, selector)
    rows, ids, links, observed = metadata.var".row", metadata.family_id, metadata.link_id, metadata.observed
    n = length(rows)
    if kind === :simulation_rank
        return _isdm_simulation_rank(fit, metadata; scale, seed=rseed, nsim, ndraws, condition_on_RE)
    end
    bounds = _isdm_rq_bounds.(observed, fit.eta[rows], ids, links, tab.n_trials[rows])
    lower = [entry[1] for entry in bounds]
    upper = [entry[2] for entry in bounds]
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    u = [ismissing(lo) ? missing : _diagnostic_interval_draw(lo, hi, stream)
         for (lo, hi) in zip(lower, upper)]
    values = scale === :uniform ? copy(u) :
        [ismissing(x) ? missing : quantile(Normal(), x) for x in u]
    data = (; metadata..., cdf_lower = lower, cdf_upper = upper,
            u, residual = values, status = last.(bounds), scale = fill(string(scale), n),
            method = fill("exact_family_cdf", n), seed = fill(something(rseed, missing), n))
    return _DiagnosticResidualReport(data, fit)
end

function _isdm_simulation_rank(fit, metadata; scale, seed, nsim, ndraws, condition_on_RE)
    draws = _diagnostic_draw_count(nsim, ndraws)
    tiebreak_seed = seed === nothing ? nothing : _coefficient_seed(seed + 1)
    simulations = simulate(fit; nsim=draws, seed, condition_on_RE)
    rows = metadata.var".row"
    n = length(rows)
    status = fill("ok", n)
    u = Vector{Union{Missing,Float64}}(missing, n)
    stream = tiebreak_seed === nothing ? nothing : _RUniformStream(tiebreak_seed)
    for (i, row) in pairs(rows)
        y = metadata.observed[i]
        if !isfinite(y)
            status[i] = "nonfinite_observed"
            continue
        end
        draws_at_row = view(simulations, row, :)
        if !all(isfinite, draws_at_row)
            status[i] = "nonfinite_simulation"
            continue
        end
        less = count(<(y), draws_at_row)
        tied = count(==(y), draws_at_row)
        q = stream === nothing ? rand(default_rng()) : _r_uniform!(stream)
        u[i] = clamp((less + q * (tied + 1)) / (draws + 1), eps(Float64), 1 - eps(Float64))
    end
    values = scale === :uniform ? copy(u) :
        [ismissing(x) ? missing : quantile(Normal(), x) for x in u]
    data = (; metadata..., cdf_lower = fill(missing, n), cdf_upper = fill(missing, n),
            u, residual = values, status, scale = fill(string(scale), n),
            method = fill("simulation_rank_residuals", n), nsim = fill(draws, n),
            seed = fill(something(seed, missing), n), condition_on_RE = fill(condition_on_RE, n))
    return _DiagnosticResidualReport(data, fit)
end

_diagnostic_health(fit::IsdmFit) = _point_diagnostic_health(fit)

"""
    residuals(fit::ZiFit; rule = :gllvmtmb, y = nothing, type = :randomized_quantile,
              scale = :normal, seed = nothing, response = nothing, trait = nothing,
              response_names = nothing, row_order = nothing, nsim = nothing,
              ndraws = nothing, condition_on_RE = true, unit_order = nothing)

Report conditional randomized quantile residuals and their CDF bounds for
zero-inflated Poisson, NB2, and grouped binomial fits. Read the fitted row
numbers, response labels and values with [`diagnostic_table`](@ref).
A signed integer `seed` reproduces the pinned R uniform stream, with response
selection applied before drawing. Without a seed, use Julia's default RNG.

Wide and long formula fits retain their training matrix and response labels.
For a matrix fit supply the original response-by-unit matrix as `y`.
With an explicit `y` on a long fit, pass `response_names` to use fitted labels
instead of the default positional names.
For a matrix made from long data, pass `row_order` as the permutation from
input rows to column-major grid indices before response filtering. Zero-trial
grouped binomial cells are omitted before row numbering and consume no draws.
Use `type = :simulation_rank` to rank the measurements against
`nsim` simulated draws (default 50). For these ranks, new scores can
be redrawn with `condition_on_RE = false`.

Use `scale = :uniform` to read the randomized probabilities, or
`residuals(fit, y)` for the native Julia residual matrix.
"""
function residuals(fit::ZiFit; rule=:gllvmtmb, y=nothing, type=:randomized_quantile,
                   scale=:normal, seed=nothing, response=nothing, trait=nothing,
                   response_names=nothing, row_order=nothing, nsim=nothing, ndraws=nothing,
                   condition_on_RE::Bool=true, unit_order=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the zero-inflated report."))
    type isa Union{Symbol,AbstractString} || throw(ArgumentError("Supply a residual type name."))
    kind = Symbol(type)
    kind in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("Use type = :randomized_quantile or :simulation_rank."))
    if kind === :randomized_quantile && !all(isnothing, (nsim, ndraws, unit_order))
        throw(ArgumentError("nsim, ndraws and unit_order require type = :simulation_rank."))
    end
    scale isa Union{Symbol,AbstractString} || throw(ArgumentError("Use scale = :normal or :uniform."))
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    rseed = _zi_seed(seed)
    use_fitted_labels = response_names === nothing && fit.training !== nothing &&
                        (y === nothing || fit.training.is_wide)
    y = _zi_training_counts(fit, y)
    p = size(y, 1)
    labels = if use_fitted_labels
        fit.training.responses
    else
        _bridge_prediction_names(response_names, p, "trait")
    end
    selected = _diagnostic_response_ids(selector, labels)
    indices = _zi_fitted_cells(fit, y, row_order)
    rows = findall(i -> mod1(i, p) in selected, indices)
    cells = indices[rows]
    ids = mod1.(cells, p)
    n = length(rows)
    family_id = fit.family === :zi_poisson ? 17 : fit.family === :zi_nbinom2 ? 18 : 19
    observed = Float64.(y[cells])
    metadata = (; var".row" = rows, trait = labels[ids], trait_id = ids,
                family_id = fill(family_id, n), family = fill(string(fit.family), n),
                link_id = zeros(Int, n), observed)
    if kind === :simulation_rank
        draws = _diagnostic_draw_count(nsim, ndraws)
        draws <= typemax(Int32) || throw(ArgumentError("nsim must fit in an R signed integer."))
        rank_seed = isnothing(rseed) ? nothing : _coefficient_seed(rseed + 1)
        simulations = _zi_simulation_draws(fit, y, indices, draws, rseed, condition_on_RE, unit_order)
        random = isnothing(rank_seed) ? rand(default_rng(), n) : _coefficient_r_uniforms(rank_seed, n)
        u = map(rows, observed, random) do row, value, uniform
            sample = view(simulations, row, :)
            rank = count(<(value), sample) + uniform * (count(==(value), sample) + 1)
            clamp(rank / (draws + 1), eps(Float64), 1 - eps(Float64))
        end
        values = scale === :uniform ? copy(u) : quantile.(Ref(Normal()), u)
        data = (; metadata..., cdf_lower = fill(missing, n), cdf_upper = fill(missing, n),
                u, residual = values, status = fill("ok", n), scale = fill(string(scale), n),
                method = fill("simulation_rank_residuals", n), nsim = fill(draws, n),
                seed = fill(isnothing(rseed) ? missing : rseed, n),
                condition_on_RE = fill(condition_on_RE, n))
        return _DiagnosticResidualReport(data, fit)
    end
    eta = predict(fit, y; type=:link)
    bounds = map(cells) do cell
        response, unit = Tuple(CartesianIndices(y)[cell])
        dist = _zi_count_distribution(fit, eta[cell], response, unit)
        _zi_cdf_bounds(dist, y[cell], fit.zi[response])
    end
    lower, upper = first.(bounds), last.(bounds)
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    u = [_diagnostic_interval_draw(lo, hi, stream) for (lo, hi) in zip(lower, upper)]
    values = scale === :uniform ? copy(u) : quantile.(Ref(Normal()), u)
    data = (; metadata..., cdf_lower = lower, cdf_upper = upper, u, residual = values,
            status = fill("ok", n), scale = fill(string(scale), n),
            method = fill("exact_family_cdf", n), seed = fill(isnothing(rseed) ? missing : rseed, n))
    return _DiagnosticResidualReport(data, fit)
end

_diagnostic_health(fit::ZiFit) = _point_diagnostic_health(fit)

_diagnostic_health(fit::PoissonFit) = _point_diagnostic_health(fit)

function _point_diagnostic_health(fit)
    value = fit.converged ? "converged" : "not_converged"
    return (; component = ["convergence_status"], status = [fit.converged ? "PASS" : "WARN"],
            value = [value], threshold = ["converged"], message = ["Fitted convergence verdict"],
            action = ["Inspect the optimizer result"])
end

function _poisson_diagnostic_cells(fit, y, response_names, response, trait, mask)
    fit.link isa LogLink || throw(ArgumentError("Poisson diagnostic reports require a log link"))
    (fit.weights === nothing || all(isone, fit.weights)) ||
        throw(ArgumentError("Poisson diagnostic reports require unit weights"))
    isnothing(response) || isnothing(trait) ||
        throw(ArgumentError("supply only one of response and trait"))
    p = size(fit.Λ, 1)
    size(y, 1) == p || throw(DimensionMismatch("y must have $p response rows"))
    labels = isnothing(response_names) ? string.(1:p) : string.(collect(response_names))
    length(labels) == p && allunique(labels) ||
        throw(ArgumentError("response_names must give one distinct name per row of y"))
    if mask === nothing && _is_poisson_aghq(fit) && size(y) == size(fit.integration.data.responses)
        mask = fit.integration.data.mask
    end
    observed = _resolve_obs_mask_cells(mask, y)
    observed === nothing && (observed = trues(size(y)))
    _check_predict_response_support(fit, y, observed)
    counts, _ = _laplace_count_postfit(y; mask = observed)
    ids = _diagnostic_response_ids(isnothing(response) ? trait : response, labels)
    indices = filter(i -> mod1(i, p) in ids, LinearIndices(counts)[:])
    return (; counts, observed, indices, labels, p)
end

_diagnostic_rng(::Nothing) = default_rng()
_diagnostic_rng(seed::Integer) = Xoshiro(seed)
_diagnostic_rng(seed) = throw(ArgumentError("seed must be an integer"))

"""
    residuals(fit::PoissonFit; y, type=nothing, rule=:native, scale=:normal,
              response_names=nothing, response=nothing, trait=nothing, seed=nothing,
              mask=nothing, offset=nothing, X_lv=nothing, unit_names=nothing,
              nsim=nothing, ndraws=nothing, condition_on_RE=nothing)

Use the training response-by-unit matrix `y` to report conditional Poisson
CDF bounds and randomized residuals. With the native rule, omitting `type`
selects `:randomized_quantile`. The report enumerates cells in Julia column
order. Pass response labels in `response_names` and select a subset with
`response` or `trait`. A seed repeats Julia's draws. Use `mask` to mark
observed cells. The native report forwards `offset` and `X_lv` to native
prediction. For the ordinary residual matrix, use `residuals(fit, y)`.

Use `rule = :gllvmtmb_julia` for the R Julia-engine response residual matrix,
or add `type = :pearson` to standardize by the conditional SD. For either
matrix type, supply only the original `y`, `type` and an optional `mask`
with the rule. Use `type = :simulation_rank` with the same rule for a seeded
rank report. That report allows `unit_names` and uses `nsim`, then `ndraws`,
then 250 for the draw count. It requires conditional training draws
and refuses explicit `offset` and `X_lv`.
"""
function residuals(fit::PoissonFit; y::AbstractMatrix, type = nothing, rule = :native,
                   scale = :normal, response_names = nothing, response = nothing,
                   trait = nothing, seed = nothing, mask = nothing, offset = nothing,
                   X_lv = nothing, unit_names = nothing, nsim = nothing, ndraws = nothing,
                   condition_on_RE = nothing)
    if rule === :gllvmtmb_julia && type !== nothing && Symbol(type) === :simulation_rank
        all(isnothing, (offset, X_lv)) || throw(ArgumentError(
            "The R Julia-engine rank report uses the retained training model."))
        return _bridge_poisson_rank(fit, y; nsim, ndraws, seed, scale, response, trait,
            condition_on_RE = something(condition_on_RE, true), mask, response_names, unit_names)
    end
    all(isnothing, (unit_names, nsim, ndraws, condition_on_RE)) ||
        throw(ArgumentError("These arguments require the R Julia-engine simulation-rank rule."))
    if rule !== :native
        kind = _bridge_residual_type(rule, type)
        all(isnothing, (response_names, response, trait, seed, offset, X_lv)) && scale === :normal ||
            throw(ArgumentError("Use only y, type and mask with rule = :gllvmtmb_julia."))
        mean = predict(fit; y, mask)
        divisor = kind === :pearson ? sqrt.(mean) : 1.0
        return _bridge_observed_residuals(y, mean, divisor, mask)
    end
    (type === nothing || Symbol(type) === :randomized_quantile) ||
        throw(ArgumentError("the Poisson report requires type = :randomized_quantile"))
    scale = Symbol(scale)
    scale in (:normal, :uniform) || throw(ArgumentError("scale must be :normal or :uniform"))
    rng = _diagnostic_rng(seed)
    data = _poisson_diagnostic_cells(fit, y, response_names, response, trait, mask)
    μ = predict(fit, data.counts; type = :response, mask = data.observed, offset, X_lv)
    return _poisson_cdf_report(fit, data, μ, () -> rand(rng); scale, seed)
end

function _poisson_cdf_report(fit, data, μ, uniform; scale, seed, row_ids=data.indices)
    n = length(data.indices)
    lower = Vector{Union{Missing,Float64}}(missing, n)
    upper = copy(lower)
    u = copy(lower)
    values = copy(lower)
    observed = zeros(Float64, n)
    status = fill("missing_response", n)
    normal = Normal()
    for (j, i) in pairs(data.indices)
        data.observed[i] || continue
        k = data.counts[i]
        observed[j] = k
        if !isfinite(μ[i]) || μ[i] < 0
            status[j] = "nonfinite_residual"
            continue
        end
        law = Poisson(μ[i])
        lo, hi = cdf(law, k - 1), cdf(law, k)
        lower[j], upper[j] = lo, hi
        prob = clamp(lo == hi ? lo : lo + (hi - lo) * uniform(), eps(Float64), 1 - eps(Float64))
        u[j] = prob
        values[j] = scale === :uniform ? prob : quantile(normal, prob)
        status[j] = "ok"
    end
    ids = mod1.(data.indices, data.p)
    rows = (; var".row" = row_ids, trait = data.labels[ids], trait_id = ids,
            family_id = fill(2, n), family = fill("poisson", n), link_id = zeros(Int, n),
            observed, cdf_lower = lower, cdf_upper = upper, u, residual = values, status,
            scale = fill(string(scale), n), method = fill("exact_family_cdf", n),
            seed = fill(isnothing(seed) ? missing : seed, n))
    return _DiagnosticResidualReport(rows, fit)
end

function _diagnostic_draw_count(nsim, ndraws)
    isnothing(nsim) || isnothing(ndraws) || nsim == ndraws ||
        throw(ArgumentError("nsim and ndraws must agree when supplied together"))
    count = isnothing(nsim) ? something(ndraws, 50) : nsim
    count isa Integer && 2 <= count <= typemax(Int) ||
        throw(ArgumentError("nsim or ndraws must be a whole number of at least 2"))
    return Int(count)
end

function _poisson_rootogram(fit, data, rng, draws, max_count, condition_on_RE; offset, X_lv)
    auto = isnothing(max_count)
    limit = auto ? 100 : max_count
    limit isa Integer && 0 <= limit <= typemax(Int) - 2 ||
        throw(ArgumentError("max_count must be a nonnegative integer"))
    cells = filter(i -> data.observed[i], data.indices)
    isempty(cells) && throw(ArgumentError("the rootogram requires observed counts in the selected responses"))
    groups = unique(mod1.(cells, data.p))
    group_cells = [filter(i -> mod1(i, data.p) == group, cells) for group in groups]
    maximum_seen = maximum(i -> data.counts[i], cells)
    simulations = zeros(Int, limit + 2, length(groups))
    bin(k) = min(k, limit + 1) + 1
    if condition_on_RE
        means = predict(fit, data.counts; type = :response, mask = data.observed, offset, X_lv)
        laws = [Poisson.(means[indices]) for indices in group_cells]
        for _ in 1:draws, j in eachindex(laws), law in laws[j]
            k = rand(rng, law)
            simulations[bin(k), j] += 1
            maximum_seen = max(maximum_seen, k)
        end
    else
        for _ in 1:draws
            sample = simulate(fit, size(data.counts, 2); rng, offset, X_lv)
            for (j, indices) in pairs(group_cells), i in indices
                k = sample[i]
                simulations[bin(k), j] += 1
                maximum_seen = max(maximum_seen, k)
            end
        end
    end
    if auto
        maximum_seen > limit && @warn "Auto max_count capped at 100. Larger counts are pooled."
        limit = min(limit, maximum_seen)
    end
    bins = limit + 2
    observed = zeros(Int, bins, length(groups))
    for (j, indices) in pairs(group_cells), i in indices
        observed[bin(data.counts[i]), j] += 1
    end
    expected = vec(simulations[1:bins, :] ./ draws)
    seen = vec(observed)
    return (; trait = repeat(data.labels[groups]; inner = bins),
            family = fill("poisson", length(seen)),
            count_label = repeat([string.(0:limit); ">$limit"]; outer = length(groups)),
            count = repeat(0:(bins - 1); outer = length(groups)),
            observed = seen, expected, root_diff = sqrt.(seen) .- sqrt.(expected),
            nsim = fill(draws, length(seen)))
end

"""
    predictive_check(fit::PoissonFit; y, type=:rq_qq, response_names=nothing,
                     response=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                     condition_on_RE=true, max_count=nothing)

Draw a normal Q–Q plot of conditional residuals or a count `type=:rootogram`
by response. Supply the fitted response-by-unit matrix as `y`. The rootogram
uses 50 simulations by default and pools counts above `max_count` in a tail
bin. With `condition_on_RE=false`, it simulates new latent scores. Use
`diagnostic_table(plot)` to retrieve the plotted data. The positional
`predictive_check(fit, y)` still returns the native simulation summary.
"""
function predictive_check(fit::PoissonFit; y::AbstractMatrix, type = :rq_qq,
                          residual_type = :randomized_quantile, response_names = nothing,
                          response = nothing, trait = nothing, seed = nothing,
                          nsim = nothing, ndraws = nothing, condition_on_RE::Bool = true,
                          max_count = nothing, mask = nothing, offset = nothing, X_lv = nothing)
    kind = Symbol(type)
    draws = _diagnostic_draw_count(nsim, ndraws)
    if kind === :rq_qq
        return _diagnostic_qq(residuals(fit; y, type = residual_type, response_names,
                                        response, trait, seed, mask, offset, X_lv))
    end
    kind === :rootogram || throw(ArgumentError("Poisson predictive plot type must be :rq_qq or :rootogram"))
    data = _poisson_diagnostic_cells(fit, y, response_names, response, trait, mask)
    rng = _diagnostic_rng(seed)
    rows = _poisson_rootogram(fit, data, rng, draws, max_count, condition_on_RE; offset, X_lv)
    return _DiagnosticRootogram(rows, fit)
end

function diagnostic_table(plot::_DiagnosticRootogram; table = :data)
    kind = Symbol(table)
    kind === :data && return map(copy, plot.rows)
    kind === :row_status && return (; status = ["not_recorded"], n = [length(plot.rows.count)])
    health = _diagnostic_health(plot.fit)
    kind === :check_gllvmTMB && return health
    kind === :fit_health_status && return _diagnostic_status_table(health.status)
    throw(ArgumentError("unknown diagnostic table: $table"))
end

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_DiagnosticRootogram)
    rows = plot.rows
    labels = unique(rows.trait)
    columns = min(3, length(labels))
    width = max(460, 50 + 265 * columns)
    height = 58 + 220 * cld(length(labels), columns)
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height"
        width="$width" height="$height" role="img" aria-labelledby="title">
      <title id="title">Poisson rootogram by response</title>
      <rect width="$width" height="$height" fill="white"/>
      <g font-family="sans-serif" fill="#20313c">
      <text x="16" y="24" font-size="17">Poisson rootogram against fitted-model draws</text>
      <text x="16" y="43" font-size="12">$(first(rows.nsim)) simulations · sqrt(observed) − sqrt(expected)</text>""")
    ylimit = max(1.0, maximum(abs, rows.root_diff))
    for (j, trait) in pairs(labels)
        ids = findall(==(trait), rows.trait)
        left = 55 + 265 * mod(j - 1, columns)
        panel_top = 76 + 220 * div(j - 1, columns)
        baseline = panel_top + 65
        center = left + 110
        label = _xml_label(trait)
        step = 220 / length(ids)
        bar_width = 0.78 * step
        println(io, """<text x="$center" y="$(panel_top-9)" text-anchor="middle" font-size="13">$label</text>
            <rect x="$left" y="$panel_top" width="220" height="130" fill="#f5f7f9" stroke="#617381"/>
            <line x1="$left" y1="$baseline" x2="$(left+220)" y2="$baseline" stroke="#617381"/>
            <text x="$center" y="$(panel_top+180)" text-anchor="middle" font-size="11">Count</text>""")
        for error in (-ylimit, 0.0, ylimit)
            y = baseline - 65 * error / ylimit + 3
            tick = round(error; digits = 1)
            println(io, """<text x="$(left-5)" y="$y" text-anchor="end" font-size="10">$tick</text>""")
        end
        stride = max(1, cld(length(ids), 9))
        for (position, i) in pairs(ids)
            x = left + (position - 0.5) * step
            dy = 65 * rows.root_diff[i] / ylimit
            y = baseline - max(0, dy)
            binlabel = _xml_label(rows.count_label[i])
            println(io, """<rect class="count-bin" x="$(x-bar_width/2)" y="$y"
                width="$bar_width" height="$(abs(dy))" fill="#286879"><title>$binlabel</title></rect>""")
            if position == length(ids) || (mod(position - 1, stride) == 0 && position <= length(ids) - stride)
                println(io, """<text transform="translate($x $(panel_top+140)) rotate(45)"
                    font-size="10">$binlabel</text>""")
            end
        end
    end
    println(io, "</g></svg>")
end

include("r_api_response_kernel_diagnostics.jl")

include("r_api_isdm_predictive.jl")
