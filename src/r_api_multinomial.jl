export multinomial

struct _FormulaMultinomial
    baseline::Union{Nothing,String}
end

"""
    multinomial(; link = "logit", baseline = nothing)

Construct the baseline-category logit family for a fixed-effect, single-response
long-table `gllvm` formula. Omit `baseline` to use the first observed category
in the response's level order. Pass an existing category to change the
reference. A plain string column uses sorted levels. Use a categorical
column to supply a different level order.
"""
function multinomial(; link = "logit", baseline = nothing)
    (link isa LogitLink || isequal(link, "logit")) ||
        throw(ArgumentError("multinomial supports only the baseline-category logit link."))
    baseline isa Union{Nothing,AbstractString,Symbol,Real} ||
        throw(ArgumentError("multinomial requires one category value or baseline = nothing."))
    baseline isa Real && !isfinite(baseline) &&
        throw(ArgumentError("The multinomial baseline must be a finite category value."))
    return _FormulaMultinomial(baseline === nothing ? nothing : _multinomial_label(baseline))
end

_multinomial_label(x) = string(x)
_multinomial_label(x::Bool) = x ? "TRUE" : "FALSE"

struct _MultinomialFormulaFit{U}
    fit::MultinomialFit
    design::Matrix{Float64}
    observed::Vector{Int}
    fit_rows::Vector{Int}
    units::Vector{U}
    response_label::String
    categories::Vector{String}
    unit_key::Symbol
    response_key::Symbol
    fixed_names::Vector{String}
    fixed_order::Vector{Int}
    anchor_weights::Union{Nothing,Vector{Float64}}
    weighted_objective::Bool
    fixed_vcov::Union{Nothing,Matrix{Float64}}
end

function _fit_multinomial_formula(formula::Expr, data; response = nothing, unit = nothing, kwargs...)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ && formula.args[2] isa Symbol ||
        throw(ArgumentError("Use one categorical measurement column on the left-hand side."))
    _, value, rhs = formula.args
    response_key = response === nothing ? :response : Symbol(response)
    terms = _compoisson_formula_terms(rhs)
    response_interaction(t) = Meta.isexpr(t, :call, 3) && first(t.args) === :(:) &&
        _compoisson_formula_terms(t.args[2]) == [0, response_key] && t.args[3] isa Symbol
    if response_key in terms
        all(t -> t in (0, response_key) || response_interaction(t), terms) ||
            throw(ArgumentError("With 0 + response, write separate category slopes as ((0 + response):x)."))
    end
    fixed = [response_interaction(t) ? t.args[3] : t for t in terms]
    model = _quoted_kernel_mean(value, fixed, response_key)
    return _fit_multinomial_formula(model, data; response = response_key, unit, kwargs...)
end

function _fit_multinomial_formula(formula::FormulaTerm, data; family::_FormulaMultinomial,
                                  response = nothing, unit = nothing, K = _FORMULA_K_UNSET,
                                  contrasts = Dict{Symbol,Any}(), missing = miss_control(),
                                  se::Bool = true, weights = nothing, kwargs...)
    isempty(kwargs) || throw(ArgumentError("Unsupported multinomial fit options: $(join(keys(kwargs), ", "))."))
    (K === _FORMULA_K_UNSET || isequal(K, 0)) ||
        throw(ArgumentError("This multinomial formula fits fixed effects only. Use K = 0 or omit K."))
    missing isa MissControl && missing.predictor == "fail" &&
        missing.response in ("drop", "include") && missing.engine == "laplace" ||
        throw(ArgumentError("Use the drop or include response policy with predictor = \"fail\"."))
    formula.lhs isa Term && !StatsModels.omitsintercept(formula.rhs) ||
        throw(ArgumentError("Use one categorical measurement column and include an intercept."))
    cols = Tables.columntable(data)
    value_key = formula.lhs.sym
    unit_key = unit === nothing ? :unit : Symbol(unit)
    response_key = response === nothing ? :response : Symbol(response)
    selectors = (value_key, response_key, unit_key)
    allunique(selectors) && all(key -> hasproperty(cols, key), selectors) &&
        !(unit_key in (:category, :est) || response_key in (:category, :est)) ||
        throw(ArgumentError("Use distinct measurement, response and unit columns. Reserve category and est for prediction."))
    predictors = StatsModels.termvars(formula.rhs)
    all(key -> hasproperty(cols, key), predictors) ||
        throw(ArgumentError("Data is missing a predictor named in the formula."))
    raw = getproperty(cols, value_key)
    measured_rows = findall(!ismissing, raw)
    isempty(measured_rows) && throw(ArgumentError("No measured categories remain."))
    include_missing = missing.response == "include"
    kept = include_missing ? cols : map(col -> col[measured_rows], cols)
    fit_rows = include_missing ? measured_rows : collect(eachindex(measured_rows))
    responses = getproperty(kept, response_key)
    units = getproperty(kept, unit_key)
    length(unique(responses)) == 1 && !any(ismissing, responses) ||
        throw(ArgumentError("This multinomial formula takes one response label."))
    !any(ismissing, units) ||
        throw(ArgumentError("Unit labels must be present on every measured row."))
    all(key -> !any(ismissing, getproperty(kept, key)), predictors) ||
        throw(ArgumentError("Multinomial predictors must be present on the measured rows."))

    measured = _multinomial_label.(raw[measured_rows])
    observed_labels = Set(measured)
    cats = filter(in(observed_labels), _multinomial_label.(StatsModels.levels(raw)))
    length(cats) >= 3 || throw(ArgumentError("Multinomial fitting requires at least three observed categories."))
    if family.baseline !== nothing
        family.baseline in cats || throw(ArgumentError("baseline must be an observed category."))
        cats = [family.baseline; filter(!=(family.baseline), cats)]
    end
    lookup = Dict(cat => i for (i, cat) in enumerate(cats))
    observed = [lookup[cat] for cat in measured]
    rhs = StatsModels.FormulaTerm(StatsModels.ConstantTerm(0), formula.rhs)
    cols_wide = _widen_narrow_integer_columns(kept)
    schema = StatsModels.schema(rhs, cols_wide, contrasts)
    applied = StatsModels.apply_schema(rhs, schema, StatsModels.StatisticalModel).rhs
    term_names = _response_kernel_coefnames(applied)
    slope_columns = findall(!=("(Intercept)"), term_names)
    design = Matrix{Float64}(StatsModels.modelmatrix(applied, cols_wide)[:, slope_columns])
    training_X = design[fit_rows, :]
    anchor_weights, weighted_objective = _multinomial_formula_weights(
        weights, length(raw), length(cats) - 1, measured_rows, include_missing)
    if weighted_objective
        @warn "Non-unit multinomial weights define a weighted estimating objective. Ordinary likelihood and covariance reports are unavailable."
    end
    native = anchor_weights === nothing ?
        fit_multinomial_gllvm(observed; X = training_X, n_categories = length(cats)) :
        _fit_weighted_multinomial(observed, training_X, length(cats), anchor_weights)
    response_label = string(first(responses))
    prefixes = [string(response_key, response_label, ":", category) for category in cats[2:end]]
    names = [prefixes; [string(prefix, ":", term_names[j]) for j in slope_columns for prefix in prefixes]]
    ncontrast = length(prefixes)
    nslopes = length(slope_columns)
    order = [collect(1:ncontrast);
             [ncontrast + (i - 1) * nslopes + j for j in 1:nslopes for i in 1:ncontrast]]
    result = _MultinomialFormulaFit(native, design, observed, fit_rows, collect(units),
                                    response_label, cats, unit_key, response_key, names, order,
                                    anchor_weights, weighted_objective, nothing)
    return se && !weighted_objective ? standard_errors(result) : result
end

_multinomial_formula_weights(::Nothing, n, contrasts, measured, include_missing) = (nothing, false)

function _multinomial_formula_weights(weights, n, contrasts, measured, include_missing)
    weights isa AbstractVector && length(weights) == n * contrasts ||
        throw(ArgumentError("Supply one weight per expanded contrast row; expected $(n * contrasts) weights."))
    expanded = reshape(collect(weights), contrasts, n)
    reported = expanded[:, measured]
    checked = include_missing ? expanded : reported
    all(w -> w isa Real && !(w isa Bool) && isfinite(Float64(w)) && w >= 0, checked) ||
        throw(ArgumentError("Retained multinomial weights must be finite nonnegative numbers."))
    anchors = Float64.(reported[1, :])
    active = any(w -> abs(w - 1) > sqrt(eps(Float64)), reported)
    return all(isone, anchors) ? (nothing, active) : (anchors, active)
end

function _multinomial_formula_vcov(fit, observed, design, order, weights)
    theta = fit.theta_packed
    blank = fill(NaN, length(theta), length(theta))
    isfinite(fit.loglik) && all(isfinite, theta) || return blank
    objective(par) = -_multinomial_loglik(observed, par, design, fit.n_categories, weights)
    information = ForwardDiff.hessian(objective, theta)
    all(isfinite, information) || return blank
    factor = cholesky(Symmetric(information); check = false)
    issuccess(factor) || return blank
    covariance = inv(factor)
    all(isfinite, covariance) || return blank
    return covariance[order, order]
end

function _require_unweighted_multinomial(fit::_MultinomialFormulaFit, caller)
    fit.weighted_objective && throw(ArgumentError(
        "$caller is unavailable for a non-unit weighted multinomial objective."))
    return nothing
end

function loglikelihood(fit::_MultinomialFormulaFit)
    _require_unweighted_multinomial(fit, "loglikelihood")
    return fit.fit.loglik
end
nobs(fit::_MultinomialFormulaFit) = length(fit.observed) * (length(fit.categories) - 1)
dof(fit::_MultinomialFormulaFit) = length(fit.fit.theta_packed)
aic(fit::_MultinomialFormulaFit; k::Real = 2) = k * dof(fit) - 2 * loglikelihood(fit)
bic(fit::_MultinomialFormulaFit) = log(nobs(fit)) * dof(fit) - 2 * loglikelihood(fit)

StatsAPI.coefnames(fit::_MultinomialFormulaFit) = copy(fit.fixed_names)

"""
    coef(fit::_MultinomialFormulaFit)

Return the fixed-effect logit contrasts with the intercepts first, followed
by one block of category contrasts per predictor column. Use `coefnames`
for the matching labels.
"""
function coef(fit::_MultinomialFormulaFit)
    return _GaussianNamedVector(fit.fit.theta_packed[fit.fixed_order], coefnames(fit))
end

"""
    vcov(fit::_MultinomialFormulaFit; corr = false)

Return the inverse observed information on the fitted fixed effects, with
the matching coefficient names on both axes. Use `corr = true` for the
coefficient correlation matrix. Fits with `se = false` provide point
estimates only.
"""
function vcov(fit::_MultinomialFormulaFit; corr::Bool = false)
    _require_unweighted_multinomial(fit, "vcov")
    covariance = fit.fixed_vcov
    covariance === nothing && throw(ArgumentError(
        "vcov needs standard errors. Call standard_errors(fit) to compute them at the fitted coefficients."))
    if any(!isfinite, covariance)
        @warn "The fitted multinomial coefficient information is not positive definite. Covariance is unavailable."
    end
    labels = coefnames(fit)
    values = corr ? _cov2cor(covariance) : copy(covariance)
    return _GaussianNamedMatrix(values, labels, Tuple(labels))
end

"""
    standard_errors(fit::_MultinomialFormulaFit)

Return the fit with its fixed-effect covariance evaluated at the fitted
coefficients. Use this after fitting with `se = false`.
"""
function standard_errors(fit::_MultinomialFormulaFit)
    _require_unweighted_multinomial(fit, "standard_errors")
    fit.fixed_vcov !== nothing && return fit
    design = view(fit.design, fit.fit_rows, :)
    covariance = _multinomial_formula_vcov(fit.fit, fit.observed, design, fit.fixed_order, fit.anchor_weights)
    return _MultinomialFormulaFit(fit.fit, fit.design, fit.observed, fit.fit_rows,
                                 fit.units, fit.response_label, fit.categories,
                                 fit.unit_key, fit.response_key, fit.fixed_names,
                                 fit.fixed_order, fit.anchor_weights, fit.weighted_objective, covariance)
end

stderror(fit::_MultinomialFormulaFit) =
    _GaussianNamedVector(sqrt.(diag(Matrix(vcov(fit)))), coefnames(fit))

function Base.show(io::IO, fit::_MultinomialFormulaFit)
    if fit.weighted_objective
        print(io, "MultinomialFit(weighted objective=", -fit.fit.loglik,
              fit.fit.converged ? ")" : ", NOT CONVERGED)")
    else
        show(io, fit.fit)
    end
end

"""
    predict(fit::_MultinomialFormulaFit; type = :link)

Report the training-row multinomial contrasts as columns keyed by unit,
response and category. Use `type = :response` for category probabilities,
including a row for the baseline.
"""
function predict(fit::_MultinomialFormulaFit, newdata_pos = nothing;
                 newdata = nothing, type = :link, se_fit::Bool = false)
    newdata_pos === nothing && newdata === nothing ||
        throw(ArgumentError("Multinomial formula prediction accepts fitted rows only."))
    se_fit && throw(ArgumentError("Multinomial formula prediction does not provide standard errors."))
    type in (:link, :response, "link", "response") ||
        throw(ArgumentError("Use type = :link or :response for multinomial formula prediction."))
    response_scale = Symbol(type) === :response
    n = length(fit.units)
    # The native prediction method uses the category vector only to size its output.
    rows = ones(Int, n)
    design = isempty(fit.design) ? nothing : fit.design
    if response_scale
        probabilities = predict(fit.fit, rows; type = :prob, X = design)
        estimates = vec(permutedims(dropdims(probabilities; dims = 1)))
        categories = fit.categories
    else
        contrasts = predict(fit.fit, rows; type = :link, X = design)
        estimates = vec(contrasts[2:end, :])
        categories = fit.categories[2:end]
    end
    ncat = length(categories)
    return NamedTuple{(fit.unit_key, fit.response_key, :category, :est)}(
        (repeat(fit.units; inner = ncat), fill(fit.response_label, n * ncat),
         repeat(categories, n), estimates))
end

fitted(fit::_MultinomialFormulaFit; type = :response, kwargs...) = predict(fit; type, kwargs...).est

# R's weighted sample.int orders probabilities with a descending heap sort.
# A stable sort would send the same uniform to a different category on ties.
function _multinomial_sample_order(probabilities)
    order = collect(eachindex(probabilities))
    for start in reverse(1:(length(order) ÷ 2))
        _multinomial_sift!(order, probabilities, start, length(order))
    end
    for stop in length(order):-1:2
        order[1], order[stop] = order[stop], order[1]
        _multinomial_sift!(order, probabilities, 1, stop - 1)
    end
    return order
end

function _multinomial_sift!(order, probabilities, parent, stop)
    while 2parent <= stop
        child = 2parent
        if child < stop && probabilities[order[child + 1]] < probabilities[order[child]]
            child += 1
        end
        probabilities[order[child]] < probabilities[order[parent]] || break
        order[child], order[parent] = order[parent], order[child]
        parent = child
    end
    return nothing
end

function _multinomial_sampling_table(probabilities)
    total = foldl(+, probabilities)
    isfinite(total) && total > 0 ||
        throw(ArgumentError("Multinomial simulation requires finite fitted probabilities."))
    normalized = probabilities ./ total
    order = _multinomial_sample_order(normalized)
    cumulative = Vector{Float64}(undef, length(order))
    mass = 0.0
    for i in eachindex(order)
        mass += normalized[order[i]]
        cumulative[i] = mass
    end
    return order, cumulative
end

function _multinomial_sample_category(table, uniform)
    order, cumulative = table
    return order[min(searchsortedfirst(cumulative, uniform), length(order))]
end

"""
    simulate(fit::_MultinomialFormulaFit, count = nothing; nsim = nothing, seed = nothing,
             newdata = nothing, condition_on_RE = false, rng = nothing)

Draw from the fitted categorical probabilities. The result has one column
per replicate and one row per retained observation and nonbaseline
contrast, in the same order as `predict(fit; type = :link)`. A baseline
draw sets all its contrasts to zero. A missing outcome retained by the
include policy leaves its entire contrast block missing in each replicate.

Set `seed` for the pinned R categorical stream or supply a Julia `rng`.
The two conditioning choices give the same draws because these models
have only fixed effects. Fresh-data simulation is unavailable.

Supply the replicate count as `count` or `nsim`. Omitting both draws
one replicate.
"""
function simulate(fit::_MultinomialFormulaFit, count = nothing; nsim = nothing, seed = nothing,
                  newdata = nothing, condition_on_RE::Bool = false,
                  rng::Union{Nothing,AbstractRNG} = nothing, kwargs...)
    haskey(kwargs, :n) && throw(ArgumentError("use nsim for the number of simulations"))
    isempty(kwargs) || @warn "simulate ignored unsupported arguments" arguments = keys(kwargs)
    count !== nothing && nsim !== nothing &&
        throw(ArgumentError("supply the simulation count once, positionally or as nsim"))
    draws = something(nsim, count, 1)
    draws isa Real && !(draws isa Bool) && isinteger(draws) && 1 <= draws <= typemax(Int32) ||
        throw(ArgumentError("nsim must be a positive integer in R's signed integer range"))
    newdata === nothing || throw(ArgumentError("Multinomial simulation accepts fitted rows only."))
    seed !== nothing && rng !== nothing && throw(ArgumentError("specify either seed or rng"))
    rseed = _coefficient_seed(seed)
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    native_rng = something(rng, default_rng())

    categories, observations = length(fit.categories), length(fit.units)
    contrasts = categories - 1
    probabilities = reshape(predict(fit; type = :response).est, categories, observations)
    tables = map(_multinomial_sampling_table, eachcol(probabilities))
    result = zeros(Float64, contrasts * observations, Int(draws))
    for draw in axes(result, 2), row in 1:observations
        uniform = stream === nothing ? rand(native_rng) : _r_uniform!(stream)
        category = _multinomial_sample_category(tables[row], uniform)
        if category > 1
            result[(row - 1) * contrasts + category - 1, draw] = 1
        end
    end

    length(fit.fit_rows) == observations && return result
    measured = falses(observations)
    measured[fit.fit_rows] .= true
    masked = repeat(.!measured; inner = contrasts)
    output = Matrix{Union{Missing,Float64}}(result)
    output[masked, :] .= missing
    return output
end

"""
    residuals(fit::_MultinomialFormulaFit; type = :randomized_quantile,
              scale = :normal, response = nothing, trait = nothing, seed = nothing,
              nsim = nothing, ndraws = nothing, condition_on_RE = true)

Report diagnostics for the fitted nonbaseline category indicators.
Unordered categories have no exact cumulative order. The default exact
report marks measured contrasts as `unsupported_family` and leaves the
residuals missing. Use `type = :simulation_rank` for residuals from the
simulated category indicators. Use `scale = :uniform` for the rank
probability instead of its standard-normal quantile.

Use `response` to select fitted contrast labels, for example
`"diet:frugivore"`. The alias `trait` takes the same labels. Seeded rank
diagnostics use `seed` for simulation and `seed + 1` for ties, after the
filter selects the contrast rows. Extract the fitted row identifiers and
status flags with [`diagnostic_table`](@ref).
"""
function StatsAPI.residuals(fit::_MultinomialFormulaFit; type = :randomized_quantile,
                            scale = :normal, response = nothing, trait = nothing,
                            seed = nothing, nsim = nothing, ndraws = nothing,
                            condition_on_RE::Bool = true)
    mode = Symbol(type)
    mode in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("type must be :randomized_quantile or :simulation_rank"))
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    seed = _coefficient_seed(seed)

    metadata, measured = _multinomial_diagnostic_rows(fit, selector)
    n = length(metadata.observed)
    fields = merge(metadata, (; cdf_lower = fill(missing, n), cdf_upper = fill(missing, n)))
    seeds = fill(something(seed, missing), n)
    if mode === :simulation_rank
        draws = _diagnostic_draw_count(nsim, ndraws)
        u, values = _multinomial_rank_residuals(fit, metadata.var".row", metadata.observed, measured;
                                                draws, seed, scale, condition_on_RE)
        report = merge(fields, (; u, residual = values,
                       status = ifelse.(measured, "ok", "missing_response"),
                       scale = fill(string(scale), n), method = fill("simulation_rank_residuals", n),
                       nsim = fill(draws, n), seed = seeds, condition_on_RE = fill(condition_on_RE, n)))
    else
        report = merge(fields, (; u = fill(missing, n), residual = fill(missing, n),
                       status = ifelse.(measured, "unsupported_family", "missing_response"),
                       scale = fill(string(scale), n), method = fill("exact_family_cdf", n),
                       seed = seeds))
    end
    return _DiagnosticResidualReport(report, fit)
end

function _multinomial_diagnostic_rows(fit, selector)
    contrast_labels = [string(fit.response_label, ':', category)
                       for category in fit.categories[2:end]]
    contrast_id = repeat(collect(eachindex(contrast_labels)), length(fit.units))
    labels = contrast_labels[contrast_id]
    selected = selector isa Union{Symbol,AbstractString} ? (selector,) : selector
    rows = selected === nothing ? collect(eachindex(labels)) : findall(in(string.(selected)), labels)
    isempty(rows) && throw(ArgumentError("No fitted contrast rows matched the response filter."))

    observed, measured = _multinomial_contrast_observations(fit, length(contrast_labels))
    observed, measured = observed[rows], measured[rows]
    n = length(rows)
    metadata = (; var".row" = rows, trait = labels[rows], trait_id = contrast_id[rows],
               family_id = fill(16, n), family = fill("family_id_16", n), link_id = zeros(Int, n),
               observed)
    return metadata, measured
end

function _multinomial_contrast_observations(fit, contrast_count)
    observed = zeros(Int, contrast_count * length(fit.units))
    measured = falses(length(fit.units))
    for (row, category) in zip(fit.fit_rows, fit.observed)
        measured[row] = true
        if category > 1
            observed[(row - 1) * contrast_count + category - 1] = 1
        end
    end
    return observed, repeat(measured; inner = contrast_count)
end

function _multinomial_rank_residuals(fit, rows, observed, measured;
                                       draws, seed, scale, condition_on_RE)
    rank_seed = seed === nothing ? nothing : _coefficient_seed(seed + 1)
    simulation = simulate(fit; nsim = draws, seed, condition_on_RE)
    eligible = findall(measured)
    random = rank_seed === nothing ? rand(default_rng(), length(eligible)) :
        _coefficient_r_uniforms(rank_seed, length(eligible))
    uniforms = Vector{Union{Missing,Float64}}(missing, length(rows))
    values = copy(uniforms)
    normal = Normal()
    for (i, uniform) in zip(eligible, random)
        sample = view(simulation, rows[i], :)
        y = observed[i]
        less = count(<(y), sample)
        ties = count(==(y), sample)
        u = clamp((less + uniform * (ties + 1)) / (draws + 1), eps(Float64), 1 - eps(Float64))
        uniforms[i] = u
        values[i] = scale === :uniform ? u : quantile(normal, u)
    end
    return uniforms, values
end

_diagnostic_health(fit::_MultinomialFormulaFit) = _point_diagnostic_health(fit.fit)

"""
    predictive_check(fit::_MultinomialFormulaFit; type = :rq_qq,
                     residual_type = :randomized_quantile, nsim = nothing,
                     seed = nothing, response = nothing)

Draw predictive checks for fitted nonbaseline category indicators.
Select `residual_type = :simulation_rank` to draw a Q–Q plot. The
default exact residual type is unavailable for unordered categories.
Use `type = :stat_grouped` for observed statistics and simulated
intervals, or `type = :dens_overlay` for densities of the observed and
simulated indicators. A count rootogram requires a count response.

Use `response` to select a fitted contrast such as `"diet:frugivore"`.
Use [`diagnostic_table`](@ref) to read the values behind the figure.
"""
function predictive_check(fit::_MultinomialFormulaFit; type = :rq_qq,
                          residual_type = :randomized_quantile,
                          response = nothing, trait = nothing, seed = nothing,
                          nsim = nothing, ndraws = nothing,
                          condition_on_RE::Bool = true,
                          group = nothing, stat = :mean, max_count = nothing)
    kind = Symbol(type)
    kind in (:rq_qq, :rootogram, :stat_grouped, :dens_overlay) ||
        throw(ArgumentError("Use type = :rq_qq, :rootogram, :stat_grouped or :dens_overlay."))
    residual_kind = Symbol(residual_type)
    residual_kind in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("Use residual_type = :randomized_quantile or :simulation_rank."))
    stat = Symbol(stat)
    stat in (:mean, :median, :zero_fraction) ||
        throw(ArgumentError("Use stat = :mean, :median or :zero_fraction."))
    draws = _diagnostic_draw_count(nsim, ndraws)
    if kind === :rq_qq
        residual_kind === :simulation_rank || throw(ArgumentError(
            "Exact multinomial residuals are unavailable for unordered categories. Use residual_type = :simulation_rank."))
        report = residuals(fit; type = residual_kind, response, trait,
                           seed, nsim = draws, condition_on_RE)
        figure = _diagnostic_qq(report; by_family = true)
        sort!(figure.panels; by = panel -> panel.label)
        return figure
    end
    kind === :rootogram && throw(ArgumentError("A rootogram requires fitted count responses."))

    _, selector = _gaussian_rq_options(:normal, seed, response, trait)
    metadata, measured = _multinomial_diagnostic_rows(fit, selector)
    simulated = simulate(fit; nsim = draws, seed, condition_on_RE)[metadata.var".row", :]
    if kind === :stat_grouped
        return _isdm_grouped_plot(fit, map(column -> column[measured], metadata),
                                  Float64.(simulated[measured, :]), group, stat)
    end
    observed = ifelse.(measured, metadata.observed, missing)
    return _isdm_density_plot(fit, merge(metadata, (; observed)), simulated)
end

_diagnostic_qq_title(::_MultinomialFormulaFit) = "Multinomial contrast"
_diagnostic_qq_columns(::_MultinomialFormulaFit, panels) = min(2, panels)
_diagnostic_qq_caption(::_MultinomialFormulaFit, status) =
    "Missing contrast rows omitted: $(count(==("missing_response"), status))"
