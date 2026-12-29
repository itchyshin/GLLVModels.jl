struct _KnownScaleGaussianDepFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    residual_sd::Float64
    loglik::Float64
    response_key::Union{Nothing,Symbol}
    training_order::Union{Nothing,Vector{Int}}
    standardized_residuals::Union{Nothing,Matrix{Float64}}
end

function _fit_known_scale_dep_formula(formula, data; unit, response, trait, known_sigma_eps)
    known_sigma_eps isa Real && !(known_sigma_eps isa Bool) ||
        throw(ArgumentError("known_sigma_eps must be a positive finite observation SD."))
    residual_sd = Float64(known_sigma_eps)
    eps² = abs2(residual_sd)
    residual_sd > 0 && isfinite(eps²) && eps² > 0 ||
        throw(ArgumentError("known_sigma_eps must have a positive finite square."))
    Y, labels, units, group, _, response_key, order = _gaussian_unit_covariance_grid(
        formula, data, :dep; unit, response, trait)

    p, n = size(Y)
    β = vec(mean(Y; dims = 2))
    centered = (Y .- β) ./ sqrt(n)
    all(isfinite, centered) ||
        throw(ArgumentError("The centered Gaussian responses must be finite."))
    # Factor the data directly to retain small directions lost by forming a Gram matrix.
    decomposition = svd!(centered)
    # Centering removes one unit direction exactly, even when computed singular
    # values in that structural null direction contain floating-point noise.
    retained = 1:min(p, n - 1)
    sample = abs2.(view(decomposition.S, retained))
    all(isfinite, sample) ||
        throw(ArgumentError("The sample Gaussian covariance must be finite."))
    marginal = max.(sample, eps²)
    loadings = view(decomposition.U, :, retained) .* sqrt.(max.(sample .- eps², 0.0))'
    logdet_marginal = sum(log, marginal) + (p - length(sample)) * log(eps²)
    loglik = -n / 2 * (p * log(2π) + logdet_marginal + sum(sample ./ marginal))
    # For an SD small relative to the response scale, avoid differencing two
    # rounded means and then amplifying the rounding error by dividing by it.
    standardized = if residual_sd < sqrt(eps(Float64)) * maximum(abs, Y)
        factors = view(decomposition.S, retained)
        weights = [s > residual_sd ? residual_sd / s : s / residual_sd for s in factors]
        sqrt(n) * ((view(decomposition.U, :, retained) .* weights') *
                   view(decomposition.Vt, retained, :))
    else
        nothing
    end
    fit = _KnownScaleGaussianDepFit(β, loadings, residual_sd, loglik, response_key, order, standardized)
    return WideGaussianFit(fit, Y, nothing, labels, units, group, true)
end

_loadings(fit::_KnownScaleGaussianDepFit) = fit.Λ
_loglik(fit::_KnownScaleGaussianDepFit) = fit.loglik
dof(fit::_KnownScaleGaussianDepFit) = length(fit.β) + _chol_cov_npar(length(fit.β))
nobs(::_KnownScaleGaussianDepFit, y::AbstractMatrix) = length(y)

coef(object::WideGaussianFit{_KnownScaleGaussianDepFit}) = copy(object.fit.β)

_known_scale_dep_fixed_names(object) =
    string.(something(object.fit.response_key, :trait), object.traits)

function _known_scale_dep_fixed_se(fit, n)
    return [hypot(norm(row), fit.residual_sd) / sqrt(n) for row in eachrow(fit.Λ)]
end

"""
    vcov(fit::WideGaussianFit{_KnownScaleGaussianDepFit}; parm=:fixed, corr=false)

Return the fixed response-intercept covariance for the complete known-SD
Gaussian `dep()` model. This is the fitted marginal covariance divided by
the number of units. `corr=true` returns the corresponding correlations.
"""
function vcov(object::WideGaussianFit{_KnownScaleGaussianDepFit}; parm=:fixed, corr::Bool=false)
    parm in (:fixed, nothing) ||
        throw(ArgumentError("Use parm=:fixed for the known-SD Gaussian dep covariance."))
    fit = object.fit
    n = length(object.units)
    covariance = if corr
        scale = _known_scale_dep_fixed_se(fit, 1)
        standardized = fit.Λ ./ scale
        result = standardized * standardized'
        for i in axes(result, 1)
            result[i, i] = 1.0
        end
        result
    else
        factor = fit.Λ ./ sqrt(n)
        result = factor * factor'
        for i in axes(result, 1)
            result[i, i] += abs2(fit.residual_sd / sqrt(n))
        end
        result
    end
    labels = _known_scale_dep_fixed_names(object)
    return _GaussianNamedMatrix(covariance, labels, Tuple(labels))
end

"""
    standard_errors(fit::WideGaussianFit{_KnownScaleGaussianDepFit})

Return estimates and standard errors for the response intercepts of a
known-SD Gaussian `dep()` fit. The positive-definite curvature flag refers
to the fixed-mean block. Fixed-mean uncertainty remains available when
the fitted unit covariance is on its boundary.
"""
function standard_errors(object::WideGaussianFit{_KnownScaleGaussianDepFit})
    fit = object.fit
    se = _known_scale_dep_fixed_se(fit, length(object.units))
    return (; term=_known_scale_dep_fixed_names(object), estimate=copy(fit.β), se,
            pd_hessian=all(x -> isfinite(x) && x > 0, se))
end

"""
    profile_targets(fit::WideGaussianFit{_KnownScaleGaussianDepFit}; ready_only=false)

List profile targets for the complete known-SD Gaussian `dep()` model.
Response means are ready. Packed unit loadings are displayed in Julia's
nonnegative-diagonal lower-factor convention and are rotation-ambiguous
profile targets. Use `ready_only=true` for the response means alone.
"""
function profile_targets(object::WideGaussianFit{_KnownScaleGaussianDepFit}; ready_only::Bool=false)
    fit = object.fit
    p = length(fit.β)
    fixed = collect(1:p)
    locations = ["b_fix[$i]" for i in fixed]
    table = (; parm=locations, target_class=fill("fixed_effect", p),
             tmb_parameter=fill("b_fix", p), index=fixed,
             estimate=copy(fit.β), link_estimate=copy(fit.β),
             scale=fill("natural", p), transformation=fill("linear_predictor", p),
             target_type=fill("direct", p), profile_ready=trues(p), profile_note=fill("ready", p))
    ready_only && return table

    lower = _known_scale_dep_simulation_factor(fit, nothing)
    if size(lower, 2) < p
        lower = hcat(lower, zeros(p, p - size(lower, 2)))
    end
    coordinates = [diag(lower); [lower[i, j] for j in 1:p for i in j+1:p]]
    k = length(coordinates)
    loadings = (; parm=["Lambda_B_packed[$i]" for i in 1:k],
                target_class=fill("loading_packed", k), tmb_parameter=fill("theta_rr_B", k),
                index=collect(1:k), estimate=coordinates, link_estimate=copy(coordinates),
                scale=fill("link", k), transformation=fill("lambda_packed", k),
                target_type=fill("direct", k), profile_ready=falses(k),
                profile_note=fill("latent_rotation_ambiguous", k))
    return map(vcat, table, loadings)
end

function _known_scale_dep_profile_deviance(data_factor, floor, target, displacement)
    p = size(data_factor, 1)
    nuisance = [i for i in 1:p if i != target]
    row = view(data_factor, target, :)
    root = norm(row)
    delta = root > 0 ? data_factor * ((row ./ root) .* (displacement / root)) : zeros(p)
    delta[target] = displacement
    # Keep small directions by flooring singular values of the augmented
    # factor, before a Gram matrix could lose them.
    factor() = svd!(hcat(data_factor, delta))
    spectral_values(trial) = abs2.(trial.S)
    score_at(trial, variances) = trial.U * ((trial.S .* (@view trial.Vt[:, end])) ./ variances)
    value_at(sample, variances) = sum(log.(variances) .+ sample ./ variances) +
        (p - length(sample)) * log(floor)
    function objective(F, G, point)
        delta[nuisance] = point
        trial = factor()
        sample = spectral_values(trial)
        variances = max.(sample, floor)
        G === nothing || (G .= 2 .* score_at(trial, variances)[nuisance])
        return F === nothing ? nothing : value_at(sample, variances)
    end
    for iteration in 1:500
        if iteration == 33
            # Conditional updates can be slow for large trial displacements.
            # Accelerate in the nuisance coordinates and still verify the score.
            result = Optim.optimize(Optim.only_fg!(objective), delta[nuisance], Optim.BFGS(),
                                    Optim.Options(; g_tol=1e-10, iterations=200))
            delta[nuisance] = Optim.minimizer(result)
        end
        trial = factor()
        sample = spectral_values(trial)
        variances = max.(sample, floor)
        score = score_at(trial, variances)
        tolerance = 1e-9 * max(1, abs(score[target]))
        if all(isfinite, score) && maximum(abs, view(score, nuisance)) <= tolerance
            return value_at(sample, variances)
        end
        excess = variances .- floor
        column = trial.U * (excess .* view(trial.U, target, :))
        column[target] += floor
        # For fixed covariance the exact constrained mean displacement is
        # proportional to its target column.
        delta .= column .* (displacement / column[target])
        delta[target] = displacement
    end
    throw(ArgumentError("The fixed-mean profile could not resolve its nuisance score."))
end

_known_scale_dep_profile_interior(fit, p) =
    size(fit.Λ, 2) == p && all(x -> any(!iszero, x), eachcol(fit.Λ))

function _known_scale_dep_floor_profile(object, se)
    fit = object.fit
    p, n = size(object.responses)
    scale = maximum(se) * sqrt(n)
    centered = (object.responses .- fit.β) ./ scale ./ sqrt(n)
    spectral = svd!(centered)
    retained = 1:min(p, n - 1)
    singular = view(spectral.S, retained)
    data_factor = view(spectral.U, :, retained) .* singular'
    floor = abs2(fit.residual_sd / scale)
    floor > 0 || throw(ArgumentError("The scaled observation variance underflowed in the profile."))
    sample = abs2.(singular)
    variances = max.(sample, floor)
    baseline = sum(log.(variances) .+ sample ./ variances) +
        (p - length(sample)) * log(floor)
    function distance(target, d)
        return n * (_known_scale_dep_profile_deviance(data_factor, floor, target, d) - baseline)
    end
    return scale, distance
end

function _known_scale_dep_profile_radius(object, selected, cutoff)
    fit = object.fit
    p, n = size(object.responses)
    se = _known_scale_dep_fixed_se(fit, n)
    if _known_scale_dep_profile_interior(fit, p)
        # The mean constraint adds a positive rank-one term to the scatter,
        # so an inactive observation-variance floor stays inactive.
        return se[selected] .* sqrt(n * expm1(cutoff / n))
    end

    scale, distance = _known_scale_dep_floor_profile(object, se)
    return map(selected) do target
        hi = se[target] / scale * sqrt(cutoff)
        lo = 0.0
        for _ in 1:30
            distance(target, hi) >= cutoff && break
            hi *= 2
        end
        distance(target, hi) >= cutoff ||
            throw(ArgumentError("The fixed-mean profile could not bracket the likelihood cutoff."))
        for _ in 1:44
            mid = (lo + hi) / 2
            if distance(target, mid) >= cutoff
                hi = mid
            else
                lo = mid
            end
        end
        return scale * ((lo + hi) / 2)
    end
end

"""
    confint(fit::WideGaussianFit{_KnownScaleGaussianDepFit}, parm; method=:profile,
             level=0.95, format=:native)

Compute fixed-mean likelihood-ratio intervals or, with `method=:wald`,
fixed-mean Wald intervals. Select by coefficient name, `b_fix[i]` labels,
or numeric positions. Omit `parm` to use every response mean. Use
`format=:matrix` for row and column labels like R. Profile endpoints
solve the likelihood cutoff directly.
"""
function confint(object::WideGaussianFit{_KnownScaleGaussianDepFit}, parm;
                 level::Real=0.95, method=:profile, format::Symbol=:native)
    !(level isa Bool) && 0 < level < 1 ||
        throw(ArgumentError("level must be strictly between zero and one."))
    method in (:profile, :wald, "profile", "wald") ||
        throw(ArgumentError("Known-SD Gaussian mean intervals support :profile and :wald."))
    format in (:native, :matrix) || throw(ArgumentError("Use format=:native or :matrix."))
    method = Symbol(method)
    labels = _known_scale_dep_fixed_names(object)
    selectors = parm === nothing ? collect(eachindex(labels)) : parm isa AbstractVector ? parm : [parm]
    raw = any(x -> x isa AbstractString && startswith(x, "b_fix["), selectors)
    if raw
        all(x -> x isa AbstractString && startswith(x, "b_fix["), selectors) ||
            throw(ArgumentError("Select b_fix labels separately from other coefficient names."))
        selected = sort!(unique(_fixed_effect_index.(selectors)))
    else
        selected = _julia_bridge_ci_indices(selectors, labels)
    end
    all(i -> 1 <= i <= length(labels), selected) ||
        throw(ArgumentError("Fixed-effect index exceeds the number of fitted responses."))
    estimate = object.fit.β[selected]
    cutoff = quantile(Chisq(1), level)
    se = _known_scale_dep_fixed_se(object.fit, length(object.units))[selected]
    radius = if method === :wald
        (-quantile(Normal(), (1 - level) / 2)) .* se
    elseif isempty(selected)
        Float64[]
    else
        _known_scale_dep_profile_radius(object, selected, cutoff)
    end
    term = raw ? ["b_fix[$i]" for i in selected] : labels[selected]
    result = (; term, estimate, se, lower=estimate .- radius, upper=estimate .+ radius,
              level, method)
    return format === :matrix ? _confidence_matrix(result, term, level) : result
end
aic(object::WideGaussianFit{_KnownScaleGaussianDepFit}) = 2 * (dof(object) - loglikelihood(object))
bic(object::WideGaussianFit{_KnownScaleGaussianDepFit}) =
    log(nobs(object)) * dof(object) - 2 * loglikelihood(object)
deviance(object::WideGaussianFit{_KnownScaleGaussianDepFit}) = -2 * loglikelihood(object)

function VP(object::WideGaussianFit{_KnownScaleGaussianDepFit})
    fit = object.fit
    components = [
        "rr_B" => vec(sum(abs2, fit.Λ; dims = 2)),
        "residual" => fill(abs2(fit.residual_sd), length(object.traits)),
    ]
    shares = _variance_share_matrix(length(object.traits), components)
    return _GaussianNamedMatrix(shares, copy(object.traits), Tuple(first.(components)))
end

function extract_Omega(object::WideGaussianFit{_KnownScaleGaussianDepFit};
                       rule=:native, tiers=nothing, link_residual=:auto)
    rule in (:native, :gllvmtmb) || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    if rule === :native
        tiers === nothing && link_residual === :auto ||
            throw(ArgumentError("tiers and link_residual require rule = :gllvmtmb."))
    end
    loadings = _loadings(object.fit)
    covariance = loadings * loadings'
    rule === :native && return covariance
    return _omega_report(covariance, object.traits, false, () -> zeros(length(object.traits));
                         tiers, link_residual)
end

function _known_scale_dep_estimates(object, conditional)
    fit = object.fit
    if !conditional
        return repeat(fit.β; outer=(1, length(object.units)))
    end
    # The columns are orthogonal and represent the unit covariance eigenvalues.
    # Scaling each column before multiplying avoids forming or inverting a
    # rounded marginal covariance when a real direction is small.
    factors = fit.Λ
    roots = [hypot(norm(col), fit.residual_sd) for col in eachcol(factors)]
    shrinkage = factors ./ roots'
    return fit.β .+ shrinkage * (shrinkage' * (object.responses .- fit.β))
end

function _known_scale_dep_table(group, label, units, responses, values)
    names = (group, label, :est)
    allunique(names) || throw(ArgumentError("Prediction column names must be distinct from est."))
    return NamedTuple{names}((units, responses, values))
end

_known_scale_dep_unit_key(value::Bool) = value ? "TRUE" : "FALSE"
_known_scale_dep_unit_key(value) = string(value)
function _known_scale_dep_unit_key(value::AbstractFloat)
    return isinteger(value) && typemin(Int) <= value <= typemax(Int) ?
        string(Int(value)) : string(value)
end

function _known_scale_dep_fresh(object, newdata, conditional, format)
    cols = Tables.columntable(newdata)
    group = object.unit_key
    default = format === :r_table ? :trait : :response
    preferred = something(object.fit.response_key, default)
    choices = (preferred, :response, :trait)
    label = findfirst(key -> key !== group && haskey(cols, key), choices)
    label === nothing && throw(ArgumentError("Use stacked newdata with a response label column."))
    response_col = choices[label]
    units = get(cols, group, nothing)
    conditional && units === nothing &&
        throw(ArgumentError("Conditional newdata prediction needs the fitted grouping column `$group`."))
    responses = cols[response_col]
    units === nothing || length(units) == length(responses) ||
        throw(ArgumentError("The unit and response columns must have the same length."))
    response_index = Dict(name => i for (i, name) in enumerate(object.traits))
    rows = [ismissing(key) ? 0 : get(response_index, string(key), 0) for key in responses]
    unknown = findfirst(i -> iszero(rows[i]) && !ismissing(responses[i]), eachindex(rows))
    unknown === nothing || throw(ArgumentError("Unseen response level: $(repr(responses[unknown]))."))
    estimate = any(iszero, rows) ?
        [iszero(i) ? missing : object.fit.β[i] for i in rows] : object.fit.β[rows]
    if conditional
        level_keys = _known_scale_dep_unit_key.(object.units)
        allunique(level_keys) || throw(ArgumentError("Fitted unit labels are ambiguous in newdata."))
        positions = Dict(key => j for (j, key) in enumerate(level_keys))
        indices = [ismissing(key) ? 0 : get(positions, _known_scale_dep_unit_key(key), 0) for key in units]
        if any(!iszero, indices)
            fitted = _known_scale_dep_estimates(object, true)
            for i in eachindex(indices)
                if !iszero(rows[i]) && !iszero(indices[i])
                    estimate[i] = fitted[rows[i], indices[i]]
                end
            end
        end
    end
    if format === :r_table
        haskey(cols, :est) && @info "newdata contains est. Replacing it with predicted estimates."
        columns = map(copy, Base.structdiff(cols, NamedTuple{(:est,)}))
        return merge(columns, (; est=estimate))
    end
    response_labels = map(x -> ismissing(x) ? missing : string(x), responses)
    units === nothing && return (; response=response_labels, est=estimate)
    output_label = group === :response ? :trait : :response
    return _known_scale_dep_table(group, output_label, copy(units), response_labels, estimate)
end

"""
    predict(fit::WideGaussianFit{_KnownScaleGaussianDepFit}, data=nothing;
            newdata=nothing, type=:response, re_form=:all, format=:native,
            se_fit=false)

Predict from the Gaussian `dep()` model fitted with `known_sigma_eps`.
Training predictions include the fitted unit effects. Use `re_form = :zero`
for the response intercepts alone. The Gaussian response and link scales
coincide. Native training results are response-by-unit matrices. The R table
view follows the original training order, including shuffled long input.

Supply stacked `newdata` with response labels. Conditional prediction
requires the fitted grouping column. A seen unit retains its fitted effect.
Unseen or missing units use the response mean. A missing response label
gives a missing estimate. `format = :r_table` echoes the input columns
and replaces an existing `est` with the new estimates.

Use `se_fit = true` for training fixed-mean standard errors, even with
conditional point predictions. The R table labels this column `se.fit`.
New-data standard errors are unavailable.
"""
function predict(object::WideGaussianFit{_KnownScaleGaussianDepFit}, data=nothing;
                 newdata=nothing, type=:response, re_form=:all, format=:native,
                 se_fit=nothing, var"se.fit"=nothing)
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    se_fit === nothing || var"se.fit" === nothing ||
        throw(ArgumentError("Supply only one of se_fit and se.fit."))
    se = something(se_fit, var"se.fit", false)
    se isa Bool || throw(ArgumentError("se_fit must be a Bool."))
    type isa Union{Symbol,AbstractString} && type in (:link, :response, "link", "response") ||
        throw(ArgumentError("type must be :link or :response."))
    re_form isa Symbol && re_form in (:all, :zero) ||
        throw(ArgumentError("re_form must be :all or :zero."))
    format isa Symbol && format in (:native, :table, :r_table) ||
        throw(ArgumentError("Use format = :native, :table, or :r_table."))

    fresh = data === nothing ? newdata : data
    if fresh !== nothing
        se && throw(ArgumentError("Prediction standard errors require training rows."))
        return _known_scale_dep_fresh(object, fresh, re_form === :all, format)
    end

    fit = object.fit
    p, n = size(object.responses)
    estimate = _known_scale_dep_estimates(object, re_form === :all)
    fixed_se = se ? _known_scale_dep_fixed_se(fit, n) : nothing
    if format === :native
        return se ? (; est=estimate, se_fit=repeat(fixed_se; outer=(1,n))) : estimate
    end
    order = fit.training_order === nothing ? (1:p*n) : fit.training_order
    group = object.unit_key
    label = if format === :r_table
        something(fit.response_key, group === :trait ? :response : :trait)
    else
        group === :response ? :trait : :response
    end
    response_rows = mod1.(order, p)
    unit_rows = cld.(order, p)
    table = _known_scale_dep_table(group, label, object.units[unit_rows],
                                   object.traits[response_rows], vec(estimate)[order])
    se || return table
    se_key = format === :r_table ? Symbol("se.fit") : :se_fit
    haskey(table, se_key) && throw(ArgumentError("Prediction SE column conflicts with a fitted label."))
    return merge(table, NamedTuple{(se_key,)}((fixed_se[response_rows],)))
end

"""
    fitted(fit::WideGaussianFit{_KnownScaleGaussianDepFit}; format=:native, kwargs...)

Return training means, using the same `type`, `re_form` and `se_fit`
options as [`predict`](@ref). Use `format = :r_vector` for one value per
training row in input order. With standard errors, that format returns
`est` and `se_fit` vectors.
"""
function fitted(object::WideGaussianFit{_KnownScaleGaussianDepFit};
                format=:native, type=:response, re_form=:all, se_fit=nothing,
                var"se.fit"=nothing)
    if format === :r_vector
        table = predict(object; format=:r_table, type, re_form, se_fit, var"se.fit")
        se_key = Symbol("se.fit")
        return haskey(table, se_key) ? (; est=table.est, se_fit=table[se_key]) : table.est
    end
    return predict(object; format, type, re_form, se_fit, var"se.fit")
end

"""
    residuals(fit::WideGaussianFit{_KnownScaleGaussianDepFit};
              type=:randomized_quantile, scale=:normal, response=nothing,
              trait=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
              condition_on_RE=true, loading_signs=nothing, unit_levels=nothing)

Report exact Gaussian CDF residuals in training row order for the
known-SD `dep()` fit. Use `diagnostic_table(report)` for the rows.
The report uses the conditional training mean and the known observation
SD. Use `scale = :uniform` for the clipped CDF and `response` for one
or more response names. Continuous Gaussian residuals consume no
random draws. A supplied seed is recorded in the report.

For simulation ranks use `type = :simulation_rank` with `nsim` or
`ndraws`. The rank stream starts at seed plus one and is applied
after selecting responses. The default is conditional simulation. Use
`loading_signs` and `unit_levels` only for marginal simulation ranks
with `condition_on_RE = false`.
"""
function residuals(object::WideGaussianFit{_KnownScaleGaussianDepFit};
                   type=:randomized_quantile, scale=:normal, response=nothing,
                   trait=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                   condition_on_RE=true, loading_signs=nothing, unit_levels=nothing)
    type isa Union{Symbol,AbstractString} && !isempty(string(type)) ||
        throw(ArgumentError("type must be :randomized_quantile or :simulation_rank."))
    exact = startswith("randomized_quantile", string(type))
    exact || startswith("simulation_rank", string(type)) ||
        throw(ArgumentError("type must be :randomized_quantile or :simulation_rank."))
    scale isa Union{Symbol,AbstractString} && !isempty(string(scale)) ||
        throw(ArgumentError("scale must be :normal or :uniform."))
    scale_name = string(scale)
    if startswith("normal", scale_name)
        scale_name = "normal"
    elseif startswith("uniform", scale_name)
        scale_name = "uniform"
    end
    scale, selector = _gaussian_rq_options(scale_name, _coefficient_seed(seed), response, trait)
    p = length(object.traits)
    order = something(object.fit.training_order, Base.OneTo(length(object.responses)))
    ids = mod1.(order, p)
    if selector === nothing
        rows = collect(eachindex(order))
    else
        keys = selector isa Union{AbstractString,Symbol,Real} || ismissing(selector) ?
            (selector,) : selector
        labels = Set(string(key) for key in keys if !ismissing(key))
        rows = findall(id -> object.traits[id] in labels, ids)
        isempty(rows) && throw(ArgumentError("No fitted rows matched the requested response names."))
    end
    selected = order[rows]
    observed = object.responses[selected]
    if !exact
        draws = _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
        conditional = condition_on_RE === true
        rank_seed = seed === nothing ? nothing : _coefficient_seed(seed + 1)
        draws_matrix = simulate(object; nsim=draws, seed, loading_signs, unit_levels,
                                condition_on_RE=conditional)
        return _gaussian_rank_report(object, rows, object.traits, ids[rows], observed,
                                     draws_matrix; scale, seed, rank_seed,
                                     condition_on_RE=conditional)
    end
    loading_signs === nothing && unit_levels === nothing ||
        throw(ArgumentError("loading_signs and unit_levels apply to marginal simulation ranks."))
    z = if object.fit.standardized_residuals === nothing
        conditional = _known_scale_dep_estimates(object, true)
        (observed .- conditional[selected]) ./ object.fit.residual_sd
    else
        object.fit.standardized_residuals[selected]
    end
    return _gaussian_rq_report(object, rows, object.traits, ids[rows], observed,
                               trues(length(rows)), z; scale, seed)
end

"""
    check_gllvmTMB(fit::WideGaussianFit{_KnownScaleGaussianDepFit}; format=:table, se=true)

Report fit-health checks for the complete known-SD Gaussian `dep()` model.
The score is evaluated at the closed-form fit in lower-triangular loading
coordinates. Boundary fits retain fixed-mean SEs. The table only certifies
full loading curvature for an interior solution. Set `se=false` to omit
the uncertainty checks. Optimizer and TMB report fields remain missing.
"""
function check_gllvmTMB(object::WideGaussianFit{_KnownScaleGaussianDepFit};
                        format=:table, se::Bool=true, gradient_thresh::Real=1e-2,
                        se_thresh::Real=100, weak_axis_thresh::Real=0.05,
                        sigma_eps_thresh::Real=1e-4, cross_loading_thresh::Real=0.6)
    format in (:table, "table") || throw(ArgumentError("Use format=:table for this fit."))
    all(t -> isfinite(t) && t >= 0, (gradient_thresh, se_thresh, weak_axis_thresh,
                                     sigma_eps_thresh, cross_loading_thresh)) ||
        throw(ArgumentError("Health thresholds must be finite and nonnegative."))

    fit = object.fit
    p, n = size(object.responses)
    lower = _known_scale_dep_simulation_factor(fit, nothing)
    interior = size(fit.Λ, 2) == p && all(x -> any(!iszero, x), eachcol(fit.Λ))
    boundary = !interior || any(<(1e-3), abs.(diag(lower)))
    verdict = boundary ? "boundary" : "converged"

    scale = max(maximum(abs, lower), fit.residual_sd)
    standardized = lower ./ scale
    marginal = standardized * standardized'
    for i in axes(marginal, 1)
        marginal[i, i] += abs2(fit.residual_sd / scale)
    end
    factor = cholesky(Symmetric(marginal); check=false)
    resolved = issuccess(factor)
    gradient = missing
    if resolved
        centered = (object.responses .- fit.β) ./ scale
        scaled = centered ./ sqrt(n)
        mean_score = (factor \ vec(sum(centered; dims=2))) ./ scale
        discrepancy = Symmetric(marginal - scaled * scaled')
        whitened = factor \ Matrix(discrepancy)
        loading_score = (n .* ((factor \ whitened')' * standardized)) ./ scale
        entries = (abs(loading_score[i, j]) for j in axes(lower, 2) for i in j:p)
        magnitude = max(maximum(abs, mean_score), maximum(entries))
        gradient = isfinite(magnitude) ? magnitude : missing
    end

    dimension = dof(object)
    # At an interior Gaussian optimum the covariance information is positive
    # definite on symmetric perturbations, and a nonsingular triangular
    # factor maps its free entries injectively into those perturbations.
    full_curvature = se && interior && resolved
    max_se = se ? maximum(_known_scale_dep_fixed_se(fit, n)) : missing
    axis_energy = vec(sum(abs2, standardized; dims=1))
    total_energy = sum(axis_energy)
    shares = isfinite(total_energy) && total_energy > 0 ?
        [axis_energy; zeros(p - length(axis_energy))] ./ total_energy : missing
    minimum_share = ismissing(shares) ? missing : minimum(shares)
    dominant_shares = [maximum(abs2, row) / sum(abs2, row)
                       for row in eachrow(standardized) if sum(abs2, row) > 0]
    dominance = isempty(dominant_shares) ? missing : median(dominant_shares)
    fmt(x; digits=4) = ismissing(x) ? missing : string(round(x; sigdigits=digits))
    passed(test) = coalesce(test, false) ? "PASS" : "WARN"
    share_text = ismissing(shares) ? missing :
        "min=$(fmt(minimum_share; digits=3)); shares=$(join(fmt.(shares; digits=3), ','))"

    component = ["optimizer_convergence", "convergence_status", "max_gradient",
                 "sdreport", "pd_hessian", "hessian_rank", "max_fixed_se",
                 "restart_history", "selected_restart", "boundary_flags",
                 "rotation_convention_unit", "weak_axis_unit", "cross_loading_structure_unit",
                 "boundary_sigma_eps"]
    status = ["INFO", passed(!boundary), passed(gradient < gradient_thresh),
              "INFO", passed(full_curvature), passed(full_curvature), passed(max_se < se_thresh),
              "INFO", "INFO", passed(!boundary), "WARN", passed(minimum_share >= weak_axis_thresh),
              passed(dominance >= cross_loading_thresh), "PASS"]
    value = [missing, verdict, fmt(gradient), missing,
             full_curvature ? "TRUE" : missing, full_curvature ? "$dimension/$dimension" : missing,
             fmt(max_se), missing, missing, boundary ? "near_zero_B_loading" : "none",
             "rotation_ambiguous", share_text, fmt(dominance; digits=3), fmt(fit.residual_sd)]
    threshold = ["0", "converged", string(gradient_thresh), "TRUE", "TRUE", "full rank",
                 string(se_thresh), ">= 1", "finite restart id", "none",
                 "rotation-invariant Sigma for covariance interpretation", string(weak_axis_thresh),
                 string(cross_loading_thresh), string(sigma_eps_thresh)]
    message = ["Closed-form fit without optimizer exit code", "Fitted convergence verdict",
               "Largest absolute Gaussian score component", "TMB report unavailable in Julia",
               "Positive-definite full working-scale information at an interior fit",
               "Rank of the full working-scale information at an interior fit",
               "Largest fixed-mean standard error", "Closed-form fit without restart history",
               "Closed-form fit without selected restart", "Small or zero unit loading diagonal",
               "Unit loadings are identified up to orientation", "Column shares of unit loading energy",
               "Median response share carried by its dominant axis", "Observation SD fixed by the caller"]
    action = ["", "Inspect the boundary and score checks", "Check response scaling",
              "", "Inspect the covariance boundary", "Inspect the covariance boundary",
              "Check response scaling and number of units", "", "", "Inspect the fitted unit covariance",
              "Use rotation-invariant covariance summaries", "Compare lower ranks",
              "Use a rotation before interpreting axes", "Check the supplied observation SD"]
    return (; component, status, value, threshold, message, action)
end

_diagnostic_health(object::WideGaussianFit{_KnownScaleGaussianDepFit}) = check_gllvmTMB(object)

function _known_scale_dep_simulation_factor(fit, signs)
    # QR of the transposed spectral factor gives a lower factor without forming
    # a Gram matrix. Rank-deficient unit covariance remains admissible.
    lower = Matrix(transpose(qr(Matrix(transpose(fit.Λ))).R))
    for axis in axes(lower, 2)
        direction = signbit(lower[axis, axis]) ? -1 : 1
        signs === nothing || (direction *= signs[axis])
        view(lower, :, axis) .*= direction
    end
    return lower
end

"""
    simulate(fit::WideGaussianFit{_KnownScaleGaussianDepFit}, count = nothing; nsim = nothing, seed = nothing,
             newdata = nothing, condition_on_RE = false, rng = nothing,
             loading_signs = nothing, unit_levels = nothing)

Draw one column per replicate, in training input order or the supplied
stacked new-data order. Training draws are marginal by default. Use
`condition_on_RE = true` to hold the fitted unit effects fixed.
Fresh draws use the fitted prediction for each supplied row.

An explicit seed uses the R Gaussian draw stream. Julia uses the
nonnegative-diagonal lower factor for marginal simulation. Supply the
reference fit's `loading_signs` to reproduce its signed factor.
Use `unit_levels` when the reference fit declares a different unit
level order.

Supply the replicate count as `count` or `nsim`. Omitting both draws
one replicate.
Supply either `seed` for the R stream or a Julia `rng`.
"""
function simulate(object::WideGaussianFit{_KnownScaleGaussianDepFit}, count=nothing;
                  nsim=nothing, seed=nothing, newdata=nothing, condition_on_RE=false,
                  rng=nothing, loading_signs=nothing, unit_levels=nothing)
    count !== nothing && nsim !== nothing &&
        throw(ArgumentError("Supply the simulation count once, positionally or as nsim."))
    draws = something(nsim, count, 1)
    draws isa Real && !(draws isa Bool) && isinteger(draws) && 1 <= draws <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer."))
    seed !== nothing && rng !== nothing && throw(ArgumentError("Supply either seed or rng."))
    rng === nothing || rng isa AbstractRNG ||
        throw(ArgumentError("rng must be a Julia random number generator."))
    rng = something(rng, default_rng())
    rseed = _coefficient_seed(seed)
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    normal() = stream === nothing ? randn(rng) : _r_normal!(stream)

    p, n = size(object.responses)
    fit = object.fit
    marginal = newdata === nothing && condition_on_RE !== true
    marginal || (loading_signs === nothing && unit_levels === nothing) ||
        throw(ArgumentError("loading_signs and unit_levels apply only to marginal training draws."))
    if loading_signs !== nothing
        loading_signs isa Union{Tuple,AbstractVector} && length(loading_signs) == p &&
            all(s -> s isa Real && !(s isa Bool) && (s == 1 || s == -1), loading_signs) ||
            throw(ArgumentError("Supply one +1 or -1 loading sign per response."))
    end
    order = something(fit.training_order, Base.OneTo(p * n))
    means = if newdata !== nothing
        predict(object; newdata, format=:r_table).est
    elseif marginal
        fit.β[mod1.(order, p)]
    else
        _known_scale_dep_estimates(object, true)[order]
    end
    result = Matrix{eltype(means)}(undef, length(means), Int(draws))
    if !marginal
        for j in axes(result, 2), i in eachindex(means)
            result[i, j] = means[i] + fit.residual_sd * normal()
        end
        return result
    end

    lower = _known_scale_dep_simulation_factor(fit, loading_signs)
    scores = Matrix{Float64}(undef, p, n)
    # R draws group effects in factor order, then noise in training row order.
    to_factor = if unit_levels === nothing
        invperm(sortperm(object.units))
    else
        unit_levels isa Union{Tuple,AbstractVector} && length(unit_levels) == n &&
            !any(ismissing, unit_levels) ||
            throw(ArgumentError("unit_levels must list the fitted units in factor order."))
        keys = _known_scale_dep_unit_key.(unit_levels)
        positions = Dict(key => j for (j, key) in enumerate(keys))
        indices = [get(positions, _known_scale_dep_unit_key(unit), 0) for unit in object.units]
        all(!iszero, indices) && allunique(indices) ||
            throw(ArgumentError("unit_levels must list each fitted unit once."))
        indices
    end
    for j in axes(result, 2)
        for i in eachindex(scores)
            scores[i] = normal()
        end
        effects = lower * view(scores, axes(lower, 2), :)
        for (i, cell) in enumerate(order)
            effect = effects[mod1(cell, p), to_factor[cld(cell, p)]]
            result[i, j] = (means[i] + effect) + fit.residual_sd * normal()
        end
    end
    return result
end

function _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
    counts = map((nsim, ndraws)) do count
        count === nothing && return nothing
        count isa Real && isinteger(count) && 2 <= count <= typemax(Int32) ||
            throw(ArgumentError("nsim or ndraws must be a whole number of at least 2."))
        return Int(count)
    end
    return _diagnostic_draw_count(counts...)
end

"""
    predictive_check(fit::WideGaussianFit{_KnownScaleGaussianDepFit}; type=:rq_qq,
                     residual_type=:randomized_quantile, response=nothing, seed=nothing,
                     nsim=nothing, condition_on_RE=true)

Draw predictive diagnostics for a Gaussian `dep()` fit with known observation
SD. The default draws a Q–Q plot of exact conditional residuals. Select
`residual_type=:simulation_rank` for a Q–Q plot based on simulated ranks.
Use `type=:dens_overlay` for observed and simulated densities or
`type=:stat_grouped` for observed and simulated group summaries. The
default grouping is by response. Choose `stat=:mean`, `:median` or
`:zero_fraction`.

Select fitted responses with `response`. Simulation defaults to conditional
draws. For marginal simulation, use `condition_on_RE=false` and optionally
supply the reference fit's `loading_signs` and `unit_levels` to match its
seeded draws. Use [`diagnostic_table`](@ref) to inspect the source rows.
"""
function predictive_check(fit::WideGaussianFit{_KnownScaleGaussianDepFit};
                          type=:rq_qq, residual_type=:randomized_quantile,
                          response=nothing, trait=nothing, seed=nothing,
                          nsim=nothing, ndraws=nothing, condition_on_RE::Bool=true,
                          group=nothing, stat=:mean, max_count=nothing,
                          loading_signs=nothing, unit_levels=nothing)
    function choice(value, options, name)
        value isa Union{Symbol,AbstractString} && !isempty(string(value)) ||
            throw(ArgumentError("Invalid $name. Use one of $options."))
        key = Symbol(value)
        key in options && return key
        matches = filter(option -> startswith(string(option), string(key)), options)
        length(matches) == 1 && return only(matches)
        throw(ArgumentError("Invalid $name. Use one of $options."))
    end
    kind = choice(type, (:rq_qq, :rootogram, :stat_grouped, :dens_overlay), :type)
    residual_kind = choice(residual_type, (:randomized_quantile, :simulation_rank), :residual_type)
    statistic = choice(stat, (:mean, :median, :zero_fraction), :stat)
    count = _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
    if kind === :rq_qq
        report = residuals(fit; type=residual_kind, response, trait, seed, nsim=count,
                           condition_on_RE, loading_signs, unit_levels)
        figure = _diagnostic_qq(report; by_family=true)
        sort!(figure.panels; by=panel -> panel.label)
        return figure
    end
    kind === :rootogram && throw(ArgumentError("A rootogram requires fitted count responses."))

    rows = residuals(fit; response, trait).rows
    metadata = (; rows.var".row", rows.trait, rows.trait_id, rows.family_id, rows.family,
                rows.link_id, rows.observed)
    draws = simulate(fit; nsim=count, seed, condition_on_RE, loading_signs, unit_levels)
    selected = draws[metadata.var".row", :]
    kind === :stat_grouped && return _isdm_grouped_plot(fit, metadata, selected, group, statistic)
    return _isdm_density_plot(fit, metadata, selected)
end

include("r_api_dependent_gaussian_inspect.jl")
