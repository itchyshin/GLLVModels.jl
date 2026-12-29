const _PointCommunalityFit = Union{WideGaussianFit,BetaGroupedFit,GroupedGaussianFit}

function _communality_matrix(fit::Union{WideGaussianFit,BetaGroupedFit}, tier, part, link_residual; kwargs...)
    tier in ("unit_obs", "phy") && return nothing
    return extract_Sigma(fit; level = tier, part, link_residual, kwargs...)
end

function _communality_matrix(fit::GroupedGaussianFit, tier, part, link_residual; kwargs...)
    isempty(kwargs) || throw(ArgumentError("The grouped Gaussian fit retains its covariance terms."))
    index = findfirst(term -> String(term.name) == tier, fit.terms)
    (index === nothing || fit.terms[index].mode === :indep) && return nothing
    return extract_Sigma(fit; level = Symbol(tier), part = Symbol(part))
end

function _communality_total_diagonal(fit, tier, link; kwargs...)
    return diag(_communality_matrix(fit, tier, "total", link; kwargs...).Sigma)
end

function _communality_total_diagonal(fit::BetaGroupedFit, tier, link;
                                      y = nothing, mask = nothing, response_names = nothing)
    shared = extract_Sigma(fit; level = tier, part = :shared,
                           link_residual = :none, response_names).Sigma
    link == "none" && return diag(shared)
    y isa AbstractMatrix || throw(ArgumentError("Supply the training response matrix as y for link_residual = :auto."))
    # Native R/TMB averages fitted means over the full retained grid,
    # including cells that the likelihood masks. The Julia bridge covariance
    # report instead uses measured cells.
    means, _ = _bridge_grouped_training(fit, y, mask)
    probabilities = vec(mean(means; dims = 2))
    residual = [_link_residual_one(Beta(), fit.link, mu, phi)
                for (mu,phi) in zip(probabilities, _bridge_grouped_dispersion(fit))]
    return diag(shared) .+ residual
end

"""
    extract_communality(fit::Union{WideGaussianFit,BetaGroupedFit,GroupedGaussianFit};
                        level = :unit, link_residual = :auto, ci = false,
                        response_names = nothing, kwargs...)

Return the named point share of the tier variance attributable to reduced-rank
loadings. Supply the training response matrix as `y` for grouped Beta with
`link_residual = :auto`, or select `:none` for the shared loading scale.
The Beta point report follows native R/TMB and averages the fitted means
over the full retained training grid. A tier without a
reduced-rank term returns `nothing`. Intervals use other fit-specific routes.
"""
function extract_communality(fit::_PointCommunalityFit; kwargs...)
    fitted_names = fit isa WideGaussianFit ? fit.traits : nothing
    return _point_communality(fit, fitted_names; kwargs...)
end

function _point_communality(fit, fitted_names; level = :unit,
                            link_residual = :auto, ci::Bool = false,
                            response_names = nothing, kwargs...)
    ci && throw(ArgumentError("This communality report supports point estimates."))
    tier = _sigma_choice(_sigma_tier(level), "level", ("unit", "unit_obs", "phy"))
    link = _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    options = fit isa BetaGroupedFit ? (; response_names, kwargs...) : (; kwargs...)
    shared = _communality_matrix(fit, tier, "shared", "none"; options...)
    shared === nothing && return nothing
    total = _communality_total_diagonal(fit, tier, link; options...)
    estimate = [_safe_ratio(s, t) for (s,t) in zip(diag(shared.Sigma), total)]
    labels = if response_names === nothing && fitted_names !== nothing
        copy(fitted_names)
    else
        _bridge_prediction_names(response_names, length(estimate), "trait")
    end
    return _GaussianNamedVector(estimate, labels)
end

function _grouped_icc_indices(fit::GroupedGaussianFit)
    return findfirst(term -> term.name === :unit, fit.terms),
           findfirst(term -> term.name === :unit_obs, fit.terms)
end

function _grouped_icc_point(fit::GroupedGaussianFit, between::Int, within::Int)
    vB = diag(fit.term_covariances[between])
    vW = diag(fit.term_covariances[within]) .+ fit.sigma_eps^2
    return [_safe_ratio(b, b + w) for (b,w) in zip(vB, vW)]
end

"""
    extract_ICC_site(fit::GroupedGaussianFit; link_residual = :auto, response_names = nothing)

Return the named between-unit variance share for an explicit grouped Gaussian
fit. The denominator includes the within-unit term and the separately estimated
observation variance. A missing unit or within-unit covariance returns `nothing`.
Both link-residual selectors use the same Gaussian definition.
"""
function extract_ICC_site(fit::GroupedGaussianFit; link_residual = :auto, response_names = nothing)
    _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    between, within = _grouped_icc_indices(fit)
    (between === nothing || within === nothing) && return nothing
    values = _grouped_icc_point(fit, between, within)
    labels = _bridge_prediction_names(response_names, length(values), "trait")
    return _GaussianNamedVector(values, labels)
end

"""
    extract_repeatability(fit::GroupedGaussianFit; level = 0.95, method = :wald,
                           response_names = nothing)

Report grouped Gaussian repeatability with log-odds Wald intervals. The
denominator is the one used by [`extract_ICC_site`](@ref). Curvature is
evaluated on the full fitted marginal objective. This report currently
supports the `:wald` method.
"""
function extract_repeatability(fit::GroupedGaussianFit; level::Real = 0.95,
                                method = :wald, response_names = nothing)
    method = _sigma_choice(method, "method", ("wald", "profile", "bootstrap"))
    method == "wald" || throw(ArgumentError("This grouped Gaussian report supports method = :wald."))
    between, within = _grouped_icc_indices(fit)
    (between === nothing || within === nothing) &&
        throw(ArgumentError("Wald repeatability requires fitted unit and unit_obs covariance terms."))
    p = size(fit.response, 1)
    q = size(fit.mean_design, 2)
    labels = _bridge_prediction_names(response_names, p, "trait")
    point = _grouped_icc_point(fit, between, within)
    all(x -> isfinite(x) && 0 < x < 1, point) ||
        throw(ArgumentError("Wald repeatability requires positive between-unit and within-unit variances."))
    covariance = theta -> _grouped_term_unpack(view(theta, q+1:length(theta)-1), p, fit.terms)[3]
    targets = [(name = labels[t], transform = :logit, value = theta -> begin
                    V = covariance(theta)
                    b = V[between][t,t]
                    w = V[within][t,t] + exp(2theta[end])
                    b / (b + w)
                end) for t in 1:p]
    objective = _grouped_gaussian_objective(fit.response, fit.mean_design, fit.terms, fit.incidences)
    result = _marginal_target_intervals(objective, fit.parameters, targets; level,
        converged = fit.converged,
        structural_redundancy = !isempty(_grouped_identification_diagnostics(fit.terms, p)))
    result.status === :available ||
        throw(ArgumentError("Wald repeatability intervals are unavailable ($(result.status))."))
    return [(trait = labels[t], R = point[t], lower = ci.lower, upper = ci.upper, method = "wald")
            for (t, ci) in enumerate(result.intervals)]
end
