# Work in identifiable coordinates. A simultaneous rescaling of the spatial
# loadings and field precision has no effect on the marginal likelihood.
# With a common Gaussian observation variance, rotate residuals into the
# singular vectors of the loadings. Each nonzero axis is a scalar spatial
# Gaussian and the orthogonal complement is independent observation noise.
function _spatial_gaussian_latent_nll(Y, β, Λ, A, Q, σ²)
    axes = svd(Λ; full=true)
    residual = axes.U' * (Y .- β)
    active = length(axes.S)
    value = -sum(1:active) do j
        spde_gaussian_marginal_loglik(view(residual, j, :), axes.S[j] * A, Q, σ²)
    end
    independent = view(residual, active + 1:size(Y, 1), :)
    return value + (length(independent) * log(2π * σ²) +
                    sum(abs2, independent) / σ²) / 2
end

function _spatial_inference_problem(fit::SPDELatentFit, Y, A, Cdiag, G; profile=false)
    p, rank = size(fit.Λ)
    θ = vcat(fit.β, log(fit.κ), log(sqrt(fit.dispersion)), pack_lambda(fit.Λ / fit.τ))
    nll = function (x)
        κ, σ = exp(x[p + 1]), exp(x[p + 2])
        isfinite(κ) && κ > 0 && isfinite(σ) && σ > 0 || return Inf
        Q = spde_precision(Cdiag, G, κ, 1.0; α=fit.α)
        Λ = unpack_lambda(view(x, p + 3:length(x)), p, rank)
        β = view(x, 1:p)
        if profile
            σ² = abs2(σ)
            isfinite(σ²) && σ² > 0 && all(isfinite, Λ) || return Inf
            return _spatial_gaussian_latent_nll(Y, β, Λ, A, Q, σ²)
        end
        return -spde_latent_marginal_loglik(Normal(0, σ), Y, fit.N, Λ, β, fit.link, A, Q)
    end
    return θ, nll
end

function _spatial_inference_problem(fit::SPDEIndepFit, Y, A, Cdiag, G; profile=false)
    p = length(fit.β)
    scales = fit.common ? [first(fit.τ)] : fit.τ
    θ = vcat(fit.β, log(fit.κ), log(sqrt(fit.σ2)), log.(scales))
    nll = function (x)
        κ, σ² = exp(x[p + 1]), exp(2 * x[p + 2])
        isfinite(κ) && κ > 0 && isfinite(σ²) && σ² > 0 || return Inf
        return -sum(1:p) do i
            τ = exp(x[p + 2 + (fit.common ? 1 : i)])
            isfinite(τ) && τ > 0 || return -Inf
            Q = spde_precision(Cdiag, G, κ, τ; α=fit.α)
            spde_gaussian_marginal_loglik(view(Y, i, :), A, Q, σ²; μ=x[i])
        end
    end
    return θ, nll
end

function _spatial_fitted_objective(fit::_SpatialGaussianFormulaFit; profile=false)
    model = fit.fit
    model.converged || return nothing
    A = spde_projector(model.nodes, model.tris, fit.locations)
    Cdiag, G = spde_fem(model.nodes, model.tris)
    θ, nll = _spatial_inference_problem(model, fit.y, A, Cdiag, G; profile)
    objective = function (x)
        try
            return nll(x)
        catch err
            _spde_infeasible(err) || rethrow()
            return Inf
        end
    end
    isapprox(objective(θ), -loglikelihood(fit); atol=1e-6, rtol=1e-7) || return nothing
    return (; θ, objective)
end

function _spatial_fixed_covariance(fit::_SpatialGaussianFormulaFit)
    model = fit.fit
    model isa SPDELatentFit && all(iszero, model.Λ) && return nothing
    model isa _SpatialGaussianUniqueFit && !_spatial_unique_identified(model) && return nothing
    problem = _spatial_fitted_objective(fit)
    problem === nothing && return nothing
    (; θ, objective) = problem
    H = _fd_hessian(objective, θ)
    all(isfinite, H) || return nothing
    factor = cholesky(Symmetric(H); check=false)
    isposdef(factor) || return nothing

    # Solve only for the inverse information's fixed-effect block.
    p = length(model.β)
    rhs = zeros(length(θ), p)
    for i in 1:p
        rhs[i, i] = 1.0
    end
    cov = (factor \ rhs)[1:p, :]
    all(isfinite, cov) && all(>(0), diag(cov)) || return nothing
    return (cov + cov') / 2
end

"""
    vcov(fit::_SpatialGaussianFormulaFit; corr=false)

Fixed-effect covariance for a quoted Gaussian spatial fit, in `coefnames(fit)`
order. Computes the fixed-effect block of the inverse observed information on
request. Set `corr=true` for the corresponding correlation matrix.
"""
function StatsAPI.vcov(fit::_SpatialGaussianFormulaFit; corr::Bool=false)
    cov = _spatial_fixed_covariance(fit)
    if cov === nothing
        @warn "Fixed-effect covariance is unavailable for this spatial fit. Returning NaN."
        p = length(fit.fit.β)
        return fill(NaN, p, p)
    end
    return corr ? _cov2cor(cov) : cov
end

# Use TMB's adaptive displacement grid for a single fixed coefficient.
# Reoptimize all other identified coordinates at every sampled point.
function _spatial_fixed_profile(problem, index, ystep, ytol, parm_range)
    (; θ, objective) = problem
    center = θ[index]
    nuisance = [j for j in eachindex(θ) if j != index]
    maxsteps = ceil(Int, 5 * (ytol / ystep))
    function walk(stride)
        work = copy(θ)
        start = θ[nuisance]
        function at_offset(offset)
            work[index] = center + offset
            function constrained(values)
                work[nuisance] .= values
                return objective(work)
            end
            algorithm = Optim.BFGS(linesearch=Optim.LineSearches.BackTracking(order=3))
            solution = Optim.optimize(constrained, start, algorithm,
                Optim.Options(g_tol=1e-7, f_reltol=1e-12, iterations=300); autodiff=:finite)
            value = Optim.minimum(solution)
            isfinite(value) && Optim.converged(solution) || return missing
            start .= Optim.minimizer(solution)
            return value
        end
        offsets = [0.0]
        values = Union{Missing,Float64}[at_offset(0.0)]
        ismissing(first(values)) && return (; offsets, values)
        for _ in 1:maxsteps
            offset = last(offsets) + stride
            parm_range[1] <= center + offset <= parm_range[2] || break
            previous = last(values)
            value = at_offset(offset)
            push!(offsets, offset)
            push!(values, value)
            (ismissing(value) || abs(value - first(values)) > ytol) && break
            change = abs(value - previous)
            low_change = value >= first(values) ? ystep / 4 : ystep / 8
            if change > ystep
                stride /= 2
            elseif change < low_change
                stride *= 2
            end
        end
        return (; offsets, values)
    end
    lo, hi = walk(-1e-4), walk(1e-4)
    return (theta=center .+ [reverse(lo.offsets); hi.offsets],
            value=[reverse(lo.values); hi.values])
end

function _spatial_interval_rows(fit, parm)
    terms = fit.coefficient_prefix .* fit.response_labels
    selectors = parm isa AbstractVector ? parm : [parm]
    if all(label -> label isa AbstractString && startswith(label, "b_fix["), selectors)
        indices = sort!(unique(_fixed_effect_index.(selectors)))
        _julia_bridge_ci_indices(indices, terms)
        return indices, ["b_fix[$j]" for j in indices]
    end
    if all(label -> label isa AbstractString, selectors)
        selectors = map(selectors) do label
            label in terms && return label
            index = findfirst(==(label), fit.response_labels)
            return index === nothing ? label : terms[index]
        end
    end
    indices = _julia_bridge_ci_indices(parm === nothing ? nothing : selectors, terms)
    return indices, terms[indices]
end

"""
    confint(fit::_SpatialGaussianFormulaFit, [parm]; level=0.95, method=:profile)
    confint(fit::_SpatialGaussianFormulaFit; parm=nothing, level=0.95, method=:profile)

Return named fixed-effect intervals for a complete quoted Gaussian spatial fit.
The default profiles the fitted likelihood and interpolates the signed-root
profile at the confidence cutoff, as in gllvmTMB. Use `method=:wald` for
intervals from the fixed-effect observed information. Both methods accept
strings or symbols. Select rows by fitted term, response name, one-based
position, or an R target such as `"b_fix[1]"`.

For a profile, `ystep` controls the adaptive likelihood step and `ytol` sets
its likelihood budget. Use `parm_range` (or `var"parm.range"`) to restrict the
searched coefficient values.
"""
function StatsAPI.confint(fit::_SpatialGaussianFormulaFit; parm=nothing, kwargs...)
    return confint(fit, parm; kwargs...)
end

function StatsAPI.confint(fit::_SpatialGaussianFormulaFit, parm; level::Real=0.95,
        method=:profile, ystep=0.5, ytol=nothing, parm_range=nothing, var"parm.range"=nothing)
    0 < level < 1 || throw(ArgumentError("level must be strictly between zero and one."))
    method isa Union{Symbol,AbstractString} && method in (:wald, "wald", :profile, "profile") ||
        throw(ArgumentError("Gaussian spatial fixed effects support profile or Wald intervals."))
    indices, terms = _spatial_interval_rows(fit, parm)
    estimates = fit.fit.β[indices]
    if method in (:wald, "wald")
        covariance = _spatial_fixed_covariance(fit)
        se = covariance === nothing ? fill(NaN, length(indices)) : sqrt.(diag(covariance)[indices])
        halfwidth = -quantile(Normal(), (1 - level) / 2) .* se
        return _confidence_matrix((lower=estimates .- halfwidth, upper=estimates .+ halfwidth),
                                  terms, level)
    end

    crit = quantile(Chisq(1), level) / 2
    budget = ytol === nothing ? crit + 1 : ytol
    ystep isa Real && !(ystep isa Bool) && isfinite(ystep) && ystep > 0 ||
        throw(ArgumentError("ystep must be positive and finite."))
    budget isa Real && !(budget isa Bool) && isfinite(budget) && budget > 0 &&
        isfinite(5 * (budget / ystep)) && 5 * (budget / ystep) < typemax(Int) ||
        throw(ArgumentError("Specify a positive, finite profile budget and step."))
    parm_range !== nothing && var"parm.range" !== nothing &&
        throw(ArgumentError("Supply only one of parm_range and parm.range."))
    limits = something(parm_range, var"parm.range", (-Inf, Inf))
    limits isa Union{Tuple,AbstractVector} && length(limits) == 2 &&
        all(x -> x isa Real && !(x isa Bool), limits) && limits[1] < limits[2] ||
        throw(ArgumentError("Specify an increasing pair for the profile range."))
    lower = fill(NaN, length(indices))
    upper = copy(lower)
    problem = _spatial_fitted_objective(fit; profile=true)
    if problem !== nothing
        nll_hat = -loglikelihood(fit)
        for index in unique(indices)
            trace = _spatial_fixed_profile(problem, index, ystep, budget, limits)
            bounds = _temporal_profile_bounds(trace.theta, trace.value, nll_hat,
                                              problem.θ[index], crit)
            selected = findall(==(index), indices)
            lower[selected] .= isfinite(coalesce(bounds.lower, NaN)) ? bounds.lower : NaN
            upper[selected] .= isfinite(coalesce(bounds.upper, NaN)) ? bounds.upper : NaN
        end
    end
    return _confidence_matrix((; lower, upper), terms, level)
end
