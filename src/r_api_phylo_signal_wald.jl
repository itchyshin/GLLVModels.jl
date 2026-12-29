function _quoted_phylo_indep_pair(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return nothing
    rhs = formula.args[3]
    Meta.isexpr(rhs, :call) && first(rhs.args) === :+ || return nothing
    terms = _flatten_plus(rhs)
    phylo = findall(term -> Meta.isexpr(term, :call) && first(term.args) in (:phylo_indep, :phylo_latent), terms)
    ordinary = findall(term -> Meta.isexpr(term, :call) && first(term.args) === :indep, terms)
    (isempty(phylo) || isempty(ordinary)) && return nothing
    length(phylo) == length(ordinary) == 1 ||
        throw(ArgumentError("Use one phylogenetic term and one indep term for this Gaussian formula."))
    ph, iid = only(phylo), only(ordinary)
    fixed = [term for (i, term) in pairs(terms) if i != ph && i != iid]
    any(term -> _is_quoted_relationship_intercept(term) || _is_quoted_spatial_intercept(term) ||
                _response_kernel_marker(term) || _is_structured_call(term), fixed) &&
        throw(ArgumentError("The paired phylogenetic formula supports two covariance terms."))
    return ((terms[ph], fixed), terms[iid])
end

function _quoted_phylo_cluster_sources(source, term, response_key, phylo_group, groups)
    term === nothing && return [source]
    cluster, common = _gaussian_unit_covariance_group(term, response_key, :indep)
    cluster === phylo_group ||
        throw(ArgumentError("The phylogenetic and indep terms must use the same grouping column."))
    levels = unique(groups)
    level_indices = Dict(label => i for (i, label) in enumerate(levels))
    ids = [level_indices[label] for label in groups]
    ordinary = SourceCovariance(Matrix{Float64}(I, length(levels), length(levels));
                               groups=ids, name=:cluster, mode=:indep, common)
    return [source, ordinary]
end

function _phylo_signal_likelihood(fit::GaussianSourcesFit)
    fit.observed_response === nothing &&
        throw(ArgumentError("Phylogenetic signal uncertainty requires retained complete Gaussian measurements."))
    length(fit.observed_response) == prod(fit.response_shape) ||
        throw(ArgumentError("Phylogenetic signal uncertainty requires a complete response grid."))
    Y = reshape(fit.observed_response, fit.response_shape)
    kernels = [s.projection * s.covariance * s.projection' for s in fit.sources]
    fixed_sigma = fit.residual_fixed ? fit.sigma_eps : nothing
    nll(theta) = _gaussian_sources_nll(Y, fit.sources, theta;
        projected=kernels, sigma_eps_fixed=fixed_sigma, X=fit.mean_design)
    isapprox(nll(fit.parameters), -fit.loglik; rtol=1e-8, atol=1e-8) ||
        throw(ArgumentError("Unable to replay the fitted Gaussian likelihood for signal uncertainty."))
    return nll
end

function _phylo_signal_information(fit::GaussianSourcesFit)
    H = ForwardDiff.hessian(_phylo_signal_likelihood(fit), fit.parameters)
    all(isfinite, H) || throw(ArgumentError("Fitted signal uncertainty requires finite likelihood curvature."))
    factor = cholesky(Symmetric(H); check=false)
    issuccess(factor) || throw(ArgumentError("Fitted signal uncertainty requires positive definite likelihood curvature."))
    return factor
end

function _phylo_signal_diag_coordinate(fit, source, response)
    p = first(fit.response_shape)
    previous = sum(s -> _source_nparams(s, p), fit.sources[1:source-1]; init=0)
    return length(fit.beta) + previous + (fit.sources[source].common ? 1 : response)
end

"""
    profile_ci_phylo_signal(fit; trait_idx=nothing, level=0.95,
                            phylo_level=:phy, cluster_level=:cluster, response_names=nothing)

Return the gllvmTMB signal-interval report for a complete Gaussian fit with
independent phylogenetic and ordinary variances at the same grouping level.
The signal is the phylogenetic share of these two fitted variances. The
observation residual lies outside the ratio.

For these diagonal fits, pinned gllvmTMB's profile request returns a
`"wald(numeric)"` interval. This method uses the same report and logit-scale
delta interval from Julia's fitted likelihood information. It requires a
unit-diagonal phylogenetic kernel. `trait_idx` selects one-based response
indices, including repeats, in fitted order.
"""
function profile_ci_phylo_signal(fit::GaussianSourcesFit;
        trait_idx=nothing, level=0.95, phylo_level=:phy, cluster_level=:cluster,
        response_names=nothing)
    level isa Real && !(level isa Bool) && 0 < level < 1 ||
        throw(ArgumentError("level must be a single number in (0, 1)."))
    phylo = _signal_source_index(fit.sources, phylo_level, :phylo_level)
    ordinary = _signal_source_index(fit.sources, cluster_level, :cluster_level)
    length(fit.sources) == 2 && phylo != ordinary && fit.sources[phylo].mode === :indep ||
        throw(ArgumentError("Signal intervals require a diagonal phylogenetic source and one ordinary diagonal."))
    K = fit.sources[phylo].covariance
    all(x -> isapprox(x, 1; atol=2e-8, rtol=0), diag(K)) ||
        throw(ArgumentError("The paired phylogenetic signal interval requires a unit-diagonal kernel."))
    labels = response_names
    if labels === nothing && fit.prediction_frame !== nothing
        labels = fit.prediction_frame.responses
    end
    point = extract_phylo_signal(fit; phylo_level, cluster_level, response_names=labels)
    requested = trait_idx === nothing ? eachindex(point.trait) :
                trait_idx isa Union{AbstractVector,Tuple} ? trait_idx : (trait_idx,)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= length(point.trait), requested) ||
        throw(ArgumentError("trait_idx must contain one-based response indices."))
    isempty(requested) && return nothing
    information = _phylo_signal_information(fit)
    z = quantile(Normal(), (1 + level) / 2)
    return map(collect(requested)) do t
        ph = _phylo_signal_diag_coordinate(fit, phylo, t)
        non = _phylo_signal_diag_coordinate(fit, ordinary, t)
        gradient = zeros(length(fit.parameters))
        gradient[ph], gradient[non] = 2, -2
        spread = z * sqrt(dot(gradient, information \ gradient))
        log_ratio = 2 * (fit.parameters[ph] - fit.parameters[non])
        h2 = point.H2[t]
        lo, hi = if 1e-8 < h2 < 1 - 1e-8
            (_tw_logistic(log_ratio - spread), _tw_logistic(log_ratio + spread))
        else
            width = spread * h2 * (1 - h2)
            (max(0, h2 - width), min(1, h2 + width))
        end
        (trait=point.trait[t], H2=h2, lower=lo, upper=hi, method="wald(numeric)")
    end
end

include("r_api_phylo_signal_profile.jl")
