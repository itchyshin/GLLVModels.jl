struct _RetainedGaussianPerVarFit{R,U,F}
    fit::GaussianPerVarFit
    responses::Matrix{Float64}
    design::Array{Float64,3}
    response_levels::Vector{R}
    units::Vector{U}
    formula::F
end

Base.show(io::IO, object::_RetainedGaussianPerVarFit) = show(io, object.fit)

coef(object::_RetainedGaussianPerVarFit) = copy(object.fit.β)
loglikelihood(object::_RetainedGaussianPerVarFit) = object.fit.loglik
nobs(object::_RetainedGaussianPerVarFit) = length(object.responses)
terms(object::_RetainedGaussianPerVarFit) = deepcopy(object.formula)

extract_Sigma(object::_RetainedGaussianPerVarFit; kwargs...) =
    _gaussian_unit_sigma(object.fit, string.(object.response_levels); kwargs...)

_sigma_table_payload(fit::_RetainedGaussianPerVarFit; kwargs...) =
    extract_Sigma(fit; _skip_info = true, kwargs...)

"""
    extract_Sigma_table(fit::_RetainedGaussianPerVarFit; format = :native, kwargs...)

Report the named covariance or correlation of a complete long Gaussian fit
retained with `pervar = true` and `keep_data = true`. The total covariance
includes the fitted independent unit variances. Use `part = :unique` for
those diagonal entries alone.
"""
extract_Sigma_table(fit::_RetainedGaussianPerVarFit; kwargs...) =
    _formatted_sigma_point_report(fit; kwargs...)

"""
    compare_Sigma_table(fit::_RetainedGaussianPerVarFit, truth; kwargs...)

Compare the retained long fit's point covariance table with a reference.
Use `truth_names` to align a matrix supplied in a different response order.
"""
compare_Sigma_table(fit::_RetainedGaussianPerVarFit, truth::AbstractMatrix; kwargs...) =
    _compare_fitted_sigma_table(fit, truth; kwargs...)

"""
    extract_residual_split(fit::_RetainedGaussianPerVarFit; rule = :gllvmtmb,
                          response_names = nothing)

Report named residual variance components for a complete long Gaussian fit
with `pervar = true` and `keep_data = true`. The independent diagonal belongs
to the unit covariance. As in the wide report, both residual columns are zero.
"""
function extract_residual_split(fit::_RetainedGaussianPerVarFit; rule = :gllvmtmb,
                                response_names = nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the Gaussian residual report."))
    n = length(fit.response_levels)
    labels = response_names === nothing ? string.(fit.response_levels) :
             _bridge_prediction_names(response_names, n, "trait")
    return _residual_split_table(labels, zeros(n), zeros(n))
end

function _communality_matrix(fit::_RetainedGaussianPerVarFit, tier, part, link_residual; kwargs...)
    tier in ("unit_obs", "phy") && return nothing
    return extract_Sigma(fit; level = tier, part, link_residual, kwargs...)
end

"""
    extract_communality(fit::_RetainedGaussianPerVarFit; level = :unit,
                        link_residual = :auto, ci = false, response_names = nothing)

Return the named shared variance fraction for a complete long Gaussian fit
with `pervar = true` and `keep_data = true`. The denominator is the unit
covariance including the fitted independent diagonal.
"""
extract_communality(fit::_RetainedGaussianPerVarFit; kwargs...) =
    _point_communality(fit, string.(fit.response_levels); kwargs...)

const _RE_SD_BLOCKS = ("diag_unit", "diag_unit_obs", "diag_species", "phylo", "re_int", "equalto")

function _re_sd_block(block)
    block === nothing && return first(_RE_SD_BLOCKS)
    name = block isa Symbol ? String(block) : block
    if name isa AbstractString
        name in _RE_SD_BLOCKS && return name
        matches = filter(choice -> startswith(choice, name), _RE_SD_BLOCKS)
        length(matches) == 1 && return only(matches)
    end
    throw(ArgumentError("block must identify one of $(join(_RE_SD_BLOCKS, ", "))."))
end

# Pinned TMB uses optimHess without an analytic marginal Hessian when random
# effects remain on the tape. Its default differences the score by 0.001
# in the fitted coordinates, including log SD rather than log variance.
function _re_sd_marginal_information(objective, theta, rank)
    rank == 0 && return ForwardDiff.hessian(objective, theta)
    information = zeros(length(theta), length(theta))
    gradient = ForwardDiff.GradientConfig(objective, theta)
    step = 1e-3
    trial = copy(theta)
    for j in eachindex(theta)
        trial[j] = theta[j] + step
        upper = ForwardDiff.gradient(objective, trial, gradient)
        trial[j] = theta[j] - step
        lower = ForwardDiff.gradient(objective, trial, gradient)
        information[:, j] .= (upper .- lower) ./ (2 * step)
        trial[j] = theta[j]
    end
    return (information + information') / 2
end

function _integrated_diag_unit_sd(fit::Union{WideGaussianFit{GaussianPerVarFit},_RetainedGaussianPerVarFit})
    gaussian = fit.fit
    y = fit.responses
    y isa Matrix{Float64} && gaussian.fixed_residual_sd > 0 ||
        throw(ArgumentError("diag_unit requires a complete Gaussian fit with an integrated unit diagonal."))

    p, rank = size(gaussian.Λ)
    q = length(gaussian.β)
    rr = rr_theta_len(p, rank)
    design = fit.design === nothing ? nothing : reshape(fit.design, length(y), q)
    centered(b) = design === nothing ? y .- b : y .- reshape(design * b, size(y))
    eps² = abs2(gaussian.fixed_residual_sd)
    if any(iszero, gaussian.ψ²)
        @warn "A fitted unique variance is on the zero boundary. Returning NaN standard errors."
        return fill(NaN, size(y))
    end
    common = fit isa WideGaussianFit && fit.common_unique
    function unpack(theta)
        b = view(theta, 1:q)
        loading = unpack_lambda(view(theta, q + 1:q + rr), p, rank)
        unique_variance = exp.(2 .* view(theta, q + rr + 1:length(theta)))
        return b, loading, common ? fill(only(unique_variance), p) : unique_variance
    end
    function objective(theta)
        b, loading, unique_variance = unpack(theta)
        return -gaussian_pervar_marginal_loglik(centered(b), loading, unique_variance .+ eps²)
    end
    function conditional_mean(theta)
        b, loading, unique_variance = unpack(theta)
        variance = unique_variance .+ eps²
        marginal = cholesky(Symmetric(loading * loading' + Diagonal(variance)))
        return vec(unique_variance .* (marginal \ centered(b)))
    end

    fitted_unique = common ? gaussian.ψ²[1:1] : gaussian.ψ²
    theta = vcat(gaussian.β, pack_lambda(gaussian.Λ), log.(fitted_unique) ./ 2)
    information = _re_sd_marginal_information(objective, theta, rank)
    factor = cholesky(Symmetric(information); check = false)
    if !isposdef(factor)
        @warn "Fit's Hessian is not positive-definite at the optimum. Returning NaN standard errors."
        return fill(NaN, size(y))
    end

    derivative = ForwardDiff.jacobian(conditional_mean, theta)
    from_parameters = vec(sum(abs2, factor.L \ derivative'; dims = 1))

    # Given the fixed parameters, marginalize the latent scores as well as
    # the independent observation errors. This sum avoids subtracting nearly
    # equal covariance matrices when the fixed observation SD is tiny.
    variance = gaussian.ψ² .+ eps²
    weight = gaussian.ψ² ./ variance
    from_cell = weight .* eps²
    if rank > 0
        loading = gaussian.Λ
        latent_factor = cholesky(Symmetric(I + loading' * (loading ./ variance)))
        from_latent = vec(sum(abs2, latent_factor.L \ loading'; dims = 1))
        from_cell .+= abs2.(weight) .* from_latent
    end
    return sqrt.(reshape(from_parameters, size(y)) .+ from_cell)
end

"""
    getREsd(fit; block = "diag_unit")

Report standard deviations for independent unit-by-response random effects.
The Gaussian `indep(1 | unit)` wide and `indep(0 + response | unit)` long
formulas support separate variances or one shared variance with
`common = true`. This report also supports a complete wide
`latent(..., unique = true)` fit or a retained long fit with `pervar = true`
and a positive `fixed_residual_sd`. Rows and columns follow the fitted
response and unit orders. The long formulas sort these levels. Each
variance includes conditional cell and latent-score variance plus the
delta contribution from estimated parameters.

An absent block raises `ArgumentError`. At an exact zero independent
variance or with information that is not positive-definite, the method
warns and returns a matrix of `NaN` values.

The legacy two-positional-argument call forwards to
[`latent_score_sd`](@ref), which reports conditional factor-score SDs.
"""
function getREsd(fit::Union{WideGaussianFit,_RetainedGaussianPerVarFit}; block = "diag_unit")
    name = _re_sd_block(block)
    name == "diag_unit" && fit.fit isa GaussianPerVarFit ||
        throw(ArgumentError("This fit has no $name random-effect block."))
    return _integrated_diag_unit_sd(fit)
end
