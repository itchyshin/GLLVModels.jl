function _wide_va_response_data(::StudentTFamily, specs, data, group, unit)
    return _wide_va_response_data(Normal(), specs, data, group, unit)
end

function _va_student_shape(logdf)
    df_offset = exp(logdf)
    df = 1 + df_offset
    invdf = inv(df)
    if df >= 50
        # The log-Gamma ratio and its df score near the Gaussian limit.
        t2 = invdf^2
        norm = -log(2π)/2 + invdf * (-1/4 + t2 * (1/24 + t2 * (-1/20 + t2 * 17/112)))
        dnorm = (df_offset * invdf) * invdf * (1/4 + t2 * (-1/8 + t2 * (1/4 - t2 * 17/16)))
    else
        norm = loggamma((df + 1)/2) - loggamma(df/2) - log(df * π)/2
        dnorm = df_offset/2 * (digamma((df + 1)/2) - digamma(df/2) - invdf)
    end
    return (; df, df_offset, norm, dnorm)
end

function _va_student_node(y, η, logscale, shape)
    df, df_offset, norm, dnorm = shape
    residual = y - η
    z = iszero(residual) ? oftype(residual, -Inf) : 2 * (log(abs(residual)) - logscale) - log(df)
    softplus, p = _va_softplus(z), _va_logistic(z)
    value = norm - logscale - (df + 1)/2 * softplus
    mean_score = iszero(residual) ? zero(residual) : (df + 1) * p / residual
    scale_score = (df + 1) * p - 1
    df_score = dnorm + (_va_nb2_scaled_slope_difference(z, df_offset) + (df_offset / df) * p)/2
    return value, mean_score, scale_score, df_score
end

function _va_student_cell(logscale, logdf, y, μ, v, nodes, weights)
    shape = _va_student_shape(logdf)
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dscale = ddf = zero(logscale + logdf + μ + v)
    for (x, weight) in zip(nodes, weights)
        node, slope, ds, dd = _va_student_node(y, μ + scale * x, logscale, shape)
        value += weight * node
        dμ += weight * slope
        dv += weight * slope * x
        dscale += weight * ds
        ddf += weight * dd
    end
    normalizer = inv(sqrt(π))
    variance_score = v > 1e-12 ? dv * normalizer / scale : zero(dv)
    return value * normalizer, dμ * normalizer, variance_score, dscale * normalizer, ddf * normalizer
end

function _fit_va_model(family::StudentTFamily, Y, N; rank, mask, gh_nodes)
    ν = family.ν
    ν === nothing || (isfinite(ν) && ν > 1) ||
        throw(ArgumentError("Wide Student-t variational fitting requires finite df greater than one."))
    start = map(axes(Y, 1)) do j
        values = mask === nothing ? view(Y, j, :) : view(Y, j, view(mask, j, :))
        isempty(values) && throw(ArgumentError(
            "Student-t variational fitting requires at least one measured value per response."))
        center = median(values)
        return center, max(1.43 * median(abs.(values .- center)), 0.1)
    end
    centers, scales = first.(start), last.(start)
    empirical = clamp.(Y, centers .- 5 .* scales, centers .+ 5 .* scales)
    nodes, weights = _gauss_hermite(gh_nodes)
    if ν === nothing
        function free_cell(parameters, y, μ, v)
            value, dμ, dv, dscale, ddf = _va_student_cell(parameters..., y, μ, v, nodes, weights)
            return value, dμ, dv, (dscale, ddf)
        end
        initial = hcat(log.(scales), fill(log(4.0), length(scales)))
        return _fit_response_profile_va(free_cell, "Student-t", Y, empirical, initial;
                                        rank, mask, initial_beta = centers)
    end
    logdf = log(ν - 1)
    function fixed_cell(logscale, y, μ, v)
        value, dμ, dv, dscale, _ = _va_student_cell(logscale, logdf, y, μ, v, nodes, weights)
        return value, dμ, dv, dscale
    end
    return _fit_response_profile_va(fixed_cell, "Student-t", Y, empirical, log.(scales);
                                    rank, mask, initial_beta = centers)
end

_va_family_link(::StudentTFamily) = "student", "identity"

function _va_scale_parameters(family::StudentTFamily, fit::_ProfiledWideVAState)
    p = length(fit.β)
    scale = fill("log_sigma_student", p)
    labels = family.ν === nothing ? vcat(scale, fill("log_df_student", p)) : scale
    return labels, copy(fit.logshape)
end
