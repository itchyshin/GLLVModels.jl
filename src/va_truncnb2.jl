# c is the negative log probability of an untruncated zero. Split the
# zero-truncation normalizer into log(c) and log(expm1(c)/c). In turn,
# log(c) is η plus log(softplus(z)/exp(z)), where z = η - logsize.
function _va_truncnb2_node(y, logsize, η, rise, drise, logfactorial)
    z = η - logsize
    softplus, p = _va_softplus(z), _va_logistic(z)
    if z < -9
        x = exp(z)
        centered_ratio = -x * (1/2 - x * (1/3 - x * (1/4 - x/5)))
        log_ratio = log1p(centered_ratio)
        complement = x * (1/2 - x * (2/3 - x * (3/4 - x * 4/5))) / (1 + centered_ratio)
        c = exp(η + log_ratio)
    else
        log_ratio = log(softplus) - z
        complement = (softplus - p) / softplus
        c = exp(logsize) * softplus
    end

    log_exprel = if c < 1e-3
        c2 = c^2
        c/2 + c2 * (1/24 - c2/2880)
    else
        c + log(-expm1(-c)) - log(c)
    end
    excess, _ = _truncpois_excess_variance(c)
    value = rise - logfactorial + (y - 1) * η - y * softplus - log_ratio - log_exprel
    # complement = 1 - logistic(z)/softplus(z), and excess is the
    # derivative of log(expm1(c)/c) with respect to log(c).
    mean_score = (y - 1) - y * p + complement - excess * (1 - complement)
    size_score = drise + y * p - complement * (1 + excess)
    return value, mean_score, size_score
end

function _va_truncnb2_cell(logsize, y::Int, μ, v, nodes, weights)
    rise, drise = _va_nb2_logrise(logsize, exp(logsize), y)
    logfactorial = loggamma(float(y) + 1)
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dsize = zero(logsize + μ + v)
    for (x, weight) in zip(nodes, weights)
        node, slope, size_score = _va_truncnb2_node(y, logsize, μ + scale * x, rise, drise, logfactorial)
        value += weight * node
        dμ += weight * slope
        dv += weight * slope * x
        dsize += weight * size_score
    end
    normalizer = inv(sqrt(π))
    variance_score = v > 1e-12 ? dv * normalizer / scale : zero(dv)
    return value * normalizer, dμ * normalizer, variance_score, dsize * normalizer
end

function _fit_va_model(::TruncatedNegBin2, Y, N; rank, mask, gh_nodes)
    empirical = log.(max.(Y .- 0.5, 0.5))
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logsize, y, μ, v) = _va_truncnb2_cell(logsize, y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, "Zero-truncated NB2", Y, empirical, 4.0; rank, mask)
end

_va_family_link(::TruncatedNegBin2) = "truncated_nbinom2", "log"
_va_scale_parameters(::TruncatedNegBin2, fit::_ProfiledWideVAState) =
    fill("log_phi_truncnb2", length(fit.logshape)), copy(fit.logshape)
