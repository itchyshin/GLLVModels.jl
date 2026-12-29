# Accumulate count * logprob and the shifted rising Gamma term together.
# The Gamma recurrence keeps the result finite when the shape underflows.
function _va_betabinomial_endpoint(logprecision, logprob, count::Int)
    logshape = logprecision + logprob
    shape = exp(logshape)
    count == 0 && return zero(shape), zero(shape), zero(shape)
    if shape < 1
        hi, lo = shape + count, shape + 1
        correction = shape * (digamma(hi) - digamma(lo))
        return (logprob - (count - 1) * logprecision + loggamma(hi) - loggamma(lo),
                1 + correction, correction - (count - 1))
    end
    rise, slope = _va_nb2_logrise(logshape, shape, count)
    return count * logprob + rise, count + slope, slope
end

function _va_betabinomial_cell(logprecision, counts, μ, v, nodes, weights)
    y, trials = counts
    failures = trials - y
    precision = exp(logprecision)
    rise, drise = _va_nb2_logrise(logprecision, precision, trials)
    constant = _logbinom(trials, y) - rise
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dprecision = zero(logprecision + μ + v)
    for (x, weight) in zip(nodes, weights)
        η = μ + scale * x
        lp, lq = -_va_softplus(-η), -_va_softplus(η)
        a, aη, ap = _va_betabinomial_endpoint(logprecision, lp, y)
        b, bη, bp = _va_betabinomial_endpoint(logprecision, lq, failures)
        slope = exp(lq) * aη - exp(lp) * bη
        value += weight * (constant + a + b)
        dμ += weight * slope
        dv += weight * slope * x
        dprecision += weight * (ap + bp - drise)
    end
    normalizer = inv(sqrt(π))
    variance_score = v > 1e-12 ? dv * normalizer / scale : zero(dv)
    return value * normalizer, dμ * normalizer, variance_score, dprecision * normalizer
end

function _fit_va_model(::BetaBinom, Y, N; rank, mask, gh_nodes)
    empirical = log.(Y .+ 0.5) .- log.(N .- Y .+ 0.5)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logprecision, counts, μ, v) = _va_betabinomial_cell(logprecision, counts, μ, v, nodes, weights)
    # N = 1 makes the precision score exactly zero and retains this start,
    # the convention used by the pinned fit for single-trial responses.
    return _fit_response_scale_va(cell, "Beta-binomial", tuple.(Y, N), empirical, exp(1.0); rank, mask)
end

function _wide_va_response_data(family::Union{TruncatedPoisson,TruncatedNegBin2}, specs, data, group, unit)
    Y, N, mask, units = _wide_va_response_data(Poisson(), specs, data, group, unit)
    _check_response_support(:positive, Y, mask; caller = "$(_va_family_link(family)[1]) variational fitting")
    return Y, N, mask, units
end

function _va_truncpois_node(y, η, logfactorial)
    rate = exp(η)
    if rate < 1e-3
        rate2 = rate^2
        value = (y - 1) * η - logfactorial - rate / 2 - rate2 * (1/24 - rate2/2880)
    else
        value = y * η - rate - logfactorial - log(-expm1(-rate))
    end
    excess, _ = _truncpois_excess_variance(rate)
    return value, (y - 1) - excess
end

function _va_truncpois_cell(y, μ, v, nodes, weights)
    logfactorial = loggamma(float(y) + 1)
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = zero(μ + v)
    for (x, weight) in zip(nodes, weights)
        node, slope = _va_truncpois_node(y, μ + scale * x, logfactorial)
        value += weight * node
        dμ += weight * slope
        dv += weight * slope * x
    end
    normalizer = inv(sqrt(π))
    variance_score = v > 1e-12 ? dv * normalizer / scale : zero(dv)
    return value * normalizer, dμ * normalizer, variance_score, zero(value)
end

function _fit_va_model(::TruncatedPoisson, Y, N; rank, mask, gh_nodes)
    empirical = log.(max.(Y .- 0.5, 0.5))
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(_, y, μ, v) = _va_truncpois_cell(y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, "Zero-truncated Poisson", Y, empirical, nothing; rank, mask)
end

_va_family_link(::BetaBinom) = "betabinomial", "logit"
_va_family_link(::TruncatedPoisson) = "truncated_poisson", "log"
_va_scale_parameters(::BetaBinom, fit::_ProfiledWideVAState) =
    fill("log_phi_betabinom", length(fit.logshape)), copy(fit.logshape)
