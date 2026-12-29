function _wide_va_response_data(::Beta, specs, data, group, unit)
    Y, _, mask, units = _wide_va_response_data(Normal(), specs, data, group, unit)
    _check_response_support(:beta, Y, mask; caller = "Beta variational fitting")
    return Y, nothing, mask, units
end

# Recurrence avoids an intermediate 1/x in the small-shape limit.
_va_beta_scaled_digamma(x) = x < 1 ? x * digamma(x + 1) - 1 : x * digamma(x)
_va_beta_digamma_correction(x) = -inv(x) / 2 - inv(x)^2 / 12 + inv(x)^4 / 120 -
                                inv(x)^6 / 252 + inv(x)^8 / 240

# When only one shape is large, subtracting its scaled digamma from
# the total's can discard its entire score. Use the log ratio directly.
function _va_beta_shape_score(shape, other, total, logresponse, scaled_total)
    if shape >= _BETA_STIRLING_FROM
        difference = log1p(other / shape) + _va_beta_digamma_correction(total) - _va_beta_digamma_correction(shape)
        return shape * (logresponse + difference)
    end
    return shape * logresponse + (shape / total) * scaled_total - _va_beta_scaled_digamma(shape)
end

function _va_beta_node(logprecision, η, y)
    a = exp(logprecision - _va_softplus(-η))
    b = exp(logprecision - _va_softplus(η))
    s = a + b
    if !(isfinite(s) && a > 0 && b > 0)
        invalid = oftype(s, -Inf)
        return invalid, zero(s), zero(s)
    end
    value = _beta_logpdf(a, b, y)
    ly, l1y = log(y), log1p(-y)
    if _beta_stirling_applies(a, b)
        # As in the native density, keep the difference y * (a + b) - a
        # accurate near the fitted mean, even at very large precision.
        bb = s - a
        compensated = (a - (s - bb)) + (b - bb)
        d = fma(y, s, -a) + y * compensated
        u, w = d / a, -d / b
        log_ratio_a = abs(u) < 0.5 ? log1p(u) : ly + log(s) - log(a)
        log_ratio_b = abs(w) < 0.5 ? log1p(w) : l1y + log(s) - log(b)
        ca, cb = _va_beta_digamma_correction(a), _va_beta_digamma_correction(b)
        dη = a * (b / s) * (log_ratio_a - log_ratio_b - ca + cb)
        kernel = a * _log1pmx(u, y * s / a) + b * _log1pmx(w, (1 - y) * s / b)
        dprecision = kernel + s * _va_beta_digamma_correction(s) - a * ca - b * cb
        return value, dη, dprecision
    end
    p, q = a / s, b / s
    common = _va_beta_scaled_digamma(s)
    ascore = _va_beta_shape_score(a, b, s, ly, common)
    bscore = _va_beta_shape_score(b, a, s, l1y, common)
    return value, q * ascore - p * bscore, ascore + bscore
end

function _va_beta_cell(logprecision, y, μ, v, nodes, weights)
    # The pinned evaluator holds the projected variance at this floor.
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dprecision = zero(logprecision + μ + v)
    for (x, weight) in zip(nodes, weights)
        node, dη, dp = _va_beta_node(logprecision, μ + scale * x, y)
        value += weight * node
        dμ += weight * dη
        dv += weight * dη * x
        dprecision += weight * dp
    end
    normalizer = inv(sqrt(π))
    variance_score = v > 1e-12 ? dv * normalizer / scale : zero(dv)
    return value * normalizer, dμ * normalizer, variance_score, dprecision * normalizer
end

function _fit_va_model(::Beta, Y, N; rank, mask, gh_nodes)
    data = mask === nothing ? Y : ifelse.(mask, Y, 0.5)
    empirical = log.(data) .- log1p.(-data)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logprecision, y, μ, v) = _va_beta_cell(logprecision, y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, "Beta", data, empirical, 12.0; rank, mask)
end

_va_family_link(::Beta) = "Beta", "logit"
_va_scale_parameters(::Beta, fit::_ProfiledWideVAState) =
    fill("log_phi_beta", length(fit.logshape)), copy(fit.logshape)
