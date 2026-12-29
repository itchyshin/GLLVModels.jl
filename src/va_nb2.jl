# log Γ(r + y) - log Γ(r) - y log(r), with its log-size derivative.
function _va_nb2_logrise(logsize, r, y::Int)
    y <= 1 && return zero(r), zero(r)
    rise, series = _truncnb2_logrise_series(r, y)
    if series
        n = y - 1
        x, z = n / r, inv(float(n))
        a, b = (2 + z) / 12, (1 + z) / 12
        c = (2 + z) * (3 + 3z - z^2) / 120
        d = (1 + z) * (2 + 2z - z^2) / 60
        return rise, -y * x * (0.5 - 2a*x + 3b*x^2 - 4c*x^3 + 5d*x^4)
    end
    q = r + y
    if r < 50
        return loggamma(q) - loggamma(r) - y * logsize, r * (digamma(q) - digamma(r)) - y
    end
    correction(z) = inv(z) / 12 - inv(z)^3 / 360 + inv(z)^5 / 1260 - inv(z)^7 / 1680
    slope(z) = -inv(z)^2 / 12 + inv(z)^4 / 120 - inv(z)^6 / 252 + inv(z)^8 / 240
    t = y / r
    h = log1p(t)
    return ((q - 0.5) * h - y + correction(q) - correction(r),
            r * (h - t + slope(q) - slope(r)) + y / (2q))
end

# The leading terms of logistic(z) and softplus(z) cancel for a
# small mean-to-size ratio. Evaluate their difference before scaling.
function _va_nb2_scaled_slope_difference(z, r)
    if z < -9
        x = exp(z)
        return -(r * x) * x * (1/2 - x * (2/3 - x * (3/4 - x * (4/5 - x * 5/6))))
    end
    return r * (_va_logistic(z) - _va_softplus(z))
end

function _va_nb2_size_offset(z, v, r, nodes, weights)
    if v <= 1e-6
        p = _va_logistic(z)
        q = 1 - p
        rp2q = (r * p) * p * q
        a = 1 - 6p * q
        b = 1 - 30p + 150p^2 - 240p^3 + 120p^4
        d2 = -2rp2q
        d4 = rp2q * (-2a + q * (-6 + 12p))
        d6 = rp2q * (-2b + q * (-30 + 300p - 720p^2 + 480p^3))
        return _va_nb2_scaled_slope_difference(z, r) + v * d2 / 2 + v^2 * d4 / 8 + v^3 * d6 / 48
    end
    scale = sqrt(2v)
    return sum(w * _va_nb2_scaled_slope_difference(z + scale * x, r)
               for (x, w) in zip(nodes, weights)) / sqrt(π)
end

function _va_nb2_cell(logsize, y::Int, μ, v, nodes, weights)
    r = exp(logsize)
    z = μ - logsize
    expected, dμ, dv = _va_rank_two_softplus(z, v, nodes, weights)
    rise, drise = _va_nb2_logrise(logsize, r, y)
    return (rise - loggamma(float(y) + 1) + y * μ - (y + r) * expected,
            y - (y + r) * dμ, -(y + r) * dv,
            drise + y * dμ + _va_nb2_size_offset(z, v, r, nodes, weights))
end

function _fit_va_model(::NegativeBinomial, Y, N; rank, mask, gh_nodes)
    empirical = log.(Y .+ 0.5)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logsize, y, μ, v) = _va_nb2_cell(logsize, y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, "NB2", Y, empirical, 4.0; rank, mask)
end

_va_family_link(::NegativeBinomial) = "nbinom2", "log"
_va_scale_parameters(::NegativeBinomial, fit::_ProfiledWideVAState) =
    fill("log_phi_nbinom2", length(fit.logshape)), copy(fit.logshape)
