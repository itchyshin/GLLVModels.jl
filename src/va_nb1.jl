# For NB1 the negative-binomial size is exp(η - logphi) at each
# quadrature node. Use the normalized log rising product from NB2.
function _va_nb1_node(y::Int, η, logphi, logfactorial, softphi, probability, penalty_ratio)
    logsize = η - logphi
    if logphi < -9
        rate = exp(η)
        phi = exp(logphi)
        penalty = rate * penalty_ratio
        # exp(η - logphi) * (logistic(logphi) - softplus(logphi)).
        offset = -rate * phi * (1/2 - phi * (2/3 - phi * (3/4 - phi * (4/5 - phi * 5/6))))
    else
        penalty = exp(logsize + log(softphi))
        offset = penalty * ((probability - softphi) / softphi)
    end
    isfinite(penalty) || return (-Inf, 0.0, 0.0)
    iszero(y) && return (-penalty, -penalty, -offset)
    if logsize < -36
        # The first term of the rising product is size. The other
        # factors give (y-1)! up to a correction of order size * log(y).
        value = logsize - log(y) - y * _va_softplus(-logphi) - penalty
        return value, 1 - penalty, -1 + y * _va_logistic(-logphi) - offset
    end
    size = exp(logsize)
    rise, drise = isfinite(size) ? _va_nb2_logrise(logsize, size, y) : (0.0, 0.0)
    value = rise - logfactorial + y * (η - softphi) - penalty
    return value, drise + y - penalty, -drise - y * probability - offset
end

function _va_nb1_cell(logphi, y::Int, μ, v, nodes, weights)
    softphi = _va_softplus(logphi)
    probability = _va_logistic(logphi)
    phi = exp(logphi)
    penalty_ratio = iszero(phi) ? 1.0 : softphi / phi
    logfactorial = loggamma(float(y) + 1)
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dphi = 0.0
    for (x, weight) in zip(nodes, weights)
        node, slope, dispersion_score =
            _va_nb1_node(y, μ + scale * x, logphi, logfactorial, softphi, probability, penalty_ratio)
        value += weight * node
        dμ += weight * slope
        dv += weight * slope * x
        dphi += weight * dispersion_score
    end
    factor = inv(sqrt(π))
    variance_score = v > 1e-12 ? factor * dv / scale : 0.0
    return value * factor, dμ * factor, variance_score, dphi * factor
end

function _fit_va_model(::NB1, Y, N; rank, mask, gh_nodes)
    empirical = log.(Y .+ 0.5)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logphi, y, μ, v) = _va_nb1_cell(logphi, y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, "NB1", Y, empirical, 1.0; rank, mask)
end

_va_family_link(::NB1) = "nbinom1", "log"
_va_elbo(::NB1, fit::_ProfiledWideVAState, Y) = fit.elbo

_va_scale_parameters(::NB1, fit::_ProfiledWideVAState) =
    fill("log_phi_nbinom1", length(fit.logshape)), copy(fit.logshape)
