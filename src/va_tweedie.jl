function _wide_va_response_data(family::_WideTweedieFamily, specs, data, group, unit)
    family.link === :log || throw(ArgumentError("Tweedie variational fitting supports only the log link."))
    Y, _, mask, units = _wide_va_response_data(Normal(), specs, data, group, unit)
    _check_response_support(:nonneg_real, Y, mask; caller = "Tweedie variational fitting")
    return Y, nothing, mask, units
end

function _va_fixed_tweedie_power(requested)
    power = clamp(requested, _TWEEDIE_RANK_POWER_LO, _TWEEDIE_RANK_POWER_HI)
    if power != requested
        @warn "Requested Tweedie power is outside the fitting limits." requested power
    end
    return power
end

function _va_tweedie_cell(logphi, power, y, μ, v, nodes, weights; free_power)
    phi = exp(logphi)
    q, t = 1 - power, 2 - power
    supported = isfinite(phi) && phi > 0 && isfinite(power) && 1 < power < 2
    if supported && !iszero(y)
        # The existing differentiated series visits up to 5,000 terms on
        # either side of its mode. Its log-term curvature there is about
        # -(1 + t/(power - 1))/mode. Keep the window beyond nine local
        # standard deviations and the rounded mode within integer range.
        mode = exp(t * log(y) - logphi - log(t))
        supported = mode <= 1e8 && mode * (power - 1) <= 3e5
    end
    supported || return (-Inf, 0.0, 0.0, 0.0, 0.0)
    normalization = _tweedie_rank_normalizer(y, phi, power, free_power, true)
    scale = sqrt(2 * max(v, 1e-12))
    value = dμ = dv = dpower = 0.0
    for (x, weight) in zip(nodes, weights)
        η = μ + scale * x
        left = iszero(y) ? 0.0 : exp(log(y) + q * η - logphi)
        right = exp(t * η - logphi)
        slope = left - right
        value += weight * (left / q - right / t)
        dμ += weight * slope
        dv += weight * slope * x
        if free_power
            dpower += weight * (left * (inv(q)^2 - η / q) - right * (inv(t)^2 - η / t))
        end
    end
    factor = inv(sqrt(π))
    kernel = value * factor
    isfinite(kernel) || return (-Inf, 0.0, 0.0, 0.0, 0.0)
    variance_score = v > 1e-12 ? factor * dv / scale : 0.0
    return (normalization.value + kernel, factor * dμ, variance_score,
            normalization.logphi - kernel, normalization.power + factor * dpower)
end

function _fit_va_model(family::_WideTweedieFamily, Y, N; rank, mask, gh_nodes)
    empirical = log.(Y .+ 0.35)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    p = size(Y, 1)
    if family.p === nothing
        function free_cell(parameters, y, μ, v)
            logphi, raw = parameters
            power = _tweedie_rank_power(raw)
            value, dμ, dv, dphi, dpower =
                _va_tweedie_cell(logphi, power, y, μ, v, nodes, weights; free_power = true)
            return value, dμ, dv, (dphi, _tweedie_rank_dpower(raw) * dpower)
        end
        result = _fit_response_profile_va(free_cell, "Tweedie", Y, empirical, zeros(p, 2); rank, mask)
        fit = first(result)
        if fit.converged
            powers = _tweedie_rank_power.(view(fit.logshape, p+1:2p))
            near = findall(power -> min(power - _TWEEDIE_RANK_POWER_LO,
                                        _TWEEDIE_RANK_POWER_HI - power) <= 1e-5, powers)
            isempty(near) || @warn "Estimated Tweedie powers are near the fitting limits." responses=near powers=powers[near]
        end
        return result
    end
    power = _va_fixed_tweedie_power(family.p)
    function fixed_cell(logphi, y, μ, v)
        value, dμ, dv, dphi, _ =
            _va_tweedie_cell(logphi, power, y, μ, v, nodes, weights; free_power = false)
        return value, dμ, dv, dphi
    end
    return _fit_response_profile_va(fixed_cell, "Tweedie", Y, empirical, zeros(p); rank, mask)
end

_va_family_link(::_WideTweedieFamily) = "tweedie", "log"
_va_elbo(::_WideTweedieFamily, fit::_ProfiledWideVAState, Y) = fit.elbo

function _va_scale_parameters(family::_WideTweedieFamily, fit::_ProfiledWideVAState)
    p = length(fit.β)
    dispersion = fill("log_phi_tweedie", p)
    labels = family.p === nothing ? vcat(dispersion, fill("logit_p_tweedie", p)) : dispersion
    return labels, copy(fit.logshape)
end
