function _wide_va_response_data(::_WideDeltaMarker, specs, data, group, unit)
    Y, _, mask, units = _wide_va_response_data(Normal(), specs, data, group, unit)
    _check_response_support(:nonneg_real, Y, mask; caller = "Delta variational fitting")
    return Y, nothing, mask, units
end

function _va_delta_amount(::DeltaLogNormal, logscale, logy, μ, v)
    precision = exp(-2logscale)
    residual = logy - μ
    quadratic = precision * (residual^2 + v)
    return (-logy - log(2π)/2 - logscale - quadratic/2,
            precision * residual, -precision/2, quadratic - 1)
end

function _va_delta_amount(::DeltaGamma, logscale, logy, μ, v)
    value, dμ, dv, dshape = _va_gamma_cell(-2logscale, logy, μ, v)
    return value, dμ, dv, -2dshape
end

function _va_delta_cell(family::_WideDeltaMarker, logscale, y, μ, v, nodes, weights)
    present = !iszero(y)
    value, dμ, dv = _va_count_cell(Binomial(), present, 1, μ, v, nodes, weights)
    present || return value, dμ, dv, zero(logscale)
    amount, mean_score, variance_score, scale_score = _va_delta_amount(family, logscale, log(y), μ, v)
    return value + amount, dμ + mean_score, dv + variance_score, scale_score
end

function _fit_va_model(family::_WideDeltaMarker, Y, N; rank, mask, gh_nodes)
    empirical = map(y -> iszero(y) ? -1.0 : log(y), Y)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(logscale, y, μ, v) = _va_delta_cell(family, logscale, y, μ, v, nodes, weights)
    return _fit_response_scale_va(cell, first(_va_family_link(family)), Y, empirical, 0.65; rank, mask)
end

_va_family_link(::DeltaLogNormal) = "delta_lognormal", "log"
_va_family_link(::DeltaGamma) = "delta_gamma", "log"
_va_elbo(::_WideDeltaMarker, fit::_ProfiledWideVAState, Y) = fit.elbo

_va_delta_scale_label(::DeltaLogNormal) = "log_sigma_lognormal_delta"
_va_delta_scale_label(::DeltaGamma) = "log_phi_gamma_delta"
_va_scale_parameters(family::_WideDeltaMarker, fit::_ProfiledWideVAState) =
    fill(_va_delta_scale_label(family), length(fit.logshape)), copy(fit.logshape)
