struct _VABinomialLink{L<:Link}
    link::L
end

_va_binomial_link(::LogitLink) = "logit"
_va_binomial_link(::ProbitLink) = "probit"
_va_binomial_link(::CLogLogLink) = "cloglog"

function _va_evaluation_option(option)
    option isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("Set va_eval_method to auto, gh or jj."))
    name = string(option)
    isempty(name) && throw(ArgumentError("Set va_eval_method to auto, gh or jj."))
    for method in ("auto", "gh", "jj")
        startswith(method, name) && return method == "jj" ? :jj : :gh
    end
    throw(ArgumentError("Set va_eval_method to auto, gh or jj."))
end

function _va_evaluation_family(family, link, method)
    method === :gh || throw(ArgumentError("va_eval_method = :jj requires binomial logit."))
    return family
end

function _va_evaluation_family(family::Binomial, link, method)
    chosen = if link === nothing || link isa LogitLink || link === :logit || isequal(link, "logit")
        LogitLink()
    elseif link isa ProbitLink || link === :probit || isequal(link, "probit")
        ProbitLink()
    elseif link isa CLogLogLink || link === :cloglog || isequal(link, "cloglog")
        CLogLogLink()
    else
        throw(ArgumentError("Wide variational binomial links are logit, probit or cloglog."))
    end
    method === :jj && !(chosen isa LogitLink) &&
        throw(ArgumentError("va_eval_method = :jj requires binomial logit."))
    chosen isa LogitLink && method === :gh && return family
    return _VABinomialLink(chosen)
end

# In the left tail, compute the Mills-ratio correction and its derivatives
# directly. Adding x to the inverse Mills ratio there loses the correction.
function _va_probit_derivatives(x)
    if x < -10
        z = -x
        c = dc = ddc = zero(x)
        for k in 20:-1:1
            denom = z + c
            factor = (k / denom) / denom
            bend = 1 + dc
            c, dc, ddc = k / denom, -factor * bend, factor * (2 * bend^2 / denom - ddc)
        end
        return z + c, -1 - dc, ddc
    end
    d = exp(logpdf(Normal(), x) - logcdf(Normal(), x))
    dd = -d * (x + d)
    return d, dd, -dd * (x + d) - d * (1 + dd)
end

function _va_probit_cell(y, n, μ, v, nodes, weights)
    failures = n - y
    constant = _logbinom(n, y)
    if v <= 1e-6
        a, a2, a3 = _va_probit_derivatives(μ)
        b, b2, b3 = _va_probit_derivatives(-μ)
        dv = (y * a2 + failures * b2) / 2
        value = constant + y * logcdf(Normal(), μ) + failures * logcdf(Normal(), -μ) + v * dv
        dμ = y * (a + v * a3 / 2) - failures * (b + v * b3 / 2)
        return value, dμ, dv
    end
    scale = sqrt(2v)
    value = dμ = dv = zero(μ)
    for (x, w) in zip(nodes, weights)
        η = μ + scale * x
        value += w * (y * logcdf(Normal(), η) + failures * logcdf(Normal(), -η))
        slope = y * first(_va_probit_derivatives(η)) - failures * first(_va_probit_derivatives(-η))
        dμ += w * slope
        dv += w * x * slope
    end
    f = inv(sqrt(π))
    return constant + f * value, f * dμ, f * dv / scale
end

function _va_cloglog_success(η)
    # The pinned 1e-300 guard is on the exp(η) argument to log1mexp.
    η <= log(1e-300) && return log(1e-300), zero(η)
    η > 7 && return zero(η), zero(η)
    rate = exp(η)
    return log(-expm1(-rate)), rate / expm1(rate)
end

function _va_cloglog_cell(y, n, μ, v, nodes, weights)
    failures = n - y
    rate = iszero(failures) ? zero(μ) : failures * exp(μ + v / 2)
    isfinite(rate) || return (-Inf, zero(μ), zero(v))
    iszero(y) && return (-rate, -rate, -rate / 2)
    scale = sqrt(2max(v, 1e-12))
    value = dμ = dv = zero(μ)
    for (x, w) in zip(nodes, weights)
        ell, slope = _va_cloglog_success(μ + scale * x)
        value += w * ell
        dμ += w * slope
        dv += w * x * slope
    end
    f = y / sqrt(π)
    return (_logbinom(n, y) + f * value - rate, f * dμ - rate,
            (v > 1e-12 ? f * dv / scale : zero(v)) - rate / 2)
end

function _va_jj_cell(y, n, μ, v)
    ξ² = μ^2 + v
    if ξ² <= 1e-6
        t = ξ² / 4
        bound = log(2) + t / 2 - t^2 / 12 + t^3 / 45
        derivative = (1/2 - t/6 + t^2/15) / 4
    else
        h = sqrt(ξ²) / 2
        bound = h + _va_softplus(-2h)
        derivative = tanh(h) / (8h)
    end
    centered = y - n / 2
    return _logbinom(n, y) + centered * μ - n * bound,
           centered - 2n * μ * derivative, -n * derivative
end

_va_link_cell(::ProbitLink, y, n, μ, v, nodes, weights) = _va_probit_cell(y, n, μ, v, nodes, weights)
_va_link_cell(::CLogLogLink, y, n, μ, v, nodes, weights) = _va_cloglog_cell(y, n, μ, v, nodes, weights)
_va_link_cell(::LogitLink, y, n, μ, v, nodes, weights) = _va_jj_cell(y, n, μ, v)

function _fit_va_model(family::_VABinomialLink, Y, N; rank, mask, gh_nodes)
    empirical = (Y .+ 0.5) ./ (N .+ 1.0)
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    function cell(_, counts, μ, v)
        value, dμ, dv = _va_link_cell(family.link, counts..., μ, v, nodes, weights)
        return value, dμ, dv, 0.0
    end
    return _fit_response_scale_va(cell, "Binomial", map(tuple, Y, N), empirical, nothing; rank, mask)
end

_va_evaluation_name(family) = "gh"
_va_evaluation_name(::_VABinomialLink{LogitLink}) = "jj"
_va_family_link(family::_VABinomialLink) = "binomial", _va_binomial_link(family.link)
_va_elbo(::_VABinomialLink, fit::_ProfiledWideVAState, Y) = fit.elbo
_va_scale_parameters(::_VABinomialLink, fit::_ProfiledWideVAState) = String[], Float64[]
