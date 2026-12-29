struct _TabFamily{ZI}
    delta::Float64
    link::Symbol
end

_tab_zi(::_TabFamily{ZI}) where {ZI} = ZI
_tab_name(family::_TabFamily) = _tab_zi(family) ? "zitab" : "tab"

function _tab_family(::Val{ZI}, delta, link) where {ZI}
    delta isa Real && !(delta isa Bool) && 0 < Float64(delta) < 0.5 ||
        throw(ArgumentError("delta must be a finite number strictly between zero and 0.5."))
    name = ZI ? "zi_tab" : "tab"
    return _TabFamily{ZI}(Float64(delta), Symbol(_reference_link(link, name)))
end

"""
    tab(delta; link="logit")
    tab(; delta, link="logit")

Construct a tail-adjusted beta family for recorded cover. Supply the
rounding cutoff `delta` in proportion units, strictly between zero and
0.5. Values in the two tails are recorded as zero and one. Fit with
[`gllvm`](@ref), a fixed-effect formula and the logit link.
"""
tab(delta; link="logit") = _tab_family(Val(false), delta, link)
tab(delta, link) = tab(delta; link)
tab(; delta, link="logit") = tab(delta; link)

"""
    zi_tab(delta; link="logit")
    zi_tab(; delta, link="logit")

Construct the zero-inflated tail-adjusted beta family. The extra-zero
probability is estimated separately for each response. The recording
cutoff and fixed-effect formula work as for [`tab`](@ref).
"""
zi_tab(delta; link="logit") = _tab_family(Val(true), delta, link)
zi_tab(delta, link) = zi_tab(delta; link)
zi_tab(; delta, link="logit") = zi_tab(delta; link)

const zitab = zi_tab

family(f::_TabFamily) = (; family=_tab_name(f), link=String(f.link), delta=f.delta)

# The shape recurrence and cap follow the pinned R engine's gllvmTMB_tab.h.
_tab_logsigmoid(x) = x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))
_tab_precision(x) = 10000 * exp(_tab_logsigmoid(x - log(10000)))
_tab_shapes(eta, phi) = (exp(_tab_logsigmoid(eta)) * phi,
                         exp(_tab_logsigmoid(-eta)) * phi)

function _tab_beta_fraction(a, b, x)
    c = one(a)
    d = inv(1 - (a + b) * x / (a + 1))
    fraction = d
    for m in 1:(a + b <= 200 ? 32 : 100)
        cstep = m * (b - m) * x / ((a + 2m - 1) * (a + 2m))
        d = inv(1 + cstep * d)
        c = 1 + cstep / c
        fraction *= d * c
        cstep = -(a + m) * (a + b + m) * x / ((a + 2m) * (a + 2m + 1))
        d = inv(1 + cstep * d)
        c = 1 + cstep / c
        fraction *= d * c
    end
    return fraction
end

function _tab_logbeta_lower(x, a, b)
    front = loggamma(a + b) - loggamma(a) - loggamma(b) + a * log(x) + b * log1p(-x)
    if x > (a + 1) / (a + b + 2)
        upper = front + log(_tab_beta_fraction(b, a, 1 - x)) - log(b)
        return log(-expm1(upper))
    end
    return front + log(_tab_beta_fraction(a, b, x)) - log(a)
end

function _tab_base_logmass(y, a, b, delta)
    iszero(y) && return _tab_logbeta_lower(delta, a, b)
    isone(y) && return _tab_logbeta_lower(delta, b, a)
    return loggamma(a + b) - loggamma(a) - loggamma(b) +
           (a - 1) * log(y) + (b - 1) * log1p(-y)
end

function _tab_zero_adjustment(logmass, y, zi)
    component = _tab_logsigmoid(-zi) + logmass
    iszero(y) || return component
    extra = _tab_logsigmoid(zi)
    larger, smaller = max(component, extra), min(component, extra)
    return larger + log1p(exp(smaller - larger))
end

function _tab_nll(par, X, values, ids, weights, family::_TabFamily{ZI}, n_responses) where {ZI}
    n_fixed = size(X, 2)
    beta = view(par, 1:n_fixed)
    phi = _tab_precision.(view(par, n_fixed + 1:n_fixed + n_responses))
    eta = X * beta
    objective = zero(eltype(par))
    for i in eachindex(values)
        iszero(weights[i]) && continue
        group = ids[i]
        a, b = _tab_shapes(eta[i], phi[group])
        a > 0 && b > 0 && isfinite(a) && isfinite(b) || return oftype(objective, Inf)
        logmass = _tab_base_logmass(values[i], a, b, family.delta)
        ZI && (logmass = _tab_zero_adjustment(logmass, values[i], par[n_fixed + n_responses + group]))
        objective -= weights[i] * logmass
    end
    return objective
end

function _tab_moment(delta, m, a, b, order)
    upper = exp(_tab_logbeta_lower(delta, b, a))
    left = exp(_tab_logbeta_lower(delta, a + order, b))
    right = exp(_tab_logbeta_lower(delta, b, a + order))
    return upper + m * max(0.0, 1 - (left + right))
end

function _tab_recorded_mean(delta, eta, phi, zi)
    a, b = _tab_shapes(eta, phi)
    return (1 - zi) * _tab_moment(delta, exp(_tab_logsigmoid(eta)), a, b, 1)
end
