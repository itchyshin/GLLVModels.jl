# Ahrens and Dieter's Poisson generator (1982, Algorithm PD,
# doi:10.1145/355993.355997), in the precision tier used by R 4.5.3.
# Stream consumption is part of the seeded compatibility contract.

const _R_EXP_LOG2 = log(2.0)
const _R_EXP_BREAKPOINTS = (Tuple(cumsum([_R_EXP_LOG2^i / factorial(i) for i in 1:15]))..., 1.0)

# Ahrens and Dieter (1972), exponential Algorithm SA. Splitting a
# positive uniform's leading binary zeros from its mantissa gives
# the integral-log(2) part of the exponential.
function _r_exponential!(stream)
    mantissa, exponent = frexp(_r_uniform!(stream))
    offset = -exponent * _R_EXP_LOG2
    remainder = 2 * mantissa - 1
    if iszero(remainder)
        # Exact powers of two lie on the preceding bin's upper boundary.
        offset += _R_EXP_LOG2
        remainder = 1.0
    end
    remainder <= _R_EXP_LOG2 && return offset + remainder
    smallest = _r_uniform!(stream)
    for j in 2:length(_R_EXP_BREAKPOINTS)
        smallest = min(smallest, _r_uniform!(stream))
        remainder <= _R_EXP_BREAKPOINTS[j] && break
    end
    return offset + _R_EXP_LOG2 * smallest
end

function _r_small_poisson!(stream, rate)
    first_mass = exp(-rate)
    while true
        u = _r_uniform!(stream)
        probability = cumulative = first_mass
        u <= cumulative && return 0.0
        for count in 1:35
            probability *= rate / count
            cumulative += probability
            u <= cumulative && return Float64(count)
        end
        # Like the PD inversion table, restart in the truncated far tail.
    end
end

# PD Table I, first (seven-digit) tier, rounded for the R oracle.
const _R_PD_COEFFICIENTS = (-0.5, 0.3333333, -0.2500068, 0.2000118,
                            -0.1661269, 0.1421878, -0.1384794, 0.1250060)

function _r_pd_poisson_logmass(count, rate)
    if count < 10
        return -rate + log(rate^count / factorial(Int(count)))
    end
    relative_gap = (rate - count) / count
    deviance = if abs(relative_gap) <= 0.25
        count * relative_gap^2 * evalpoly(relative_gap, _R_PD_COEFFICIENTS)
    else
        count * log1p(relative_gap) - (rate - count)
    end
    stirling = (1 - inv(30 * count^2)) / (12 * count)
    return deviance - stirling - log(2π * count) / 2
end

function _r_pd_normal_logmass(count, rate, sigma)
    standardized = ((count - rate) + 0.5) / sigma
    correction₁ = inv(24 * rate)
    correction₂ = 0.3 * correction₁^2
    correction₃ = correction₁ * correction₂ / 7
    squared = standardized^2
    hermite₄ = evalpoly(squared, (3, -6, 1))
    hermite₆ = evalpoly(squared, (-15, 45, -15, 1))
    correction = 1 + correction₁ * (squared - 1) +
                     correction₂ * hermite₄ + correction₃ * hermite₆
    return log(correction) - squared / 2 - log(2π * rate) / 2
end

function _r_large_poisson!(stream, rate)
    sigma = sqrt(rate)
    normal = _r_normal!(stream)
    proposal = floor(rate + sigma * normal)
    if proposal >= 0
        proposal >= floor(rate - 1.1484) && return proposal
        u = _r_uniform!(stream)
        6 * rate^2 * u >= (rate - proposal)^3 && return proposal
        log_ratio = _r_pd_poisson_logmass(proposal, rate) -
                    _r_pd_normal_logmass(proposal, rate, sigma)
        log1p(-u) <= log_ratio && return proposal
    end
    while true
        tail = _r_exponential!(stream)
        sign_draw = 2 * _r_uniform!(stream) - 1
        standardized = 1.8 + copysign(tail, sign_draw)
        standardized <= -0.6744 && continue
        proposal = floor(rate + sigma * standardized)
        log_normal = _r_pd_normal_logmass(proposal, rate, sigma)
        log_ratio = _r_pd_poisson_logmass(proposal, rate) - log_normal
        excess = exp(tail + log_normal) * expm1(log_ratio)
        0.1069 * abs(sign_draw) / rate <= excess && return proposal
    end
end

function _r_poisson!(stream, rate::Float64)
    isfinite(rate) && rate >= 0 || throw(ArgumentError("Poisson rates must be finite and nonnegative."))
    iszero(rate) && return 0.0
    return rate < 10 ? _r_small_poisson!(stream, rate) : _r_large_poisson!(stream, rate)
end
