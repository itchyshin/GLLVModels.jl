module Rank1LaplaceReference

using SpecialFunctions: digamma, loggamma, trigamma

# Independent scalar-mode reference for the fixed, rank-one release fixtures.
# All terms except the high-shape Beta trigamma use 256-bit arithmetic. The
# Float64 trigammas feed only the log-determinant, which is well-conditioned
# at those fitted points.
_rank1_score(::Val{:gamma}, η, y, a) = a * (y * exp(-η) - 1)

function _rank1_score(::Val{:beta}, η, y, φ)
    μ = inv(1 + exp(-η))
    return φ * μ * (1 - μ) * (log(y / (1 - y)) - digamma(μ * φ) + digamma((1 - μ) * φ))
end

function _rank1_score(::Val{:gp1}, η, y, α)
    μ = exp(η)
    return (y - μ) / (1 + α * μ)^2
end

function _rank1_score(::Val{:nb2}, η, y, r)
    μ = exp(η)
    return (y - μ) / (1 + μ / r)
end

function _rank1_density_weight(::Val{:gamma}, η, y, a)
    t = y * exp(-η)
    return a * (log(a) - η) + (a - 1) * log(y) - a * t - loggamma(a), a * t
end

function _rank1_density_weight(::Val{:beta}, η, y, φ)
    μ = inv(1 + exp(-η))
    a, b = φ * μ, φ * (1 - μ)
    μ₁ = μ * (1 - μ)
    bracket = log(y / (1 - y)) - digamma(a) + digamma(b)
    weight = (φ * μ₁)^2 * (trigamma(Float64(a)) + trigamma(Float64(b))) -
             φ * μ₁ * (1 - 2μ) * bracket
    value = loggamma(φ) - loggamma(a) - loggamma(b) +
            (a - 1) * log(y) + (b - 1) * log1p(-y)
    return value, weight
end

function _rank1_density_weight(::Val{:gp1}, η, y, α)
    μ = exp(η)
    g, h = 1 + α * μ, 1 + α * y
    value = y * (η - log(g)) + (y - 1) * log(h) - loggamma(y + 1) - μ * h / g
    return value, μ / g^2 # Fisher log-determinant, as used by GP-1/log.
end

function _rank1_density_weight(::Val{:nb2}, η, y, r)
    μ = exp(η)
    value = loggamma(r + y) - loggamma(r) - loggamma(y + 1) +
            y * (η - log(r)) - (r + y) * log1p(μ / r)
    return value, μ * (1 + y / r) / (1 + μ / r)^2
end

function rank1_laplace_reference(family, Y, predictor, loadings, dispersion)
    return setprecision(BigFloat, 256) do
        η₀, λ, d = BigFloat.(predictor), BigFloat.(only(eachcol(loadings))), BigFloat.(dispersion)
        total = zero(BigFloat)
        for i in axes(Y, 2)
            y = BigFloat.(view(Y, :, i))
            η = view(η₀, :, i)
            score(z) = sum(λ[t] * _rank1_score(family, η[t] + λ[t] * z, y[t], d[t])
                           for t in eachindex(λ)) - z
            lo, hi = BigFloat(-16), BigFloat(16)
            score(lo) > 0 > score(hi) || error("Rank-one reference mode is not bracketed")
            for _ in 1:100
                mid = (lo + hi) / 2
                if score(mid) > 0
                    lo = mid
                else
                    hi = mid
                end
            end
            z = (lo + hi) / 2
            value, curvature = -z^2 / 2, one(BigFloat)
            for t in eachindex(λ)
                ℓ, w = _rank1_density_weight(family, η[t] + λ[t] * z, y[t], d[t])
                value += ℓ
                curvature += λ[t]^2 * w
            end
            total += value - log(curvature) / 2
        end
        return Float64(total)
    end
end

end
