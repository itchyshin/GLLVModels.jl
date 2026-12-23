using Test, GLLVModels, Random
using Distributions
using Optim
using SpecialFunctions: loggamma
using StableRNGs

# cv_gllvm predicts a held-out cell at the site's conditional mode of z given the training
# cells of that site. For NB2, Gamma and Beta that mode depends on the dispersion. The mode
# solve was given the family marker the caller passed (`NegativeBinomial()` has r = 1,
# `Gamma()` shape 1, `Beta()` precision 1) instead of the dispersion the fold fit estimated.
# The reference below maximises the site log-posterior written out here, with the fold
# fit's own dispersion, by a bounded one-dimensional search (K = 1).

_f817_logpdf(::NegativeBinomial, d, y, μ) =
    loggamma(y + d) - loggamma(d) - loggamma(y + 1) + d * log(d / (d + μ)) + y * log(μ / (d + μ))
_f817_logpdf(::Gamma, d, y, μ) = d * log(d) - loggamma(d) + (d - 1) * log(y) - d * log(μ) - d * y / μ
_f817_logpdf(::Beta, d, y, μ) = loggamma(d) - loggamma(μ * d) - loggamma((1 - μ) * d) +
                                (μ * d - 1) * log(y) + ((1 - μ) * d - 1) * log(1 - y)
_f817_mean(::Beta, η) = 1 / (1 + exp(-η))
_f817_mean(_, η) = exp(η)

function _f817_disp(fit, t)
    nm = fieldnames(typeof(fit))
    :r_group in nm && return fit.r_group[fit.group[t]]
    :r in nm && return fit.r
    v = :φ in nm ? fit.φ : fit.α
    return v isa AbstractVector ? v[fit.group[t]] : v
end

# cv_gllvm's :random fold assignment from `rng` (its first draw is the shuffle).
function _f817_folds(p, n, k, seed)
    sh = Random.shuffle(StableRNG(seed), [(t, s) for s in 1:n for t in 1:p])
    g = [Tuple{Int, Int}[] for _ in 1:k]
    for (i, c) in enumerate(sh); push!(g[mod1(i, k)], c); end
    return g
end

function _f817_data(fam, rng, p, n, disp)
    β = fam isa Beta ? 0.2 .* randn(rng, p) : fill(fam isa Gamma ? 1.0 : 2.0, p)
    Λ = 0.8 .* randn(rng, p)
    Y = fam isa NegativeBinomial ? zeros(Int, p, n) : zeros(Float64, p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            μ = _f817_mean(fam, β[t] + Λ[t] * z)
            Y[t, s] = fam isa NegativeBinomial ? rand(rng, NegativeBinomial(disp, disp / (disp + μ))) :
                      fam isa Gamma ? rand(rng, Gamma(disp, μ / disp)) :
                      clamp(rand(rng, Beta(μ * disp, (1 - μ) * disp)), 1e-4, 1 - 1e-4)
        end
    end
    return Y
end

@testset "cv_gllvm site modes use the fold fit's dispersion" begin
    p, n, k, seed = 8, 150, 3, 2
    cases = (("NB2", NegativeBinomial(), 30.0, (;)),
             ("Gamma", Gamma(), 20.0, (;)),
             ("Beta", Beta(), 40.0, (;)),
             ("NB2 grouped", NegativeBinomial(), 30.0, (; disp_group = repeat([1, 2]; inner = p ÷ 2))))
    for (label, fam, disp, kw) in cases
        @testset "$label" begin
            Y = _f817_data(fam, StableRNG(20261214), p, n, disp)
            res = cv_gllvm(Y; k_folds = k, split = :random, family = fam, K = 1,
                           rng = StableRNG(seed), kw...)
            folds = _f817_folds(p, n, k, seed)
            worst = 0.0
            for j in 1:k
                fit = res.fits[j]
                d = [_f817_disp(fit, t) for t in 1:p]
                @test all(x -> isfinite(x) && x > 3, d)      # far from the marker's 1
                held = falses(p, n)
                for (t, s) in folds[j]; held[t, s] = true; end
                for s in 1:n
                    any(view(held, :, s)) || continue
                    tr = findall(!, view(held, :, s))
                    negpost(z) = 0.5 * z^2 - sum(_f817_logpdf(fam, d[t], Y[t, s],
                                     _f817_mean(fam, fit.β[t] + fit.Λ[t, 1] * z)) for t in tr; init = 0.0)
                    ẑ = Optim.minimizer(Optim.optimize(negpost, -8.0, 8.0; abs_tol = 1e-12, rel_tol = 1e-12))
                    for t in findall(view(held, :, s))
                        μ = _f817_mean(fam, fit.β[t] + fit.Λ[t, 1] * ẑ)
                        worst = max(worst, abs(res.predictions[t, s] - μ) / μ)
                    end
                end
            end
            @test worst < 1e-5
        end
    end
end
