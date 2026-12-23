using GLLVModels, Test, Random, StableRNGs
using Distributions: Poisson, NegativeBinomial

# Wald intervals of the zero-inflated and hurdle NB2 fits when the size r sits at the
# Poisson limit (T14 F1). `fit_zinb_gllvm`, `fit_zinb_gllvm_cov` and `fit_hurdle_nb_gllvm`
# on counts with no overdispersion stop at an r above 1e6, where the likelihood is flat in
# log r. Their interval adapters did not set the `boundary` flag that NBGroupedFit and the
# truncated NB2 fits set, so the flat direction passed the positive-definiteness test:
# `pd_hessian = true` and an interval for r such as [1.8e-42, 2.7e54], whose width follows
# the point where the optimiser happened to stop.

const _B828 = GLLVModels

# Zero-inflated counts, p×n, K = 1. `r = Inf` draws Poisson counts.
function _b828_data(rng, p, n; r = Inf, zi = 0.3)
    Λ = [0.8, -0.5, 0.6, 0.4, -0.7][1:p]; β = 1.0 .+ 0.3 .* (1:p) ./ p
    z = randn(rng, n)
    Y = zeros(Int, p, n)
    for s in 1:n, t in 1:p
        rand(rng) < zi && continue
        μ = exp(β[t] + Λ[t] * z[s])
        Y[t, s] = isfinite(r) ? rand(rng, NegativeBinomial(r, r / (r + μ))) : rand(rng, Poisson(μ))
    end
    return Y
end

# The same fit with the size set to `r` and `loglik` recomputed there, so the estimate is
# the same on every machine wherever the optimiser stopped.
function _b828_pin(fit, Y, r; kw...)
    T = typeof(fit)
    f1 = T((f === :r ? float(r) : getfield(fit, f) for f in fieldnames(T))...)
    ad = _B828._family_ci(f1, Y; kw...)
    ll = -ad.nll(ad.θ)
    return T((f === :r ? float(r) : f === :loglik ? ll : getfield(fit, f) for f in fieldnames(T))...)
end

const _B828_P, _B828_N = 5, 80
# A stable generator: the same counts on every Julia version. On these the three fits stop at
# r above 1e6, so the point pinned at 1e8 below is still their optimum.
const _B828_Y = _b828_data(StableRNG(1), _B828_P, _B828_N)
const _B828_X = reshape(Float64[((7s + 3t) % 11) / 5 - 1 for t in 1:_B828_P, s in 1:_B828_N],
                        _B828_P, _B828_N, 1)

const _B828_ROUTES = (
    ("ZINBFit", fit_zinb_gllvm(_B828_Y; K = 1), (;)),
    ("HurdleNBFit", fit_hurdle_nb_gllvm(_B828_Y; K = 1), (;)),
    ("ZINBCovFit", fit_zinb_gllvm_cov(_B828_Y; X = _B828_X, K = 1), (; X = _B828_X)),
)

@testset "ZINB / hurdle NB2 Wald interval at the dispersion boundary (f8-28)" begin
    @testset "$name: adapter flags r at the dispersion boundary" for (name, fit, kw) in _B828_ROUTES
        ad_hi = _B828._family_ci(_b828_pin(fit, _B828_Y, 1e8; kw...), _B828_Y; kw...)
        @test ad_hi.names[end] == "r"
        @test ad_hi.boundary[end]
        @test !any(ad_hi.boundary[1:(end - 1)])
        @test _B828._family_ci(_b828_pin(fit, _B828_Y, 1e-8; kw...), _B828_Y; kw...).boundary[end]
        @test !any(_B828._family_ci(_b828_pin(fit, _B828_Y, 3.0; kw...), _B828_Y; kw...).boundary)
    end

    @testset "$name: Wald interval at the Poisson limit" for (name, fit, kw) in _B828_ROUTES
        pinned = _b828_pin(fit, _B828_Y, 1e8; kw...)
        ci = confint(pinned, _B828_Y; kw...)
        i = lastindex(ci.term)
        @test ci.term[i] == "r"
        @test ci.estimate[i] ≈ 1e8
        # r is not identified: no SE, no bounds, and the fit says which term was conditioned out.
        @test isnan(ci.se[i]) && isnan(ci.lower[i]) && isnan(ci.upper[i])
        @test "r" in ci.boundary_terms
        @test !ci.pd_hessian
        # The other terms keep their intervals (the conditioned sub-Hessian is positive definite).
        @test ci.boundary_terms == ["r"]
        @test all(isfinite, ci.se[1:(i - 1)])
        @test all(ci.lower[1:(i - 1)] .< ci.estimate[1:(i - 1)] .< ci.upper[1:(i - 1)])
        V = vcov(pinned, _B828_Y; kw...)
        @test all(isnan, V[i, :]) && all(isnan, V[:, i])
        @test all(isfinite, V[1:(i - 1), 1:(i - 1)])
    end

    @testset "interior r is unchanged: full Hessian, finite interval" begin
        Y = _b828_data(MersenneTwister(829), _B828_P, 150; r = 2.0)
        for fit in (fit_zinb_gllvm(Y; K = 1), fit_hurdle_nb_gllvm(Y; K = 1))
            @test 1e-6 < fit.r < 1e6
            ci = confint(fit, Y)
            @test ci.pd_hessian
            @test isempty(ci.boundary_terms)
            @test 0 < ci.lower[end] < ci.estimate[end] < ci.upper[end] < Inf
            @test ci.estimate[end] ≈ fit.r
        end
    end
end
