# Dunn–Smyth residuals of NB2-type fits at a large size r (lane f8-04-1214).
#
# `residuals(::NBFit)`, `residuals(::NB1Fit)` and `residuals(::ZINBFit)` took the count CDF
# from `NegativeBinomial(r, r/(r+μ))`, which keeps only the rounded success probability, so
# 1 − p = μ/(r+μ) is lost as r grows. An NB2 fit to Poisson-like data returns r of 1e12 to
# 1e13 (fit_nb_gllvm on p = 5, n = 60 Poisson counts: 6.7e11 to 2.5e13 over eight seeds);
# there the CDF was off by 2e-5 to 1e-4, at r = 1e16 it was 0.18 for a true 0.42, from 1e18
# every positive count scored +37.5, and r = Inf (NB1: φ = 0) threw a DomainError or gave NaN.
using Test
using Random
using Distributions
using GLLVModels

@testset "NB2-type residuals at a large size" begin
    p, n = 3, 40
    β = [0.2, 1.1, 1.8]
    Λ = zeros(p, 1)                                    # latent mode is 0: μ = exp(β)
    rngY = MersenneTwister(21)
    Y = [rand(rngY, Poisson(exp(β[t]))) for t in 1:p, s in 1:n]
    link = GLLVModels.LogLink()

    # Reference from a count distribution `d(μ)`: Φ⁻¹(F(y−1) + v·(F(y) − F(y−1))), one
    # uniform per cell, sites outer and traits inner; `π0` is a zero-inflation probability.
    function reference(d, seed; π0 = zeros(p))
        rng = MersenneTwister(seed)
        R = Matrix{Float64}(undef, p, n)
        for s in 1:n, t in 1:p
            v = rand(rng); y = Y[t, s]; dd = d(exp(β[t]))
            F(k) = k < 0 ? 0.0 : π0[t] + (1 - π0[t]) * cdf(dd, k)
            R[t, s] = quantile(Normal(), F(y - 1) + v * (F(y) - F(y - 1)))
        end
        return R
    end
    pois = reference(μ -> Poisson(μ), 4)

    @testset "NBFit, r = $r" for r in (1e12, 1e13, 1e16, 1e20, 1e300, Inf)
        fit = GLLVModels.NBFit(β, Λ, r, link, -1.0, true, 1)
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
        @test all(isfinite, R)
        # NB2 of size r differs from Poisson by O(μ²/r) < 1e-10 here.
        @test maximum(abs, R .- pois) < 1e-8
    end

    @testset "NBFit, ordinary r unchanged" begin
        for r in (0.3, 1.5, 50.0)
            fit = GLLVModels.NBFit(β, Λ, r, link, -1.0, true, 1)
            R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
            @test maximum(abs, R .- reference(μ -> NegativeBinomial(r, r / (r + μ)), 4)) < 1e-10
        end
        # small r with a large mean: 1 − p is near 1 and p is the small exact one
        βbig = [6.0, 8.0, 10.0]
        fit = GLLVModels.NBFit(βbig, Λ, 0.3, link, -1.0, true, 1)
        Yb = [rand(rngY, NegativeBinomial(0.3, 0.3 / (0.3 + exp(βbig[t])))) for t in 1:p, s in 1:n]
        R = GLLVModels.residuals(fit, Yb; rng = MersenneTwister(4))
        rng = MersenneTwister(4)
        for s in 1:n, t in 1:p
            v = rand(rng); y = Yb[t, s]; d = NegativeBinomial(0.3, 0.3 / (0.3 + exp(βbig[t])))
            lo = y == 0 ? 0.0 : cdf(d, y - 1)
            @test isapprox(R[t, s], quantile(Normal(), lo + v * (cdf(d, y) - lo)); atol = 1e-9)
        end
    end

    @testset "NB1Fit, φ = $φ" for φ in (1e-13, 1e-16, 1e-20, 0.0)
        fit = GLLVModels.NB1Fit(β, Λ, φ, link, -1.0, true, 1)
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
        @test all(isfinite, R)
        @test maximum(abs, R .- pois) < 1e-8
    end
    @testset "NB1Fit, ordinary φ unchanged" begin
        fit = GLLVModels.NB1Fit(β, Λ, 0.8, link, -1.0, true, 1)
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
        @test maximum(abs, R .- reference(μ -> NegativeBinomial(μ / 0.8, 1 / 1.8), 4)) < 1e-10
    end

    # r = Inf is not tried on ZINB: its latent-mode search (families/twopart.jl) builds a
    # NegativeBinomial(Inf, NaN) before the residual is reached.
    @testset "ZINBFit, r = $r" for r in (1e13, 1e16, 1e20)
        βz = [-1.0, 0.0, 0.5]; π0 = inv.(1 .+ exp.(-βz))
        fit = GLLVModels.ZINBFit(βz, β, Λ, r, -1.0, true, 1)
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
        @test all(isfinite, R)
        @test maximum(abs, R .- reference(μ -> Poisson(μ), 4; π0 = π0)) < 1e-8
    end
    @testset "ZINBFit, ordinary r unchanged" begin
        βz = [-1.0, 0.0, 0.5]; π0 = inv.(1 .+ exp.(-βz))
        fit = GLLVModels.ZINBFit(βz, β, Λ, 1.5, -1.0, true, 1)
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(4))
        @test maximum(abs, R .- reference(μ -> NegativeBinomial(1.5, 1.5 / (1.5 + μ)), 4; π0 = π0)) < 1e-10
    end
end
