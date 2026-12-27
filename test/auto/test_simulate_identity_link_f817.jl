# simulate: an identity-link fit is drawn at its fitted mean, not at a mean capped at 30.
#
# The simulators in src/simulate_fit.jl passed the linear predictor through the link-blind
# `_clamp_eta(η)`, which caps it at ±30 for every link. Under an identity link the predictor
# is the mean itself, so every trait with a fitted mean above 30 was simulated at mean 30:
# a Gamma identity-link fit with intercepts (122.8, 44.9, 30.5, 12.1) simulated row means
# (29.3, 30.5, 30.5, 12.4). `predictive_check` reads these draws. The link-aware
# `_clamp_eta(link, η)` leaves an identity-link predictor alone and still clamps the others.
# (Student-t is PR #1885; the Laplace fit itself is PR #1881.)

using Test, GLLVModels, Random, Statistics
using Distributions: Gamma, Poisson

const _G_sid = GLLVModels

@testset "simulate: identity-link mean is not capped at 30 (f8-17)" begin
    p = 4
    Λ = reshape([0.6, -0.4, 0.5, 0.3], p, 1)
    β = [120.0, 45.0, 31.0, 12.0]                 # three means above the old cap, one below
    id = _G_sid.IdentityLink()
    nsim = 4000
    fits = (
        "GammaFit"       => (_G_sid.GammaFit(β, Λ, 5.0, id, -1.0, true, 1), β ./ sqrt(5.0)),
        "PoissonFit"     => (_G_sid.PoissonFit(β, Λ, id, -1.0, true, 1), sqrt.(β)),
        "NBFit"          => (_G_sid.NBFit(β, Λ, 5.0, id, -1.0, true, 1), sqrt.(β .+ β .^ 2 ./ 5.0)),
        "ExponentialFit" => (_G_sid.ExponentialFit(β, Λ, id, -1.0, true, 1), β),
        "TweedieFit"     => (_G_sid.TweedieFit(β, Λ, 1.0, 1.5, id, -1.0, true, 1), β .^ 0.75),
    )
    @testset "$name" for (name, (fit, sd)) in fits
        S = simulate(fit, nsim; rng = MersenneTwister(1))
        @test size(S) == (p, nsim)
        @test all(isfinite, S)
        m = vec(mean(S; dims = 2))
        # E[y_t] = β_t under an identity link; allow 6 standard errors of the row mean
        # (response SD plus the latent term, |Λ_t| <= 0.6).
        se = sqrt.(sd .^ 2 .+ 0.36) ./ sqrt(nsim)
        @test all(abs.(m .- β) .< 6 .* se)
        @test m[1] > 100                           # was about 30 on main
    end

    @testset "GllvmCovFit, simulate(fit, X)" begin
        γ = [2.0]
        fit = _G_sid.GllvmCovFit(Gamma(), β, γ, [false], Λ, 5.0, id, -1.0, true, 1, nothing,
                                 _G_sid._fit_unavailable_convergence(-1.0))
        X = fill(1.5, p, nsim, 1)
        S = simulate(fit, X; rng = MersenneTwister(2))
        m = vec(mean(S; dims = 2))
        target = β .+ 3.0
        se = sqrt.(target .^ 2 ./ 5.0 .+ 0.36) ./ sqrt(nsim)
        @test all(abs.(m .- target) .< 6 .* se)
        @test m[1] > 100
    end

    @testset "a fitted Gamma identity-link model simulates at its own means" begin
        rng = MersenneTwister(3); n = 60
        μ = β .+ 3 .* (Λ * randn(rng, 1, n))
        Y = [rand(rng, Gamma(8.0, μ[t, s] / 8.0)) for t in 1:p, s in 1:n]
        fit = _G_sid.fit_gamma_gllvm(Y; K = 1, link = id, iterations = 200)
        @test fit.link isa _G_sid.IdentityLink
        S = simulate(fit, nsim; rng = MersenneTwister(4))
        @test maximum(abs.(vec(mean(S; dims = 2)) .- fit.β) ./ fit.β) < 0.05
        pc = predictive_check(fit, Y; nsim = 50, rng = MersenneTwister(5), stats = (mean = mean,))
        @test all(abs.(pc.sim_mean .- pc.observed) ./ pc.observed .< 0.10)
    end

    @testset "other links keep the ±30 clamp" begin
        lg = _G_sid.LogLink()
        # η = 40 is clamped to 30 before exp, so the draw is finite and near exp(30).
        fit = _G_sid.GammaFit([40.0, 1.0], zeros(2, 1), 50.0, lg, -1.0, true, 1)
        S = simulate(fit, 200; rng = MersenneTwister(6))
        @test all(isfinite, S)
        @test 0.9 < mean(S[1, :]) / exp(30.0) < 1.1
        @test 0.9 < mean(S[2, :]) / exp(1.0) < 1.1
        # an in-range log-link fit draws exactly as before: same stream as the explicit loop
        fitp = _G_sid.PoissonFit([1.0, 2.0], reshape([0.3, -0.2], 2, 1), lg, -1.0, true, 1)
        S1 = simulate(fitp, 50; rng = MersenneTwister(7))
        r = MersenneTwister(7)
        S2 = Matrix{Int}(undef, 2, 50)
        for s in 1:50
            η = fitp.β .+ fitp.Λ * randn(r, 1)
            for t in 1:2
                S2[t, s] = rand(r, Poisson(exp(η[t])))
            end
        end
        @test S1 == S2
    end
end
