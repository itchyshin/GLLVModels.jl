using GLLVModels, Test, Random, Distributions, Statistics, LinearAlgebra

# Truncated CMP pmf (same tolerance/cap as the likelihood) for sampler checks.
function _cmp_pmf_probs(η, ν)
    masses = Float64[]
    total = 0.0
    y = 0
    tol = GLLVModels._CMP_LOGZ_TOL
    cap = GLLVModels._CMP_LOGZ_CAP
    while y < cap
        mass = exp(GLLVModels.compoisson_logpdf(y, η, ν))
        push!(masses, mass)
        total += mass
        y += 1
        mass < tol * total && break
    end
    return masses ./ total
end

@testset "COMPoisson simulate / sampler (#1533)" begin
    rng = MersenneTwister(1533)
    n_samp = 80_000
    η = 1.1
    λ = exp(GLLVModels._clamp_eta(η))

    for ν in (0.6, 1.0, 1.8)
        @testset "pmf check ν=$ν" begin
            probs = _cmp_pmf_probs(η, ν)
            ymax = length(probs) - 1
            counts = zeros(Int, length(probs))
            for _ in 1:n_samp
                y = GLLVModels._compoisson_sample(rng, η, ν)
                @test 0 ≤ y ≤ ymax
                counts[y + 1] += 1
            end
            emp = counts ./ n_samp
            if ν == 1.0
                pois = [pdf(Poisson(λ), y) for y in 0:ymax]
                @test maximum(abs.(emp[1:(ymax + 1)] .- pois)) < 0.01
            else
                @test maximum(abs.(emp .- probs)) < 0.01
            end
        end
    end

    # Mode exp(η/ν) near or above the 10,000-term cap: the draws were all 0, or piled up
    # just below 10,000. The CMP mean is λ^(1/ν) - (ν - 1)/(2ν) and its variance
    # λ^(1/ν)/ν, both to O(1/mode). Limits are 5 standard errors.
    @testset "mode near or above the term cap: η=$ηc, ν=$νc" for (ηc, νc) in
            ((5.0, 0.5), (4.7, 0.5), (3.0, 0.3), (2.8, 0.3), (4.58, 0.5))
        m = 2_000
        mode = exp(ηc / νc)
        draws = [GLLVModels._compoisson_sample(rng, ηc, νc) for _ in 1:m]
        @test abs(mean(draws) - (mode - (νc - 1) / (2νc))) < 5 * sqrt(mode / νc / m)
        @test isapprox(var(draws), mode / νc; rtol = 5 * sqrt(2 / m))
    end

    @testset "both enumerations give the same pmf where both apply" begin
        a = [GLLVModels._compoisson_sample(MersenneTwister(k), 3.0, 0.6) for k in 1:2_000]
        b = [GLLVModels._compoisson_sample_from_mode(MersenneTwister(k), 3.0, 0.6) for k in 1:2_000]
        @test a == b
    end

    @testset "simulate(fit, n) above the cap, and a refusal when too wide" begin
        fit = COMPoissonFit([1.0, 3.0], zeros(2, 1), LogLink(), 0.3, -1.0, true, 1)
        Yc = simulate(fit, 500; rng = MersenneTwister(5))
        @test all(Yc[2, :] .> 15_000)            # mode exp(10) = 22026, sd 271
        @test 15 < mean(Yc[1, :]) < 45           # mode 28, below the cap
        @test_throws ArgumentError GLLVModels._compoisson_sample(rng, 30.0, 0.5)
    end

    @testset "simulate(fit, n) vs predict rates" begin
        Random.seed!(42)
        p, n0, K = 3, 80, 1
        β = [0.5, 0.2, 0.8]
        Λ = reshape([0.15, -0.1, 0.12], p, K)
        Z = randn(K, n0)
        Y = [rand(Poisson(exp(β[t] + dot(view(Λ, t, :), view(Z, :, s))))) for t in 1:p, s in 1:n0]
        fit = fit_compoisson_gllvm(Y; K = K, iterations = 80)
        n_sim = 25_000
        Ysim = simulate(fit, n_sim; rng = MersenneTwister(77))
        @test Ysim isa Matrix{Int}
        @test size(Ysim) == (p, n_sim)
        @test all(Ysim .>= 0)
        ref_rng = MersenneTwister(88)
        rates = predict(fit, Y; type = :rate)
        for t in 1:p
            sim_mean = mean(Ysim[t, :])
            marg_mean = mean(GLLVModels._compoisson_sample(ref_rng, fit.β[t] + dot(fit.Λ[t, :], randn(ref_rng, K)), fit.ν) for _ in 1:20_000)
            @test sim_mean ≈ marg_mean rtol = 0.08
            # Mean in-sample rate (Laplace λ per site) is on the same scale as simulate counts.
            pred_mean = mean(rates[t, :])
            @test abs(log1p(sim_mean) - log1p(pred_mean)) < 3.0
        end
        @test simulate(fit, 10; rng = MersenneTwister(1)) ==
              simulate(fit, 10; rng = MersenneTwister(1))
    end
end