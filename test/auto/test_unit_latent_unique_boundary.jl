using GLLVModels, Test, LinearAlgebra, Random, StableRNGs

# The verdict of fit_latent_unique_unit_gaussian when a unique SD is estimated at zero,
# independence from the units of Y and X, and the rank bound (refs #1649).
function _ulub_sim(rng, Λ, d, σ, ms)
    p, K = size(Λ)
    unit = reduce(vcat, [fill(g, m) for (g, m) in enumerate(ms)])
    U = Λ * randn(rng, K, length(ms)) .+ d .* randn(rng, p, length(ms))
    return U[:, unit] .+ σ .* randn(rng, p, length(unit)), unit
end

@testset "unit latent unique: boundary, units, rank" begin
    @testset "a unique SD at zero is a named boundary, not a converged fit" begin
        # Trait 3 has its noise unit means removed, so its unique variance estimate is zero.
        G, m, p = 80, 4, 4
        rng = StableRNG(5)
        Λ = reshape([0.9, 0.6, -0.5, 0.7], p, 1)
        Y, unit = _ulub_sim(rng, zeros(p, 1), [0.6, 0.6, 0.0, 0.6], 0.5, fill(m, G))
        z = randn(rng, G)
        for g in 1:G
            idx = findall(==(g), unit)
            Y[3, idx] .-= sum(Y[3, idx]) / m
        end
        Y .+= Λ * z[unit]'
        # The trait order moves the rounding error, which must not decide the verdict.
        for ord in ([1, 2, 3, 4], [3, 1, 4, 2], [2, 4, 1, 3], [4, 3, 2, 1])
            t = findfirst(==(3), ord)
            fit = @test_logs (:warn, Regex("unique SD of trait\\(s\\) $t is")) match_mode = :any begin
                fit_latent_unique_unit_gaussian(Y[ord, :], unit)
            end
            @test !fit.converged
            @test occursin("NOT CONVERGED", sprint(show, fit))
            @test fit.d_B[t] < 1e-3 * fit.sigma_eps
            j = length(fit.se) - 1 - p + t                  # position of log(d_B[t])
            @test findall(isnan, fit.se) == [j]
            @test all(isnan, fit.vcov[j, :]) && all(isnan, fit.vcov[:, j])
            @test maximum(filter(isfinite, fit.se)) < 1
            # Balanced units: the intercept covariance is (Σ_B + σ_eps² I / m) / G.
            V_mean = (fit.Sigma_B + fit.sigma_eps^2 / m * I) / G
            @test fit.vcov[1:p, 1:p] ≈ V_mean rtol = 1e-6
        end
    end

    @testset "a zero is reported only where the likelihood has its maximum there" begin
        # In these samples log(d_B) ran to -Inf for a trait whose unique variance has a
        # positive estimate: the gradient in log(d_B) vanishes there all the same.
        for seed in (39, 57)
            rng = StableRNG(1000 * seed + 41)
            ms = rand(rng, 1:5, 60)
            ms[1] = 3
            Λ, d = 0.8 .* randn(rng, 4, 1), 0.5 .* rand(rng, 4)
            Y, unit = _ulub_sim(rng, Λ, d, 0.5, ms)
            fit = fit_latent_unique_unit_gaussian(Y, unit)
            for t in 1:4, ratio in (0.01, 0.03, 0.1)
                d1 = copy(fit.d_B)
                d1[t] = ratio * fit.sigma_eps
                @test unit_latent_unique_marginal_loglik(Y, unit, fit.intercepts,
                    fit.Lambda_B, d1, fit.sigma_eps) <= fit.loglik + 1e-7
            end
        end
    end

    @testset "a small unique SD above zero is an interior fit" begin
        # The second unique SD is 0.07, with a standard error of 3.3 on the log scale.
        Y, unit = _ulub_sim(StableRNG(29), reshape([0.9, 0.6, -0.5, 0.7], 4, 1),
            [0.5, 0.15, 0.5, 0.5], 0.5, fill(3, 80))
        fit = @test_logs fit_latent_unique_unit_gaussian(Y, unit)
        @test fit.converged
        @test all(isfinite, fit.se)
    end

    @testset "a fit stopped early is not converged" begin
        Λ = reshape([0.9, 0.6, -0.5, 0.7], 4, 1)
        Y, unit = _ulub_sim(StableRNG(77), Λ, fill(0.55, 4), 0.5, fill(4, 100))
        @test fit_latent_unique_unit_gaussian(Y, unit).converged
        @test !fit_latent_unique_unit_gaussian(Y, unit; iterations = 1).converged
    end

    @testset "units of Y and X" begin
        rng = StableRNG(77)
        p, q = 4, 2
        Λ = reshape([0.9, 0.6, -0.5, 0.7], p, 1)
        Y, unit = _ulub_sim(rng, Λ, [0.5, 0.6, 0.55, 0.6], 0.5, repeat([1, 2, 3, 4, 5], 20))
        X = randn(rng, size(Y, 2), q)
        Y .+= [0.3 0.2; -0.2 0.1; 0.1 -0.3; 0.4 0.0] * X'
        f0 = fit_latent_unique_unit_gaussian(Y, unit; X = X)
        nloc = length(f0.theta) - p - 1            # intercepts, slopes, loadings
        @test f0.converged
        for c in (1e-6, 1e-3, 1e3, 1e6)
            f = fit_latent_unique_unit_gaussian(c .* Y, unit; X = X)
            @test f.converged
            @test f.loglik ≈ f0.loglik - length(Y) * log(c) atol = 1e-6
            @test f.sigma_eps ≈ c * f0.sigma_eps rtol = 1e-6
            @test f.Sigma_B ≈ c^2 .* f0.Sigma_B rtol = 1e-5
            @test f.se[1:nloc] ≈ c .* f0.se[1:nloc] rtol = 1e-5
            @test f.se[(nloc + 1):end] ≈ f0.se[(nloc + 1):end] rtol = 1e-5
        end
        # A calendar-year covariate, and one on a very small scale.
        a, s = [2000.0, 0.0], [10.0, 1e-3]
        f = fit_latent_unique_unit_gaussian(Y, unit; X = a' .+ s' .* X)
        @test f.converged
        @test f.loglik ≈ f0.loglik atol = 1e-6
        @test f.beta ≈ f0.beta ./ s' rtol = 1e-5
        @test f.intercepts ≈ f0.intercepts .- f0.beta * (a ./ s) rtol = 1e-5
        ib = (p + 1):(p + p * q)
        @test f.se[ib] ≈ f0.se[ib] ./ repeat(s; inner = p) rtol = 1e-5
        # Var(b - β r) with r = a ./ s, from the covariance of the first fit.
        R = [Matrix(I, p, p) kron(-(a ./ s)', Matrix(I, p, p))]
        @test f.vcov[1:p, 1:p] ≈ R * f0.vcov[1:(p + p * q), 1:(p + p * q)] * R' rtol = 1e-5
        # Slopes far larger than the noise: adding b x to Y only moves the slopes.
        b = [300.0, -200.0, 1000.0, 0.0]
        f = fit_latent_unique_unit_gaussian(Y .+ b * X[:, 1]', unit; X = X)
        @test f.converged
        @test f.loglik ≈ f0.loglik atol = 1e-6
        @test f.beta ≈ f0.beta .+ [b zeros(p)] rtol = 1e-6
        @test f.Sigma_B ≈ f0.Sigma_B rtol = 1e-5
        @test f.se ≈ f0.se rtol = 1e-5
        # Times in seconds since 1970, over about an hour: full rank, not a second intercept.
        f = fit_latent_unique_unit_gaussian(Y, unit; X = [1.7e9 0.0] .+ [1000.0 1.0] .* X)
        @test f.converged
        @test f.loglik ≈ f0.loglik atol = 1e-6
        x = X[:, 1]
        for Xbad in (fill(0.1, length(x), 1), fill(1.7e9, length(x), 1), [x 2 .* x], [x 5 .+ 1e-9 .* x])
            @test_throws r"full column rank" fit_latent_unique_unit_gaussian(Y, unit; X = Xbad)
        end
        # Larger samples carry more rounding error: one dummy per level, which repeats the
        # intercept, and a constant (its mean is inexact under --check-bounds=yes).
        for Xbad in (Float64.(mod1.(1:2000, 4) .== (1:4)'), fill(1234.56, 2000, 1))
            @test_throws r"full column rank" fit_latent_unique_unit_gaussian(
                randn(rng, 4, 2000), repeat(1:500; inner = 4); X = Xbad)
        end
    end

    @testset "ranks past the Ledermann bound are refused" begin
        Y, unit = _ulub_sim(StableRNG(3), fill(0.8, 6, 1), fill(0.6, 6), 0.5, fill(4, 50))
        for (p, K) in ((2, 1), (3, 2), (4, 2), (4, 3), (5, 3), (6, 4))
            @test_throws r"not separately identified" begin
                fit_latent_unique_unit_gaussian(Y[1:p, :], unit; K = K)
            end
        end
        # Equality, (p - K)^2 == p + K, is allowed.
        @test fit_latent_unique_unit_gaussian(Y[1:3, :], unit; K = 1).converged
    end
end
