# rotate_loadings / extract_rotated_loadings_table for the one-part non-Gaussian fits (Q-F5P2-3).
using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Poisson, Gamma, Beta

@testset "rotate_loadings: non-Gaussian fits" begin
    rng = MersenneTwister(1215)
    p, n, K = 8, 120, 2
    Λt = 0.8 .* randn(rng, p, K); βt = 0.3 .* randn(rng, p)
    η = βt .+ Λt * randn(rng, K, n)
    Yp = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
    ηm = 0.5 .* η   # milder signal for the binary and ordinal fits (no separation)
    Yb = Int.(rand(rng, p, n) .< 1 ./ (1 .+ exp.(-ηm)))
    Yn = [rand(rng, Poisson(exp(η[t, s]) * rand(rng, Gamma(4, 0.25)))) for t in 1:p, s in 1:n]
    Yg = [rand(rng, Gamma(3.0, exp(η[t, s]) / 3.0)) for t in 1:p, s in 1:n]
    Ybe = [clamp(rand(rng, Beta(5 / (1 + exp(-η[t, s])), 5 / (1 + exp(η[t, s])))), 1e-3, 1 - 1e-3) for t in 1:p, s in 1:n]
    Yo = [1 + (ηm[t, s] + randn(rng) > 0.5) + (ηm[t, s] + randn(rng) > -0.5) for t in 1:p, s in 1:n]

    cases = ((fit_poisson_gllvm(Yp; K = K, iterations = 60), Yp),
             (fit_nb_gllvm(Yn; K = K), Yn),
             (fit_binomial_gllvm(Yb; K = K), Yb),
             (fit_gamma_gllvm(Yg; K = K), Yg),
             (fit_beta_gllvm(Ybe; K = K), Ybe),
             (fit_ordinal_gllvm(Yo; K = K), Yo))
    for (fit, Y) in cases
        @testset "$(nameof(typeof(fit)))" begin
            Λ = GLLVModels._loadings(fit)
            S0 = getLV(fit, Y; rotate = false)
            for method in (:varimax, :promax, :none)
                out = rotate_loadings(fit, Y; method = method)
                @test out.Lambda ≈ Λ * out.T atol = 1e-10
                Tinv = method === :promax ? inv(out.T)' : out.T
                @test out.scores ≈ S0 * Tinv atol = 1e-10
                @test out.Lambda * out.scores' ≈ Λ * S0' atol = 1e-8
            end
            @test_throws ArgumentError rotate_loadings(fit, Y; level = :unit_obs)

            raw = extract_rotated_loadings_table(fit, Y)
            rot = rotate_loadings(fit, Y)
            @test raw.loading ≈ vec(rot.Lambda) atol = 1e-12
            std = extract_rotated_loadings_table(fit, Y; loading_scale = :standardized)
            sd = sqrt.(diag(sigma_y_site(fit, Y)))
            @test std.loading ≈ vec(rot.Lambda ./ sd) atol = 1e-12
            @test all(std.axis_variance .== raw.axis_variance)
        end
    end

    @testset "trial counts, mask and X_lv reach the scores" begin
        N10 = fill(10, p, n)
        Y10 = [sum(rand(rng, 10) .< 1 / (1 + exp(-ηm[t, s]))) for t in 1:p, s in 1:n]
        fitN = fit_binomial_gllvm(Y10; K = K, N = N10)
        out = rotate_loadings(fitN, Y10; N = N10)
        S0 = getLV(fitN, Y10; N = N10, rotate = false)
        @test out.scores ≈ S0 * out.T atol = 1e-10
        # The fit remembers its trial counts (#1475), so a call without N gives the same
        # scores, and another N gives others.
        @test rotate_loadings(fitN, Y10).scores ≈ out.scores atol = 1e-10
        @test !isapprox(out.scores, getLV(fitN, Y10; N = 2 .* N10, rotate = false) * out.T; rtol = 0.05)
        std = extract_rotated_loadings_table(fitN, Y10; N = N10, loading_scale = :standardized)
        sd = sqrt.(diag(sigma_y_site(fitN, Y10; N = N10)))
        @test std.loading ≈ vec(out.Lambda ./ sd) atol = 1e-12

        M = trues(p, n); M[1, 1:10] .= false
        fitM = fit_poisson_gllvm(Yp; K = K, mask = M, iterations = 60)
        outM = rotate_loadings(fitM, Yp; mask = M)
        @test outM.scores ≈ getLV(fitM, Yp; mask = M, rotate = false) * outM.T atol = 1e-10
        stdM = extract_rotated_loadings_table(fitM, Yp; mask = M, loading_scale = :standardized)
        @test stdM.loading ≈ vec(outM.Lambda ./ sqrt.(diag(sigma_y_site(fitM, Yp; mask = M)))) atol = 1e-12

        X_lv = randn(rng, n, 1)
        fitX = fit_poisson_gllvm(Yp; K = K, X_lv = X_lv, iterations = 60)
        outX = rotate_loadings(fitX, Yp; X_lv = X_lv)
        @test outX.scores ≈ getLV(fitX, Yp; X_lv = X_lv, rotate = false) * outX.T atol = 1e-10
        @test_throws ArgumentError rotate_loadings(fitX, Yp)

        @test_throws ArgumentError rotate_loadings(cases[1][1], Yp; X = zeros(p, n, 1))
        @test_throws ArgumentError rotate_loadings(cases[1][1], Yp; N = N10)
    end
end
