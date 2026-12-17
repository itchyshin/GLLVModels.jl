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
end
