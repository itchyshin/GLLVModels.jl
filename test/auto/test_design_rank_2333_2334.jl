# Intercept-plus-X rank checks (#2333, #2334). The default `rank` tolerance can report
# two identical columns of ones as independent when there are many rows, so the designs
# here are checked over several row counts.
using GLLVModels, Random, Test

@testset "rank of intercept plus X: fit_dep_gllvm, fit_indep_gllvm" begin
    for n_units in (1, 2, 8, 30, 100, 400)
        rng = MersenneTwister(2333)
        unit = repeat(1:max(n_units, 2), inner = n_units == 1 ? 3 : 6)
        n = length(unit)
        Y = randn(rng, 3, n)
        x = randn(rng, n)
        for X in (ones(n), reshape(ones(n), n, 1), 2 .* ones(n), hcat(x, x), hcat(x, 2 .* x .+ 1))
            @test_throws ArgumentError fit_dep_gllvm(Y, unit; X = X)
            @test_throws ArgumentError fit_indep_gllvm(Y, unit; X = X)
        end
    end
end

@testset "rank of intercept plus X: fit_per_trait_random_slope_gaussian" begin
    for G in (2, 8, 30, 100, 400)
        rng = MersenneTwister(2334)
        g = repeat(1:G, inner = 6)
        n = length(g)
        x = randn(rng, n)
        Z = [ones(n) x]
        Y = randn(rng, 3, n)
        for X in (ones(n, 1), 2 .* ones(n, 1), zeros(n, 1), hcat(x, x), hcat(x, 2 .* x .+ 1))
            err = try
                fit_per_trait_random_slope_gaussian(Y, g, Z; X = X, iterations = 2)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError &&
                  startswith(err.msg, "fit_per_trait_random_slope_gaussian: intercept plus X has rank")
        end
    end
end

@testset "full-rank X is still accepted" begin
    rng = MersenneTwister(5)
    g = repeat(1:30, inner = 6)
    n = length(g)
    Y = randn(rng, 3, n)
    x = randn(rng, n)
    # A covariate far from zero (a calendar year) and one on a small scale are full rank.
    for X in (reshape(x, n, 1), reshape(2000 .+ x, n, 1), reshape(1e-6 .* x, n, 1))
        @test fit_indep_gllvm(Y, g; X = X) !== nothing
        @test fit_per_trait_random_slope_gaussian(Y, g, [ones(n) x]; X = X, iterations = 2) !== nothing
    end
end
