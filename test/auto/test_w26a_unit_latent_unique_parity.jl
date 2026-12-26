module TestW26AUnitLatentUniqueParity

using Test, Random
using GLLVModels: GLLVModels, StatsAPI, fit_latent_unique_unit_gaussian

@testset "Replicated Gaussian unit latent rank and inference" begin
    rng = Random.Xoshiro(260126)
    unit = repeat(1:16, inner = 2)
    Y = randn(rng, 5, 16)[:, unit] + 0.4 * randn(rng, 5, length(unit))
    X = randn(rng, length(unit), 1)
    fit = fit_latent_unique_unit_gaussian

    @testset "Rank aliases and legacy default" begin
        default = fit(Y, unit; iterations = 1)
        explicit = fit(Y, unit; K = 1, num_lv = 1, iterations = 1)
        @test default.K == explicit.K == 1
        @test default.theta ≈ explicit.theta
        legacy = fit(Y, unit; K = 2, iterations = 1)
        alias = fit(Y, unit; num_lv = 2, iterations = 1)
        @test alias.K == legacy.K == 2
        @test size(alias.Lambda_B) == (5, 2)
        @test alias.theta ≈ legacy.theta
        @test alias.loglik ≈ legacy.loglik

        @test StatsAPI.loglikelihood(alias) == alias.loglik
        @test StatsAPI.nobs(alias) == length(Y)
        @test StatsAPI.dof(alias) == length(alias.theta)
        @test StatsAPI.aic(alias) ≈ 2 * alias.npar - 2 * alias.loglik
        @test StatsAPI.bic(alias) ≈ log(length(Y)) * alias.npar - 2 * alias.loglik
        @test StatsAPI.coef(alias) == alias.theta
        @test isequal(StatsAPI.vcov(alias), alias.vcov)
        @test isequal(StatsAPI.stderror(alias), alias.se)
        @test GLLVModels.isconverged(alias) === alias.converged
        if isdefined(StatsAPI, :isconverged)
            @test StatsAPI.isconverged(alias) === alias.converged
        end

        ci = StatsAPI.confint(alias)
        @test size(ci) == (alias.npar, 2)
        @test isequal(ci, StatsAPI.confint(alias; level = 0.95))
        @test size(StatsAPI.confint(alias; level = 0.8)) == size(ci)
        for level in (NaN, Inf, -Inf, -0.1, 0, 1, 1.1)
            @test_throws ArgumentError StatsAPI.confint(alias; level = level)
        end
    end

    @testset "Rank and optimiser validation" begin
        @test_throws ArgumentError fit(Y, unit; K = 1, num_lv = 2)
        @test_throws ArgumentError fit(Y, unit; K = 2, num_lv = 1)
        # Three factors are below p but violate the Ledermann bound.
        for k in (true, false, -1, 0, 3, 5, 6, 1.5, NaN, Inf, missing)
            @test_throws ArgumentError fit(Y, unit; K = k)
            @test_throws ArgumentError fit(Y, unit; num_lv = k)
        end
        for tol in (true, 0, -1e-8, Inf, -Inf, NaN, missing)
            @test_throws ArgumentError fit(Y, unit; g_tol = tol)
        end
        for n in (true, 0, -1, 1.5, Inf, NaN, missing, typemax(UInt))
            @test_throws ArgumentError fit(Y, unit; iterations = n)
        end
    end

    @testset "Finite responses and design" begin
        for bad in (NaN, Inf, -Inf, missing, big"1e500")
            badY, badX = Matrix{Any}(Y), Matrix{Any}(X)
            badY[1, 1] = badX[1, 1] = bad
            @test_throws ArgumentError fit(badY, unit)
            @test_throws ArgumentError fit(Y, unit; X = badX)
        end
    end
end

end
