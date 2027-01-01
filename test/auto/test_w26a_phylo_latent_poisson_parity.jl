module TestW26APhyloLatentPoissonParity

using Test
using GLLVModels: StatsAPI, fit_phylo_latent_poisson_gllvm

const Y = [0 2 1 3 1; 2 1 3 0 2]
const species = ["a", "b", "c", "d", "a"]
const tree = "((a:1,b:1):1,(c:1,d:1):1);"

# A single outer step exercises the API without requiring convergence.
fit(y = Y; kwargs...) = fit_phylo_latent_poisson_gllvm(
    y, species; tree = tree, iterations = 1, kwargs...)

@testset "Poisson phylo_latent rank and extractors" begin
    default = fit()
    @test default.d == 1
    @test size(default.Lambda) == (2, 1)
    @test length(default.parameters) == 4

    start = [0.1, 0.2, 0.3, 0.4, -0.1]
    legacy = fit(; d = 2, start = start)
    alias = fit(Float64.(Y); num_lv = 2, start = start)
    both = fit(; d = 2, num_lv = 2, start = Tuple(start))
    @test alias.d == both.d == legacy.d == 2
    @test size(alias.Lambda) == (2, 2)
    @test isfinite(alias.loglik)
    @test alias.loglik ≈ legacy.loglik
    @test both.parameters ≈ legacy.parameters
    @test alias.parameters ≈ legacy.parameters
    @test StatsAPI.loglikelihood(alias) == alias.loglik
    @test StatsAPI.nobs(alias) == length(Y)
    @test StatsAPI.dof(alias) == length(start)
    estimates = StatsAPI.coef(alias)
    @test estimates == alias.parameters
    @test estimates !== alias.parameters
end

@testset "Poisson phylo_latent invalid inputs" begin
    @test_throws ArgumentError fit(; d = 1, num_lv = 2)
    @test_throws ArgumentError fit(; d = 2, num_lv = 1)
    for rank in (-1, 0, 3, 1.5, true)
        @test_throws ArgumentError fit(; d = rank)
        @test_throws ArgumentError fit(; num_lv = rank)
    end
    for limit in (-1, 1.5, true)
        @test_throws ArgumentError fit(; iterations = limit)
        @test_throws ArgumentError fit(; newton_maxiter = limit)
    end
    @test_throws ArgumentError fit(; newton_maxiter = 0)
    @test fit(; iterations = 0).d == 1
    @test fit(; start = (x for x in (0.1, 0.2, 0.3, 0.4))).d == 1
    for tol in (-1.0, 0.0, NaN, Inf, -Inf)
        @test_throws ArgumentError fit(; g_tol = tol)
        @test_throws ArgumentError fit(; newton_tol = tol)
    end
    for start in (zeros(3), zeros(5), zeros(2, 2), [0, 0, 0, missing])
        @test_throws ArgumentError fit(; start = start)
    end
    @test_throws ArgumentError fit(; num_lv = 2, start = zeros(4))
    for bad in (NaN, Inf, -Inf)
        @test_throws ArgumentError fit(; start = [0, 0, 0, bad])
    end
    for bad in (-1, 0.5, NaN, Inf, -Inf, missing)
        @test_throws ArgumentError fit([bad 2 1 3 1; 2 1 3 0 2])
    end
    @test_throws ArgumentError fit(zeros(0, 5))
    @test_throws ArgumentError fit(zeros(2, 0))
end

end
