module TestW26APrecisionMvFitParity

using Test, GLLVModels, LinearAlgebra, SparseArrays

@testset "Precision multivariate fit arguments and summaries" begin
    # Two tips with repeated observations, as in test_precision_multivariate_fit.jl.
    Q = [4.0 -1 -1 0; -1 3 0 -1; -1 0 3 0; 0 -1 0 3]
    i, j, x = findnz(sparse(Q))
    phy = PrecisionPhy(i, j, x, 4, 2, ["a1", "a2", "s1", "s2"],
        logdet(cholesky(Symmetric(Q))), 1.0, [3, 4])
    Y = [1.3 0.8 1.1 0.9; -0.2 0.3 0.1 -0.1; 0.7 0.5 0.6 0.8]
    runfit(data = Y; kwargs...) = GLLVModels.fit_precision_multivariate(data, phy;
        species_id = [1, 2, 1, 2], iterations = 0, kwargs...)

    fit = runfit()
    @test (fit.rank, fit.mode, fit.residual_mode) == (1, :barelowrank, :trait)
    @test StatsAPI.isfitted(fit)
    @test !fit.converged
    @test StatsAPI.coefnames(fit) == String.(fit.coefficient_names)
    @test StatsAPI.coef(fit) == fit.beta
    @test StatsAPI.loglikelihood(fit) == fit.loglik
    @test StatsAPI.nobs(fit) == length(Y)
    @test StatsAPI.dof(fit) == length(fit.parameters)

    legacy = runfit(rank = 2, mode = :barelowrank, residual_mode = :shared)
    alias = runfit(num_lv = 2, mode = SubString("barelowrank!", 1, 11),
        residual_mode = "shared")
    @test (alias.rank, alias.mode, alias.residual_mode) == (2, :barelowrank, :shared)
    @test alias.parameters == legacy.parameters
    @test alias.loglik ≈ legacy.loglik
    both = runfit(rank = 1, num_lv = 1, mode = "explicitunique", residual_mode = "trait")
    @test both.phylo_unique_variance !== nothing
    @test both.residual_mode == :trait

    for options in ((rank = 1, num_lv = 2), (rank = 2, num_lv = 1),
                    (mode = "invalid",), (residual_mode = "invalid",),
                    (mode = nothing,), (residual_mode = :bad,))
        @test_throws ArgumentError runfit(; options...)
    end
    for bad in (0, -1, 4, 1.5, true, "1")
        @test_throws ArgumentError runfit(rank = bad)
        @test_throws ArgumentError runfit(num_lv = bad)
    end
    for bad in (-1, 0.5, Inf, NaN, true, big(typemax(Int)) + 1)
        @test_throws ArgumentError runfit(iterations = bad)
    end
    for bad in (-Inf, Inf, NaN)
        data = copy(Y)
        data[2, 1] = bad
        @test_throws ArgumentError runfit(data)
    end

    intervals = GLLVModels.precision_multivariate_intervals
    @test intervals(fit).status == :not_converged
    @test intervals(fit; level = 0.9, gradient_tolerance = 1e-5).status == :not_converged
    for bad in (-Inf, Inf, NaN, -1, 0, true, "0.95")
        @test_throws ArgumentError runfit(g_tol = bad)
        @test_throws ArgumentError intervals(fit; level = bad)
        @test_throws ArgumentError intervals(fit; gradient_tolerance = bad)
    end
    for bad in (1, 1.1)
        @test_throws ArgumentError intervals(fit; level = bad)
    end
end

end
