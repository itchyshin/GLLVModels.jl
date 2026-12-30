# Coverage lane w7 (27 November 2026): refusal and helper branches of
# grouped_nongaussian_fit.jl, cv.jl and lowrank_cholesky.jl.
using GLLVModels, Test, Random, LinearAlgebra, Distributions

# Stand-ins for the field layouts `_cv_extract_params` and `_cv_cell_eval` accept.
struct _CvW7BetaOnly
    Λ::Matrix{Float64}
    β::Vector{Float64}
end
struct _CvW7NestedPars
    pars::NamedTuple
end

@testset "coverage 1127cov w7" begin

    @testset "lowrank Cholesky matvec and guards" begin
        Λ = reshape([0.5, 0.2, 0.1], 3, 1)
        d = [1.0, 1.2, 0.8]
        F = GLLVModels.low_rank_chol(Λ, d)
        x = [1.0, -0.5, 2.0]
        y = F * x
        y2 = similar(y)
        mul!(y2, F, x)
        @test y ≈ y2
        X = randn(MersenneTwister(1127030), 3, 4)
        Z = F * X
        Z2 = similar(X)
        mul!(Z2, F, X)
        @test Z ≈ Z2
        @test_throws DimensionMismatch mul!(y2, F, [1.0, 2.0])
        @test_throws DimensionMismatch mul!(zeros(2, 2), F, X)
        @test_throws DimensionMismatch mul!(zeros(3, 2), F, zeros(2, 4))
        @test logdet(F) ≈ logdet(Λ * Λ' + Diagonal(d))
    end

    @testset "grouped non-Gaussian validation and init branches" begin
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_kind(Gamma())
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_kind(Beta(2.0, 2.0))
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_kind(Beta(Inf, 1.0))
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_kind(
            NegativeBinomial(1.0, 0.3))
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_dispersion_mode(:poisson, :bad)
        @test_throws ArgumentError GLLVModels._grouped_nongaussian_internal_dispersion_mode(:poisson, :bogus)

        p, n = 2, 6
        Random.seed!(1127031)
        data = Float64.(max.(0, rand(Poisson(3), p, n)))
        trials = GLLVModels._grouped_nongaussian_trials(data, nothing, :poisson)
        D = GLLVModels._trait_mean_design(p, n)
        term = GLLVModels.GroupingTerm(:unit; mode = :indep, common = false)
        labels = [[mod1(s, 2) for s in 1:n]]
        θ = GLLVModels._grouped_nongaussian_initial_parameters(
            data, trials, D, [term], :poisson, Poisson(), :none;
            group_labels = labels, moment_start = true)
        @test length(θ) > 0
        @test all(isfinite, θ)

        fit = GLLVModels.fit_grouped_nongaussian(data; family = Poisson(),
            terms = [GLLVModels.GroupingTerm(:unit; mode = :indep)],
            unit = collect(1:n), iterations = 40)
        @test fit isa GLLVModels.GroupedNonGaussianFit
        @test_throws DimensionMismatch GLLVModels.grouped_nongaussian_intervals(
            vcat(data, data[1:1, :]), fit; unit = collect(1:n))
        Ybad = zeros(BigFloat, p, n)
        @test_throws ArgumentError GLLVModels.grouped_nongaussian_intervals(Ybad, fit; unit = collect(1:n))
    end

    @testset "cv.jl helpers and masked Gaussian fold" begin
        p, n = 2, 3
        fit_po = GLLVModels.PoissonFit(
            zeros(p), 0.1 .* ones(p, 1), GLLVModels.LogLink(),
            -1.0, true, 1, nothing, zeros(0), :laplace, nothing, nothing, nothing, nothing)
        Λ, β, link = GLLVModels._cv_extract_params(fit_po)
        @test link isa GLLVModels.LogLink
        @test Λ ≈ fit_po.Λ

        Λb, βb, linkb = GLLVModels._cv_extract_params(_CvW7BetaOnly(ones(2, 1), [0.1, 0.2]))
        @test linkb isa GLLVModels.IdentityLink

        Λn, βn, _ = GLLVModels._cv_extract_params(_CvW7NestedPars((
            Λ = ones(2, 1), β = [0.0, 0.0])))
        @test size(Λn) == (2, 1)

        σ = 0.42
        mock = _CvW7NestedPars((σ_eps = σ,))
        ll, r = GLLVModels._cv_cell_eval(mock, Normal(), 0.1, 0.0, 1, 1, nothing, Random.MersenneTwister(1))
        @test ll ≈ logpdf(Normal(0.0, σ), 0.1)
        @test r ≈ 0.1 / σ

        kwargs = (weights = ones(p, n), disp_group = ones(Int, p))
        ts = [1]
        sub = GLLVModels._cv_species_subset_kwargs(kwargs, ts, p)
        @test size(sub.weights, 1) == 1
        @test sub.disp_group == [1]

        # Data of full rank, so the fold fits have a finite optimum.
        Y = Matrix{Union{Missing,Float64}}(randn(Random.MersenneTwister(1127), 3, 12))
        Y[1, 3] = missing
        mask = .!ismissing.(Y)
        mask[2, 5] = false
        res = cv_gllvm(Y; family = Normal(), K = 1, k_folds = 2, split = :random,
                       mask = mask, rng = Random.MersenneTwister(1127), iterations = 20)
        @test res isa GLLVModels.CVResult
        @test isfinite(res.loglik)

        Yint = [0 1 0 1; 1 0 1 0]
        res_p = cv_gllvm(Yint; family = Poisson(), K = 1, k_folds = 2, split = :species,
                         rng = Random.MersenneTwister(42), iterations = 25)
        @test res_p isa GLLVModels.CVResult

        fit_p2 = GLLVModels.PoissonFit(
            [0.0, 0.0], reshape([0.2, 0.1], 2, 1), GLLVModels.LogLink(),
            -1.0, true, 1, nothing, zeros(0), :laplace, nothing, nothing, nothing, nothing)
        Yp = [1 2; 0 1; 2 0]
        @test_throws DimensionMismatch GLLVModels._cv_site_mode(
            fit_p2, Poisson(), Yp, 1, nothing, nothing, [1, 2, 3]; X = nothing)
    end
end
