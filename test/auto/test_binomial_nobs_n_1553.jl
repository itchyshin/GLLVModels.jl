# Binomial trials matrix `N` keyword support for `nobs` and `bic` (#1553).
using GLLVModels, Test, Random, Distributions
using GLLVModels: StatsAPI, nobs, bic, dof, loglikelihood

@testset "BinomialFit nobs/bic with trials matrix N (#1553)" begin
    rng = MersenneTwister(1553)
    p, n, K = 4, 30, 1
    β_true = [-0.4, 0.1, 0.5, -0.2]
    Λ_true = reshape([0.6, -0.5, 0.4, 0.7], p, K)
    Z_true = randn(rng, K, n)
    η = β_true .+ Λ_true * Z_true
    N = [3 + ((t + s) % 5) for t in 1:p, s in 1:n]
    Y = [rand(rng, Binomial(N[t, s], inv(1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
    # Guarantee at least one multi-trial count > 1.
    Y[1, 1] = N[1, 1]

    fit = fit_gllvm(Y; family = Binomial(), K = K, N = N, iterations = 150)
    @test fit isa BinomialFit

    @testset "complete data with and without N" begin
        pn = p * n
        @test nobs(fit, Y) == pn
        @test nobs(fit, Y; N = nothing) == pn
        @test nobs(fit, Y; N = N) == pn
        @test StatsAPI.nobs(fit, Y; N = N) == pn
        @test nobs(fit, Y; N = Float64.(N)) == pn

        expected_bic = dof(fit) * log(pn) - 2 * loglikelihood(fit)
        @test bic(fit, Y) ≈ expected_bic
        @test bic(fit, Y; N = nothing) ≈ expected_bic
        @test bic(fit, Y; N = N) ≈ expected_bic
        @test StatsAPI.bic(fit, Y; N = N) ≈ bic(fit, pn)
        @test bic(fit, Y; N = Float64.(N)) ≈ expected_bic

        # Bernoulli fit still accepts both default and explicit all-ones N.
        Y_bern = Int.(rand(rng, p, n) .< inv.(1 .+ exp.(-η)))
        fit_bern = fit_binomial_gllvm(Y_bern; K = K, iterations = 150)
        @test nobs(fit_bern, Y_bern) == pn
        @test nobs(fit_bern, Y_bern; N = ones(Int, p, n)) == pn
        @test bic(fit_bern, Y_bern; N = ones(Int, p, n)) ≈ bic(fit_bern, Y_bern)
    end

    @testset "mask and missing cells respected with N" begin
        mask = trues(p, n)
        mask[1, 2] = false
        mask[3, 7] = false
        mask[4, 15] = false
        n_obs = count(mask)
        @test n_obs == p * n - 3

        @test nobs(fit, Y; mask = mask) == n_obs
        @test nobs(fit, Y; mask = mask, N = N) == n_obs
        expected_masked_bic = dof(fit) * log(n_obs) - 2 * loglikelihood(fit)
        @test bic(fit, Y; mask = mask) ≈ expected_masked_bic
        @test bic(fit, Y; mask = mask, N = N) ≈ expected_masked_bic
        @test !isapprox(bic(fit, Y; mask = mask, N = N), bic(fit, Y; N = N))

        # Invalid trial values at masked-out cells are ignored.
        N_masked_bad = Matrix{Float64}(N)
        N_masked_bad[1, 2] = -1.0
        N_masked_bad[3, 7] = NaN
        N_masked_bad[4, 15] = 2.5
        @test nobs(fit, Y; mask = mask, N = N_masked_bad) == n_obs
        @test bic(fit, Y; mask = mask, N = N_masked_bad) ≈ expected_masked_bic

        # Y > N at a masked-out cell is also ignored.
        Y_masked_over = copy(Y)
        Y_masked_over[1, 2] = 3
        N_masked_small = copy(N)
        N_masked_small[1, 2] = 0
        @test nobs(fit, Y_masked_over; mask = mask, N = N_masked_small) == n_obs
        @test bic(fit, Y_masked_over; mask = mask, N = N_masked_small) ≈ expected_masked_bic

        # Missing entries in Y derive the mask and skip N validation on those cells.
        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[2, 4] = missing
        Ym[4, 10] = missing
        n_miss = p * n - 2
        @test nobs(fit, Ym) == n_miss
        @test nobs(fit, Ym; N = N) == n_miss
        @test bic(fit, Ym; N = N) ≈ dof(fit) * log(n_miss) - 2 * loglikelihood(fit)

        N_miss_bad = Matrix{Union{Missing, Float64}}(N)
        N_miss_bad[2, 4] = missing
        N_miss_bad[4, 10] = -3.0
        @test nobs(fit, Ym; N = N_miss_bad) == n_miss
        @test bic(fit, Ym; N = N_miss_bad) ≈ bic(fit, Ym)

        # Explicit mask compatible with missing entries in Y.
        mask_m = trues(p, n)
        mask_m[2, 4] = false
        mask_m[4, 10] = false
        mask_m[1, 1] = false
        @test nobs(fit, Ym; mask = mask_m, N = N_miss_bad) == p * n - 3
        @test bic(fit, Ym; mask = mask_m, N = N_miss_bad) ≈
              dof(fit) * log(p * n - 3) - 2 * loglikelihood(fit)

        # Inconsistent mask (marking a missing cell observed) or mis-shaped mask fails.
        @test_throws ArgumentError nobs(fit, Ym; mask = trues(p, n), N = N)
        @test_throws ArgumentError bic(fit, Ym; mask = trues(p, n), N = N)
        @test_throws DimensionMismatch nobs(fit, Y; mask = trues(p, n - 1), N = N)
        @test_throws DimensionMismatch bic(fit, Y; mask = trues(p, n - 1), N = N)
    end

    @testset "zero-trial cell boundary" begin
        Y0 = copy(Y)
        N0 = copy(N)
        Y0[2, 2] = 0
        N0[2, 2] = 0
        @test nobs(fit, Y0; N = N0) == p * n
        @test bic(fit, Y0; N = N0) ≈ bic(fit, Y)

        Y0_bad = copy(Y0)
        Y0_bad[2, 2] = 1
        @test_throws ArgumentError nobs(fit, Y0_bad; N = N0)
        @test_throws ArgumentError bic(fit, Y0_bad; N = N0)
    end

    @testset "reject bad N" begin
        # Non-matrix N
        for bad in (5, fill(5, p), "trials")
            @test_throws ArgumentError nobs(fit, Y; N = bad)
            @test_throws ArgumentError bic(fit, Y; N = bad)
        end

        # Wrong dimensions
        for bad in (N[:, 1:end-1], N[1:end-1, :], Matrix(N'))
            @test_throws DimensionMismatch nobs(fit, Y; N = bad)
            @test_throws DimensionMismatch bic(fit, Y; N = bad)
        end

        # Negative trial count at an observed cell
        N_neg = copy(N)
        N_neg[1, 1] = -1
        @test_throws ArgumentError nobs(fit, Y; N = N_neg)
        @test_throws ArgumentError bic(fit, Y; N = N_neg)

        # Fractional and non-finite trial counts at an observed cell
        for v in (5.5, NaN, Inf, -Inf)
            N_bad = Float64.(N)
            N_bad[2, 3] = v
            @test_throws ArgumentError nobs(fit, Y; N = N_bad)
            @test_throws ArgumentError bic(fit, Y; N = N_bad)
        end

        # Missing trial count at an observed cell
        N_miss = Matrix{Union{Missing, Int}}(N)
        N_miss[2, 3] = missing
        @test_throws ArgumentError nobs(fit, Y; N = N_miss)
        @test_throws ArgumentError bic(fit, Y; N = N_miss)

        # Successes exceeding trials at an observed cell
        N_small = copy(N)
        N_small[1, 1] = Y[1, 1] - 1
        @test_throws ArgumentError nobs(fit, Y; N = N_small)
        @test_throws ArgumentError bic(fit, Y; N = N_small)
    end

    @testset "dispatch specificity and no method ambiguities" begin
        @test which(StatsAPI.nobs, Tuple{BinomialFit, Matrix{Int}}) ===
              which(StatsAPI.nobs, Tuple{BinomialFit, AbstractMatrix})
        @test which(StatsAPI.bic, Tuple{BinomialFit, Matrix{Int}}) ===
              which(StatsAPI.bic, Tuple{BinomialFit, AbstractMatrix})
        amb = Test.detect_ambiguities(GLLVModels)
        @test isempty([pair for pair in amb if pair[1].name in (:nobs, :bic)])
    end
end
