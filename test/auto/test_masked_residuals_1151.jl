using GLLVModels, Test, Random

# Issue #1151: residuals() on a masked fit returned finite values computed from the
# placeholder in Y[.!mask] for Poisson and Binomial Laplace (and lacked `mask` on
# several other shared-dispersion and covariate Laplace post-fit methods), whereas
# Gaussian, NB2 grouped, and AGHQ returned NaN at unobserved cells.
#
# Unified contract verified here:
#   1. Every masked/unobserved cell (!mask[t, s] or `missing` in Y) returns NaN for
#      all supported residual types (:pearson, :dunnsmyth).
#   2. Observed cells are invariant to the placeholder values stored in Y[.!mask].
#   3. Discrete :dunnsmyth residuals consume no RNG draws at unobserved cells.

function _check_masked_residuals_1151(fit, Y, Y2, M;
                                      discrete::Bool,
                                      extra_kw = (;))
    @testset "pearson" begin
        r1 = residuals(fit, Y; mask = M, type = :pearson, extra_kw...)
        r2 = residuals(fit, Y2; mask = M, type = :pearson, extra_kw...)
        @test size(r1) == size(Y)
        @test all(isnan, r1[.!M])
        @test all(isnan, r2[.!M])
                @test isequal(r1[M], r2[M])
    end

    @testset "dunnsmyth" begin
        if discrete
            rng1 = MersenneTwister(42)
            r1 = residuals(fit, Y; mask = M, type = :dunnsmyth, rng = rng1, extra_kw...)
            r2 = residuals(fit, Y2; mask = M, type = :dunnsmyth, rng = MersenneTwister(42), extra_kw...)
            @test size(r1) == size(Y)
            @test all(isnan, r1[.!M])
            @test all(isnan, r2[.!M])
                        @test isequal(r1[M], r2[M])
            # Masked cells must consume zero RNG draws: exactly count(M) draws taken.
            rng_ref = MersenneTwister(42)
            for _ in 1:count(M)
                rand(rng_ref)
            end
            @test rand(rng1) == rand(rng_ref)
        else
            r1 = residuals(fit, Y; mask = M, type = :dunnsmyth, extra_kw...)
            r2 = residuals(fit, Y2; mask = M, type = :dunnsmyth, extra_kw...)
            @test size(r1) == size(Y)
            @test all(isnan, r1[.!M])
            @test all(isnan, r2[.!M])
                        @test isequal(r1[M], r2[M])
        end
    end
end

function _check_missing_matches_mask_1151(fit, Y, M;
                                          discrete::Bool,
                                          extra_kw = (;))
    Ym = Matrix{Union{Missing, eltype(Y)}}(Y)
    Ym[.!M] .= missing
    for type in (:pearson, :dunnsmyth)
        kw_m = discrete && type === :dunnsmyth ?
            merge(extra_kw, (type = type, rng = MersenneTwister(42))) :
            merge(extra_kw, (type = type,))
        r_ref = residuals(fit, Y; mask = M, kw_m...)
        kw_miss1 = discrete && type === :dunnsmyth ?
            merge(extra_kw, (type = type, rng = MersenneTwister(42))) :
            merge(extra_kw, (type = type,))
        r_miss_nomask = residuals(fit, Ym; kw_miss1...)
        kw_miss2 = discrete && type === :dunnsmyth ?
            merge(extra_kw, (type = type, rng = MersenneTwister(42))) :
            merge(extra_kw, (type = type,))
        r_miss_mask = residuals(fit, Ym; mask = M, kw_miss2...)
        @test all(isnan, r_miss_nomask[.!M])
        @test all(isnan, r_miss_mask[.!M])
        @test isequal(r_miss_nomask[M], r_ref[M])
        @test isequal(r_miss_mask[M], r_ref[M])
    end
end

@testset "masked residuals return NaN and ignore placeholders (#1151)" begin
    @testset "Poisson Laplace (issue #1151 reproducer)" begin
        rng = MersenneTwister(3)
        p, n = 6, 40
        Y = rand(rng, 0:6, p, n)
        M = rand(rng, p, n) .> 0.3
        f = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 1, mask = M)
        @test f isa PoissonFit

        Y2 = copy(Y); Y2[.!M] .= 3
        _check_masked_residuals_1151(f, Y, Y2, M; discrete = true)

        # Out-of-support negative placeholder at masked cells is also ignored.
        Y3 = copy(Y); Y3[.!M] .= -5
        _check_masked_residuals_1151(f, Y, Y3, M; discrete = true)

        _check_missing_matches_mask_1151(f, Y, M; discrete = true)
        @test_throws DimensionMismatch residuals(f, Y; mask = trues(p, n - 1))
    end

    @testset "Binomial Laplace (binary and multi-trial)" begin
        rng = MersenneTwister(11)
        p, n = 6, 40
        Y = rand(rng, 0:1, p, n)
        M = rand(rng, p, n) .> 0.3
        f = fit_gllvm(Y; family = GLLVModels.Binomial(), K = 1, mask = M)
        @test f isa BinomialFit

        Y2 = copy(Y); Y2[.!M] .= 1 .- Y[.!M]
        _check_masked_residuals_1151(f, Y, Y2, M; discrete = true)

        # Out-of-support placeholder (99 > N=1) at masked cells is also ignored.
        Y3 = copy(Y); Y3[.!M] .= 99
        _check_masked_residuals_1151(f, Y, Y3, M; discrete = true)

        _check_missing_matches_mask_1151(f, Y, M; discrete = true)
        @test_throws DimensionMismatch residuals(f, Y; mask = trues(p, n - 1))

        # Multi-trial Binomial
        N = fill(5, p, n)
        Yb = rand(MersenneTwister(12), 0:5, p, n)
        fb = fit_gllvm(Yb; family = GLLVModels.Binomial(), K = 1, N = N, mask = M)
        @test fb isa BinomialFit
        Yb2 = copy(Yb); Yb2[.!M] .= 4
        _check_masked_residuals_1151(fb, Yb, Yb2, M; discrete = true, extra_kw = (N = N,))
        _check_missing_matches_mask_1151(fb, Yb, M; discrete = true, extra_kw = (N = N,))
    end

    @testset "Gaussian (GllvmFit)" begin
        rng = MersenneTwister(21)
        p, n = 6, 40
        z = randn(rng, n)
        lam = [0.7, -0.5, 0.6, -0.4, 0.5, 0.3]
        Y = [0.2 * t + lam[t] * z[s] + 0.6 * randn(rng) for t in 1:p, s in 1:n]
        M = rand(rng, p, n) .> 0.3
        f = fit_gllvm(Y; family = GLLVModels.Normal(), K = 1, mask = M)
        @test f isa GllvmFit

        Y2 = copy(Y); Y2[.!M] .= 999.0
        _check_masked_residuals_1151(f, Y, Y2, M; discrete = false)

        Y3 = copy(Y); Y3[.!M] .= NaN
        _check_masked_residuals_1151(f, Y, Y3, M; discrete = false)

        _check_missing_matches_mask_1151(f, Y, M; discrete = false)
    end

    @testset "NB2 shared (NBFit) and grouped (NBGroupedFit)" begin
        rng = MersenneTwister(31)
        p, n = 6, 40
        Y = rand(rng, 0:8, p, n)
        M = rand(rng, p, n) .> 0.3

        f_shared = fit_gllvm(Y; family = GLLVModels.NegativeBinomial(), K = 1, mask = M)
        @test f_shared isa NBFit
        Y2 = copy(Y); Y2[.!M] .= 3
        Y3 = copy(Y); Y3[.!M] .= -7
        _check_masked_residuals_1151(f_shared, Y, Y2, M; discrete = true)
        _check_masked_residuals_1151(f_shared, Y, Y3, M; discrete = true)
        _check_missing_matches_mask_1151(f_shared, Y, M; discrete = true)
        @test_throws DimensionMismatch residuals(f_shared, Y; mask = trues(p, n - 1))

        f_grp = fit_gllvm(Y; family = GLLVModels.NegativeBinomial(), K = 1,
                          disp_group = :species, mask = M)
        @test f_grp isa NBGroupedFit
        _check_masked_residuals_1151(f_grp, Y, Y2, M; discrete = true)
        _check_masked_residuals_1151(f_grp, Y, Y3, M; discrete = true)
    end

    @testset "Gamma shared (GammaFit) and grouped (GammaGroupedFit)" begin
        rng = MersenneTwister(41)
        p, n = 6, 40
        Y = exp.(0.4 .+ 0.5 .* randn(rng, p, n))
        M = rand(rng, p, n) .> 0.3
        Y2 = copy(Y); Y2[.!M] .= 50.0
        Y3 = copy(Y); Y3[.!M] .= -5.0

        f_shared = fit_gamma_gllvm(Y; K = 1, mask = M)
        @test f_shared isa GammaFit
        _check_masked_residuals_1151(f_shared, Y, Y2, M; discrete = false)
        _check_masked_residuals_1151(f_shared, Y, Y3, M; discrete = false)
        _check_missing_matches_mask_1151(f_shared, Y, M; discrete = false)

        f_grp = fit_gamma_gllvm_grouped(Y; K = 1, mask = M)
        @test f_grp isa GammaGroupedFit
        _check_masked_residuals_1151(f_grp, Y, Y2, M; discrete = false)
        _check_masked_residuals_1151(f_grp, Y, Y3, M; discrete = false)
    end

    @testset "Beta shared (BetaFit) and grouped (BetaGroupedFit)" begin
        rng = MersenneTwister(51)
        p, n = 6, 40
        Y = clamp.(1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* randn(rng, p, n)))), 0.05, 0.95)
        M = rand(rng, p, n) .> 0.3
        Y2 = copy(Y); Y2[.!M] .= 0.9
        Y3 = copy(Y); Y3[.!M] .= 5.0

        f_shared = fit_beta_gllvm(Y; K = 1, mask = M)
        @test f_shared isa BetaFit
        _check_masked_residuals_1151(f_shared, Y, Y2, M; discrete = false)
        _check_masked_residuals_1151(f_shared, Y, Y3, M; discrete = false)
        _check_missing_matches_mask_1151(f_shared, Y, M; discrete = false)

        f_grp = fit_beta_gllvm_grouped(Y; K = 1, mask = M)
        @test f_grp isa BetaGroupedFit
        _check_masked_residuals_1151(f_grp, Y, Y2, M; discrete = false)
        _check_masked_residuals_1151(f_grp, Y, Y3, M; discrete = false)
    end

    @testset "Exponential (ExponentialFit)" begin
        rng = MersenneTwister(61)
        p, n = 6, 40
        Y = exp.(0.3 .+ 0.5 .* randn(rng, p, n))
        M = rand(rng, p, n) .> 0.3
        f = fit_exponential_gllvm(Y; K = 1, mask = M)
        @test f isa ExponentialFit

        Y2 = copy(Y); Y2[.!M] .= 50.0
        Y3 = copy(Y); Y3[.!M] .= -5.0
        _check_masked_residuals_1151(f, Y, Y2, M; discrete = false)
        _check_masked_residuals_1151(f, Y, Y3, M; discrete = false)
        _check_missing_matches_mask_1151(f, Y, M; discrete = false)
    end

    @testset "NB1Fit and GP1Fit" begin
        rng = MersenneTwister(71)
        p, n = 6, 30
        Y = rand(rng, 0:6, p, n)
        M = rand(rng, p, n) .> 0.3
        Y2 = copy(Y); Y2[.!M] .= 3
        Y3 = copy(Y); Y3[.!M] .= -5
        β = fill(0.8, p)
        Λ = reshape([0.4, -0.3, 0.5, -0.2, 0.3, 0.1], p, 1)

        f_nb1 = NB1Fit(β, Λ, 0.5, GLLVModels.LogLink(), -1.0, true, 1)
        _check_masked_residuals_1151(f_nb1, Y, Y2, M; discrete = true)
        _check_masked_residuals_1151(f_nb1, Y, Y3, M; discrete = true)
        _check_missing_matches_mask_1151(f_nb1, Y, M; discrete = true)

        f_gp1 = GP1Fit(β, Λ, 0.1, GLLVModels.LogLink(), -1.0, true, 1)
        _check_masked_residuals_1151(f_gp1, Y, Y2, M; discrete = true)
        _check_masked_residuals_1151(f_gp1, Y, Y3, M; discrete = true)
        _check_missing_matches_mask_1151(f_gp1, Y, M; discrete = true)
    end

    @testset "GllvmCovFit (Poisson with covariates)" begin
        rng = MersenneTwister(81)
        p, n = 6, 40
        Y = rand(rng, 0:6, p, n)
        X = randn(rng, p, n, 1)
        M = rand(rng, p, n) .> 0.3
        f = fit_gllvm_cov(Y; family = GLLVModels.Poisson(), X = X, K = 1, mask = M)
        @test f isa GllvmCovFit

        Y2 = copy(Y); Y2[.!M] .= 3
        Y3 = copy(Y); Y3[.!M] .= -5
        _check_masked_residuals_1151(f, Y, Y2, M; discrete = true, extra_kw = (X = X,))
        _check_masked_residuals_1151(f, Y, Y3, M; discrete = true, extra_kw = (X = X,))
        _check_missing_matches_mask_1151(f, Y, M; discrete = true, extra_kw = (X = X,))

        # Positional X method forwards mask identically to keyword X method.
        rp_pos = residuals(f, Y, X; mask = M, type = :pearson)
        rp_kw = residuals(f, Y; X = X, mask = M, type = :pearson)
        @test isequal(rp_pos, rp_kw)
        rd_pos = residuals(f, Y, X; mask = M, type = :dunnsmyth, rng = MersenneTwister(9))
        rd_kw = residuals(f, Y; X = X, mask = M, type = :dunnsmyth, rng = MersenneTwister(9))
        @test isequal(rd_pos, rd_kw)
    end
end
