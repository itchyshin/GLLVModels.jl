using Test, GLLVModels, Random, Distributions

# Targeted bounds-validation tests for getLV and predict across PoissonFit,
# BinomialFit, GllvmCovFit, and sibling Laplace fit types (refs #1219).
@testset "getLV and predict reject mismatched mask, N, offset, and X (#1219)" begin
    rng = MersenneTwister(1219)
    p, n, q = 4, 24, 1
    N = fill(5, p, n)
    Y_bin = [rand(rng, Binomial(5, 0.4)) for _ in 1:p, _ in 1:n]
    Y_cnt = [rand(rng, Poisson(2.5)) for _ in 1:p, _ in 1:n]
    X = randn(rng, p, n, q)
    Xsite = randn(rng, n, 1)
    TR = randn(rng, p, 1)

    bad_masks = (trues(p, n - 4), trues(p, n + 3), trues(p + 1, n), trues(n, p))
    bad_N_int = (fill(5, p, n - 4), fill(5, p, n + 3), fill(5, p + 1, n), fill(5, n, p))
    bad_N_flt = (fill(5.0, p, n - 4), fill(5.0, p, n + 3))
    bad_offsets = (zeros(p, n - 4), zeros(p, n + 3), zeros(p + 1, n), zeros(n, p))
    bad_X = (X[1:(p - 1), :, :], X[:, 1:(n - 4), :], cat(X, X; dims = 2), cat(X, X; dims = 3))

    @testset "PoissonFit" begin
        fp = fit_poisson_gllvm(Y_cnt; K = 1)
        for M in bad_masks
            @test_throws DimensionMismatch getLV(fp, Y_cnt; mask = M)
            @test_throws DimensionMismatch predict(fp, Y_cnt; mask = M)
        end
        for O in bad_offsets
            @test_throws ArgumentError getLV(fp, Y_cnt; offset = O)
            @test_throws ArgumentError predict(fp, Y_cnt; offset = O)
        end
        @test getLV(fp, Y_cnt; mask = trues(p, n), offset = zeros(p, n)) == getLV(fp, Y_cnt)
        @test predict(fp, Y_cnt; mask = trues(p, n), offset = zeros(p, n)) == predict(fp, Y_cnt)
        # Poisson documents that N is ignored.
        @test getLV(fp, Y_cnt; N = fill(5, p, 3)) == getLV(fp, Y_cnt)
        @test predict(fp, Y_cnt; N = fill(5, p, 3)) == predict(fp, Y_cnt)
    end

    @testset "BinomialFit" begin
        fb = fit_binomial_gllvm(Y_bin; K = 1, N = N)
        for M in bad_masks
            @test_throws DimensionMismatch getLV(fb, Y_bin; N = N, mask = M)
            @test_throws DimensionMismatch predict(fb, Y_bin; N = N, mask = M)
        end
        for badN in (bad_N_int..., bad_N_flt...)
            @test_throws DimensionMismatch getLV(fb, Y_bin; N = badN)
            @test_throws DimensionMismatch predict(fb, Y_bin; N = badN)
        end
        for O in bad_offsets
            @test_throws ArgumentError getLV(fb, Y_bin; N = N, offset = O)
            @test_throws ArgumentError predict(fb, Y_bin; N = N, offset = O)
        end
        @test getLV(fb, Y_bin; N = N, mask = trues(p, n), offset = zeros(p, n)) ==
              getLV(fb, Y_bin; N = N)
        @test predict(fb, Y_bin; N = N, mask = trues(p, n), offset = zeros(p, n)) ==
              predict(fb, Y_bin; N = N)
    end

    @testset "GllvmCovFit" begin
        fc = fit_gllvm_cov(Y_bin; family = Binomial(), X = X, K = 1, N = N)
        for M in bad_masks
            @test_throws DimensionMismatch getLV(fc, Y_bin, X; N = N, mask = M)
            @test_throws DimensionMismatch predict(fc, Y_bin, X; N = N, mask = M)
        end
        for badN in (bad_N_int..., bad_N_flt...)
            @test_throws DimensionMismatch getLV(fc, Y_bin, X; N = badN)
            @test_throws DimensionMismatch predict(fc, Y_bin, X; N = badN)
        end
        for badX in bad_X
            @test_throws DimensionMismatch getLV(fc, Y_bin, badX; N = N)
            @test_throws DimensionMismatch predict(fc, Y_bin, badX; N = N)
        end
        @test getLV(fc, Y_bin, X; N = N, mask = trues(p, n)) == getLV(fc, Y_bin, X; N = N)
        @test predict(fc, Y_bin, X; N = N, mask = trues(p, n)) == predict(fc, Y_bin, X; N = N)
    end

    @testset "NBFit, NB1Fit, and GP1Fit N/mask bounds" begin
        fnb = fit_nb_gllvm(Y_cnt; K = 1)
        fnb1 = fit_nb1_gllvm(Y_cnt; K = 1, iterations = 30)
        fgp1 = fit_gp1_gllvm(Y_cnt; K = 1, iterations = 30)
        for fit in (fnb, fnb1, fgp1)
            for badN in (bad_N_int[1], bad_N_int[2])
                @test_throws DimensionMismatch getLV(fit, Y_cnt; N = badN)
                @test_throws DimensionMismatch predict(fit, Y_cnt; N = badN)
            end
            for M in (bad_masks[1], bad_masks[2])
                @test_throws DimensionMismatch getLV(fit, Y_cnt; mask = M)
                @test_throws DimensionMismatch predict(fit, Y_cnt; mask = M)
            end
            @test size(getLV(fit, Y_cnt; N = ones(Int, p, n), mask = trues(p, n))) == (n, 1)
            @test size(predict(fit, Y_cnt; N = ones(Int, p, n), mask = trues(p, n))) == (p, n)
        end
    end

    @testset "Grouped Laplace _grouped_getLV mask/offset bounds" begin
        fnbg = fit_nb_gllvm_grouped_cov(Y_cnt; X = X, K = 1, starts = :default, iterations = 30)
        for M in (bad_masks[1], bad_masks[2])
            @test_throws DimensionMismatch getLV(fnbg, Y_cnt, X; mask = M)
            @test_throws DimensionMismatch predict(fnbg, Y_cnt, X; mask = M)
        end
        for badX in (bad_X[1], bad_X[2], bad_X[4])
            @test_throws DimensionMismatch getLV(fnbg, Y_cnt, badX)
            @test_throws DimensionMismatch predict(fnbg, Y_cnt, badX)
        end
        rvec = [fnbg.r_group[fnbg.group[t]] for t in 1:p]
        fams = [NegativeBinomial(float(rvec[t]), 0.5) for t in 1:p]
        @test_throws DimensionMismatch GLLVModels._grouped_getLV(
            Y_cnt, fnbg.Λ, fnbg.β, fnbg.link, fams; offset = zeros(p, n - 4))
        @test_throws DimensionMismatch GLLVModels._grouped_getLV(
            Y_cnt, fnbg.Λ, fnbg.β, fnbg.link, fams; mask = trues(p, n - 4))
        @test size(getLV(fnbg, Y_cnt, X; mask = trues(p, n))) == (n, 1)
        @test size(predict(fnbg, Y_cnt, X; mask = trues(p, n))) == (p, n)
    end

    @testset "Sibling offset-aware Laplace fits" begin
        fre = fit_roweffect_gllvm(Y_cnt; family = Poisson(), K = 1, iterations = 30)
        @test_throws DimensionMismatch getLV(fre, Y_cnt[:, 1:(n - 2)])
        @test_throws DimensionMismatch getLV(fre, hcat(Y_cnt, Y_cnt))
        @test_throws DimensionMismatch predict(fre, hcat(Y_cnt, Y_cnt))
        @test size(getLV(fre, Y_cnt)) == (n, 1)

        fsc = fit_gllvm_speciescov(Y_cnt; family = Poisson(), X = X, K = 1, iterations = 30)
        for badX in (bad_X[2], bad_X[3])
            @test_throws DimensionMismatch getLV(fsc, Y_cnt, badX)
            @test_throws DimensionMismatch predict(fsc, Y_cnt, badX)
        end
        @test size(getLV(fsc, Y_cnt, X)) == (n, 1)

        ffc = fit_fourthcorner_gllvm(Y_cnt; family = Poisson(), Xenv = Xsite, TR = TR,
                                     K = 1, iterations = 30)
        @test_throws DimensionMismatch getLV(ffc, Y_cnt, Xsite[1:(n - 2), :], TR)
        @test_throws DimensionMismatch predict(ffc, Y_cnt, Xsite[1:(n - 2), :], TR)
        @test_throws DimensionMismatch getLV(ffc, Y_cnt, Xsite, TR[1:(p - 1), :])
        @test_throws DimensionMismatch predict(ffc, Y_cnt, Xsite, TR[1:(p - 1), :])
        @test size(getLV(ffc, Y_cnt, Xsite, TR)) == (n, 1)

        fco = fit_constrained_gllvm(Y_cnt; family = Poisson(), X = Xsite, K = 1, iterations = 30)
        @test_throws DimensionMismatch getLV(fco, Y_cnt, Xsite[1:(n - 2), :])
        @test_throws DimensionMismatch predict(fco, Y_cnt, Xsite[1:(n - 2), :])
        @test size(getLV(fco, Y_cnt, Xsite)) == (n, 1)
    end
end
