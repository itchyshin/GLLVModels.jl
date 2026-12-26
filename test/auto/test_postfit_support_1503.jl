using Test, Random, Distributions, GLLVModels
using GLLVModels: predict, fitted, residuals, getLV

# Issue #1503: predict / fitted / residuals (and getLV) must reject out-of-support
# observed responses that the corresponding fitters already reject, across Binomial
# (N = 1 and N > 1), Poisson (and NB/NB1 count twins), and Gamma (shared, grouped,
# and covariate fits), while respecting `mask` / `missing` placeholders at unobserved
# cells and valid integral Float64 matrices.
@testset "post-fit response support validation (#1503)" begin
    rng = MersenneTwister(15032026)
    p, n = 4, 20

    # Deterministic, well-conditioned valid response matrices
    Yb = rand(rng, 0:1, p, n)
    for t in 1:p
        Yb[t, 1] = 0
        Yb[t, 2] = 1
    end
    N5 = fill(5, p, n)
    Y5 = [rand(rng, Binomial(5, 0.45)) for _ in 1:p, _ in 1:n]
    Y5[1, 1] = 3    # guaranteed > 1 so omitting N is out of Bernoulli support
    Y5[2, 2] = 0

    Yp = [rand(rng, Poisson(2.5)) for _ in 1:p, _ in 1:n]
    for t in 1:p
        Yp[t, 1] = 1
    end

    Yg = [rand(rng, Gamma(3.0, 1.0)) for _ in 1:p, _ in 1:n]

    X = randn(rng, p, n, 1)

    M = trues(p, n)
    M[2, 3] = false
    M[4, 10] = false

    function err_of(f)
        try
            f()
            return nothing
        catch e
            return e
        end
    end

    @testset "BinomialFit (N = 1 Bernoulli and N > 1 trials)" begin
        fit1 = fit_binomial_gllvm(Yb; K = 1, iterations = 80)
        @test fit1 isa BinomialFit

        # Valid Int and integral Float64 matrices still work
        Ybf = Float64.(Yb)
        @test predict(fit1, Ybf) ≈ predict(fit1, Yb)
        @test fitted(fit1, Ybf) ≈ fitted(fit1, Yb)
        @test all(isfinite, residuals(fit1, Yb; rng = MersenneTwister(1)))
        @test all(isfinite, residuals(fit1, Ybf; rng = MersenneTwister(1)))
        @test all(isfinite, residuals(fit1, Yb; type = :pearson))
        @test all(isfinite, getLV(fit1, Ybf))

        # Out-of-support observed responses throw ArgumentError
        Yb_hi = Yb .+ 1
        Yb_lo = Yb .- 1
        Yb_frac = copy(Ybf); Yb_frac[1, 1] = 0.5
        Yb_nan = copy(Ybf); Yb_nan[1, 2] = NaN
        Yb_inf = copy(Ybf); Yb_inf[2, 1] = Inf
        for Ybad in (Yb_hi, Yb_lo, Yb_frac, Yb_nan, Yb_inf)
            @test_throws ArgumentError fit_binomial_gllvm(Ybad; K = 1)
            @test_throws ArgumentError predict(fit1, Ybad)
            @test_throws ArgumentError predict(fit1, Ybad; type = :link)
            @test_throws ArgumentError fitted(fit1, Ybad)
            @test_throws ArgumentError residuals(fit1, Ybad; rng = MersenneTwister(1))
            @test_throws ArgumentError residuals(fit1, Ybad; type = :pearson)
            @test_throws ArgumentError getLV(fit1, Ybad)
        end

        # Masked cells with out-of-support placeholders (Int and Float64/NaN) are ignored
        Yb_mask_int = copy(Yb); Yb_mask_int[2, 3] = -2; Yb_mask_int[4, 10] = 9
        Yb_mask_flt = copy(Ybf); Yb_mask_flt[2, 3] = NaN; Yb_mask_flt[4, 10] = -1.5
        ref_pred = predict(fit1, Yb; mask = M)
        for Yh in (Yb_mask_int, Yb_mask_flt)
            @test_throws ArgumentError predict(fit1, Yh)
            @test_throws ArgumentError fitted(fit1, Yh)
            @test_throws ArgumentError residuals(fit1, Yh; rng = MersenneTwister(1))
            @test predict(fit1, Yh; mask = M) ≈ ref_pred
            @test fitted(fit1, Yh; mask = M) ≈ ref_pred
            @test all(isfinite, getLV(fit1, Yh; mask = M))
            rds = residuals(fit1, Yh; mask = M, rng = MersenneTwister(2))
            rp = residuals(fit1, Yh; type = :pearson, mask = M)
            @test isnan.(rds) == .!M
            @test isnan.(rp) == .!M
            @test all(isfinite, rds[M])
            @test all(isfinite, rp[M])
        end

        # Observed invalid cell combined with a mask still throws ArgumentError (not InexactError)
        Yb_obs_bad = copy(Yb_mask_flt); Yb_obs_bad[1, 1] = 0.5
        @test err_of(() -> predict(fit1, Yb_obs_bad; mask = M)) isa ArgumentError
        @test err_of(() -> residuals(fit1, Yb_obs_bad; mask = M, rng = MersenneTwister(1))) isa ArgumentError
        @test err_of(() -> getLV(fit1, Yb_obs_bad; mask = M)) isa ArgumentError

        # Missing entries derive the observation mask
        Ybm = Matrix{Union{Missing, Int}}(Yb); Ybm[2, 3] = missing
        @test all(isfinite, predict(fit1, Ybm))
        @test all(isfinite, fitted(fit1, Ybm))
        rm = residuals(fit1, Ybm; rng = MersenneTwister(3))
        @test isnan(rm[2, 3]) && all(isfinite, rm[GLLVModels.observed_mask(Ybm)])
        @test_throws ArgumentError predict(fit1, Ybm; mask = trues(p, n))

        # General trials N > 1
        fit5 = fit_binomial_gllvm(Y5; K = 1, N = N5, iterations = 80)
        Y5f = Float64.(Y5)
        @test predict(fit5, Y5f; N = N5) ≈ predict(fit5, Y5; N = N5)
        @test fitted(fit5, Y5; N = N5) ≈ predict(fit5, Y5; N = N5)
        @test all(isfinite, residuals(fit5, Y5; N = N5, rng = MersenneTwister(4)))
        @test all(isfinite, residuals(fit5, Y5; N = N5, type = :pearson))
        @test all(isfinite, getLV(fit5, Y5; N = N5))

        # Omitting N (assumes N = 1) or exceeding N or negative/fractional throws ArgumentError
        @test_throws ArgumentError predict(fit5, Y5)
        @test_throws ArgumentError fitted(fit5, Y5)
        @test_throws ArgumentError residuals(fit5, Y5; rng = MersenneTwister(4))
        @test_throws ArgumentError getLV(fit5, Y5)

        Y5_over = copy(Y5); Y5_over[1, 2] = 6
        Y5_neg = copy(Y5); Y5_neg[1, 2] = -1
        Y5_frac = copy(Y5f); Y5_frac[1, 2] = 2.5
        for Ybad in (Y5_over, Y5_neg, Y5_frac)
            @test_throws ArgumentError fit_binomial_gllvm(Ybad; K = 1, N = N5)
            @test_throws ArgumentError predict(fit5, Ybad; N = N5)
            @test_throws ArgumentError fitted(fit5, Ybad; N = N5)
            @test_throws ArgumentError residuals(fit5, Ybad; N = N5, rng = MersenneTwister(4))
            @test_throws ArgumentError residuals(fit5, Ybad; N = N5, type = :pearson)
            @test_throws ArgumentError getLV(fit5, Ybad; N = N5)
        end

        # Masked placeholder > N5 or NaN is allowed when masked out
        Y5_masked = copy(Y5f); Y5_masked[2, 3] = 99.0; Y5_masked[4, 10] = NaN
        @test predict(fit5, Y5_masked; N = N5, mask = M) ≈ predict(fit5, Y5; N = N5, mask = M)
        @test fitted(fit5, Y5_masked; N = N5, mask = M) ≈ fitted(fit5, Y5; N = N5, mask = M)
        r5m = residuals(fit5, Y5_masked; N = N5, mask = M, rng = MersenneTwister(5))
        @test isnan.(r5m) == .!M && all(isfinite, r5m[M])
        @test_throws DimensionMismatch predict(fit5, Y5; N = N5[:, 1:end-1])
    end

    @testset "PoissonFit" begin
        fitp = fit_poisson_gllvm(Yp; K = 1, iterations = 80)
        @test fitp isa PoissonFit

        Ypf = Float64.(Yp)
        @test predict(fitp, Ypf) ≈ predict(fitp, Yp)
        @test fitted(fitp, Ypf) ≈ fitted(fitp, Yp)
        @test all(isfinite, residuals(fitp, Yp; rng = MersenneTwister(1)))
        @test all(isfinite, residuals(fitp, Ypf; rng = MersenneTwister(1)))
        @test all(isfinite, residuals(fitp, Yp; type = :pearson))
        @test all(isfinite, getLV(fitp, Ypf))

        Yp_neg = Yp .- 3
        Yp_frac = copy(Ypf); Yp_frac[1, 1] = 1.5
        Yp_nan = copy(Ypf); Yp_nan[1, 2] = NaN
        Yp_inf = copy(Ypf); Yp_inf[2, 1] = Inf
        Yp_huge = copy(Ypf); Yp_huge[1, 1] = 1e20
        for Ybad in (Yp_neg, Yp_frac, Yp_nan, Yp_inf, Yp_huge)
            @test_throws ArgumentError predict(fitp, Ybad)
            @test_throws ArgumentError predict(fitp, Ybad; type = :link)
            @test_throws ArgumentError fitted(fitp, Ybad)
            @test_throws ArgumentError residuals(fitp, Ybad; rng = MersenneTwister(1))
            @test_throws ArgumentError residuals(fitp, Ybad; type = :pearson)
            @test_throws ArgumentError getLV(fitp, Ybad)
        end

        # Masked placeholders (-3, NaN, 2.5) at unobserved cells are allowed
        Yp_mask_int = copy(Yp); Yp_mask_int[2, 3] = -3; Yp_mask_int[4, 10] = -1
        Yp_mask_flt = copy(Ypf); Yp_mask_flt[2, 3] = NaN; Yp_mask_flt[4, 10] = 2.5
        ref_pred = predict(fitp, Yp; mask = M)
        for Yh in (Yp_mask_int, Yp_mask_flt)
            @test_throws ArgumentError predict(fitp, Yh)
            @test predict(fitp, Yh; mask = M) ≈ ref_pred
            @test fitted(fitp, Yh; mask = M) ≈ ref_pred
            @test all(isfinite, getLV(fitp, Yh; mask = M))
            rds = residuals(fitp, Yh; mask = M, rng = MersenneTwister(2))
            rp = residuals(fitp, Yh; type = :pearson, mask = M)
            @test isnan.(rds) == .!M && all(isfinite, rds[M])
            @test isnan.(rp) == .!M && all(isfinite, rp[M])
        end

        # Regression: observed fractional/NaN with a mask at another cell must throw ArgumentError (not InexactError)
        for badval in (2.5, NaN, -1.0)
            Ybadm = copy(Yp_mask_flt)
            Ybadm[1, 1] = badval
            @test err_of(() -> predict(fitp, Ybadm; mask = M)) isa ArgumentError
            @test err_of(() -> fitted(fitp, Ybadm; mask = M)) isa ArgumentError
            @test err_of(() -> residuals(fitp, Ybadm; mask = M, rng = MersenneTwister(1))) isa ArgumentError
            @test err_of(() -> residuals(fitp, Ybadm; type = :pearson, mask = M)) isa ArgumentError
            @test err_of(() -> getLV(fitp, Ybadm; mask = M)) isa ArgumentError
        end
    end

    @testset "NB / NB1 count post-fit twins" begin
        Ypf = Float64.(Yp)
        Yp_neg = Yp .- 3
        Yp_frac = copy(Ypf); Yp_frac[1, 1] = 1.5
        Yp_mask = copy(Ypf); Yp_mask[2, 3] = NaN; Yp_mask[4, 10] = -4.0

        fnb = fit_nb_gllvm(Yp; K = 1, iterations = 80)
        fnb1 = fit_nb1_gllvm(Yp; K = 1, iterations = 80)
        fnbg = fit_nb_gllvm_grouped(Yp; K = 1, group = ones(Int, p), iterations = 80)
        fnb1g = fit_nb1_gllvm_grouped(Yp; K = 1, group = ones(Int, p), iterations = 80)

        for (label, fit) in (("NBFit", fnb), ("NB1Fit", fnb1),
                             ("NBGroupedFit", fnbg), ("NB1GroupedFit", fnb1g))
            @testset "$label" begin
                @test predict(fit, Ypf) ≈ predict(fit, Yp)
                @test fitted(fit, Yp) ≈ predict(fit, Yp)
                @test all(isfinite, residuals(fit, Yp; rng = MersenneTwister(1)))
                @test all(isfinite, residuals(fit, Yp; type = :pearson))
                for Ybad in (Yp_neg, Yp_frac)
                    @test_throws ArgumentError predict(fit, Ybad)
                    @test_throws ArgumentError fitted(fit, Ybad)
                    @test_throws ArgumentError residuals(fit, Ybad; rng = MersenneTwister(1))
                    @test_throws ArgumentError residuals(fit, Ybad; type = :pearson)
                    @test_throws ArgumentError getLV(fit, Ybad)
                end
                @test predict(fit, Yp_mask; mask = M) ≈ predict(fit, Yp; mask = M)
                @test fitted(fit, Yp_mask; mask = M) ≈ fitted(fit, Yp; mask = M)
                rm = residuals(fit, Yp_mask; mask = M, rng = MersenneTwister(2))
                @test isnan.(rm) == .!M && all(isfinite, rm[M])
            end
        end

        fnbgc = fit_nb_gllvm_grouped_cov(Yp; X = X, K = 1, group = ones(Int, p), iterations = 80)
        @test predict(fnbgc, Ypf, X) ≈ predict(fnbgc, Yp, X)
        @test fitted(fnbgc, Yp, X) ≈ predict(fnbgc, Yp, X)
        for Ybad in (Yp_neg, Yp_frac)
            @test_throws ArgumentError predict(fnbgc, Ybad, X)
            @test_throws ArgumentError fitted(fnbgc, Ybad, X)
            @test_throws ArgumentError residuals(fnbgc, Ybad, X; rng = MersenneTwister(1))
            @test_throws ArgumentError getLV(fnbgc, Ybad, X)
        end
        @test predict(fnbgc, Yp_mask, X; mask = M) ≈ predict(fnbgc, Yp, X; mask = M)
        rmc = residuals(fnbgc, Yp_mask, X; mask = M, rng = MersenneTwister(2))
        @test isnan.(rmc) == .!M && all(isfinite, rmc[M])
    end

    @testset "GammaFit, GammaGroupedFit, and GammaGroupedCovFit" begin
        Yg_zero = copy(Yg); Yg_zero[1, 1] = 0.0
        Yg_neg = copy(Yg); Yg_neg[1, 2] = -0.5
        Yg_nan = copy(Yg); Yg_nan[2, 1] = NaN
        Yg_inf = copy(Yg); Yg_inf[2, 2] = Inf
        Yg_ninf = copy(Yg); Yg_ninf[3, 1] = -Inf
        Yg_masked = copy(Yg); Yg_masked[2, 3] = 0.0; Yg_masked[4, 10] = NaN
        Yg_masked_neg = copy(Yg); Yg_masked_neg[2, 3] = -5.0; Yg_masked_neg[4, 10] = -Inf

        fg = fit_gamma_gllvm(Yg; K = 1, iterations = 80)
        fgg = fit_gamma_gllvm_grouped(Yg; K = 1, group = ones(Int, p), iterations = 80)

        for (label, fit) in (("GammaFit", fg), ("GammaGroupedFit", fgg))
            @testset "$label" begin
                @test all(>(0), predict(fit, Yg))
                @test fitted(fit, Yg) ≈ predict(fit, Yg)
                @test all(isfinite, residuals(fit, Yg))
                @test all(isfinite, residuals(fit, Yg; type = :pearson))
                @test all(isfinite, getLV(fit, Yg))

                for Ybad in (Yg_zero, Yg_neg, Yg_nan, Yg_inf, Yg_ninf)
                    @test_throws ArgumentError fit_gamma_gllvm(Ybad; K = 1)
                    @test_throws ArgumentError predict(fit, Ybad)
                    @test_throws ArgumentError predict(fit, Ybad; type = :link)
                    @test_throws ArgumentError fitted(fit, Ybad)
                    @test_throws ArgumentError residuals(fit, Ybad)
                    @test_throws ArgumentError residuals(fit, Ybad; type = :pearson)
                    @test_throws ArgumentError getLV(fit, Ybad)
                end

                # Masked placeholders (0.0, -5.0, NaN, -Inf) at unobserved cells are allowed
                ref_pred = predict(fit, Yg; mask = M)
                for Yh in (Yg_masked, Yg_masked_neg)
                    @test_throws ArgumentError predict(fit, Yh)
                    @test_throws ArgumentError fitted(fit, Yh)
                    @test_throws ArgumentError residuals(fit, Yh)
                    @test predict(fit, Yh; mask = M) ≈ ref_pred
                    @test fitted(fit, Yh; mask = M) ≈ ref_pred
                    @test all(isfinite, getLV(fit, Yh; mask = M))
                    rds = residuals(fit, Yh; mask = M)
                    rp = residuals(fit, Yh; type = :pearson, mask = M)
                    @test isnan.(rds) == .!M && all(isfinite, rds[M])
                    @test isnan.(rp) == .!M && all(isfinite, rp[M])
                    @test rds[M] ≈ residuals(fit, Yg; mask = M)[M]
                    @test rp[M] ≈ residuals(fit, Yg; type = :pearson, mask = M)[M]
                end

                # Missing entries derive the observation mask
                Ygm = Matrix{Union{Missing, Float64}}(Yg); Ygm[2, 3] = missing
                @test all(>(0), predict(fit, Ygm))
                @test all(>(0), fitted(fit, Ygm))
                rgm = residuals(fit, Ygm)
                @test isnan(rgm[2, 3]) && all(isfinite, rgm[GLLVModels.observed_mask(Ygm)])
                @test_throws ArgumentError predict(fit, Ygm; mask = trues(p, n))
            end
        end

        @testset "GammaGroupedCovFit" begin
            fggc = fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1, group = ones(Int, p), iterations = 80)
            @test fggc isa GammaGroupedCovFit
            @test all(>(0), predict(fggc, Yg, X))
            @test fitted(fggc, Yg, X) ≈ predict(fggc, Yg, X)
            @test all(isfinite, getLV(fggc, Yg, X))
            @test_throws ArgumentError predict(fggc, Yg)

            for Ybad in (Yg_zero, Yg_neg, Yg_nan, Yg_inf)
                @test_throws ArgumentError predict(fggc, Ybad, X)
                @test_throws ArgumentError predict(fggc, Ybad, X; type = :link)
                @test_throws ArgumentError fitted(fggc, Ybad, X)
                @test_throws ArgumentError getLV(fggc, Ybad, X)
            end

            ref_pred = predict(fggc, Yg, X; mask = M)
            for Yh in (Yg_masked, Yg_masked_neg)
                @test_throws ArgumentError predict(fggc, Yh, X)
                @test predict(fggc, Yh, X; mask = M) ≈ ref_pred
                @test fitted(fggc, Yh, X; mask = M) ≈ ref_pred
                @test all(isfinite, getLV(fggc, Yh, X; mask = M))
            end
        end
    end

    @testset "GllvmCovFit (Binomial, Poisson, Gamma)" begin
        fc_bin1 = fit_gllvm_cov(Yb; family = Binomial(), X = X, K = 1, iterations = 60)
        fc_bin5 = fit_gllvm_cov(Y5; family = Binomial(), X = X, K = 1, N = N5, iterations = 60)
        fc_pois = fit_gllvm_cov(Yp; family = Poisson(), X = X, K = 1, iterations = 60)
        fc_gam  = fit_gllvm_cov(Yg; family = Gamma(), X = X, K = 1, iterations = 60)

        # Population-level predict(fit, X) without Y still works
        for fit in (fc_bin1, fc_bin5, fc_pois, fc_gam)
            @test size(predict(fit, X)) == (p, n)
            @test all(isfinite, predict(fit, X))
        end

        # Binomial N = 1
        @test all(isfinite, predict(fc_bin1, Yb, X))
        @test fitted(fc_bin1, Yb, X) ≈ predict(fc_bin1, Yb, X)
        @test all(isfinite, residuals(fc_bin1, Yb, X; rng = MersenneTwister(1)))
        Yb_cov_frac = Float64.(Yb); Yb_cov_frac[1, 1] = 0.5
        for Ybad in (Yb .+ 1, Yb .- 1, Yb_cov_frac)
            @test_throws ArgumentError predict(fc_bin1, Ybad, X)
            @test_throws ArgumentError predict(fc_bin1, Ybad; X = X)
            @test_throws ArgumentError fitted(fc_bin1, Ybad, X)
            @test_throws ArgumentError fitted(fc_bin1, Ybad; X = X)
            @test_throws ArgumentError residuals(fc_bin1, Ybad, X; rng = MersenneTwister(1))
            @test_throws ArgumentError residuals(fc_bin1, Ybad; X = X, type = :pearson)
            @test_throws ArgumentError getLV(fc_bin1, Ybad, X)
        end
        Ybh = Float64.(Yb); Ybh[2, 3] = NaN; Ybh[4, 10] = -1.0
        @test predict(fc_bin1, Ybh, X; mask = M) ≈ predict(fc_bin1, Yb, X; mask = M)
        rbm = residuals(fc_bin1, Ybh, X; mask = M, rng = MersenneTwister(1))
        @test isnan.(rbm) == .!M && all(isfinite, rbm[M])

        # Binomial N = 5 (uses stored N5 by default)
        @test all(isfinite, predict(fc_bin5, Y5, X))
        @test all(isfinite, residuals(fc_bin5, Y5, X; rng = MersenneTwister(1)))
        @test_throws ArgumentError predict(fc_bin5, Y5 .+ 6, X)
        @test_throws ArgumentError fitted(fc_bin5, Y5 .- 6, X)
        @test_throws ArgumentError residuals(fc_bin5, Y5 .+ 6, X; rng = MersenneTwister(1))

        # Poisson
        @test all(isfinite, predict(fc_pois, Yp, X))
        @test all(isfinite, residuals(fc_pois, Yp, X; rng = MersenneTwister(1)))
        Yp_cov_frac = Float64.(Yp); Yp_cov_frac[1, 1] = 2.5
        for Ybad in (Yp .- 3, Yp_cov_frac)
            @test_throws ArgumentError predict(fc_pois, Ybad, X)
            @test_throws ArgumentError fitted(fc_pois, Ybad, X)
            @test_throws ArgumentError residuals(fc_pois, Ybad, X; rng = MersenneTwister(1))
            @test_throws ArgumentError residuals(fc_pois, Ybad, X; type = :pearson)
            @test_throws ArgumentError getLV(fc_pois, Ybad, X)
        end
        Yph = Float64.(Yp); Yph[2, 3] = -3.0; Yph[4, 10] = NaN
        @test predict(fc_pois, Yph, X; mask = M) ≈ predict(fc_pois, Yp, X; mask = M)
        rpm = residuals(fc_pois, Yph, X; mask = M, rng = MersenneTwister(1))
        @test isnan.(rpm) == .!M && all(isfinite, rpm[M])

        # Gamma
        @test all(>(0), predict(fc_gam, Yg, X))
        @test all(isfinite, residuals(fc_gam, Yg, X))
        Yg_cov_zero = copy(Yg); Yg_cov_zero[1, 1] = 0.0
        Yg_cov_neg = copy(Yg); Yg_cov_neg[1, 2] = -1.0
        Yg_cov_nan = copy(Yg); Yg_cov_nan[2, 1] = NaN
        for Ybad in (Yg_cov_zero, Yg_cov_neg, Yg_cov_nan)
            @test_throws ArgumentError predict(fc_gam, Ybad, X)
            @test_throws ArgumentError predict(fc_gam, Ybad; X = X)
            @test_throws ArgumentError fitted(fc_gam, Ybad, X)
            @test_throws ArgumentError residuals(fc_gam, Ybad, X)
            @test_throws ArgumentError residuals(fc_gam, Ybad, X; type = :pearson)
            @test_throws ArgumentError getLV(fc_gam, Ybad, X)
        end
        Ygh = copy(Yg); Ygh[2, 3] = 0.0; Ygh[4, 10] = NaN
        @test predict(fc_gam, Ygh, X; mask = M) ≈ predict(fc_gam, Yg, X; mask = M)
        rgm = residuals(fc_gam, Ygh, X; mask = M)
        rgmp = residuals(fc_gam, Ygh, X; type = :pearson, mask = M)
        @test isnan.(rgm) == .!M && all(isfinite, rgm[M])
        @test isnan.(rgmp) == .!M && all(isfinite, rgmp[M])
    end
end
