using Test, GLLVModels, Random, Distributions, LinearAlgebra

const G1149 = GLLVModels

_i1149_ok_mat(R, p, n) = R isa AbstractMatrix && size(R) == (p, n) && all(isfinite, R)

@testset "issue 1149 remaining post-fit generics" begin
    Random.seed!(1149)
    p, n = 4, 20
    Yi = rand(0:4, p, n)
    Yb = clamp.(rand(p, n), 0.05, 0.95)
    Yg = rand(p, n) .+ 0.25
    Yn = randn(p, n)
    Yo = rand(1:3, p, n)
    Ybb = rand(0:3, p, n)
    Nbin = fill(3, p, n)
    group = collect(1:p)
    X = randn(p, n, 1)

    @testset "already-landed IC methods still work" begin
        fo = fit_ordered_beta_gllvm(Yb; K = 1)
        fq = fit_quadratic_gllvm(Yi; K = 1)
        fm = fit_mixed_gllvm(Yi; families = [G1149.Poisson() for _ in 1:p], K = 1)
        for (f, Y) in ((fo, Yb), (fq, Yi), (fm, Yi))
            ll = G1149.StatsAPI.loglikelihood(f)
            @test ll == f.loglik
            @test isfinite(G1149.StatsAPI.aic(f))
            @test isfinite(G1149.StatsAPI.bic(f, n))
            @test G1149.StatsAPI.nobs(f, Y) == p * n
            @test G1149.StatsAPI.dof(f) >= 1
        end
        @test _i1149_ok_mat(residuals(fo, Yb), p, n)
        @test _i1149_ok_mat(residuals(fm, Yi), p, n)
    end

    @testset "QuadraticFit remaining generics" begin
        fq = fit_quadratic_gllvm(Yi; K = 1)
        @test G1149.StatsAPI.coef(fq) == fq.β
        @test G1149.StatsAPI.deviance(fq) ≈ -2 * fq.loglik
        R = residuals(fq, Yi; rng = MersenneTwister(1))
        @test _i1149_ok_mat(R, p, n)
        Rp = residuals(fq, Yi; type = :pearson)
        μ = predict(fq, Yi; type = :response)
        @test Rp ≈ (Yi .- μ) ./ sqrt.(μ)
        se = G1149.StatsAPI.stderror(fq, Yi)
        @test length(se) == G1149.StatsAPI.dof(fq)
        ct = G1149.StatsAPI.coeftable(fq, Yi)
        @test length(ct.term) == length(se)
        @test_throws ArgumentError residuals(fq, Yi; type = :foo)
    end

    @testset "MixedFamilyFit remaining generics" begin
        fm = fit_mixed_gllvm(Yi; families = [G1149.Poisson() for _ in 1:p], K = 1)
        @test G1149.StatsAPI.coef(fm) == fm.β
        @test G1149.StatsAPI.deviance(fm) ≈ -2 * fm.loglik
        @test fitted(fm, Yi) ≈ predict(fm, Yi; type = :response)
        se = G1149.StatsAPI.stderror(fm, Yi)
        @test length(se) == G1149.StatsAPI.dof(fm)
        @test all(s -> isfinite(s) || isnan(s), se)
        ct = G1149.StatsAPI.coeftable(fm, Yi)
        @test length(ct.estimate) == length(se)
        ci = confint(fm, Yi)
        @test length(ci.se) == G1149.StatsAPI.dof(fm)
        V = G1149.StatsAPI.vcov(fm, Yi)
        @test size(V) == (G1149.StatsAPI.dof(fm), G1149.StatsAPI.dof(fm))
        @test length(coef_table(fm, Yi).term) == G1149.StatsAPI.dof(fm)
    end

    @testset "residuals still missing on main for these types" begin
        fcmp = fit_compoisson_gllvm(Yi; K = 1)
        R = residuals(fcmp, Yi; rng = MersenneTwister(2))
        @test _i1149_ok_mat(R, p, n)
        Rp = residuals(fcmp, Yi; type = :pearson)
        @test _i1149_ok_mat(Rp, p, n)
        se = G1149.StatsAPI.stderror(fcmp, Yi)
        @test length(se) == G1149.StatsAPI.dof(fcmp)

        # Ledermann: (p-K)^2 >= p+K for p=4, K=1
        fgp = fit_gaussian_pervar_gllvm(Yn; K = 1)
        Rg = residuals(fgp, Yn)
        μ = predict(fgp, Yn; type = :response)
        φ = sqrt.(fgp.φ²)
        @test Rg ≈ (Yn .- μ) ./ φ
        @test residuals(fgp, Yn; type = :pearson) ≈ Rg
        Ymiss = Matrix{Union{Missing, Float64}}(Yn)
        Ymiss[1, 1] = missing
        Rm = residuals(fgp, Ymiss)
        @test isnan(Rm[1, 1])
        @test isfinite(Rm[2, 1])
        se_g = G1149.StatsAPI.stderror(fgp, Yn)
        @test length(se_g) == length(fgp.β) + G1149.rr_theta_len(p, 1) + p

        fq = fit_quadratic_gllvm(Yi; K = 1)
        @test _i1149_ok_mat(residuals(fq, Yi; type = :pearson), p, n)
    end

    @testset "covariate-grouped residuals need X, then match (Y, X)" begin
        fnb = fit_nb_gllvm_grouped_cov(Yi; X = X, K = 1, group = group)
        @test_throws ArgumentError residuals(fnb, Yi)
        @test _i1149_ok_mat(residuals(fnb, Yi, X; rng = MersenneTwister(3)), p, n)
        @test residuals(fnb, Yi; X = X, type = :pearson) ≈
              residuals(fnb, Yi, X; type = :pearson)

        fb = fit_beta_gllvm_grouped_cov(Yb; X = X, K = 1, group = group)
        @test_throws ArgumentError residuals(fb, Yb)
        Rb = residuals(fb, Yb, X)
        @test _i1149_ok_mat(Rb, p, n)
        μb = predict(fb, Yb, X; type = :response)
        φv = fb.φ[fb.group]
        @test residuals(fb, Yb, X; type = :pearson) ≈
              (Yb .- μb) ./ sqrt.(μb .* (1 .- μb) ./ (1 .+ φv))

        fg = fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1, group = group)
        @test_throws ArgumentError residuals(fg, Yg)
        @test _i1149_ok_mat(residuals(fg, Yg, X), p, n)

        fo = fit_ordinal_gllvm_pertrait_cov(Yo; X = X, K = 1)
        @test_throws ArgumentError residuals(fo, Yo)
        @test _i1149_ok_mat(residuals(fo, Yo, X; rng = MersenneTwister(4)), p, n)
        @test_throws ArgumentError residuals(fo, Yo, X; type = :pearson)

        fz = fit_zip_gllvm_cov(Yi; X = X, K = 1)
        @test_throws ArgumentError residuals(fz, Yi)
        @test _i1149_ok_mat(residuals(fz, Yi, X; rng = MersenneTwister(5)), p, n)
    end

    @testset "item 3 Wald tables" begin
        fcp = fit_censored_poisson_gllvm(Yi; K = 1)
        @test length(G1149.StatsAPI.stderror(fcp, Yi)) >= 1
        @test length(G1149.StatsAPI.coeftable(fcp, Yi).term) >= 1

        fsc = fit_gllvm_speciescov(Yi; family = Poisson(), X = X, K = 1)
        @test_throws ArgumentError G1149.StatsAPI.stderror(fsc, Yi)
        se = G1149.StatsAPI.stderror(fsc, Yi, X)
        @test length(se) >= 1
        ct = G1149.StatsAPI.coeftable(fsc, Yi; X = X)
        @test length(ct.term) == length(se)
    end

    @testset "already implemented residual types still return a matrix" begin
        fnb1 = fit_nb1_gllvm_grouped(Yi; K = 1, group = group)
        @test size(residuals(fnb1, Yi)) == (p, n)
        @test size(residuals(fit_studentt_gllvm(Yn; K = 1), Yn)) == (p, n)
        @test size(residuals(fit_beta_binomial_gllvm(Ybb; K = 1, N = Nbin), Ybb; N = Nbin)) == (p, n)
        @test size(residuals(fit_roweffect_gllvm(Yi; family = Poisson(), K = 1), Yi)) == (p, n)
        @test size(residuals(fit_row_random_gllvm(Yi; family = Poisson(), K = 1), Yi)) == (p, n)
    end
end
