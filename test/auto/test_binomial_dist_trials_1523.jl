# Issue #1523: Distributions.Binomial(n) family marker with n > 1 propagates N = fill(n, size(Y))
# when N is omitted, raises ArgumentError on conflicting explicit N, and leaves Binomial()
# (ntrials == 1) and explicit N behavior unchanged.
using Test, Random, LinearAlgebra, GLLVModels, Distributions, StatsModels

@testset "Binomial(n) family marker trial counts (#1523)" begin
    rng = MersenneTwister(1523)
    p, n = 4, 40
    x = randn(rng, n)
    site = (x = x,)
    β = [-0.4, 0.0, 0.3, -0.2]
    Λ = [0.6, -0.5, 0.4, 0.7]
    z = randn(rng, n)
    η = [β[t] + 0.5 * x[s] + Λ[t] * z[s] for t in 1:p, s in 1:n]
    Y = [rand(rng, Binomial(10, 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
    Yb = [rand(rng, Binomial(1, 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
    @test maximum(Y) > 1

    N10 = fill(10, p, n)
    N5 = fill(5, p, n)
    Nmix = copy(N10)
    Nmix[2, 3] = 9
    X3 = Array{Float64, 3}(undef, p, n, 1)
    for s in 1:n, t in 1:p
        X3[t, s, 1] = x[s]
    end

    @testset "fit_gllvm propagates ntrials > 1" begin
        f_b10 = fit_gllvm(Y; family = Binomial(10), K = 1)
        f_exp = fit_gllvm(Y; family = Binomial(), K = 1, N = N10)
        @test f_b10 isa BinomialFit
        @test isfinite(f_b10.loglik)
        @test f_b10.loglik == f_exp.loglik
        @test f_b10.β == f_exp.β
        @test f_b10.Λ == f_exp.Λ
        @test f_b10.converged == f_exp.converged
        @test f_b10.iterations == f_exp.iterations

        f_b10_match = fit_gllvm(Y; family = Binomial(10), K = 1, N = N10)
        @test f_b10_match.loglik == f_exp.loglik
        f_b10_p = fit_gllvm(Y; family = Binomial(10, 0.3), K = 1)
        @test f_b10_p.loglik == f_exp.loglik
        f_b10_none = fit_gllvm(Y; family = Binomial(10), K = 1, N = nothing)
        @test f_b10_none.loglik == f_exp.loglik

        # K omitted routes through select_lv with resolved N (multi-trial, no binary ridge)
        f_auto = fit_gllvm(Y; family = Binomial(10), Kmax = 1)
        f_auto_exp = fit_gllvm(Y; family = Binomial(), Kmax = 1, N = N10)
        @test f_auto.loglik == f_auto_exp.loglik
        @test f_auto.β == f_auto_exp.β
        @test f_auto.Λ == f_auto_exp.Λ
    end

    @testset "gllvm and fit_gllvm_cov propagate ntrials > 1" begin
        f0_b10 = gllvm(@formula(y ~ 1), Y, site; family = Binomial(10), K = 1)
        f0_exp = gllvm(@formula(y ~ 1), Y, site; family = Binomial(), K = 1, N = N10)
        @test f0_b10 isa BinomialFit
        @test f0_b10.loglik == f0_exp.loglik
        @test f0_b10.β == f0_exp.β
        @test f0_b10.Λ == f0_exp.Λ

        fc_b10 = gllvm(@formula(y ~ 1 + x), Y, site; family = Binomial(10), K = 1)
        fc_exp = gllvm(@formula(y ~ 1 + x), Y, site; family = Binomial(), K = 1, N = N10)
        @test fc_b10 isa GllvmCovFit
        @test fc_b10.N == N10
        @test fc_b10.loglik == fc_exp.loglik
        @test fc_b10.β == fc_exp.β
        @test fc_b10.γ == fc_exp.γ
        @test fc_b10.Λ == fc_exp.Λ

        fmat_b10 = fit_gllvm_cov(Y; family = Binomial(10), X = X3, K = 1)
        fmat_exp = fit_gllvm_cov(Y; family = Binomial(), X = X3, K = 1, N = N10)
        @test fmat_b10.N == N10
        @test fmat_b10.loglik == fmat_exp.loglik
        @test fmat_b10.γ == fmat_exp.γ

        long_data = (
            y = [Y[t, s] for s in 1:n for t in 1:p],
            species = [t for s in 1:n for t in 1:p],
            site = [s for s in 1:n for t in 1:p],
            x = [x[s] for s in 1:n for t in 1:p],
        )
        fl_b10 = gllvm(@formula(y ~ 1 + x), long_data; family = Binomial(10), K = 1)
        @test fl_b10 isa GllvmCovFit
        @test fl_b10.N == N10
        @test fl_b10.loglik == fc_b10.loglik
    end

    @testset "conflicting or invalid explicit N raises ArgumentError" begin
        err = try
            fit_gllvm(Y; family = Binomial(10), K = 1, N = N5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Binomial(10)", err.msg)
        @test occursin("conflicts", err.msg)

        @test_throws ArgumentError fit_gllvm(Y; family = Binomial(10), K = 1, N = Nmix)
        @test_throws ArgumentError fit_gllvm(Y; family = Binomial(10), K = 1, N = 10)
        @test_throws ArgumentError gllvm(@formula(y ~ 1), Y, site; family = Binomial(10), K = 1, N = N5)
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + x), Y, site; family = Binomial(10), K = 1, N = N5)
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + x), Y, site; family = Binomial(10), K = 1, N = 10)
        @test_throws ArgumentError fit_gllvm_cov(Y; family = Binomial(10), X = X3, K = 1, N = N5)
        @test_throws DimensionMismatch fit_gllvm(Y; family = Binomial(10), K = 1, N = fill(5, 2, 2))
    end

    @testset "Binomial() and Binomial(1) stay unchanged" begin
        fb_def = fit_gllvm(Yb; family = Binomial(), K = 1)
        fb_one = fit_gllvm(Yb; family = Binomial(), K = 1, N = fill(1, p, n))
        @test fb_def.loglik == fb_one.loglik
        @test fb_def.β == fb_one.β
        @test fb_def.Λ == fb_one.Λ
        @test_throws ArgumentError fit_gllvm(Y; family = Binomial(), K = 1)

        f_b1_exp = fit_gllvm(Y; family = Binomial(1), K = 1, N = N10)
        f_exp = fit_gllvm(Y; family = Binomial(), K = 1, N = N10)
        @test f_b1_exp.loglik == f_exp.loglik

        fc_def = gllvm(@formula(y ~ 1 + x), Yb, site; family = Binomial(), K = 1)
        @test fc_def.N == fill(1, p, n)
        fc_exp = gllvm(@formula(y ~ 1 + x), Y, site; family = Binomial(), K = 1, N = N10)
        @test fc_exp.N == N10
    end

    @testset "structured rank selection propagates ntrials > 1" begin
        Y_sr = [2 3 4 2 4 2; 4 2 6 1 3 5; 2 1 5 3 1 2]
        N_sr = fill(10, size(Y_sr))
        K_sr = [0.6^abs(i - j) for i in 1:6, j in 1:6]
        sources_sr = [SourceCovariance(K_sr; groups = 1:6, name = :phy, mode = :indep)]
        s_b10 = select_lv(Y_sr, sources_sr; family = Binomial(10), ranks = (phy = [1],), criterion = :bic)
        s_exp = select_lv(Y_sr, sources_sr; family = Binomial(), N = N_sr, ranks = (phy = [1],), criterion = :bic)
        @test s_b10.attempts[1].status == s_exp.attempts[1].status
        @test isequal(s_b10.attempts[1].loglik, s_exp.attempts[1].loglik)
        @test_throws ArgumentError select_lv(Y_sr, sources_sr; family = Binomial(10),
                                             N = fill(5, size(Y_sr)), ranks = (phy = [1],), criterion = :bic)
    end

    @testset "helper edge cases" begin
        @test GLLVModels._resolve_binomial_family_trials(Binomial(), Y, nothing) === nothing
        @test GLLVModels._resolve_binomial_family_trials(Binomial(1), Y, N5) === N5
        @test GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, nothing) == N10
        @test GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, N10) === N10
        @test GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, Float64.(N10)) == Float64.(N10)
        @test GLLVModels._resolve_binomial_family_trials(Poisson(), Y, nothing) === nothing
        @test GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, fill(5, 2, 2)) == fill(5, 2, 2)

        N_nan = Float64.(N10)
        N_nan[1, 1] = NaN
        @test_throws ArgumentError GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, N_nan)

        N_miss = Matrix{Union{Missing, Int}}(N10)
        N_miss[1, 1] = missing
        @test_throws ArgumentError GLLVModels._resolve_binomial_family_trials(Binomial(10), Y, N_miss)
    end
end
