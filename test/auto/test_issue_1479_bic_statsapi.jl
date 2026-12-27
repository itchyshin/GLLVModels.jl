# refs #1479: Laplace scalar-μ fits support fit-only bic(fit), matching aic(fit).
# nobs(fit) uses the package p·n cell-count convention, so bic(fit) == bic(fit, Y)
# on complete data. bic(fit, n) and bic(fit, Y) stay unchanged.

using Test, Random, Distributions
using GLLVModels
using GLLVModels: StatsAPI

_i1479_n_sites(Y) = size(Y, 2)
_i1479_pn(Y) = length(Y)

function _i1479_check_fit_only_ic(fit, Y)
    pn = _i1479_pn(Y)
    @test StatsAPI.nobs(fit) == pn
    @test StatsAPI.nobs(fit, Y) == pn
    @test isfinite(StatsAPI.aic(fit))
    @test isfinite(StatsAPI.bic(fit))
    @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, pn)
    @test StatsAPI.bic(fit) ≈ StatsAPI.bic(fit, Y)
    @test StatsAPI.bic(fit) ≈ StatsAPI.dof(fit) * log(pn) - 2 * StatsAPI.loglikelihood(fit)
    # The two-argument forms stay available and keep their previous meaning.
    @test StatsAPI.bic(fit, _i1479_n_sites(Y)) ≈
          StatsAPI.dof(fit) * log(_i1479_n_sites(Y)) - 2 * StatsAPI.loglikelihood(fit)
    return nothing
end

@testset "issue 1479: fit-only bic on Laplace scalar-μ families" begin
    Random.seed!(42)
    p, n, K = 4, 30, 1
    Y_pois = rand(Poisson(2), p, n)
    fit_pois = fit_poisson_gllvm(Y_pois; K = K, iterations = 100)

    @testset "PoissonFit issue repro" begin
        @test isfinite(aic(fit_pois))
        @test isfinite(bic(fit_pois))
        _i1479_check_fit_only_ic(fit_pois, Y_pois)
        @test fit_pois.n_sites == n
    end

    Y_bin = rand(0:1, p, n)
    Y_gam = rand(Gamma(2.0, 1.0), p, n)
    Y_bet = clamp.(rand(p, n), 0.05, 0.95)
    Y_exp = rand(Exponential(1.0), p, n)
    Y_stu = randn(p, n)
    Y_nb1 = rand(0:6, p, n)
    Y_ord = rand(1:3, p, n)
    Y_twe = [rand() < 0.3 ? 0.0 : rand(Gamma(2.0, 1.0)) for _ in 1:p, _ in 1:n]
    Y_ln = exp.(0.2 .* randn(p, n))

    families = (
        binomial = fit_binomial_gllvm(Y_bin; K = K, iterations = 80),
        nb = fit_nb_gllvm(Y_pois; K = K, iterations = 80),
        nb1 = fit_nb1_gllvm(Y_nb1; K = K, iterations = 80),
        gamma = fit_gamma_gllvm(Y_gam; K = K, iterations = 80),
        beta = fit_beta_gllvm(Y_bet; K = K, iterations = 80),
        exponential = fit_exponential_gllvm(Y_exp; K = K, iterations = 80),
        studentt = fit_studentt_gllvm(Y_stu; K = K, iterations = 80),
        ordinal = fit_ordinal_gllvm(Y_ord; K = K, iterations = 80),
        tweedie = fit_tweedie_gllvm(Y_twe; K = K, iterations = 80),
        lognormal = fit_lognormal_gllvm(Y_ln; K = K),
    )
    responses = (
        binomial = Y_bin, nb = Y_pois, nb1 = Y_nb1, gamma = Y_gam, beta = Y_bet,
        exponential = Y_exp, studentt = Y_stu, ordinal = Y_ord, tweedie = Y_twe,
        lognormal = Y_ln,
    )
    for name in keys(families)
        @testset "$name" begin
            _i1479_check_fit_only_ic(families[name], responses[name])
        end
    end

    @testset "Gaussian GllvmFit fit-only bic uses stored nobs" begin
        Yg = randn(p, n)
        fitg = fit_gaussian_gllvm(Yg; K = K)
        @test nobs(fitg) == p * n
        @test bic(fitg) ≈ bic(fitg, nobs(fitg))
        @test bic(fitg) ≈ bic(fitg, Yg)
    end

    @testset "GllvmCovFit still asks for Y or n" begin
        X = zeros(p, n, 1)
        x = randn(n)
        @inbounds for t in 1:p, s in 1:n
            X[t, s, 1] = x[s]
        end
        fitc = fit_gllvm_cov(Y_pois; family = Poisson(), X = X, K = K, iterations = 30)
        err = try
            bic(fitc)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("use bic(fit, Y), or bic(fit, n)", err.msg)
    end

    @testset "hand-built PoissonFit without n_sites still asks for n or Y" begin
        dummy = PoissonFit(fit_pois.β, fit_pois.Λ, fit_pois.link, fit_pois.loglik,
                           fit_pois.converged, fit_pois.iterations)
        err_nobs = try
            nobs(dummy)
            nothing
        catch e
            e
        end
        @test err_nobs isa ArgumentError
        err_bic = try
            bic(dummy)
            nothing
        catch e
            e
        end
        @test err_bic isa ArgumentError
        @test occursin("supply n or Y, as bic(fit, n) or bic(fit, Y)", err_bic.msg)
        @test isfinite(bic(dummy, n))
    end
end
