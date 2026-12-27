using GLLVModels, Test, Random
import Distributions

# An unknown `hessian` symbol (a typo) reached the per-site kernel, whose ArgumentError the
# fitters' objective `try`/`catch` turned into the failure sentinel on every evaluation. The
# call then returned the warm start with `loglik = -Inf`, `converged = false` and no message.
# `fit_tweedie_gllvm_grouped` already refused it; the other eight grouped fitters now do too.
@testset "grouped-dispersion fitters refuse an unknown hessian symbol" begin
    rng = MersenneTwister(20261214)
    p, n = 3, 20
    η = 1.0 .+ 0.3 .* randn(rng, p, n)
    Yc = [rand(rng, Distributions.Poisson(exp(η[t, i]))) for t in 1:p, i in 1:n]
    Yg = [rand(rng, Distributions.Gamma(3.0, exp(η[t, i]) / 3.0)) for t in 1:p, i in 1:n]
    Yb = [clamp(rand(rng, Distributions.Beta(4.0, 6.0)), 1e-3, 1 - 1e-3) for t in 1:p, i in 1:n]
    X = randn(rng, p, n, 1)
    g = collect(1:p)
    nox = (("fit_nb_gllvm_grouped", fit_nb_gllvm_grouped, Yc),
           ("fit_beta_gllvm_grouped", fit_beta_gllvm_grouped, Yb),
           ("fit_gamma_gllvm_grouped", fit_gamma_gllvm_grouped, Yg),
           ("fit_nb1_gllvm_grouped", GLLVModels.fit_nb1_gllvm_grouped, Yc),
           ("fit_tweedie_gllvm_grouped", GLLVModels.fit_tweedie_gllvm_grouped, Yg))
    cov = (("fit_nb_gllvm_grouped_cov", fit_nb_gllvm_grouped_cov, Yc),
           ("fit_beta_gllvm_grouped_cov", fit_beta_gllvm_grouped_cov, Yb),
           ("fit_gamma_gllvm_grouped_cov", fit_gamma_gllvm_grouped_cov, Yg),
           ("fit_nb1_gllvm_grouped_cov", GLLVModels.fit_nb1_gllvm_grouped_cov, Yc))
    for (name, fitter, Y) in nox
        @testset "$name" begin
            err = try
                fitter(Y; K = 1, group = g, hessian = :obsrved, iterations = 3)
            catch e
                e
            end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin("$name: hessian must be :fisher or :observed; got :obsrved", err.msg)
        end
    end
    for (name, fitter, Y) in cov
        @testset "$name" begin
            err = try
                fitter(Y; X = X, K = 1, group = g, hessian = :obsrved, iterations = 3)
            catch e
                e
            end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin("$name: hessian must be :fisher or :observed; got :obsrved", err.msg)
        end
    end
    # The two valid symbols still fit, and with n_init > 1 the refusal is not swallowed.
    @test isfinite(fit_nb_gllvm_grouped(Yc; K = 1, group = g, hessian = :fisher, iterations = 5).loglik)
    @test isfinite(fit_gamma_gllvm_grouped(Yg; K = 1, group = g, hessian = :observed, iterations = 5).loglik)
    @test_throws ArgumentError fit_nb_gllvm_grouped(Yc; K = 1, group = g, hessian = :obsrved, n_init = 2)
end
