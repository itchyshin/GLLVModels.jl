# A weighted Poisson fit could not be displayed: `summary(fit)` and the REPL `show` both call
# `aic(fit)`, which throws for a fit with observation weights (the log-likelihood is undefined
# there), so printing the fit at the REPL, or `display(fit)`, raised an ArgumentError.
using Test
using GLLVModels
using Distributions: Poisson
using Random

@testset "a weighted Poisson fit can be displayed" begin
    rng = Xoshiro(5)
    p, n, K = 4, 30, 1
    lam = [0.6, -0.4, 0.5, 0.3]; mu = [0.8, 0.4, 0.6, 1.0]
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(mu[t] + lam[t] * z[s]))) for t in 1:p, s in 1:n]
    W = 0.5 .+ rand(Xoshiro(3), p, n)
    fw = fit_gllvm(Y; family = Poisson(), K = K, weights = W)
    f0 = fit_gllvm(Y; family = Poisson(), K = K)

    # likelihood-based summaries stay refused on the weighted fit
    @test_throws ArgumentError aic(fw)
    @test_throws ArgumentError loglikelihood(fw)

    plain = sprint(show, MIME"text/plain"(), fw)
    @test occursin("Poisson GLLVM fit", plain)
    @test occursin("weighted objective = ", plain)
    @test occursin(string(round(fw.loglik; sigdigits = 7)), plain)
    @test !occursin("AIC = ", plain)
    @test occursin("converged = true", plain)
    s = summary(fw)
    @test occursin("Poisson GLLVM fit (p=4, K=1, weighted objective=", s)
    @test occursin(string(round(fw.loglik; sigdigits = 5)), s)
    @test !occursin("AIC=", s)
    @test sprint(show, fw) isa String
    @test sprint(show, MIME"text/plain"(), [fw]) isa String      # inside a container

    # the unweighted display is unchanged
    plain0 = sprint(show, MIME"text/plain"(), f0)
    @test occursin("logLik = $(round(f0.loglik; sigdigits = 7)), AIC = $(round(aic(f0); sigdigits = 7))", plain0)
    @test !occursin("weighted", plain0)
    @test endswith(summary(f0), "Poisson GLLVM fit (p=4, K=1, logLik=$(round(f0.loglik; sigdigits=5)), AIC=$(round(aic(f0); sigdigits=5)))")
end
