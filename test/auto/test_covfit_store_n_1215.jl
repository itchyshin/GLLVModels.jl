using Test, Random, GLLVModels
using Distributions: Binomial, Poisson

# Q-F24-1: GllvmCovFit stores the Binomial trial counts; simulate / getLV / predict /
# fitted default to them. On main, simulate(fit, X) after an N = 5 fit drew 0:1.
@testset "GllvmCovFit stores Binomial N (1215)" begin
    rng = MersenneTwister(1215)
    p, n, q = 5, 60, 1
    X = randn(rng, p, n, q)
    N = fill(5, p, n)
    η = [-0.3 + 0.5 * X[t, s, 1] for t in 1:p, s in 1:n]
    Y = [rand(rng, Binomial(5, 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
    fit = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, N = N)

    @test fit.N == N
    sim = simulate(fit, X; rng = MersenneTwister(7))
    @test maximum(sim) > 1
    @test all(0 .<= sim .<= 5)
    @test sim == simulate(fit, X; N = N, rng = MersenneTwister(7))

    N2 = fill(2, p, n)
    sim2 = simulate(fit, X; N = N2, rng = MersenneTwister(7))
    @test all(0 .<= sim2 .<= 2)
    @test maximum(sim2) == 2

    # a different site count with stored multi-trial N needs an explicit N
    X3 = randn(rng, p, n + 3, q)
    @test_throws ArgumentError simulate(fit, X3)
    @test size(simulate(fit, X3; N = fill(5, p, n + 3))) == (p, n + 3)

    # getLV / predict / fitted default to the stored N, explicit N wins
    @test getLV(fit, Y, X) == getLV(fit, Y, X; N = N)
    @test getLV(fit, Y, X) != getLV(fit, Y, X; N = fill(1, p, n))
    @test predict(fit, Y, X) == predict(fit, Y, X; N = N)
    @test fitted(fit, Y, X) == fitted(fit, Y, X; N = N)

    # old 12-argument constructor: no stored N, Bernoulli default as before
    old = GllvmCovFit(fit.family, fit.β, fit.γ, fit.γ_fixed, fit.Λ, fit.dispersion,
                      fit.link, fit.loglik, fit.converged, fit.iterations,
                      fit.prior_metadata, fit.convergence)
    @test old.N === nothing
    @test maximum(simulate(old, X; rng = MersenneTwister(7))) <= 1

    # N = 1 Binomial fit and a Poisson fit store no multi-trial matrix and keep working
    Yb = min.(Y, 1)
    fit1 = fit_gllvm_cov(Yb; family = Binomial(), X = X, K = 1)
    @test all(==(1), fit1.N)
    @test maximum(simulate(fit1, randn(rng, p, n + 2, q); rng = MersenneTwister(3))) <= 1
    fitp = fit_gllvm_cov(Y; family = Poisson(), X = X, K = 1)
    @test fitp.N === nothing
    @test size(simulate(fitp, X; rng = MersenneTwister(3))) == (p, n)
end
