# fit_gllvm_cov never checked the shape of the Binomial trial matrix `N`.
# With p = 4 traits and n = 60 sites, on main: an N of (p, n + 3) was accepted and its
# extra columns ignored; an N of (p + 2, n) was read by its first p rows; an N of
# (p - 1, n) was a raw BoundsError. Any of these means the trial counts do not line up
# with the responses, so the fit now refuses them with a DimensionMismatch that names
# both shapes (what fit_mixed_gllvm already does).
using Test, Random
using GLLVModels
using Distributions: Binomial, Poisson

@testset "fit_gllvm_cov: N must have the shape of Y (f8-12)" begin
    rng = MersenneTwister(20261214)
    p, n = 4, 60
    x = randn(rng, n)
    X = zeros(p, n, 1)
    for t in 1:p
        X[t, :, 1] .= x
    end
    Y = rand(rng, 0:5, p, n)
    for sz in ((p, n + 3), (p + 2, n), (p - 1, n), (n, p), (p, n - 1))
        N = fill(5, sz...)
        err = try
            fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, N = N)
            nothing
        catch e
            e
        end
        @test err isa DimensionMismatch
        err isa DimensionMismatch && @test occursin("N must be (p, n) = ($p, $n)", err.msg)
        err isa DimensionMismatch && @test occursin(string(sz), err.msg)
    end
    # A wrong-shape N is refused for every family, not only Binomial.
    @test_throws DimensionMismatch fit_gllvm_cov(Y; family = Poisson(), X = X, K = 1,
                                                 N = fill(1, p, n + 1))
    # The right shape still fits, and N = nothing still means one trial.
    f5 = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, N = fill(5, p, n))
    @test isfinite(f5.loglik)
    Y1 = Int.(Y .> 2)
    f1 = fit_gllvm_cov(Y1; family = Binomial(), X = X, K = 1)
    f1b = fit_gllvm_cov(Y1; family = Binomial(), X = X, K = 1, N = fill(1, p, n))
    @test f1.loglik == f1b.loglik
end
