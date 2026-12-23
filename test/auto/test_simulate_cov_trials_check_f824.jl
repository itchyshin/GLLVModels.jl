# `simulate(fit::GllvmCovFit, X; N)` indexed the trial-count matrix `N` under `@inbounds`
# with no check of its shape or values. With bounds checking off (the default outside the
# test suite) an `N` with too few rows was read past its end: the call returned draws made
# with whatever integers lay in memory (values in the billions for trial counts of 3 to 9)
# and no error. Other wrong shapes ended in a `DomainError` quoting a garbage number, a
# non-integer `N` in an `InexactError`, and an `N` with too many columns was accepted.
# The trial counts are now checked up front, as the AGHQ binomial simulator already does.
using Test, GLLVModels, Random, Distributions

@testset "simulate(GllvmCovFit, X): trial counts N are checked (f8-24)" begin
    p, n, K = 4, 80, 1
    r = MersenneTwister(3)
    lgs(x) = 1 / (1 + exp(-x))
    Λ0 = [0.6, -0.4, 0.5, 0.3]; z = randn(r, n); β = [-0.2, 0.2, -0.5, 0.0]
    N0 = rand(r, 3:9, p, n); X = randn(r, p, n, 1)
    Y = [rand(r, Binomial(N0[t, s], lgs(β[t] + 0.5 * X[t, s, 1] + Λ0[t] * z[s]))) for t in 1:p, s in 1:n]
    fit = fit_gllvm_cov(Y; family = Binomial(), X = X, K = K, N = N0)

    # Valid input: draws lie in 0:N, an integer-valued Float64 N gives the same draws, and
    # the default (no N) is the trial counts stored on the fit (N0 here).
    Ys = simulate(fit, X; N = N0, rng = MersenneTwister(1))
    @test size(Ys) == (p, n)
    @test all(0 .<= Ys .<= N0)
    @test maximum(Ys) > 1
    @test simulate(fit, X; N = float.(N0), rng = MersenneTwister(1)) == Ys
    @test simulate(fit, X; rng = MersenneTwister(1)) == Ys
    @test all(iszero, simulate(fit, X; N = zeros(Int, p, n), rng = MersenneTwister(1)))

    # Wrong shapes are refused before anything is drawn (DimensionMismatch, as for the other
    # simulators; refs #1965, #1367).
    for Nbad in (N0[:, 1:(n - 1)], N0[1:(p - 1), :], N0[:, 1:1], permutedims(N0), hcat(N0, N0))
        @test_throws DimensionMismatch simulate(fit, X; N = Nbad, rng = MersenneTwister(1))
    end
    # The full training N with only the first 10 sites of X is refused, not silently cut.
    @test_throws DimensionMismatch simulate(fit, X[:, 1:10, :]; N = N0)
    @test size(simulate(fit, X[:, 1:10, :]; N = N0[:, 1:10])) == (p, 10)
    # Values that are not trial counts are refused with the same error type.
    for Nbad in (fill(2.5, p, n), fill(-1, p, n), fill(NaN, p, n), fill(Inf, p, n),
                 Matrix{Union{Missing, Int}}(fill(missing, p, n)))
        @test_throws ArgumentError simulate(fit, X; N = Nbad, rng = MersenneTwister(1))
    end
    err = try simulate(fit, X; N = N0[1:(p - 1), :]); nothing catch e; e end
    @test err isa DimensionMismatch && occursin("N", err.msg) && occursin("$(p)×$(n)", err.msg)

    # A family without trials does not use the values of a p×n N.
    Yp = rand.(r, Poisson.(exp.(0.5 .+ 0.3 .* X[:, :, 1])))
    fp = fit_gllvm_cov(Yp; family = Poisson(), X = X, K = K)
    @test simulate(fp, X; N = fill(2.5, p, n), rng = MersenneTwister(1)) ==
          simulate(fp, X; rng = MersenneTwister(1))
    @test_throws DimensionMismatch simulate(fp, X; N = fill(1, 1, 1))
end
