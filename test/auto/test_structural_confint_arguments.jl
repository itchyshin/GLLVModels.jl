# Argument validation for the four covariate-structural Wald entries (`confint_speciescov`,
# `confint_fourthcorner`, `confint_rrr`, `confint_constrained`). They bypass the shared
# `confint(fit, Y)` setup, so on main: `level` was never checked (level = -0.5 returned
# lower > upper, level = 1 infinite bounds, level = 0 zero-width intervals, level = 95 a raw
# DomainError), and a design of the wrong shape was sliced as if it matched: another number
# of covariate columns than the fit ended in a raw BoundsError, and a wrong number of sites
# gave all-NaN intervals with no message.
using Test
using GLLVModels
using Random
using Distributions: Poisson

@testset "structural confint entries validate level and design shape" begin
    rng = MersenneTwister(1214)
    p, n, q, r, K = 3, 30, 2, 2, 1
    Y = Float64.([rand(rng, Poisson(exp(0.8 + 0.3 * randn(rng)))) for _ in 1:p, _ in 1:n])
    Xs = randn(rng, p, n, q); Xenv = randn(rng, n, q); TR = randn(rng, p, r); X = randn(rng, n, q)
    fs = fit_gllvm_speciescov(Y; family = Poisson(), X = Xs, K = K, iterations = 60)
    ff = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = Xenv, TR = TR, K = K, iterations = 60)
    fr = fit_rrr_gllvm(Y; family = Poisson(), X = X, K = K, iterations = 60)
    fc = fit_constrained_gllvm(Y; family = Poisson(), X = X, K = K, iterations = 60)
    entries = (
        ("speciescov", (; kw...) -> confint_speciescov(fs, Y, Xs; kw...)),
        ("fourthcorner", (; kw...) -> confint_fourthcorner(ff, Y, Xenv, TR; kw...)),
        ("rrr", (; kw...) -> confint_rrr(fr, Y, X; kw...)),
        ("constrained", (; kw...) -> confint_constrained(fc, Y, X; kw...)),
    )

    @testset "level outside (0, 1) is an ArgumentError: $name" for (name, ci) in entries
        for lv in (-0.5, 0.0, 1.0, 95, NaN)
            @test_throws ArgumentError ci(level = lv)      # main: returns, or DomainError at 95
        end
        ok = ci(level = 0.9)
        @test all(ok.lower[i] <= ok.estimate[i] <= ok.upper[i] for i in eachindex(ok.term) if isfinite(ok.lower[i]))
        @test isequal(ci(), ci(level = 0.95))               # the default call is unchanged
    end

    @testset "a design of the wrong shape is an ArgumentError" begin
        # wrong number of sites (main: all-NaN intervals, pd_hessian = false, no message)
        @test_throws ArgumentError confint_speciescov(fs, Y, Xs[:, 1:(n - 5), :])
        @test_throws ArgumentError confint_fourthcorner(ff, Y, Xenv[1:(n - 5), :], TR)
        @test_throws ArgumentError confint_rrr(fr, Y, X[1:(n - 5), :])
        @test_throws ArgumentError confint_constrained(fc, Y, X[1:(n - 5), :])
        # fewer covariate columns than the fit (main: BoundsError)
        @test_throws ArgumentError confint_speciescov(fs, Y, Xs[:, :, 1:1])
        @test_throws ArgumentError confint_fourthcorner(ff, Y, Xenv[:, 1:1], TR)
        @test_throws ArgumentError confint_fourthcorner(ff, Y, Xenv, TR[:, 1:1])
        @test_throws ArgumentError confint_rrr(fr, Y, X[:, 1:1])
        @test_throws ArgumentError confint_constrained(fc, Y, X[:, 1:1])
        # more covariate columns than the fit (main: BoundsError)
        @test_throws ArgumentError confint_speciescov(fs, Y, cat(Xs, Xs; dims = 3))
        @test_throws ArgumentError confint_fourthcorner(ff, Y, hcat(Xenv, Xenv), TR)
        @test_throws ArgumentError confint_rrr(fr, Y, hcat(X, X))
        @test_throws ArgumentError confint_constrained(fc, Y, hcat(X, X))
        # a response with another number of traits, and trial counts of another size than Y
        @test_throws ArgumentError confint_rrr(fr, Y[1:2, :], X)
        @test_throws ArgumentError confint_speciescov(fs, Y[1:2, :], Xs[1:2, :, :])
        @test_throws ArgumentError confint_constrained(fc, Y, X; N = ones(Int, p, n - 1))
        @test_throws ArgumentError confint_fourthcorner(ff, Y, Xenv, TR; N = ones(Int, p - 1, n))
    end
end
