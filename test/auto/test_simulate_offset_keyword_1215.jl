using Test, GLLVModels, Random, Statistics
using Distributions
using StableRNGs

# `simulate` on a Laplace fit made with an offset takes an `offset` keyword (a p × n matrix
# for the n being simulated): it wins over the stored training offset, a wrong shape is a
# DimensionMismatch, a non-finite cell an ArgumentError, and a new n without the keyword
# is refused with a message that names the keyword. `LognormalFit` now stores its training
# offset (new last field) and simulates with it. The offset is 0 on the first half of the
# sites and 2 on the second half, so on the log link the simulated mean of the second half
# is about exp(2) = 7.39 times that of the first.
@testset "simulate offset keyword on Laplace fits" begin
    p, n = 5, 120
    half = n ÷ 2
    off = [s <= half ? 0.0 : 2.0 for t in 1:p, s in 1:n]
    lam = [0.3, -0.2, 0.25, -0.3, 0.2]
    eta(rng, b0) = [b0 + off[t, s] + lam[t] * z for t in 1:p, (s, z) in enumerate(randn(rng, n))]
    lo(Y) = view(Y, :, 1:half)
    hi(Y) = view(Y, :, (half + 1):n)
    posmean(Y) = mean(filter(>(0), vec(Y)))
    sim(fit, m; kw...) = simulate(fit, m; rng = StableRNG(11), kw...)

    # `skw`: extra keywords simulate needs (Binomial trials), as a function of the site count.
    function check(fit; kind = :log, positive_only = false, skw = m -> (;))
        @test fit.offset !== nothing
        Y0 = sim(fit, n; skw(n)...)
        @test Y0 == sim(fit, n; offset = off, skw(n)...)           # keyword = stored offset
        Y2 = sim(fit, 2n; offset = [off off], skw(2n)...)           # a new site count
        @test size(Y2) == (p, 2n)
        stat = positive_only ? posmean : mean
        if kind == :log
            @test 5.5 < stat(hi(Y2)) / stat(lo(Y2)) < 9.5
        else
            @test (mean(hi(Y2)) - mean(lo(Y2))) / (kind == :binom ? 6 : 1) > 0.25
        end
        @test sim(fit, n; offset = off .+ 1.0, skw(n)...) != Y0     # the keyword wins
        @test_throws DimensionMismatch sim(fit, n; offset = off[:, 1:(n - 1)], skw(n)...)
        @test_throws DimensionMismatch sim(fit, n; offset = off[1:(p - 1), :], skw(n)...)
        @test_throws DimensionMismatch sim(fit, n; offset = 1.0, skw(n)...)
        bad = copy(off); bad[2, 3] = NaN
        @test_throws ArgumentError sim(fit, n; offset = bad, skw(n)...)
        err = try sim(fit, n + 7; skw(n + 7)...); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("offset = a $(p)×$(n + 7) matrix", err.msg)
    end

    @testset "NegativeBinomial" begin
        rng = StableRNG(1)
        Y = [rand(rng, NegativeBinomial(10.0, 10 / (10 + exp(e)))) for e in eta(rng, 0.5)]
        check(fit_gllvm(Y; family = NegativeBinomial(), K = 1, offset = off))
    end
    @testset "Gamma" begin
        rng = StableRNG(2)
        Y = [rand(rng, Gamma(8.0, exp(e) / 8.0)) for e in eta(rng, 0.5)]
        check(fit_gllvm(Y; family = Gamma(), K = 1, offset = off))
    end
    @testset "Exponential" begin
        rng = StableRNG(3)
        Y = [rand(rng, Exponential(exp(e))) for e in eta(rng, 0.5)]
        check(fit_gllvm(Y; family = Exponential(), K = 1, offset = off))
    end
    @testset "DeltaLogNormal" begin
        rng = StableRNG(4)
        Y = [rand(rng) < 0.3 ? 0.0 : rand(rng, LogNormal(e, 0.4)) for e in eta(rng, 0.5)]
        check(fit_delta_lognormal_gllvm(Y; K = 1, offset = off); positive_only = true)
    end
    @testset "DeltaGamma" begin
        rng = StableRNG(5)
        Y = [rand(rng) < 0.3 ? 0.0 : rand(rng, Gamma(6.0, exp(e) / 6.0)) for e in eta(rng, 0.5)]
        check(fit_delta_gamma_gllvm(Y; K = 1, offset = off); positive_only = true)
    end
    @testset "Beta" begin
        rng = StableRNG(6)
        Y = [(m = 1 / (1 + exp(-e)); clamp(rand(rng, Beta(m * 20, (1 - m) * 20)), 1e-4, 1 - 1e-4))
             for e in eta(rng, -0.5)]
        check(fit_beta_gllvm(Y; K = 1, offset = off); kind = :prop)
    end
    @testset "Binomial (Laplace)" begin
        rng = StableRNG(7)
        Y = [rand(rng, Binomial(6, 1 / (1 + exp(-e)))) for e in eta(rng, -0.5)]
        fit = fit_gllvm(Y; family = Binomial(), K = 1, N = fill(6, p, n), offset = off)
        check(fit; kind = :binom, skw = m -> (; N = fill(6, p, m)))
    end

    @testset "fits with no offset simulate at any n, and take the keyword" begin
        rng = StableRNG(8)
        Y = [rand(rng, NegativeBinomial(10.0, 10 / (10 + exp(0.5 + lam[t] * z)))) for t in 1:p, z in randn(rng, n)]
        f0 = fit_gllvm(Y; family = NegativeBinomial(), K = 1)
        @test f0.offset === nothing
        @test size(simulate(f0, 17; rng = StableRNG(1))) == (p, 17)
        @test simulate(f0, 17; offset = zeros(p, 17), rng = StableRNG(1)) ==
              simulate(f0, 17; rng = StableRNG(1))
    end
end

@testset "LognormalFit stores its training offset and simulate uses it" begin
    p, n = 4, 60
    rng = StableRNG(21)
    O = 0.4 .* randn(rng, p, n)
    lam = [0.5, -0.3, 0.4, 0.2]
    Y = [exp(0.3 + O[t, s] + lam[t] * z + 0.4 * randn(rng)) for t in 1:p, (s, z) in enumerate(randn(rng, n))]
    f1 = fit_lognormal_gllvm(Y; K = 1, offset = O)
    f2 = fit_lognormal_gllvm(Y; K = 1, offset = O .+ 1.0)
    f0 = fit_lognormal_gllvm(Y; K = 1)
    @test f1.offset == O
    @test f2.offset == O .+ 1.0
    @test f0.offset === nothing

    # Same model: the intercepts moved by -1, the draws at the training size agree
    # (on main the two fits' simulated means differed by a factor of 2.7).
    O400 = repeat(O, 1, 7)[:, 1:400]
    S1 = simulate(f1, 400; offset = O400, rng = StableRNG(5))
    S2 = simulate(f2, 400; offset = O400 .+ 1.0, rng = StableRNG(5))
    @test mean(S1) ≈ mean(S2) rtol = 1e-6
    T1 = simulate(f1, n; rng = StableRNG(5))
    T2 = simulate(f2, n; rng = StableRNG(5))
    @test T1 ≈ T2 rtol = 1e-8
    @test simulate(f1, n; rng = StableRNG(5)) == simulate(f1, n; offset = O, rng = StableRNG(5))

    @test_throws DimensionMismatch simulate(f1, n; offset = O[:, 1:(n - 1)])
    bad = copy(O); bad[1, 1] = Inf
    @test_throws ArgumentError simulate(f1, n; offset = bad)
    err = try simulate(f1, n + 5); nothing catch e; e end
    @test err isa ArgumentError && occursin("offset = a $(p)×$(n + 5) matrix", err.msg)

    # No offset: any n, and the keyword is optional
    @test size(simulate(f0, 17; rng = StableRNG(1))) == (p, 17)

    # The 8-argument constructor still works and stores no offset
    old = LognormalFit(f0.β, f0.Λ, f0.σ, f0.link, f0.loglik, f0.converged, f0.iterations,
                       f0.theta_packed)
    @test old.offset === nothing
    @test simulate(old, n; rng = StableRNG(5)) == simulate(f0, n; rng = StableRNG(5))
end
