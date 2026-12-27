using Test, GLLVModels, Random, Statistics
using Distributions
using StableRNGs

# simulate(fit, n) on a Laplace fit made with an offset drew as if the offset were zero:
# the fit keeps its training offset in `fit.offset`, and predict / getLV use it, but the
# simulators formed η = β + Λz. The offset here is 0 on the first half of the sites and 2
# on the second half, so on the log link the simulated mean of the second half must be
# about exp(2) = 7.39 times that of the first (it was about 1), and on the logit link the
# mean must rise by a clear margin (it did not move). PoissonFit is not covered here
# (refs #1525).
@testset "simulate uses the stored training offset of a Laplace fit" begin
    p, n = 5, 240
    half = n ÷ 2
    off = [s <= half ? 0.0 : 2.0 for t in 1:p, s in 1:n]
    lam = [0.3, -0.2, 0.25, -0.3, 0.2]
    eta(rng, b0) = [b0 + off[t, s] + lam[t] * z for t in 1:p, (s, z) in enumerate(randn(rng, n))]
    lo(Y) = view(Y, :, 1:half)
    hi(Y) = view(Y, :, (half + 1):n)
    posmean(Y) = mean(filter(>(0), vec(Y)))

    function check_log(fit; positive_only = false, kw...)
        @test fit.offset !== nothing
        Ys = simulate(fit, n; rng = StableRNG(11), kw...)
        stat = positive_only ? posmean : mean
        ratio = stat(hi(Ys)) / stat(lo(Ys))
        @test 5.5 < ratio < 9.5                  # exp(2) = 7.39; about 1 without the offset
        @test_throws ArgumentError simulate(fit, n + 7; rng = StableRNG(11))
        @test Ys == simulate(fit, n; rng = StableRNG(11), kw...)
    end

    @testset "NegativeBinomial" begin
        rng = StableRNG(1)
        Y = [rand(rng, NegativeBinomial(10.0, 10 / (10 + exp(e)))) for e in eta(rng, 0.5)]
        check_log(fit_gllvm(Y; family = NegativeBinomial(), K = 1, offset = off))
    end
    @testset "Gamma" begin
        rng = StableRNG(2)
        Y = [rand(rng, Gamma(8.0, exp(e) / 8.0)) for e in eta(rng, 0.5)]
        check_log(fit_gllvm(Y; family = Gamma(), K = 1, offset = off))
    end
    @testset "Exponential" begin
        rng = StableRNG(3)
        Y = [rand(rng, Exponential(exp(e))) for e in eta(rng, 0.5)]
        check_log(fit_gllvm(Y; family = Exponential(), K = 1, offset = off))
    end
    @testset "DeltaLogNormal" begin
        rng = StableRNG(4)
        Y = [rand(rng) < 0.3 ? 0.0 : rand(rng, LogNormal(e, 0.4)) for e in eta(rng, 0.5)]
        check_log(fit_delta_lognormal_gllvm(Y; K = 1, offset = off); positive_only = true)
    end
    @testset "DeltaGamma" begin
        rng = StableRNG(5)
        Y = [rand(rng) < 0.3 ? 0.0 : rand(rng, Gamma(6.0, exp(e) / 6.0)) for e in eta(rng, 0.5)]
        check_log(fit_delta_gamma_gllvm(Y; K = 1, offset = off); positive_only = true)
    end
    @testset "Beta" begin
        rng = StableRNG(6)
        Y = [(m = 1 / (1 + exp(-e)); clamp(rand(rng, Beta(m * 20, (1 - m) * 20)), 1e-4, 1 - 1e-4))
             for e in eta(rng, -0.5)]
        fit = fit_beta_gllvm(Y; K = 1, offset = off)      # the shared-precision BetaFit
        @test fit.offset !== nothing
        Ys = simulate(fit, n; rng = StableRNG(11))
        @test mean(hi(Ys)) - mean(lo(Ys)) > 0.25     # data: about 0.38 and 0.81
        @test_throws ArgumentError simulate(fit, n + 7; rng = StableRNG(11))
    end
    @testset "Binomial (Laplace)" begin
        rng = StableRNG(7)
        N = fill(6, p, n)
        Y = [rand(rng, Binomial(6, 1 / (1 + exp(-e)))) for e in eta(rng, -0.5)]
        fit = fit_gllvm(Y; family = Binomial(), K = 1, N = N, offset = off)
        @test fit.offset !== nothing
        Ys = simulate(fit, n; N = N, rng = StableRNG(11))
        @test (mean(hi(Ys)) - mean(lo(Ys))) / 6 > 0.25
        @test_throws ArgumentError simulate(fit, n + 7; N = fill(6, p, n + 7), rng = StableRNG(11))
    end

    @testset "fits with no offset, or an all-zero one, simulate at any n" begin
        rng = StableRNG(8)
        Y = [rand(rng, NegativeBinomial(10.0, 10 / (10 + exp(0.5 + lam[t] * z)))) for t in 1:p, z in randn(rng, n)]
        f0 = fit_gllvm(Y; family = NegativeBinomial(), K = 1)
        @test f0.offset === nothing
        @test size(simulate(f0, 17; rng = StableRNG(1))) == (p, 17)
        fz = fit_gllvm(Y; family = NegativeBinomial(), K = 1, offset = zeros(p, n))
        @test size(simulate(fz, 17; rng = StableRNG(1))) == (p, 17)
    end
end
