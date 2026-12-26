using GLLVModels, Test, Random, Statistics
using Distributions: NegativeBinomial, Poisson

# Simulated and bootstrap data from an NB2 (or NB1) fit at the Poisson limit. The samplers
# drew through `NegativeBinomial(r, r / (r + μ))`. That probability loses the mean as r grows
# and rounds to 1 once r is above about 1e16·μ, where every draw is 0. Fits on counts with no
# overdispersion stop at such an r, so `simulate(fit, n)` and the data sets behind
# `confint(...; method = :bootstrap)` were all zeros (all ones for the zero-truncated fits,
# after 10,000 rejected draws per cell).

const _D828 = GLLVModels

# The same fit with one field replaced.
function _d828_set(fit, field::Symbol, value)
    T = typeof(fit)
    return T((f === field ? value : getfield(fit, f) for f in fieldnames(T))...)
end

@testset "NB2 / NB1 draws at the Poisson limit (f8-28)" begin
    @testset "draw distribution keeps the mean at every size" begin
        μ = 2.0; nd = 20_000
        for r in (1e10, 1e13, 1e16, 1e17, 1e24, 1e38, Inf)
            x = rand(MersenneTwister(1), _D828._nb2_draw_dist(r, μ), nd)
            @test isapprox(mean(x), μ; atol = 0.08)             # 0 on main from r = 1e17
            @test isapprox(mean(==(0), x), exp(-μ); atol = 0.02)
        end
        for φ in (1e-10, 1e-13, 1e-17, 1e-30, 0.0)
            x = rand(MersenneTwister(1), _D828._nb1_draw_dist(φ, μ), nd)
            @test isapprox(mean(x), μ; atol = 0.08)
            @test isapprox(mean(==(0), x), exp(-μ); atol = 0.02)
        end
        # Below the switch the distribution object is the one used before, so seeded draws
        # do not change.
        @test _D828._nb2_draw_dist(3.0, μ) == NegativeBinomial(3.0, 3.0 / (3.0 + μ))
        @test _D828._nb2_draw_dist(1e8, μ) == NegativeBinomial(1e8, 1e8 / (1e8 + μ))
        @test _D828._nb1_draw_dist(0.5, μ) == NegativeBinomial(μ / 0.5, 1 / 1.5)
        @test _D828._nb1_draw_dist(1e-6, μ) == NegativeBinomial(μ / 1e-6, 1 / (1 + 1e-6))
        # The switch: r >= 1e12·max(μ, 1) and φ <= 1e-12. Just below it the old call is kept.
        for (m, r) in ((μ, 1.9e12), (0.01, 1e8), (0.01, 9.9e11), (50.0, 4.9e13))
            @test _D828._nb2_draw_dist(r, m) == NegativeBinomial(r, r / (r + m))
        end
        for (m, r) in ((μ, 2e12), (0.01, 1e12), (50.0, 5e13))
            @test _D828._nb2_draw_dist(r, m) == Poisson(m)
        end
        @test _D828._nb1_draw_dist(1.1e-12, μ) == NegativeBinomial(μ / 1.1e-12, 1 / (1 + 1.1e-12))
        @test _D828._nb1_draw_dist(1e-12, μ) == Poisson(μ)
    end

    @testset "shared samplers" begin
        rng = MersenneTwister(2)
        x = [_D828._cov_sample(NegativeBinomial(1e20, 0.5), 2.0, 1, rng) for _ in 1:20_000]
        @test isapprox(mean(x), 2.0; atol = 0.08)
        x1 = [_D828._cov_sample(_D828.NB1(1e-20), 2.0, 1, rng) for _ in 1:20_000]
        @test isapprox(mean(x1), 2.0; atol = 0.08)
        # Zero-truncated NB2: mean μ / (1 - exp(-μ)) at the Poisson limit, not 1 everywhere.
        zt = [_D828._rand_ztnb(rng, 1e20, 2.0) for _ in 1:20_000]
        @test all(>=(1), zt)
        @test isapprox(mean(zt), 2.0 / (1 - exp(-2.0)); atol = 0.08)
    end

    # Counts with no overdispersion, K = 1.
    rng = MersenneTwister(3); p, n = 5, 80
    Λ = [0.8, -0.5, 0.6, 0.4, -0.7]; z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(0.3 * t / p + Λ[t] * z[s]))) for t in 1:p, s in 1:n]
    Ypos = [(y = 0; while y == 0; y = rand(rng, Poisson(exp(0.5 + 0.3 * t / p + Λ[t] * z[s]))); end; y)
            for t in 1:p, s in 1:n]
    Yzi = [rand(rng) < 0.3 ? 0 : rand(rng, Poisson(exp(1.0 + 0.3 * t / p + Λ[t] * z[s]))) for t in 1:p, s in 1:n]

    @testset "bootstrap data set of a Poisson-limit fit" begin
        fits = (
            ("NBFit", _d828_set(fit_nb_gllvm(Y; K = 1), :r, 1e20), Y),
            ("NB1Fit", _d828_set(fit_nb1_gllvm(Y; K = 1), :φ, 1e-20), Y),
            ("ZINBFit", _d828_set(fit_zinb_gllvm(Yzi; K = 1), :r, 1e20), Yzi),
            ("TruncatedNegBin2Fit",
             fit_truncated_nbinom2_gllvm(Ypos; K = 1, r_init = 1e20, iterations = 0, eigmin_floor = -Inf),
             Ypos),
        )
        for (name, fit, Yd) in fits
            @testset "$name" begin
                Yb = _D828._family_ci(fit, Yd).simulate(MersenneTwister(11))
                @test size(Yb) == size(Yd)
                # Same model, same size of data: the two means agree to well within a factor
                # of 2 (they were 0.025 against 1.46 for the NB2 fit, and all ones for the
                # truncated fit).
                @test 0.5 * mean(Yd) < mean(Yb) < 2 * mean(Yd)
                @test length(unique(Yb)) > 2
            end
        end
    end

    @testset "simulate(fit, n) of a Poisson-limit NB2 fit" begin
        fit = _d828_set(fit_nb_gllvm(Y; K = 1), :r, 1e20)
        Ys = simulate(fit, 400; rng = MersenneTwister(12))
        @test size(Ys) == (p, 400)
        @test 0.5 * mean(Y) < mean(Ys) < 2 * mean(Y)
    end

    # The zero-inflated NB2 routes draw their counts from the same distribution.
    @testset "zero-inflated NB2 fits at the Poisson limit" begin
        zinb = _d828_set(fit_zinb_gllvm(Yzi; K = 1), :r, 1e20)
        zi = _d828_set(fit_zi_gllvm(Yzi; family = ZiNbinom2(), K = 1), :phi, fill(1e20, p))
        for fit in (zinb, zi)
            Ys = simulate(fit, 400; rng = MersenneTwister(12))
            @test size(Ys) == (p, 400)
            @test 0.5 * mean(Yzi) < mean(Ys) < 2 * mean(Yzi)
        end
        Yb = _D828._family_ci(zi, Yzi).simulate(MersenneTwister(11))
        @test 0.5 * mean(Yzi) < mean(Yb) < 2 * mean(Yzi)
    end
end
