using Test
using GLLVModels
using Random
using Distributions: Binomial

# The observed statistic of a Float32 response was accumulated in single precision
# (mean 79.41999816894531 against 79.42 for the simulated Float64 draws), so exact ties
# between observed and simulated statistics broke and the p-values changed with the
# element type of `y` (by up to 0.25).
@testset "predictive_check: Float32 response gives the Float64 p-values" begin
    Random.seed!(5)
    p, n, K = 5, 50, 1
    z = randn(n)
    L0 = [0.5, -0.4, 0.6, 0.3, -0.5]
    eta = log.([20.0, 1.5, 3.0, 2.0, 4.0]) .+ 0.4 .* (L0 * z')
    Nt = fill(100, p, n)
    Nt[2:end, :] .= 20
    Y = [rand(Binomial(Nt[t, s], 0.1 + 0.8 / (1 + exp(-eta[t, s] + 1)))) for t in 1:p, s in 1:n]
    fit = fit_binomial_gllvm(Y; K = K, N = Nt)
    msk = trues(p, n)
    msk[1, 1:5] .= false

    for seed in 1:6
        a = predictive_check(fit, Y; N = Nt, nsim = 50, rng = MersenneTwister(seed))
        for T in (Float32, Float64, Int32, Rational{Int})
            b = predictive_check(fit, T.(Y); N = Nt, nsim = 50, rng = MersenneTwister(seed))
            @test b.p_value == a.p_value
            @test b.observed == a.observed
        end
        am = predictive_check(fit, Y; N = Nt, mask = msk, nsim = 50, rng = MersenneTwister(seed))
        bm = predictive_check(fit, Float32.(Y); N = Nt, mask = msk, nsim = 50, rng = MersenneTwister(seed))
        @test bm.p_value == am.p_value
        @test bm.observed == am.observed
    end
end
