# The parametric-bootstrap simulator of `BetaHurdleFit` (src/confint_family.jl) drew the
# positive part as a raw `Beta(μφ, (1−μ)φ)` variate. In Float64 such a draw rounds to
# exactly 1.0 with probability about eps^((1−μ)φ), which is not small for a low-precision
# (U-shaped) fit or a mean near 1. `fit_beta_hurdle_gllvm` refuses a response of 1.0, so the
# replicate's refit threw and the replicate was dropped without a message: `confint(fit, Y;
# method = :bootstrap)` then used only the replicates that happened to contain no such draw.
# A draw that rounds to exactly 0.0 would be read as an absence. The simulator now keeps the
# positive part inside the open interval, as the ordered-beta simulator already does.
#
# Example. On these data `confint(fit, Y; method = :bootstrap, n_boot = 40, seed = 1)` kept 18
# of 40 replicates before the change and keeps 40 of 40 now:
#   r = MersenneTwister(1); Λ = [0.5, -0.4, 0.3, 0.4]; z = randn(r, 150); βc = [1.0, 1.5, 0.5, 2.0]
#   Y = zeros(4, 150)
#   for t in 1:4, s in 1:150
#       if rand(r) < 0.8
#           μ = 1 / (1 + exp(-(βc[t] + Λ[t] * z[s])))
#           Y[t, s] = clamp(rand(r, Beta(μ * 0.4, (1 - μ) * 0.4)), 0.001, 0.999)
#       end
#   end
#   fit = fit_beta_hurdle_gllvm(Y; K = 1)
using Test, GLLVModels, Random, Statistics

@testset "Beta-hurdle bootstrap simulator stays inside the fitter's support (f8-24)" begin
    p, n = 4, 150
    βz = [1.5, 1.0, 2.0, 0.5]
    βc = [1.5, 2.0, 1.0, 2.5]
    Λc = reshape([0.5, -0.4, 0.3, 0.4], p, 1)
    # Built directly at known parameters, so the simulator is tested on its own.
    fit = GLLVModels.BetaHurdleFit(βz, βc, Λc, 0.6, 0.0, true, 0)
    Y0 = fill(0.5, p, n)                  # only its size is used by the simulator
    ad = GLLVModels._family_ci(fit, Y0)

    draws = [ad.simulate(MersenneTwister(100 + b)) for b in 1:40]
    # No positive-part draw is exactly 1.0, and every cell is 0 or strictly inside (0, 1).
    @test sum(count(==(1.0), Yb) for Yb in draws) == 0
    @test all(all(y -> y == 0 || 0 < y < 1, Yb) for Yb in draws)
    # The occurrence part is unchanged: share of non-zero cells per trait is logistic(βz).
    share = vec(mean(reduce(hcat, draws) .> 0; dims = 2))
    @test maximum(abs.(share .- 1 ./ (1 .+ exp.(-βz)))) < 0.03
    # Positive draws still follow the Beta law closely: their mean per trait is near the
    # marginal mean of logistic(βc + Λc z).
    zs = randn(MersenneTwister(7), 200_000)
    for t in 1:p
        target = mean(1 ./ (1 .+ exp.(-(βc[t] .+ Λc[t] .* zs))))
        pos = [y for Yb in draws for y in view(Yb, t, :) if y > 0]
        @test abs(mean(pos) - target) < 0.02
    end
    # Every replicate is accepted by the fitter (on main the support check threw for any
    # replicate holding a 1.0 and the adapter returned `nothing`).
    @test all(ad.refit(draws[b]) !== nothing for b in 1:4)
end
