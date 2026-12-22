# Issue #1422: all-zero Poisson GLLVM is not reported converged (warning unchanged).
using Test, GLLVModels, Distributions, Random

@testset "All-zero Poisson fit is not converged (#1422)" begin
    Y = zeros(Int, 6, 45)
    fit = fit_gllvm(Y; family = Poisson(), K = 2, iterations = 80)
    @test isfinite(fit.loglik)
    @test !fit.converged

    # Predictor-informed route.
    Xlv = reshape(sin.(1:45), :, 1)
    fx = fit_poisson_gllvm(Y; K = 1, X_lv = Xlv, iterations = 80)
    @test isfinite(fx.loglik)
    @test !fx.converged

    # Only observed cells count: a non-zero value under `mask = false` or a zero weight
    # does not make the data informative.
    Ym = copy(Y); Ym[2, 7] = 3
    M = trues(size(Y)); M[2, 7] = false
    @test !fit_poisson_gllvm(Ym; K = 1, mask = M, iterations = 80).converged
    @test !fit_poisson_gllvm(Ym; K = 1, weights = Float64.(M), iterations = 80).converged
end

@testset "One all-zero species leaves the verdict to the optimiser (#1422)" begin
    rng = Random.Xoshiro(20261113)
    Y = [rand(rng, Poisson(exp(0.8 + 0.5 * sin(i + 2j)))) for i in 1:6, j in 1:50]
    @test fit_poisson_gllvm(Y; K = 1).converged
    Y[2, :] .= 0
    @test fit_poisson_gllvm(Y; K = 1).converged
end
