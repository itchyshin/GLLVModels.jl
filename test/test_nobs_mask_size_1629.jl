using Test, Random, Distributions, GLLVModels
using GLLVModels: StatsAPI

@testset "nobs/bic refuse a wrong-size mask (#1629)" begin
    Random.seed!(1129)
    p, n = 6, 40
    Y = rand(Poisson(2), p, n)
    fit = fit_poisson_gllvm(Y; K = 1, iterations = 30)
    bad = trues(p, n + 1)
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = bad)
    @test_throws DimensionMismatch StatsAPI.bic(fit, Y; mask = bad)
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = trues(p - 1, n))
    good = trues(p, n); good[1, 1] = false
    @test StatsAPI.nobs(fit, Y; mask = good) == p * n - 1
end
