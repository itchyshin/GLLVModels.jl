# refs #1631 — `fit_gllvm` / `fit_gaussian_gllvm` with `link = IdentityLink()` used to
# forward `link` into `_fit_gaussian_gllvm_exact` (unsupported keyword).
using Test, GLLVModels, Random, Statistics, Distributions

@testset "Gaussian Normal() link keyword (#1631)" begin
    Random.seed!(1129)
    Y = randn(3, 16)
    Y .-= mean(Y; dims = 2)

    fit0 = fit_gllvm(Y; family = Normal(), K = 1)

    fit_id = fit_gllvm(Y; family = Normal(), K = 1, link = IdentityLink())
    @test fit_id.logLik === fit0.logLik
    @test fit_id.pars.θ_packed == fit0.pars.θ_packed
    @test fit_id.converged == fit0.converged

    fit_g0 = fit_gaussian_gllvm(Y; K = 1)
    fit_g = fit_gaussian_gllvm(Y; K = 1, link = IdentityLink())
    @test fit_g.logLik === fit_g0.logLik
    @test fit_g.pars.θ_packed == fit_g0.pars.θ_packed

    @test_throws ArgumentError fit_gllvm(Y; family = Normal(), K = 1, link = LogLink())
    @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 1, link = LogLink())
end