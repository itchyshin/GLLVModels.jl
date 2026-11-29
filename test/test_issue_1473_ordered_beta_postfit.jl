using Random, Distributions, Test
using GLLVModels

@testset "issue #1473 OrderedBeta post-fit" begin
    Random.seed!(1473)
    Y = clamp.(rand(Beta(2, 2), 3, 40), 0.01, 0.99)
    fit = fit_ordered_beta_gllvm(Y; K = 1, iterations = 120)
    @test fit.converged
    @test GLLVModels.fitted(fit, Y) ≈ predict(fit, Y; type = :response)
    @test size(GLLVModels.residuals(fit, Y)) == size(Y)
    Ysim = simulate(fit, 40)
    @test size(Ysim) == (3, 40)
    @test all(0 .<= Ysim .<= 1)
end