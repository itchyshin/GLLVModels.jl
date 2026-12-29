# refs #1476: another number of sites is accepted. (`rng` on a Gaussian fit is now main's
# bootstrap route, refs #1490, and is tested with it.)
using GLLVModels, Test, Random, Distributions

@testset "ordination scores the sites it is given (#1476)" begin
    rng = MersenneTwister(1476)
    Y = [rand(rng, Poisson(3.0)) for _ in 1:5, _ in 1:40]
    fit = fit_gllvm(Y; family = Poisson(), K = 1)
    @test size(ordination(fit, Y[:, 1:12]).sites, 1) == 12
    @test ordination(fit, Y; rotate = false).sites[1:12, :] ≈
          ordination(fit, Y[:, 1:12]; rotate = false).sites rtol = 1e-6
    @test_throws Exception ordination(fit, Y[1:4, :])      # the traits must match
end
