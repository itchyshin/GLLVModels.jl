# refs #1490 (D-388, item 12): `rng` is accepted by the closed-form Gaussian method, which draws
# nothing. `n_boot` is still refused there. Also refs #1476: another number of sites is accepted.
using GLLVModels, Test, Random, Distributions

@testset "ordination_uncertainty of a Gaussian fit takes rng and ignores it (#1490)" begin
    Y = randn(MersenneTwister(1490), 5, 40)
    fit = fit_gaussian_gllvm(Y; K = 1)
    u0 = ordination_uncertainty(fit, Y)
    state = MersenneTwister(1)
    u1 = ordination_uncertainty(fit, Y; rng = state)
    @test keys(u0) == keys(u1)
    @test all(isequal(u0[k], u1[k]) for k in keys(u0))
    @test rand(state) == rand(MersenneTwister(1))          # nothing was drawn
    err = @test_throws ArgumentError ordination_uncertainty(fit, Y; n_boot = 10, rng = MersenneTwister(1))
    @test occursin("n_boot", err.value.msg)
end

@testset "ordination scores the sites it is given (#1476)" begin
    rng = MersenneTwister(1476)
    Y = [rand(rng, Poisson(3.0)) for _ in 1:5, _ in 1:40]
    fit = fit_gllvm(Y; family = Poisson(), K = 1)
    @test size(ordination(fit, Y[:, 1:12]).sites, 1) == 12
    @test ordination(fit, Y; rotate = false).sites[1:12, :] ≈
          ordination(fit, Y[:, 1:12]; rotate = false).sites rtol = 1e-6
    @test_throws Exception ordination(fit, Y[1:4, :])      # the traits must match
end
