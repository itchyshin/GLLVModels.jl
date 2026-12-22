# refs #780 decision B: Wald confint/vcov refuse non-converged input fits.
using Test, GLLVModels, Random, Distributions

@testset "Wald confint/vcov refuse non-converged fit (refs #780)" begin
    Random.seed!(3)
    Y = rand(Poisson(3), 5, 60)
    fit = fit_poisson_gllvm(Y; K = 1, iterations = 2)
    @test fit.converged == false

    @test_throws ArgumentError confint(fit, Y; method = :wald)
    @test_throws ArgumentError vcov(fit, Y)

    ci_p = confint(fit, Y; method = :profile, parm = "beta[1]")
    @test hasproperty(ci_p, :status)

    ci_b = confint(fit, Y; method = :bootstrap, n_boot = 20, seed = 1)
    @test hasproperty(ci_b, :method)
end
