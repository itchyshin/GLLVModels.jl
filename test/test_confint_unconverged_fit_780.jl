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

@testset "Gaussian bridge profile does not go through Wald (refs #780)" begin
    rng = MersenneTwister(1)
    y = randn(rng, 4, 30) .+ [0.8, -0.5, 0.6, 0.3] * randn(rng, 1, 30)
    fit = fit_gaussian_gllvm(y; K = 1)
    @test fit.converged
    wald = confint(fit; y = y)
    prof = GLLVModels._bridge_compute_ci_gaussian(fit, y, "profile", 0.95, 2, 1)
    @test prof.ci_param_names == wald.term
    @test prof.ci_estimate ≈ wald.estimate

    stopped = typeof(fit).name.wrapper(
        (n === :converged ? false : getfield(fit, n) for n in fieldnames(typeof(fit)))...)
    @test_throws ArgumentError confint(stopped; y = y)
    @test_throws ArgumentError vcov(stopped, y)
    prof_stopped = GLLVModels._bridge_compute_ci_gaussian(stopped, y, "profile", 0.95, 2, 1)
    @test prof_stopped.ci_method == "profile"
    @test isequal(prof_stopped.ci_lower, prof.ci_lower)
    @test isequal(prof_stopped.ci_upper, prof.ci_upper)
end
