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

@testset "Gaussian confint/vcov refuse non-converged fit, plain and retained record (refs #1608)" begin
    rng = MersenneTwister(1608)
    p, n = 4, 60
    x = randn(rng, n)
    X = zeros(p, n, p + 1)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
        X[t, s, p + 1] = x[s]
    end
    Y = 0.5 .* reshape(x, 1, n) .+ [0.9, -0.6, 0.5, 0.7] * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    mask = trues(p, n); mask[2, 5] = false
    # The masked fit keeps its data record and takes its own Wald and vcov route.
    for kw in ((;), (; mask = mask))
        stopped = fit_gaussian_gllvm(Y; K = 1, X = X, iterations = 1, kw...)
        @test !stopped.converged
        @test_throws "did not converge" confint(stopped, Y; X = X)
        @test_throws "did not converge" vcov(stopped, Y; X = X)
        ci = confint(stopped, Y; X = X, method = :profile, parm = "sigma_eps")
        @test ci.method === :profile
        @test_throws "did not converge" coef_table(stopped, Y; X = X)
        healthy = fit_gaussian_gllvm(Y; K = 1, X = X, kw...)
        @test healthy.converged
        @test confint(healthy, Y; X = X).pd_hessian
        @test all(isfinite, vcov(healthy, Y; X = X))
    end
end
