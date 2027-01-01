# The default L-BFGS line search can try a NaN step near the optimum and then stops with
# `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`. One start doing so must not end the fit.

using GLLVModels, Optim, Random, Test

@testset "column_coef repeats a start whose line search meets NaN" begin
    # NaN at the default search's second trial point, so it stops on every Julia version.
    f(x) = 1.36 < x[1] < 1.38 ? oftype(x[1], NaN) : cosh(x[1] - 1.3)      # minimum 1 at 1.3
    opts = Optim.Options(; g_tol = 1e-8, iterations = 400)
    @test_throws AssertionError optimize(f, [0.0], LBFGS(), opts; autodiff = :forward)
    res = GLLVModels._column_coef_optimize(f, [0.0], opts)
    @test Optim.converged(res)
    @test Optim.minimizer(res)[1] ≈ 1.3 atol = 1e-7

    # A start that did not fail keeps the default search's result.
    g(x) = cosh(x[1] - 1.3)
    @test Optim.minimizer(GLLVModels._column_coef_optimize(g, [0.0], opts)) ==
          Optim.minimizer(optimize(g, [0.0], LBFGS(), opts; autodiff = :forward))
    # Other errors still reach the caller.
    @test_throws ErrorException GLLVModels._column_coef_optimize(x -> error("stop"), [0.0], opts)
end

@testset "column_coef fits data that stopped the line search on Julia 1.13.1" begin
    rng = MersenneTwister(369)
    p, n = rand(rng, 2:12), rand(rng, 8:40)
    x = randn(rng, n)
    sb, sg = rand(rng, (0.0, 0.05, 0.5, 2.0)), rand(rng, (0.1, 1.0, 3.0))
    Y = 0.3 .+ sb .* randn(rng, p) .* x' .+ sb .* randn(rng, p) .+ sg .* randn(rng, p, n)
    @test isfinite(fit_gaussian_column_coef(Y, x, column_coef(:(1 + x | trait))).loglik)
end
