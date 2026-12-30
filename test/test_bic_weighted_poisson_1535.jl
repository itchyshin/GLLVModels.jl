# refs #1535: weighted PoissonFit, bic(fit) should match aic ArgumentError
using GLLVModels, Test, Random, Distributions

@testset "weighted PoissonFit bic vs aic (#1535)" begin
    Random.seed!(1)
    Y = rand(Poisson(2), 3, 10)
    w = ones(3, 10)
    w[:, 1] .= 2      # weights that are all 0 or 1 are not refused: test/auto/test_zero_one_weights_1598.jl
    fit = fit_gllvm(Y; family = Poisson(), K = 1, weights = w, iterations = 200)

    err_aic = @test_throws ArgumentError aic(fit)
    err_bic = @test_throws ArgumentError bic(fit)
    @test err_aic.value == err_bic.value

    # Unweighted fit: aic works, and bic(fit) says what to supply.
    fit0 = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 200)
    @test isfinite(aic(fit0))
    err0 = @test_throws ArgumentError bic(fit0)
    @test occursin("supply n or Y, as bic(fit, n) or bic(fit, Y)", err0.value.msg)
    @test bic(fit0, Y) == bic(fit0, length(Y))
end
