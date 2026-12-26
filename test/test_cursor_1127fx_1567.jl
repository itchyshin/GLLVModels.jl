using GLLVModels, Test, Distributions, Random, StatsModels

@testset "gllvm(Y; family, K) matrix-first refusal (#1567)" begin
    Random.seed!(1127)
    Y = randn(5, 12)
    @test_throws ArgumentError gllvm(Y; family = Normal(), K = 2)
    msg = try
        gllvm(Y; family = Normal(), K = 2)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("fit_gllvm", msg) && occursin("fit_gaussian_gllvm", msg) &&
          occursin("@formula", msg)
    # The advice names the fitter with an intercept first, and says that the other one is
    # for centred data only.
    @test findfirst("fit_gllvm(Y; family, K)", msg) < findfirst("fit_gaussian_gllvm(Y; K)", msg)
    @test occursin("zero mean", msg) && occursin("centred", msg)

    # The advice is right on data with mean 10: `fit_gllvm` gives the formula fit, and
    # `fit_gaussian_gllvm` without `X` is far below it.
    Yc = 10 .+ randn(5, 1) * randn(1, 40) .+ 0.5 .* randn(5, 40)
    by_formula = gllvm(@formula(y ~ 1), Yc, (x = zeros(40),); family = Normal(), K = 1)
    by_matrix = fit_gllvm(Yc; family = Normal(), K = 1)
    @test isapprox(loglikelihood(by_matrix), loglikelihood(by_formula); atol = 1e-4)
    @test loglikelihood(fit_gaussian_gllvm(Yc; K = 1)) < loglikelihood(by_matrix) - 50
end
