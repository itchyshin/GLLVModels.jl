using GLLVModels, Test, Random, Distributions

@testset "Poisson confint explicit response (refs #1524)" begin
    Random.seed!(271127)
    Y = rand(Poisson(2), 3, 12)
    fit = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 80)
    @test fit isa PoissonFit
    @test_throws r"Supply the original response matrix as y" confint(fit)

    positional = confint(fit, Y)
    @test positional isa NamedTuple
    @test isequal(confint(fit; y = Y), positional)
    @test isequal(confint(fit; y = Y, parm = "beta", level = 0.9),
                  confint(fit, Y; parm = "beta", level = 0.9))
end
