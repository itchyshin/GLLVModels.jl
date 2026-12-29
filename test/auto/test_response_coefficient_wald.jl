using Distributions: Normal, quantile
using GLLVModels, Random, Test

@testset "Fixed Wald interval selection for ordinary Gaussian response coefficients" begin
    n = 18
    labels = ["a", "b", "c", "d", "e"]
    x = repeat(collect(range(-1, 1; length = n)), length(labels))
    rng = MersenneTwister(311)
    y = 0.2 .+ 0.7 .* x .+ repeat([-0.5, 0.1, 0.65, -0.3, 0.15]; inner = n) .+
        0.22 .* randn(rng, length(x))
    data = (; unit = repeat(1:n, length(labels)), response = repeat(labels; inner = n),
            x, value = y)
    formula = :(value ~ 1 + x + column_coef(1 | response))
    fit = gllvm(formula, data; response = :response, unit = :unit, se = true)
    interval = confint(fit)
    width = quantile(Normal(), 0.975) .* stderror(fit)
    @test interval.rownames == ["(Intercept)", "x"]
    @test Matrix(interval) ≈ hcat(coef(fit) - width, coef(fit) + width)
    @test confint(fit; parm = ["x", "x"]).rownames == ["x", "x"]
    @test confint(fit, ["b_fix[2]", "b_fix[1]", "b_fix[2]"]).rownames == ["b_fix[1]", "b_fix[2]"]
    @test size(confint(fit, Int[])) == (0, 2)
    @test_throws ArgumentError confint(fit, "b_fix[3]")
    @test_throws ArgumentError confint(fit, [1, 2.5])
    @test_throws ArgumentError confint(fit; level = 1)
    @test_throws ArgumentError confint(fit; method = :profile)
    @test_throws ArgumentError confint(gllvm(formula, data; response = :response, unit = :unit))
end
