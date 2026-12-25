using Test, Random, Distributions, GLLVModels

@testset "predict on training Y with missing cells (refs #1483)" begin
    @testset "Gamma" begin
        Random.seed!(55)
        Y = abs.(randn(4, 20)) .+ 0.1
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[1, 1] = missing
        fit = fit_gllvm(Ym; family = Gamma(), K = 1, iterations = 120)
        μ = predict(fit, Ym)
        @test size(μ) == size(Ym)
        @test all(isfinite, skipmissing(μ))
        # The placeholder never reaches the fitted values: the same as naming the mask.
        M = .!ismissing.(Ym)
        @test μ == predict(fit, Y; mask = M)
        @test getLV(fit, Ym) == getLV(fit, Y; mask = M)
        @test_throws ArgumentError predict(fit, Ym; mask = trues(size(Y)))
        @test_throws ArgumentError ordination_uncertainty(fit, Ym; n_boot = 2)
    end
    @testset "Binomial" begin
        Random.seed!(57)
        Y = rand(0:1, 4, 40)
        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[3, 5] = missing
        fit = fit_gllvm(Ym; family = Binomial(), K = 1, iterations = 120)
        M = .!ismissing.(Ym)
        p = predict(fit, Ym)
        @test size(p) == size(Ym)
        @test all(isfinite, p)
        @test p == predict(fit, Y; mask = M)
        @test getLV(fit, Ym) == getLV(fit, Y; mask = M)
        @test_throws ArgumentError predict(fit, Ym; mask = trues(size(Y)))
        @test_throws ArgumentError residuals(fit, Ym)
        @test_throws ArgumentError ordination_uncertainty(fit, Ym; n_boot = 2)
        # A `Union` eltype with no `missing` still refuses a fraction rather than rounding it.
        Yf = Matrix{Union{Missing, Float64}}(Y)
        Yf[1, 1] = 0.5
        @test_throws ArgumentError getLV(fit, Yf)
    end
    @testset "Poisson" begin
        Random.seed!(56)
        Y = rand(Poisson(2), 4, 20)
        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[2, 3] = missing
        fit = fit_gllvm(Ym; family = Poisson(), K = 1, iterations = 120)
        λ = predict(fit, Ym)
        @test size(λ) == size(Ym)
        @test all(x -> ismissing(x) || isfinite(x), λ)
    end
end
