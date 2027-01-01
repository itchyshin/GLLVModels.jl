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
        # Binomial Laplace residuals take `missing` and are NaN there (refs #1151).
        @test isnan.(residuals(fit, Ym)) == .!M
        @test_throws ArgumentError ordination_uncertainty(fit, Ym; n_boot = 2)
        # A `Union` eltype with no `missing` still refuses a fraction rather than rounding it.
        Yf = Matrix{Union{Missing, Float64}}(Y)
        Yf[1, 1] = 0.5
        @test_throws ArgumentError getLV(fit, Yf)
    end
    @testset "Binomial AGHQ still takes missing cells" begin
        rng = MersenneTwister(58)
        Y = rand(rng, 0:1, 4, 60)
        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[3, 5] = missing
        Ym[1, 9] = missing
        fit = fit_gllvm(Ym; family = Binomial(), K = 1, aghq = true)
        @test GLLVModels._is_binomial_aghq(fit)
        u = ordination_uncertainty(fit, Ym; n_boot = 3, rng = MersenneTwister(1))
        @test size(u.scores) == (60, 1)
        @test u.n_boot == 3
        @test u.scores == getLV(fit, Ym)
        # Why this is safe: a complete replicate of the training size is read with the training
        # mask, so its values at the unobserved cells do not reach the scores.
        Y0 = copy(Y); Y0[3, 5] = 0; Y0[1, 9] = 0
        Y1 = copy(Y); Y1[3, 5] = 1; Y1[1, 9] = 1
        @test getLV(fit, Y0) == getLV(fit, Y1)
        r = residuals(fit, Ym; rng = MersenneTwister(1))
        @test isnan.(r) == ismissing.(Ym)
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
