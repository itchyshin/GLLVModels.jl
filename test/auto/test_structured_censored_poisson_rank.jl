using GLLVModels, LinearAlgebra, Test

@testset "Right-censored Poisson rank derivatives" begin
    family = GLLVModels.CensoredPoisson()
    for (y, limit, rate) in ((0, 0, 0.3), (5, 0, 3.4), (6, 6, 0.05),
                             (6, 6, 4.0), (2, 2, 10.0), (8, 8, 25.0))
        terms = GLLVModels._censored_rank_cell_terms(y, limit, rate)
        lograte = log(rate)
        h = 1e-5
        upper, lower = exp(lograte + h), exp(lograte - h)
        density(μ) = GLLVModels._glm_logpdf(family, μ, limit, y)
        weight(μ) = GLLVModels._glm_weight(family, μ, limit, μ)
        @test isapprox(terms.score, (density(upper) - density(lower)) / (2h); atol=1e-8)
        @test terms.weight == weight(rate)
        @test isapprox(terms.dweight, (weight(upper) - weight(lower)) / (2h); atol=1e-8)
    end
    Y = [0 2 3 5 4 3; 1 3 2 0 2 4; 3 1 4 2 5 0]
    N = [0 0 3 5 0 0; 0 3 0 0 0 4; 3 0 4 0 5 0]
    p, n = size(Y)
    groups = collect(axes(Y, 2))
    K = [0.45^abs(i-j) for i in groups, j in groups]
    tip = Matrix{Float64}(I, n, n)
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(tip; groups, name=:tip, rank=1, unique=true)]
    design = GLLVModels._trait_mean_design(p, n)
    theta = GLLVModels._laplace_rank_start(Y, design, sources; family=GLLVModels.Poisson())
    y, limits = vec(Float64.(Y)), vec(Float64.(N))
    gradient = similar(theta)
    objective(t, g=nothing) = GLLVModels._laplace_rank_fg!(true, g, t, y, limits,
        design, [K, tip], sources, p; family)
    @test isfinite(objective(theta, gradient))
    for k in eachindex(theta)
        step = zeros(length(theta))
        step[k] = 1e-5
        numerical = (objective(theta + step) - objective(theta - step)) / (2e-5)
        @test isapprox(gradient[k], numerical; atol=2e-6)
    end

    options = (; ranks=(phy=[0, 1], tip=[1]), criterion=:bic, iterations=0)
    result = select_lv(Y, sources; options..., family, N)
    @test length(result.attempts) == 2
    @test result.best === nothing
    @test all(row -> row.nobs == length(Y) && row.status === :nonconverged, result.attempts)
    @test all(row -> isapprox(row.bic, -2row.loglik + log(length(Y))*row.npar), result.attempts)
    uncensored = select_lv(Y, sources; options..., family, N=zeros(Int, size(N)))
    ordinary = select_lv(Y, sources; options..., family=GLLVModels.Poisson())
    @test all(isapprox(a.loglik, b.loglik; atol=1e-10, rtol=0)
              for (a, b) in zip(uncensored.attempts, ordinary.attempts))
    invalid = copy(N)
    invalid[1, 3] = 2
    @test_throws ArgumentError select_lv(Y, sources; options..., family, N=invalid)
    invalid = Float64.(N)
    invalid[1, 3] = 2.5
    @test_throws ArgumentError select_lv(Y, sources; options..., family, N=invalid)
    @test_throws ArgumentError select_lv(Y, sources; options..., family)
    positive = Y .+ 1
    all_censored = zeros(Int, size(N))
    all_censored[1, :] = positive[1, :]
    @test_throws ArgumentError select_lv(positive, sources; options..., family, N=all_censored)
    @test_throws ArgumentError select_lv(Y, sources; ranks=options.ranks, family, N, criterion=:blocked_cv)
end
