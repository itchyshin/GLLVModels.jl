using GLLVModels, LinearAlgebra, Test

@testset "Zero-truncated Poisson structured ranks" begin
    family = TruncatedPoisson()
    for rate in (1e-12, 0.0009, 0.0011, 0.7, 4.0, 800.0)
        terms = GLLVModels._rank_conditional_terms(family, [1.0], [1.0], [rate])
        reference = setprecision(BigFloat, 128) do
            λ = BigFloat(rate)
            m = λ / (-expm1(-λ))
            w = m * (1 + λ - m)
            (1 - m, w, w * (1 - 2 * m * exp(-λ)) + λ * m^2 * exp(-λ))
        end
        for (value, expected) in zip((only(terms.score), only(terms.weight), only(terms.dweight)), reference)
            @test isapprox(value, Float64(expected); rtol=1e-8)
        end
        log_at_one = GLLVModels._glm_logpdf(family, rate, 1.0, 1)
        @test isapprox(log_at_one, log(rate) - rate - log(-expm1(-rate)); atol=1e-14, rtol=1e-12)
    end

    Y = [2 1 3 1 5 2 1 2; 1 2 4 2 1 6 2 3; 3 2 5 1 4 1 1 2]
    K = [0.45^abs(i - j) for i in axes(Y, 2), j in axes(Y, 2)]
    groups = collect(axes(Y, 2))
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 8, 8); groups, name=:tip, rank=1, unique=true)]
    design = GLLVModels._trait_mean_design(size(Y)...)
    θ = GLLVModels._laplace_rank_start(Y, design, sources; family)
    gradient = similar(θ)
    y, trials = vec(Float64.(Y)), ones(length(Y))
    objective(t, g=nothing) = GLLVModels._laplace_rank_fg!(true, g, t, y, trials, design,
        [K, Matrix{Float64}(I, 8, 8)], sources, size(Y, 1); family)
    @test isfinite(objective(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 1e-5
        numerical = (objective(θ + step) - objective(θ - step)) / (2e-5)
        @test isapprox(gradient[i], numerical; atol=2e-7)
    end
    rank_arguments = (; ranks=(phy=[0, 1], tip=[1]), family)
    forced = select_lv(Y, sources; rank_arguments..., criterion=:bic, iterations=0)
    @test length(forced.attempts) == 2
    @test all(row -> row.status == :nonconverged && isfinite(row.bic), forced.attempts)
    @test forced.best === nothing
    @test_throws ArgumentError select_lv(fill(1, size(Y)), sources; rank_arguments..., criterion=:bic)
    @test_throws ArgumentError select_lv(Y .- 1, sources; rank_arguments..., criterion=:bic)
    @test_throws ArgumentError select_lv(Y, sources; rank_arguments..., criterion=:blocked_cv)
end
