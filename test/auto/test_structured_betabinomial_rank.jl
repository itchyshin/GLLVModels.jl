using GLLVModels, LinearAlgebra, Test

@testset "structured beta-binomial trials and signed-curvature gradients" begin
    G = GLLVModels
    Y = [0 2 3 0 2 3 1 4; 8 4 5 5 4 7 3 9; 7 10 5 8 12 10 7 5]
    p, n = size(Y)
    N = [12 + mod(t+i, 4) for t in 1:p, i in 1:n]
    groups = repeat(1:4; inner=2)
    family = BetaBinom(4.0)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family, N)
    θ[1] = 5.0
    shaped = G._source_trait_covariances(sources, p, θ[p+1:end-p])
    covariance = sum(kron(K, B) for (K, B) in zip(reduced, shaped))
    point = G._dispersed_rank_mode_value(family, vec(Y), vec(N), design, covariance,
                                         θ[1:p], θ[end-p+1:end], lift)
    @test point !== nothing
    @test any(<(0), point.weight)
    floored = cholesky(Symmetric(I + point.loading' * (max.(point.weight, 1e-8) .* point.loading)))
    @test abs(logdet(floored) - logdet(point.curvature)) > 0.01

    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), vec(N),
        design, reduced, sources, p; family, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=6e-6 rtol=6e-6
    end

    model = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, N, iterations=0)
    candidate = only(model.attempts)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 5p
    @test candidate.status === :nonconverged
    @test model.best === nothing
    @test G._betabinomial_rank_diagnostic((; precisions=[9999.0, 3.0, 2.0]), p) === nothing
    @test occursin("binomial-limit", G._betabinomial_rank_diagnostic((; precisions=[1e4, 3.0, 2.0]), p))
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family, N=ones(Int, p, n))
end
