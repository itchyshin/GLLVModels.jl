using GLLVModels
using LinearAlgebra
using Test

@testset "structured Gaussian, Poisson and Exponential selection" begin
    G = GLLVModels
    Y = [-0.6 -0.3 0.2 0.45 0.6 0.8 -0.25 -0.53;
         2    0    1   5    2   4    1     2;
         0.1  2.0  0.5 3.2  2.0 1.1  2.4   5.2]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    families = [G.Normal(), G.Poisson(), G.Exponential()]
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    mask = trues(size(Y))
    mask[3, 1] = false
    opts = (; ranks=(phy=[0], tip=[1]), criterion=:bic, family=families, iterations=0)
    selected = select_lv(Y, sources; opts..., mask)
    row = only(selected.attempts)
    @test row.status === :nonconverged
    @test row.nobs == 23
    @test row.npar == 13
    @test row.fit.gaussian_sd == 0.5
    @test isempty(row.fit.shapes)

    unmeasured = copy(Y)
    unmeasured[3, 1] = Inf
    @test only(select_lv(unmeasured, sources; opts..., mask).attempts).fit.loglik == row.fit.loglik
    with_missing = Matrix{Union{Missing,Float64}}(Y)
    with_missing[3, 1] = missing
    @test only(select_lv(with_missing, sources; opts...).attempts).fit.loglik == row.fit.loglik
    for value in (0.0, -0.1, Inf)
        invalid = copy(Y)
        invalid[3, 2] = value
        @test_throws r"positive finite.*trait row 3" select_lv(invalid, sources; opts..., mask)
    end
    @test G._mixed_rank_response([G.Normal(), G.Exponential()], 2).exponential == [false, true]
    @test G._mixed_rank_response([G.Poisson(), G.Exponential()], 2).exponential == [false, true]
    @test_throws ArgumentError G._mixed_rank_response([G.Poisson(), G.Exponential(), G.Gamma()], 3)

    family = G._mixed_rank_response(families, p)
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    for masked in (false, true)
        observed = masked ? G._masked_canonical_rank_data(family, Y, mask) : nothing
        cells = masked ? observed.cells : eachindex(vec(Y))
        D = design[cells, :]
        θ = G._laplace_rank_start(Y, D, sources; family, observed)
        trials = ones(length(cells))
        L = lift[cells, :]
        fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y)[cells], trials,
            D, reduced, sources, p; family, lift=L, observed)
        gradient = similar(θ)
        @test isfinite(fg(θ, gradient))
        @test length(θ) == row.npar
        for i in eachindex(θ)
            step = zeros(length(θ))
            step[i] = 2e-5
            @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=5e-6 rtol=5e-6
        end
    end

    # Marginal Gaussian variance adds in quadrature. The Poisson count
    # of five and positive measurement have independent exact densities.
    observations = [-0.2, 5.0, 1.3]
    covariance = Matrix(Diagonal([0.3, 0.0, 0.0]))
    sigma = 0.5
    intercept = 0.2
    point = G._dispersed_rank_mode_value(family, observations, ones(3), ones(3, 1),
                                        covariance, [intercept], [log(sigma)], nothing)
    expected = G.logpdf(G.Normal(intercept, sqrt(0.3 + sigma^2)), observations[1]) +
               G.logpdf(G.Poisson(exp(intercept)), observations[2]) +
               G.logpdf(G.Exponential(exp(intercept)), observations[3])
    @test point !== nothing
    @test point.value ≈ expected atol=1e-11
end
