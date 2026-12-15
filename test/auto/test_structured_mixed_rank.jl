using GLLVModels
using LinearAlgebra
using Test

@testset "structured mixed Gaussian and Poisson selection" begin
    G = GLLVModels
    Y = [-0.6 -0.3 0.2 0.45 0.6 0.8 -0.25 -0.53;
         2    0    1   5    2   4    1     2;
         1    0    3   4    2   1    2     5]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    families = [G.Normal(), G.Poisson(), G.Poisson()]
    internal = G._mixed_rank_response(families, p)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family=internal)
    trials = ones(length(Y))
    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), trials,
        design, reduced, sources, p; family=internal, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    @test length(θ) == 13
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=5e-6 rtol=5e-6
    end

    # Exact marginal likelihood when the Gaussian cells have independent
    # latent variance and the Poisson cells have no latent contribution.
    independent = G._mixed_rank_response([G.Normal(), G.Poisson()], 2)
    covariance = Matrix(Diagonal([0.3, 0.0, 0.5, 0.0]))
    observations = [-0.2, 0.0, -0.8, 5.0]
    sigma = 0.5
    intercept = 0.2
    point = G._dispersed_rank_mode_value(independent, observations, ones(4), ones(4, 1),
                                        covariance, [intercept], [log(sigma)], nothing)
    expected = G.logpdf(G.Normal(intercept, sqrt(0.3 + sigma^2)), observations[1]) +
               G.logpdf(G.Normal(intercept, sqrt(0.5 + sigma^2)), observations[3]) +
               sum(G.logpdf.(G.Poisson(exp(intercept)), observations[[2, 4]]))
    @test point !== nothing
    @test point.value ≈ expected atol=1e-11

    result = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family=families, iterations=0)
    row = only(result.attempts)
    @test row.status === :nonconverged
    @test row.nobs == length(Y) && row.npar == length(θ)
    @test row.fit.gaussian_sd == 0.5
    @test result.best === nothing
    @test_throws DimensionMismatch select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                              family=families[1:2])
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family=reverse(families))
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv,
                                         family=families)
    folds = repeat(1:2; inner=4)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv,
                                         family=families, site_groups=groups,
                                         folds=[1, 2, 1, 1, 2, 2, 2, 2])
    blocked = select_lv(Y, sources; ranks=(phy=0:1,), criterion=:blocked_cv,
                         family=families, site_groups=groups, folds, iterations=0)
    @test blocked.best === nothing && !blocked.complete
    @test all(row -> row.status === :incomplete && all(f -> ismissing(f.log_score), row.folds), blocked.attempts)

    two_groups = repeat(1:2; inner=4)
    shared = SourceCovariance([1.0 0.7; 0.7 1.0]; groups=two_groups, name=:phy, mode=:indep)
    insufficient = select_lv(Y, [shared]; ranks=(phy=[0],), criterion=:blocked_cv,
                              family=families, folds=two_groups, site_groups=two_groups)
    @test insufficient.best === nothing && !insufficient.complete
    @test all(f -> ismissing(f.log_score) && occursin("at least two groups", f.message),
              only(insufficient.attempts).folds)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family=families, N=ones(size(Y)))
    missing_trait = trues(size(Y))
    missing_trait[1, :] .= false
    @test_throws r"trait 1 .*has no observed cell" select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                                 family=families, mask=missing_trait)

    A = zeros(n, n)
    A[1, 2] = A[2, 1] = 0.2
    confounded = [SourceCovariance(Matrix(I + A); groups=1:n, name=:phy, mode=:indep),
                  SourceCovariance(Matrix(I - A); groups=1:n, name=:tip, mode=:indep)]
    refused = select_lv(Y, confounded; ranks=(phy=[0],), criterion=:bic, family=families)
    @test refused.best === nothing
    @test occursin("residual variance is aliased", only(refused.attempts).message)

    two_traits = Y[1:2, :]
    two_families = families[1:2]
    identity = Matrix{Float64}(I, n, n)
    common_latent = SourceCovariance(identity; groups=1:n, name=:tip, rank=1, unique=true, common=true)
    aliased = select_lv(two_traits, [common_latent]; ranks=(tip=[1],), criterion=:bic,
                        family=two_families, iterations=0)
    @test aliased.best === nothing
    @test occursin("residual variance is aliased", only(aliased.attempts).message)
    common_independent = SourceCovariance(identity; groups=1:n, name=:tip, mode=:indep, common=true)
    admissible = select_lv(two_traits, [common_independent]; ranks=(tip=[0],), criterion=:bic,
                           family=two_families, iterations=0)
    @test only(admissible.attempts).status === :nonconverged
end

@testset "Mixed held-block score uses training parameters and a joint density" begin
    G = GLLVModels
    Y = [0.3 -0.65; 2.0 5.0]
    family = G._mixed_rank_response([G.Normal(), G.Poisson()], 2)
    source = SourceCovariance([1.0 0.75; 0.75 1.0]; groups=1:2, name=:tip, mode=:indep)
    design = G._trait_mean_design(2, 2)
    beta = [-0.15, log(2.6)]
    covariance = 0.55 .* [1.0 0.55; 0.55 1.0]
    function training_fit(data, restricted, train_design)
        @test data == reshape([0.3, 2.0], 2, 1)
        @test size(restricted[1].projection, 1) == 1
        @test train_design == Matrix{Float64}(I, 2, 2)
        return G.LaplaceRankSourcesFit(beta, [covariance], Float64[], -2.75467616060213,
            2, true, 0.0, 1, NamedTuple[], Float64[], Float64[], Float64[], Float64[], 0.6)
    end
    evaluate(data) = G._structured_dispersed_cv_score(data, design, [1], [source], training_fit, family)
    @test evaluate(Y) ≈ -3.87624951260333 atol=1e-9
    @test evaluate([0.3 0.45; 2.0 5.0]) ≈ -3.40404499078897 atol=1e-9
    @test evaluate([0.3 -0.65; 2.0 8.0]) ≈ -5.48624928235838 atol=1e-9
end
