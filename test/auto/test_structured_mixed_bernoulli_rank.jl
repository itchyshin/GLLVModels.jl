using GLLVModels
using LinearAlgebra
using Test

@testset "structured Gaussian, Poisson, Exponential and Bernoulli selection" begin
    G = GLLVModels
    Y = [-0.6 -0.3 0.2 0.45 0.6 0.8 -0.25 -0.53;
         2    0    1   5    2   4    1     2;
         0.1  2.0  0.5 3.2  2.0 1.1  2.4   5.2;
         0    1    0   1    1   0    1     0]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    families = [G.Normal(), G.Poisson(), G.Exponential(), G.Bernoulli()]
    sources = [
        SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true),
    ]
    mask = trues(size(Y))
    mask[4, 1] = false
    opts = (; ranks=(phy=[0], tip=[1]), family=families, iterations=0)
    selected = select_lv(Y, sources; opts..., mask, criterion=:bic)
    row = only(selected.attempts)
    @test row.status === :nonconverged
    @test row.nobs == 31
    @test row.npar == 17
    @test row.fit.gaussian_sd == 0.5
    @test isempty(row.fit.shapes)
    @test only(select_lv(Y, sources; opts..., criterion=:bic).attempts).nobs == length(Y)

    unmeasured = copy(Y)
    unmeasured[4, 1] = Inf
    @test only(select_lv(unmeasured, sources; opts..., mask, criterion=:bic).attempts).fit.loglik ==
          row.fit.loglik
    omitted = Matrix{Union{Missing,Float64}}(Y)
    omitted[4, 1] = missing
    @test only(select_lv(omitted, sources; opts..., criterion=:bic).attempts).fit.loglik == row.fit.loglik
    for value in (-1, 0.5, 2, Inf)
        invalid = copy(Y)
        invalid[4, 2] = value
        @test_throws r"Bernoulli.*zero or one.*trait row 4" select_lv(invalid, sources;
            opts..., mask, criterion=:bic)
    end
    @test_throws r"Bernoulli.*both outcomes.*trait row 4" select_lv(vcat(Y[1:3, :], zeros(1, n)),
        sources; opts..., mask, criterion=:bic)
    @test_throws r"Bernoulli.*implicitly uses one trial" select_lv(Y, sources; opts..., mask,
        criterion=:bic, N=1)
    @test_throws r"Bernoulli.*implicitly uses one trial" select_lv(Y, sources; opts...,
        criterion=:bic, N=ones(Int, size(Y)))
    @test_throws DimensionMismatch select_lv(Y, sources;
        ranks=opts.ranks, family=families[1:3], criterion=:bic)
    @test G._mixed_rank_response([G.Normal(), G.Poisson(), G.Bernoulli()], 3).bernoulli == [false, false, true]
    @test_throws ArgumentError G._mixed_rank_response([families[1:3]; G.Binomial()], 4)

    # Fold 1 holds every success of the binary trait. The whole grid must
    # withhold a winner and retain the failure and measured fold counts.
    concentrated = copy(Y)
    concentrated[4, :] .= [1, 1, 0, 1, 0, 0, 0, 0]
    folds = repeat(1:2; inner=4)
    cv = select_lv(concentrated, sources; opts..., mask, criterion=:blocked_cv,
                   site_groups=groups, folds)
    failed = only(cv.attempts).folds[1]
    @test !cv.complete && cv.best === nothing
    @test ismissing(failed.log_score)
    @test occursin(r"Bernoulli.*both outcomes.*trait row 4", failed.message)
    @test (failed.n_train, failed.n_held, failed.groups_train, failed.groups_held) == (16, 15, 2, 2)

    family = G._mixed_rank_response(families, p)
    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    for masked in (false, true)
        observed = masked ? G._masked_canonical_rank_data(family, Y, mask) : nothing
        cells = masked ? observed.cells : eachindex(vec(Y))
        D = design[cells, :]
        θ = G._laplace_rank_start(Y, D, sources; family, observed)
        L = lift[cells, :]
        fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y)[cells], ones(length(cells)),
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

    # Only the Gaussian response has latent variance in this exact comparison.
    covariance = Matrix(Diagonal([0.3, 0.0, 0.0, 0.0]))
    sigma, intercept = 0.5, 0.2
    probability = inv(1 + exp(-intercept))
    for outcome in (0.0, 1.0)
        observations = [-0.2, 5.0, 1.3, outcome]
        point = G._dispersed_rank_mode_value(family, observations, ones(4), ones(4, 1),
                                            covariance, [intercept], [log(sigma)], nothing)
        expected = G.logpdf(G.Normal(intercept, sqrt(0.3 + sigma^2)), observations[1]) +
                   G.logpdf(G.Poisson(exp(intercept)), observations[2]) +
                   G.logpdf(G.Exponential(exp(intercept)), observations[3]) +
                   G.logpdf(G.Bernoulli(probability), outcome)
        @test point !== nothing
        @test point.value ≈ expected atol=1e-11
        @test point.score[4] ≈ outcome - probability atol=1e-12
        @test point.weight[4] ≈ probability * (1 - probability) atol=1e-12
    end
end
