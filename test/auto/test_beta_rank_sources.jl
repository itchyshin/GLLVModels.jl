using GLLVModels
using LinearAlgebra
using Test

@testset "structured Beta log-precision gradients and fits" begin
    Y = [0.19 0.32 0.64 0.20 0.71 0.55 0.49 0.72;
         0.51 0.20 0.46 0.31 0.45 0.53 0.29 0.75;
         0.33 0.35 0.34 0.52 0.77 0.20 0.54 0.45]
    p, n = size(Y)
    groups = repeat(1:(n÷2); inner=2)
    K = [0.6^abs(i-j) for i in 1:(n÷2), j in 1:(n÷2)]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n÷2, n÷2); groups, name=:tip,
                                rank=1, unique=true)]
    kernels = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = GLLVModels._rank_source_span(sources, kernels, p)
    @test lift !== nothing
    family = GLLVModels.Beta(8.0, 1.0)
    design = GLLVModels._trait_mean_design(p, n)
    y = vec(Y)
    trials = ones(length(y))
    start = GLLVModels._laplace_rank_start(Y, design, sources; family)
    fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(
        F, G, theta, y, trials, design, projected, sources, p; family, lift)
    for theta in (start, start + 0.2sin.(eachindex(start)))
        gradient = similar(theta)
        @test isfinite(fg!(true, gradient, theta))
        for j in eachindex(theta)
            step = zeros(length(theta))
            step[j] = 1e-5
            numeric = (fg!(true, nothing, theta + step) - fg!(true, nothing, theta - step)) / 2e-5
            @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
        end
    end
    short = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=0)
    @test short.precisions ≈ fill(family.α, p)
    @test isempty(short.sizes) && isempty(short.shapes)
    alternate = GLLVModels._fit_laplace_rank_sources(Y; sources, family=GLLVModels.Beta(8, 3), iterations=0)
    @test alternate.loglik == short.loglik
    fit = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=90)
    fresh = similar(fit.parameters)
    @test fit.loglik > short.loglik && fit.loglik ≈ -fg!(true, fresh, fit.parameters)
    @test fit.gradient_norm ≈ norm(fresh, Inf)
    @test GLLVModels.nobs(fit) == length(Y)
    @test GLLVModels.dof(fit) == 5p
    @test length(fit.precisions) == p && all(>(0), fit.precisions)
    @test maximum(fit.precisions) > minimum(fit.precisions)
    @test isdiag(fit.trait_covariances[1]) && all(>(0), diag(fit.trait_covariances[1]))
    options = (; family, ranks=(phy=[0], tip=[1]), site_groups=groups)
    grid = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    attempt = only(grid.attempts)
    @test attempt.nobs == length(Y) && attempt.npar == 5p
    @test attempt.bic ≈ -2attempt.loglik + log(length(Y))*attempt.npar
    @test attempt.bic_sites ≈ -2attempt.loglik + log(n÷2)*attempt.npar
    @test attempt.status === :nonconverged && grid.best === nothing
    @test_throws ArgumentError select_lv(Y, sources; family, ranks=(phy=[0],), criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, N=ones(p, n))
    for rejected in (0.0, 1.0, 1e-15, 1 - 1e-15, NaN)
        @test_throws ArgumentError select_lv(fill(rejected, p, n), sources; options..., criterion=:bic)
    end

    @test GLLVModels._beta_rank_diagnostic(short, p) === nothing
    @test GLLVModels._beta_rank_diagnostic((; precisions=[1.0, Inf, 2.0]), p) !== nothing
    @test GLLVModels._beta_rank_diagnostic((; precisions=[1.0, 2e8, 2.0]), p) === nothing
    flagged = GLLVModels.LaplaceRankSourcesFit(fit.beta, fit.trait_covariances, fit.parameters,
        fit.loglik, fit.observations, true, 0.0, 0, NamedTuple[], Float64[], Float64[], [1e-6, 2.0, 1e5])
    result = GLLVModels._select_structured_ranks(_ -> flagged, sources, (phy=[0],);
        criterion=:bic, ntraits=p, cells=length(Y), sites=n÷2,
        check_fit=(fit, _) -> GLLVModels._beta_rank_diagnostic(fit, p))
    row = only(result.attempts)
    @test row.status === :diagnostic_failure
    @test endswith(row.message, "trait rows 1")
    @test isfinite(row.bic) && row.fit === flagged
    @test result.best === nothing
end

@testset "Beta logit blocked fold eligibility" begin
    family = GLLVModels.Beta(12.0, 1.0)
    Y = [0.19 0.32 0.64 0.20 0.71 0.55 0.49 0.72;
         0.51 0.20 0.46 0.31 0.45 0.53 0.29 0.75;
         0.33 0.35 0.34 0.52 0.77 0.20 0.54 0.45]
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    K = [0.7^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    ranks = (phy=[0], tip=[1])
    options = (; ranks, family, criterion=:blocked_cv, site_groups=groups, iterations=0)
    @test_throws ArgumentError select_lv(Y, sources; ranks, family, folds, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; options..., folds=repeat(1:2, 4))
    @test_throws ArgumentError select_lv(Y, sources; options..., folds, N=ones(Int, size(Y)))
    masked = Matrix{Union{Missing, Float64}}(Y)
    masked[1, 1] = missing
    observed_only = select_lv(masked, sources; options..., folds)
    @test !observed_only.complete && observed_only.best === nothing
    @test [(r.n_train, r.n_held) for r in only(observed_only.attempts).folds] == [(12, 11), (11, 12)]
    for value in (0.0, 1.0, 0.5e-12, 1-0.5e-12)
        invalid = copy(Y)
        invalid[1, 1] = value
        @test_throws ArgumentError select_lv(invalid, sources; options..., folds)
    end

    one_group = select_lv(Y, sources; options..., folds=repeat([1, 2, 2, 2]; inner=2))
    @test occursin("at least two groups", only(one_group.attempts).folds[2].message)
    @test !one_group.complete && one_group.best === nothing
    unfinished = select_lv(Y, sources; options..., folds)
    @test length(only(unfinished.attempts).folds) == 2
    @test all(row -> ismissing(row.log_score) && occursin("did not converge", row.message),
              only(unfinished.attempts).folds)
    @test !unfinished.complete && unfinished.best === nothing
end

@testset "Beta signed observed weights and clamp fence" begin
    y = [0.002, 0.004, 0.006, 0.009]
    design = ones(4, 1)
    family = GLLVModels.Beta(10.0, 1.0)
    trials = ones(4)
    covariance = 1e-4 .* Matrix{Float64}(I, 4, 4)
    result = GLLVModels._dispersed_rank_mode_value(family, y, trials, design, covariance,
                                                    [2.0], [log(10.0)], nothing)
    @test result !== nothing
    @test all(<(0), result.weight) && isposdef(result.curvature)
    source = SourceCovariance(Matrix{Float64}(I, 4, 4); groups=1:4, name=:tip, mode=:indep)
    theta = [2.0, log(0.01), log(10.0)]
    fg!(F, G, theta) = GLLVModels._laplace_rank_fg!(
        F, G, theta, y, trials, design, [source.covariance], [source], 1; family)
    gradient = similar(theta)
    @test isfinite(fg!(true, gradient, theta))
    for j in eachindex(theta)
        step = zeros(length(theta))
        step[j] = 1e-5
        numeric = (fg!(true, nothing, theta + step) - fg!(true, nothing, theta - step)) / 2e-5
        @test gradient[j] ≈ numeric atol=1e-6 rtol=1e-6
    end
    @test GLLVModels._dispersed_rank_mode_value(family, y, trials, design, covariance,
                                                [15.0], [log(10.0)], nothing) === nothing
end

@testset "Beta predictive mode retains signed curvature" begin
    family = GLLVModels.Beta(12.0, 1.0)
    y = [0.58, 0.95, 0.35]
    X = Matrix{Float64}(I, 3, 3)
    covariance = 0.25 .* [0.7^abs(i-j) for i in 1:3, j in 1:3]
    eta = [-0.15, -3.0, 0.5]
    log_precision = log.([5.0, 5.0, 9.0])
    point = GLLVModels._dispersed_rank_mode_value(family, y, ones(3), X, covariance,
                                                  eta, log_precision, nothing; allow_roundoff_psd=true)
    @test point !== nothing
    @test minimum(point.weight) < -0.9 && isposdef(point.curvature)
    @test point.value ≈ -12.1048397550395 atol=1e-10

    # Three measured rows from a two-trait matrix, with the second measured
    # response belonging to the same trait as the first.
    Y = [0.58 0.95 NaN; NaN NaN 0.35]
    observed = GLLVModels._masked_canonical_rank_data(family, Y, isfinite.(Y))
    @test observed.traits == [1, 1, 2]
    masked = GLLVModels._masked_dispersed_rank_point(family, observed.y, observed.trials,
        X, covariance, eta, log.([5.0, 9.0]), nothing, observed.traits)
    @test masked !== nothing
    @test masked.precisions ≈ [5.0, 5.0, 9.0]
    @test minimum(masked.weight) < -0.9 && isposdef(masked.curvature)
    @test masked.value ≈ point.value atol=1e-12

    boundary = [0.25 0.25 0.0; 0.25 nextfloat(0.25, -1) 0.0; 0.0 0.0 0.25]
    @test GLLVModels._dispersed_rank_mode_value(family, y, ones(3), X, boundary,
                                                eta, log_precision, nothing) === nothing
    rounded = GLLVModels._dispersed_rank_mode_value(family, y, ones(3), X, boundary,
                                     eta, log_precision, nothing; allow_roundoff_psd=true)
    @test rounded !== nothing && isfinite(rounded.value)
end

@testset "Beta log-precision score at high precision" begin
    mean, y, precision = 0.5, 0.5001, 1e5
    log_precision = log(precision)
    log_density(x) = GLLVModels._beta_logker(mean, exp(x), y)
    numeric = (log_density(log_precision + 1e-5) - log_density(log_precision - 1e-5)) / 2e-5
    @test GLLVModels._beta_rank_precision_score(mean, precision, y) ≈ numeric atol=1e-8
end
