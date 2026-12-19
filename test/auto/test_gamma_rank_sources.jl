using GLLVModels
using LinearAlgebra
using Test

@testset "structured Gamma log-shape gradients and fits" begin
    Y = [0.8 2.2 4.6 0.6 5.8 1.9 2.1 5.5;
         3.4 0.7 2.7 1.8 2.0 2.9 1.1 6.2;
         1.2 1.1 0.9 3.0 7.1 0.7 2.9 2.0]
    p, n = size(Y)
    groups = repeat(1:(n÷2); inner=2)
    K = [0.6^abs(i-j) for i in 1:(n÷2), j in 1:(n÷2)]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, n÷2, n÷2); groups, name=:tip,
                                rank=1, unique=true)]
    kernels = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = GLLVModels._rank_source_span(sources, kernels, p)
    @test lift !== nothing
    family = GLLVModels.Gamma(2.0, 1.0)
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
    @test short.shapes ≈ fill(family.α, p)
    @test isempty(short.sizes)
    alternate = GLLVModels._fit_laplace_rank_sources(Y; sources, family=GLLVModels.Gamma(2, 3), iterations=0)
    @test alternate.loglik == short.loglik
    fit = GLLVModels._fit_laplace_rank_sources(Y; sources, family, iterations=80)
    fresh = similar(fit.parameters)
    @test fit.loglik > short.loglik && fit.loglik ≈ -fg!(true, fresh, fit.parameters)
    @test fit.gradient_norm ≈ norm(fresh, Inf)
    @test GLLVModels.nobs(fit) == length(Y)
    @test GLLVModels.dof(fit) == 5p
    @test length(fit.shapes) == p && all(>(0), fit.shapes)
    @test maximum(fit.shapes) > minimum(fit.shapes)
    @test isdiag(fit.trait_covariances[1]) && all(>(0), diag(fit.trait_covariances[1]))
    options = (; family, ranks=(phy=[0], tip=[1]), site_groups=groups)
    grid = select_lv(Y, sources; options..., criterion=:bic, iterations=0)
    attempt = only(grid.attempts)
    @test attempt.nobs == length(Y) && attempt.npar == 5p
    @test attempt.bic ≈ -2attempt.loglik + log(length(Y))*attempt.npar
    @test attempt.bic_sites ≈ -2attempt.loglik + log(n÷2)*attempt.npar
    @test attempt.status === :nonconverged && grid.best === nothing
    @test_throws ArgumentError select_lv(Y, sources; family, ranks=(phy=[0],), criterion=:blocked_cv)
    blocked = (; options..., criterion=:blocked_cv, iterations=0)
    @test_throws ArgumentError select_lv(Y, sources; blocked..., folds=repeat(1:2, n÷2))
    @test_throws ArgumentError select_lv(Y, sources; blocked..., folds=repeat(1:2; inner=n÷2), N=ones(p, n))
    masked = Matrix{Union{Missing,Float64}}(Y)
    masked[1, 1] = missing
    measured = select_lv(masked, sources; blocked..., folds=repeat(1:2; inner=n÷2))
    @test measured.observation_mask == .!ismissing.(masked)
    @test [(f.n_train, f.n_held) for f in only(measured.attempts).folds] == [(12, 11), (11, 12)]
    sparse_training = select_lv(Y, sources; blocked..., folds=[1, 1, 2, 2, 2, 2, 2, 2])
    scores = only(sparse_training.attempts).folds
    @test length(scores) == 2 && all(ismissing(row.log_score) for row in scores)
    @test occursin("at least two groups", only(filter(row -> row.fold == 2, scores)).message)
    @test !sparse_training.complete && sparse_training.best === nothing
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, N=ones(p, n))
    @test_throws ArgumentError select_lv(Y .- minimum(Y), sources; options..., criterion=:bic)
    @test_throws ArgumentError select_lv(fill(Inf, p, n), sources; options..., criterion=:bic)
    @test_throws ArgumentError select_lv(fill(big"1e400", p, n), sources; options..., criterion=:bic)

    @test GLLVModels._gamma_rank_diagnostic(short, p) === nothing
    @test GLLVModels._gamma_rank_diagnostic((; shapes=[1.0, Inf, 2.0]), p) !== nothing
    @test GLLVModels._structured_dispersed_cv_diagnostic(family, short, p) === nothing
    @test GLLVModels._structured_dispersed_cv_diagnostic(family, (; shapes=[1e-6, 2.0, 1e5]), p) !== nothing
    flagged = GLLVModels.LaplaceRankSourcesFit(fit.beta, fit.trait_covariances, fit.parameters,
        fit.loglik, fit.observations, true, 0.0, 0, NamedTuple[], Float64[], [1e-6, 2.0, 1e5])
    result = GLLVModels._select_structured_ranks(_ -> flagged, sources, (phy=[0],);
        criterion=:bic, ntraits=p, cells=length(Y), sites=n÷2,
        check_fit=(fit, _) -> GLLVModels._gamma_rank_diagnostic(fit, p))
    row = only(result.attempts)
    @test row.status === :diagnostic_failure
    @test occursin("trait rows 1, 3", row.message)
    @test isfinite(row.bic) && row.fit === flagged
    @test result.best === nothing
end

@testset "Gamma log-shape score at high shape" begin
    mean, y, shape = 2.0, 2.001, 5e4
    log_shape = log(shape)
    log_density(x) = GLLVModels._gamma_logker(mean, exp(x), y)
    numeric = (log_density(log_shape + 1e-5) - log_density(log_shape - 1e-5)) / 2e-5
    @test GLLVModels._gamma_rank_shape_score(mean, shape, y) ≈ numeric atol=1e-8
end

@testset "Gamma predictive mode at a covariance rounding boundary" begin
    family = GLLVModels.Gamma(2.0, 1.0)
    score(covariance; allow_roundoff_psd=false) = GLLVModels._dispersed_rank_mode_value(
        family, [1.0, 2.0], ones(2), ones(2, 1), covariance, [0.1], [log(2.0)], nothing;
        allow_roundoff_psd)
    rounded = [1.0 1.0; 1.0 prevfloat(1.0)]
    @test score(rounded) === nothing
    point = score(rounded; allow_roundoff_psd=true)
    singular = score(ones(2, 2); allow_roundoff_psd=true)
    @test point.value ≈ singular.value atol=1e-12 rtol=0
    @test score([1.0 1.0; 1.0 0.99]; allow_roundoff_psd=true) === nothing
end
