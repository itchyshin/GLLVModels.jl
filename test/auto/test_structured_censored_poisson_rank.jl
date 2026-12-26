using GLLVModels, LinearAlgebra, Test

@testset "Bounded continuation after a censored Poisson gradient stall" begin
    continuation = GLLVModels._masked_censored_stall_options
    attempt(termination, gradient) = (; diagnostic=(; termination), gradient)
    g_tol = 1e-6
    stalled = attempt("NoObjectiveChange", 1.5e-6)
    options = continuation(stalled, g_tol, 500)
    @test options.g_abstol == g_tol
    @test options.iterations == 60
    @test options.successive_f_tol == 8
    @test continuation(attempt("NoXChange", 1.5e-6), g_tol, 12).iterations == 12
    @test continuation(nothing, g_tol, 500) === nothing
    @test continuation(attempt("IterationLimit", 1.5e-6), g_tol, 500) === nothing
    @test continuation(attempt("NoObjectiveChange", g_tol), g_tol, 500) === nothing
    @test continuation(attempt("NoObjectiveChange", 2e-4), g_tol, 500) === nothing
    @test continuation(attempt("NoObjectiveChange", NaN), g_tol, 500) === nothing
end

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

@testset "Right-censored Poisson blocked fold eligibility" begin
    family = GLLVModels.CensoredPoisson()
    Y = [0 2 4 5 4 3 1 2; 1 3 2 0 2 4 1 3; 3 1 4 2 5 0 3 1]
    N = [0 2 4 0 0 3 0 0; 0 3 0 0 0 4 0 0; 3 0 4 0 5 0 3 0]
    groups = repeat(1:4; inner=2)
    K = [0.6^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    ranks = (phy=[0], tip=[1])
    options = (; ranks, family, criterion=:blocked_cv, site_groups=groups, iterations=0)
    folds = repeat(1:2; inner=4)
    @test_throws ArgumentError select_lv(Y, sources; ranks, family, N, folds, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; options..., N, folds=repeat(1:2, 4))
    @test_throws ArgumentError select_lv(Y, sources; options..., N=N[:, 2:end], folds)
    invalid = copy(N)
    invalid[1, 1] = 1
    @test_throws ArgumentError select_lv(Y, sources; options..., N=invalid, folds)
    single_group = select_lv(Y, sources; options..., N, folds=repeat([1, 2, 2, 2]; inner=2))
    @test occursin("at least two groups", only(single_group.attempts).folds[2].message)
    @test !single_group.complete && single_group.best === nothing

    weak = copy(N)
    weak[1, 5:8] = Y[1, 5:8]
    failed = select_lv(Y, sources; options..., N=weak, folds)
    @test length(only(failed.attempts).folds) == 2
    @test occursin("requires an exact count", only(failed.attempts).folds[1].message)
    @test !failed.complete && failed.best === nothing
    fully_censored = select_lv(Y .+ 1, sources; options..., N=Y .+ 1, folds)
    @test !fully_censored.complete && fully_censored.best === nothing
    @test all(row -> ismissing(row.log_score) && occursin("requires an exact count", row.message),
              only(fully_censored.attempts).folds)

    no_events, no_limits = copy(Y), copy(N)
    no_events[2, 5:8] .= 0
    no_limits[2, 5:8] .= 0
    zero_training = select_lv(no_events, sources; options..., N=no_limits, folds)
    @test occursin("positive count or censor limit", only(zero_training.attempts).folds[1].message)
end

@testset "Measured cells in structured right-censored Poisson selection" begin
    G = GLLVModels
    family = G.CensoredPoisson()
    Y = [0 2 4 5 4 3 1 2; 1 3 2 0 2 4 1 3; 3 1 4 2 5 0 3 1]
    N = [0 2 4 0 0 3 0 0; 0 3 0 0 0 4 0 0; 3 0 4 0 5 0 3 0]
    groups = repeat(1:4; inner=2)
    folds = repeat(1:2; inner=4)
    K = [0.6^abs(i-j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)]
    ranks = (phy=[0], tip=[1])
    opts = (; ranks, family, iterations=0, site_groups=groups)
    mask = trues(size(Y))
    mask[1, 1] = mask[2, 2] = false
    masked_Y, masked_N = Matrix{Union{Missing,Int}}(Y), Matrix{Union{Missing,Int}}(N)
    masked_Y[1, 1], masked_N[1, 1] = missing, -50
    masked_Y[2, 2], masked_N[2, 2] = -50, missing
    result = select_lv(masked_Y, sources; opts..., criterion=:bic, N=masked_N)
    @test result.observation_mask == mask
    row = only(result.attempts)
    @test row.status === :nonconverged && result.best === nothing
    @test row.nobs == count(mask) == 22
    @test row.npar == 12
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(4) * row.npar
    @test isdiag(row.fit.trait_covariances[1]) && all(>(0), diag(row.fit.trait_covariances[1]))
    explicit = select_lv(Y, sources; opts..., criterion=:bic, N, mask)
    @test only(explicit.attempts).fit.parameters == row.fit.parameters
    with_mask = select_lv(masked_Y, sources; opts..., criterion=:bic, N=masked_N, mask=trues(size(Y)))
    @test with_mask.observation_mask == mask
    @test only(with_mask.attempts).loglik == row.loglik
    without_group = copy(mask)
    without_group[:, 3:4] .= false
    group_bic = select_lv(Y, sources; opts..., criterion=:bic_sites, N, mask=without_group)
    group_row = only(group_bic.attempts)
    @test group_row.nobs == count(without_group) == 16
    @test group_row.bic_sites ≈ -2group_row.loglik + log(3) * group_row.npar

    bad_N = copy(masked_N)
    bad_N[2, 6] = 3
    @test_throws ArgumentError select_lv(masked_Y, sources; opts..., criterion=:bic, N=bad_N)
    bad_N[2, 6] = -1
    @test_throws ArgumentError select_lv(masked_Y, sources; opts..., criterion=:bic, N=bad_N)
    bad_N = Float64.(N)
    bad_N[2, 6] = 3.5
    @test_throws ArgumentError select_lv(Y, sources; opts..., criterion=:bic, N=bad_N, mask)
    @test_throws ArgumentError select_lv(Y, sources; opts..., criterion=:bic, N=N[:, 1:7], mask)
    @test_throws DimensionMismatch select_lv(Y, sources; opts..., criterion=:bic, N, mask=mask[:, 1:7])
    @test_throws ArgumentError select_lv(Y, sources; opts..., criterion=:bic, N, mask=Int.(mask))
    zero_limits = select_lv(Y, sources; opts..., criterion=:bic, N=zeros(size(N)), mask)
    ordinary = select_lv(Y, sources; ranks, site_groups=groups, iterations=0,
                         criterion=:bic, family=G.Poisson(), mask)
    @test only(ordinary.attempts).loglik ≈ only(zero_limits.attempts).loglik atol=1e-10 rtol=0
    no_missing = select_lv(Y, sources; opts..., criterion=:bic, N=Matrix{Union{Missing,Int}}(N))
    complete = select_lv(Y, sources; opts..., criterion=:bic, N)
    @test only(no_missing.attempts).loglik == only(complete.attempts).loglik

    cv(Y, N; kw...) = select_lv(Y, sources; opts..., criterion=:blocked_cv, N, folds, kw...)
    blocked = cv(masked_Y, masked_N)
    rows = only(blocked.attempts).folds
    @test [(r.n_train, r.n_held) for r in rows] == [(12, 10), (10, 12)]
    @test all(r -> (r.groups_train, r.groups_held) == (2, 2), rows)
    @test !blocked.complete && blocked.best === nothing
    @test fit_gllvm(masked_Y, sources; opts..., criterion=:blocked_cv, N=masked_N, folds) === nothing

    exact_missing = copy(N)
    exact_missing[1, 5:8] = Y[1, 5:8]
    failed = cv(Y, exact_missing; mask)
    @test !failed.complete && failed.best === nothing
    @test occursin("trait row 1 requires an exact count", only(failed.attempts).folds[1].message)
    all_tails = cv(Y .+ 1, Y .+ 1; mask)
    @test all(r -> ismissing(r.log_score) && occursin("requires an exact count", r.message),
              only(all_tails.attempts).folds)
    no_events, no_limits = copy(Y), copy(N)
    no_events[2, 5:8] .= no_limits[2, 5:8] .= 0
    no_positive = cv(no_events, no_limits; mask)
    @test occursin("trait row 2 requires a positive count or censor limit", only(no_positive.attempts).folds[1].message)

    fewer_groups = copy(mask)
    fewer_groups[:, 3:4] .= false
    weakened = cv(Y, N; mask=fewer_groups)
    @test only(weakened.attempts).folds[2].groups_train == 1
    @test occursin("at least two observed groups", only(weakened.attempts).folds[2].message)
    fewer_groups[:, 1:2] .= false
    no_holdout = cv(Y, N; mask=fewer_groups)
    @test only(no_holdout.attempts).folds[1].n_held == 0
    @test occursin("no observed held responses", only(no_holdout.attempts).folds[1].message)
end
