using GLLVModels, LinearAlgebra, Logging, Random, Test

@testset "named structured hurdle Beta ranks" begin
    G = GLLVModels
    Y = [0.0 0.22 0.0 0.30 0.0 0.18 0.0 0.36 0.0 0.26 0.0 0.39;
         0.4 0.0 0.59 0.0 0.52 0.0 0.61 0.0 0.46 0.0 0.57 0.0]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [
        SourceCovariance([0.65^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep),
    ]
    mask = trues(size(Y))
    mask[2, 12] = false
    options = (; family=G.BetaHurdle(), ranks=(phy=[0], tip=[0]), site_groups=groups, mask, iterations=0)
    result = select_lv(Y, sources; options..., criterion=:bic)
    row = only(result.attempts)
    @test (row.nobs, row.npar, row.status) == (23, 5p, :nonconverged)
    @test row.fit isa G.HurdleBetaRankSourcesFit
    @test length(row.fit.positive_fit.precisions) == p
    @test G.nobs(row.fit.positive_fit) == count(mask .& (Y .> 0))
    @test G.dof(row.fit) == G.dof(row.fit.positive_fit) + p
    @test result.observation_mask == mask
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(length(unique(groups))) * row.npar
    @test G.loglikelihood(row.fit) == G.loglikelihood(row.fit.positive_fit) + row.fit.occurrence_loglik
    with_missing = Matrix{Union{Missing,Float64}}(Y)
    with_missing[.!mask] .= missing
    recovered = select_lv(with_missing, sources; options..., mask=nothing, criterion=:bic)
    @test recovered.observation_mask == mask
    @test only(recovered.attempts).loglik == row.loglik
    for invalid in (1.0, -0.1, 1.1, Inf, NaN)
        bad = copy(Y)
        bad[1, 2] = invalid
        @test_throws r"strictly between zero and one" select_lv(bad, sources; options..., criterion=:bic)
        bad[1, 2] = Y[1, 2]
        bad[2, 12] = invalid
        @test only(select_lv(bad, sources; options..., criterion=:bic).attempts).loglik == row.loglik
    end
    @test_throws r"one intercept per trait" select_lv(Y, sources; options..., criterion=:bic, X=ones(n, 1))
    @test_throws r"logit occurrence and positive-mean links" select_lv(Y, sources;
        options..., criterion=:bic, link=G.LogitLink())

    unsupported = copy(Y)
    unsupported[1, 5:end] .= 0.3
    folds = repeat(1:3; inner=4)
    blocked = (; options..., criterion=:blocked_cv, folds)
    logger = Test.TestLogger()
    fit = with_logger(() -> fit_gllvm(unsupported, sources; blocked...), logger)
    @test fit === nothing
    selected = only(filter(entry -> haskey(entry.kwargs, :selection), logger.logs)).kwargs[:selection]
    @test !selected.complete && selected.best === nothing
    failed = only(selected.attempts).folds[1]
    @test failed.n_held == 8 && ismissing(failed.log_score)
    @test occursin(r"measured zero and positive response.*trait row 1", failed.message)
end

@testset "hurdle Beta held densities and zero-only folds" begin
    G = GLLVModels
    rng = MersenneTwister(534)
    base_groups = 20
    groups = repeat(1:(base_groups + 1); inner=8)
    Y = zeros(1, length(groups))
    for group in 1:base_groups
        μ = 0.5 + 0.05sin(0.65group) + 0.03cos(2group)
        ϕ = 750
        law = G.Beta(μ * ϕ, (1 - μ) * ϕ)
        Y[1, (8(group - 1) + 1):(8(group - 1) + 4)] .= rand(rng, law, 4)
    end
    folds = [g > base_groups ? 1 : g <= base_groups ÷ 2 ? 2 : 3 for g in groups]
    sources = [
        SourceCovariance([0.7^abs(i-j) for i in 1:(base_groups + 1), j in 1:(base_groups + 1)];
                         groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, base_groups + 1, base_groups + 1);
                         groups, name=:tip, mode=:indep),
    ]
    result = select_lv(Y, sources; family=G.BetaHurdle(), ranks=(phy=[0], tip=[0]),
                       criterion=:blocked_cv, site_groups=groups, folds)
    outcomes = only(result.attempts).folds
    zeros_only = only(filter(f -> f.fold == 1, outcomes))
    @test (zeros_only.n_train, zeros_only.n_held, zeros_only.positive_train, zeros_only.positive_held) == (160, 8, 80, 0)
    @test zeros_only.message === nothing
    @test isapprox(zeros_only.log_score, 8log(0.5); atol=1e-12) === true
    @test any(f -> !ismissing(f.log_score) && f.log_score > 0, outcomes)
end
