using GLLVModels
using LinearAlgebra
using Test

@testset "named structured hurdle Poisson ranks" begin
    G = GLLVModels
    Y = [0 0 2 4 0 3 5 0 1 3 0 4;
         0 0 0 5 4 0 2 5 0 3 4 1;
         0 0 3 0 1 4 0 2 4 0 2 5]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    phy = [0.65^abs(i-j) for i in 1:6, j in 1:6]
    sources = [
        SourceCovariance(phy; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep),
    ]
    mask = trues(size(Y))
    mask[2, 12] = false
    options = (; family=G.HurdlePoisson(), ranks=(phy=[0], tip=[0]),
               site_groups=groups, mask, iterations=0)
    result = select_lv(Y, sources; options..., criterion=:bic)
    row = only(result.attempts)
    @test (row.nobs, row.npar, row.status) == (35, 4p, :nonconverged)
    @test row.fit isa G.HurdlePoissonRankSourcesFit
    @test G.nobs(row.fit.count_fit) == count(mask .& (Y .> 0))
    @test G.dof(row.fit) == G.dof(row.fit.count_fit) + p
    @test result.observation_mask == mask

    report_fit = G._FormulaHurdleRankFit(row.fit, ["a", "b", "c"], result, 6)
    @test family(report_fit) == (; family = "hurdle_poisson", link = ["logit", "log"])
    @test occursin("35 measured cells in 6 groups, $(nobs(row.fit.count_fit)) positive counts",
                   sprint(show, MIME"text/plain"(), report_fit))

    positive = mask .& (Y .> 0)
    n_positive = vec(sum(positive; dims=2))
    n_zero = vec(sum(mask; dims=2)) .- n_positive
    occurrence = sum(n_positive .* log.(n_positive ./ (n_positive + n_zero)) .+
                     n_zero .* log.(n_zero ./ (n_positive + n_zero)))
    @test row.fit.occurrence_logits ≈ log.(n_positive ./ n_zero)
    @test row.fit.occurrence_loglik ≈ occurrence
    @test row.loglik ≈ G.loglikelihood(row.fit.count_fit) + occurrence
    @test row.bic ≈ -2row.loglik + log(count(mask)) * row.npar
    @test row.bic_sites ≈ -2row.loglik + log(length(unique(groups))) * row.npar
    @test result.positive_observations == count(positive)

    hidden = copy(Float64.(Y))
    hidden[.!mask] .= NaN
    @test only(select_lv(hidden, sources; options..., criterion=:bic).attempts).loglik == row.loglik
    with_missing = Matrix{Union{Missing,Int}}(Y)
    with_missing[.!mask] .= missing
    auto_mask = select_lv(with_missing, sources; options..., mask=nothing, criterion=:bic)
    @test auto_mask.observation_mask == mask
    @test only(auto_mask.attempts).loglik == row.loglik

    folds = repeat([1, 2, 2, 3, 3, 3]; inner=2)
    blocked = (; options..., iterations=500, criterion=:blocked_cv, folds)
    cv = select_lv(Y, sources; blocked...)
    zero_only = only(cv.attempts).folds[1]
    @test (zero_only.n_held, zero_only.positive_held, zero_only.groups_held) == (6, 0, 1)
    @test (zero_only.n_train, zero_only.positive_train, zero_only.groups_train) == (29, count(positive), 5)
    measured_training = vec(sum(mask[:, 3:end]; dims=2))
    expected_zero_only = 2sum(log1p.(-n_positive ./ measured_training))
    @test zero_only.log_score ≈ expected_zero_only atol=1e-12

    changed = copy(Y)
    changed[1, 3:end] .= 2
    failed = select_lv(changed, sources; blocked..., iterations=0)
    @test !failed.complete && failed.best === nothing
    failed_fold = only(failed.attempts).folds[1]
    @test ismissing(failed_fold.log_score)
    @test occursin(r"measured zero and positive count.*trait row 1", failed_fold.message)
    @test (failed_fold.n_train, failed_fold.n_held) == (29, 6)

    @test_throws r"requires site_groups" select_lv(Y, sources; blocked..., site_groups=nothing)
    bad_folds = copy(folds)
    bad_folds[1] = 2
    @test_throws r"belongs to more than one fold" select_lv(Y, sources; blocked..., folds=bad_folds)
    @test_throws r"one intercept per trait" select_lv(Y, sources; options..., criterion=:bic, X=ones(n, 1))
    @test_throws ArgumentError select_lv(Y, sources; options..., criterion=:bic, N=1)
    @test_throws r"logit occurrence link and a log count link" select_lv(Y, sources;
        options..., criterion=:bic, link=G.LogitLink())
    invalid = copy(Y)
    invalid[1, 3] = -1
    @test_throws ArgumentError select_lv(invalid, sources; options..., criterion=:bic)
end
