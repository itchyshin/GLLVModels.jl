# Run after the paired guide. ARGS[2] holds the pinned R output.
using Test

@testset "Repeated measurements in COM-Poisson blocked rank selection" begin
    @test length(long.value) == 72
    @test length(Set(zip(long.unit, long.response))) == 24
    @test length(Set(zip(long.measurement, long.response))) == 72
    @test length(unique(wide.unit)) == 12
    @test isequal(wide, data)
    @test wide_folds == folds
    @test count(ismissing, wide.count_b) == 2
    @test count(iszero, wide.count_a) == 3
    @test nobs(fit_from_long) == nobs(fit) == 70
    @test GLLVModels.StatsAPI.coefnames(fit_from_long) == ["count_a", "count_b"]
    @test coef(fit_from_long) == coef(fit)
    @test loglikelihood(fit_from_long) == loglikelihood(fit)
    @test ismissing(aic(fit_from_long)) && ismissing(bic(fit_from_long))
    from_long = only(fit_from_long.select_lv.attempts)
    direct = only(fit.select_lv.attempts)
    @test from_long.blocked_cv == direct.blocked_cv
    @test isequal(from_long.folds, direct.folds)
    @test from_long.ranks == (; phy=0, tip=0)

    reference, _ = readdlm(joinpath(ARGS[2], "refit.tsv"), '\t', Any; header=true)
    @test GLLVModels.StatsAPI.coefnames(fit_from_long) == reference[:, 1]
    @test coef(fit_from_long) ≈ Float64.(reference[:, 2]) atol=2e-7 rtol=0
    @test loglikelihood(fit_from_long) ≈ only(unique(reference[:, 4])) atol=2e-7 rtol=0
    @test from_long.blocked_cv ≈ only(unique(reference[:, 5])) atol=2e-7 rtol=0

    fold_values, fold_names = readdlm(joinpath(ARGS[2], "folds.tsv"), '\t', Any; header=true)
    pinned = Dict(Symbol(name) => fold_values[:, i] for (i, name) in enumerate(fold_names))
    @test getproperty.(from_long.folds, :log_score) ≈ Float64.(pinned[:log_score]) atol=2e-7 rtol=0
    for field in (:fold, :n_train, :n_held, :groups_train, :groups_held)
        @test getproperty.(from_long.folds, field) == pinned[field]
    end
    @test getproperty.(from_long.folds, :n_held) == [35, 35]
    @test getproperty.(from_long.folds, :groups_held) == [6, 6]
    @test_throws ArgumentError gllvm(
        :(value ~ 0 + response + kernel_latent(unit, K=K, unique=true, name="phy") +
                                  kernel_latent(unit, K=I12, unique=true, name="tip")),
        long; family=COMPoisson(), unit=:unit, response=:response, kernel_env=(; K, I12),
        rank_candidates=(; phy=0, tip=0), rank_criterion=:blocked_cv,
        rank_folds=[1 + mod(group[unit] - 1, 2) for unit in long.unit],
    )
    println("Largest pinned fold-score gap: ",
            maximum(abs, getproperty.(from_long.folds, :log_score) .- pinned[:log_score]))
end
