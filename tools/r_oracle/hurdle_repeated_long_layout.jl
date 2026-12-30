# Run after executing the published paired guide. ARGS[2] holds the pinned R tables.
using Test

@testset "Repeated hurdle measurements and blocked folds" begin
    @test isequal(data, wide)
    @test length(Set(zip(long.unit, long.response))) == 40
    @test length(Set(zip(long.measurement, long.response))) == 200
    @test all(unit -> length(unique(wide.fold[wide.unit .== unit])) == 1, unique(wide.unit))
    @test nobs(fit_from_long) == nobs(fit) == 198
    @test loglikelihood(fit_from_long) == loglikelihood(fit)
    @test loglikelihood(fit_from_long) ≈ parse(Float64, strip(read(joinpath(ARGS[2], "loglik.txt"), String))) atol=2e-6 rtol=0
    selected = only(fit_from_long.select_lv.attempts)
    @test isequal(selected.folds, only(fit.select_lv.attempts).folds)
    @test selected.ranks == (; phy=0, tip=0)
    matrix, header = readdlm(joinpath(ARGS[2], "folds.tsv"), '\t', Any; header=true)
    pinned = Dict(Symbol(name) => matrix[:, i] for (i, name) in enumerate(header))
    @test getproperty.(selected.folds, :log_score) ≈ Float64.(pinned[:log_score]) atol=2e-6 rtol=0
    for label in (:fold, :n_train, :n_held, :groups_train, :groups_held, :positive_train, :positive_held)
        @test getproperty.(selected.folds, label) == pinned[label]
    end
    for (i, fold) in enumerate(selected.folds)
        held = wide.fold .== fold.fold
        training_counts = vcat(wide.a[.!held], wide.b[.!held])
        held_counts = vcat(wide.a[held], wide.b[held])
        @test fold.positive_held == count(>(0), skipmissing(held_counts))
        @test fold.n_held - fold.positive_held == count(iszero, skipmissing(held_counts)) == pinned[:zeros_held][i]
        @test fold.n_train - fold.positive_train == count(iszero, skipmissing(training_counts)) == pinned[:zeros_train][i]
        @test length(held_counts) - fold.n_held == count(ismissing, held_counts) == pinned[:missing_held][i]
        @test length(training_counts) - fold.n_train == count(ismissing, training_counts) == pinned[:missing_train][i]
    end
    @test_throws ArgumentError gllvm(
        :(value ~ 0 + response + phylo_latent(0 + response | unit, vcv=K, unique=true) +
                                 latent(0 + response | unit, unique=true)),
        long; family=hurdle_poisson(), unit=:unit, response=:response, cluster=:unit,
        kernel_env=(; K), rank_candidates=(; phy=0, tip=0),
        rank_criterion=:blocked_cv, rank_folds=long.fold,
    )
    println("Largest pinned fold-score gap: ",
            maximum(abs, getproperty.(selected.folds, :log_score) .- pinned[:log_score]))
end
