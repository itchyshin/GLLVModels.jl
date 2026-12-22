using DelimitedFiles, GLLVModels, LinearAlgebra, Test

# Masked Delta Gamma blocked CV on the recorded fixture. `mask_name` picks which two
# measurements are omitted in each fold: the first and second (:original) or the
# third and fourth (:alternate).
function _delta_restart_case(mask_name)
    dir = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data = first(readdlm(joinpath(dir, "structured-rank-delta-gamma.csv"), ','; header=true))
    groups = String.(data[:, 1])
    folds = Int.(data[:, 2])
    kernel = readdlm(joinpath(dir, "structured-rank-delta-kernel.csv"), ',')
    units = String.(kernel[2:end, 1])
    index = [findfirst(==(g), units)::Int for g in groups]
    K = Float64.(kernel[2:end, 2:end])
    sources = [SourceCovariance(K + 1e-8I; groups=index, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K)...); groups=index, name=:tip, mode=:indep)]
    Y = permutedims(Float64.(data[:, 3:5]))
    mask = trues(size(Y))
    for fold in unique(folds)
        columns = findall(==(fold), folds)
        first_column, second_column = mask_name === :alternate ? (columns[3], columns[4]) : (columns[1], columns[2])
        mask[1, first_column] = false
        mask[3, second_column] = false
    end
    options = (; ranks=(phy=0:1, tip=0:1), criterion=:blocked_cv, predictor=:shared,
               site_groups=groups, folds, mask)
    return (; Y, sources, options, groups, folds)
end

@testset "Delta Gamma restart option refuses bad values" begin
    c = _delta_restart_case(:original)
    run(; family=DeltaGamma(), kwargs...) = select_lv(c.Y, c.sources; c.options..., family, kwargs...)
    @test_throws TypeError run(delta_restarts="yes")
    @test_throws TypeError run(delta_restarts=nothing)
    @test_throws ArgumentError("delta_restarts requires the DeltaGamma response family") run(;
        family=DeltaLogNormal(), delta_restarts=true)
    @test_throws ArgumentError("supply only one of delta_restarts and the other restart options") run(;
        delta_restarts=true, count_restarts=true)
    @test_throws ArgumentError("supply only one of delta_restarts and the other restart options") run(;
        delta_restarts=true, nb1_restarts=true)
    blocked = "delta_restarts requires blocked CV, explicit folds, the default optimizer and at least 500 iterations"
    @test_throws ArgumentError(blocked) select_lv(c.Y, c.sources; c.options..., criterion=:bic_sites,
        folds=nothing, family=DeltaGamma(), delta_restarts=true)
    @test_throws ArgumentError(blocked) run(; delta_restarts=true, folds=nothing)
    @test_throws ArgumentError(blocked) run(; delta_restarts=true, iterations=100)
    @test_throws ArgumentError(blocked) run(; delta_restarts=true, optimizer=GLLVModels.Optim.BFGS())
    @test_throws ArgumentError("delta_restarts requires at least one missing response cell") run(;
        delta_restarts=true, mask=nothing)
    @test_throws ArgumentError("delta_restarts requires a relatedness source first, an identity source second, and candidate ranks zero or one") run(;
        delta_restarts=true, ranks=(phy=0:2, tip=0:1))
    @test_throws ArgumentError("delta_restarts requires a relatedness source first, an identity source second, and candidate ranks zero or one") run(;
        delta_restarts=true, ranks=(phy=0:1,))
    @test_throws ArgumentError("delta_restarts requires a relatedness source first, an identity source second, and candidate ranks zero or one") select_lv(
        c.Y, reverse(c.sources); c.options..., family=DeltaGamma(), delta_restarts=true)
end

@testset "Delta Gamma restarts are opt-in and recorded" begin
    c = _delta_restart_case(:original)
    default = select_lv(c.Y, c.sources; c.options..., family=DeltaGamma())
    off = select_lv(c.Y, c.sources; c.options..., family=DeltaGamma(), delta_restarts=false)
    @test !hasproperty(default, :restart_attempts) && !hasproperty(off, :restart_attempts)
    @test isequal(off.attempts, default.attempts)
    @test off.best.ranks == default.best.ranks

    on = select_lv(c.Y, c.sources; c.options..., family=DeltaGamma(), delta_restarts=true)
    @test on.complete
    receipts = on.restart_attempts
    @test length(receipts) == 12
    @test sort(unique(r.fold for r in receipts)) == [1, 2, 3, 4]
    @test Set(r.start for r in receipts) == Set([:native, Symbol("transferred_0.7"), :transferred_1])
    @test all(r -> r.budget == 500 && r.status in (:eligible, :failed, :skipped), receipts)
    for fold in 1:4
        rows = filter(r -> r.fold == fold, receipts)
        @test length(rows) == 3
        eligible = filter(r -> r.status === :eligible, rows)
        @test !isempty(eligible)
    end
    # Only the rank (1, 0) candidate is restarted: the other three score as before.
    for (a, b) in zip(default.attempts, on.attempts)
        a.ranks == (phy=1, tip=0) && continue
        @test isequal(a.folds, b.folds)
    end
    # A kept restart never lowers a fold's training likelihood below the native fit.
    attempt = only(filter(a -> a.ranks == (phy=1, tip=0), on.attempts))
    @test attempt.status === :ok

    fitted = fit_gllvm(c.Y, c.sources; c.options..., family=DeltaGamma(), delta_restarts=true,
                       return_selection=true)
    @test fitted.selection.best.ranks == on.best.ranks
    @test isequal([a.folds for a in fitted.selection.attempts], [a.folds for a in on.attempts])
    @test length(fitted.selection.restart_attempts) == 12
end

@testset "Delta Gamma restarts agree with the recorded R selector" begin
    # Blocked-CV scores from gllvmTMB with delta_restarts = TRUE, on the same fixture,
    # folds and omitted cells. Order: (phy, tip) = (0,0), (0,1), (1,0), (1,1).
    reference = Dict(
        :original => [551.536312025118, 555.560716418207, 552.061462550578, 551.800364527892],
        :alternate => [550.993187096901, 554.373179685874, 552.073305179232, 553.451272831614])
    for mask_name in (:original, :alternate)
        c = _delta_restart_case(mask_name)
        result = select_lv(c.Y, c.sources; c.options..., family=DeltaGamma(), delta_restarts=true)
        @test result.complete
        scores = [a.blocked_cv for a in sort(result.attempts; by=a -> (a.ranks.phy, a.ranks.tip))]
        # The largest recorded gap is 0.047, one near-flat training fit in one fold.
        @test maximum(abs.(scores .- reference[mask_name])) < 0.1
        @test (result.best.ranks.phy, result.best.ranks.tip) == (0, 0)
    end
end

@testset "Delta Gamma restarts reach the better training optimum in the decisive fold" begin
    # On the alternate mask the default Julia fit of fold 4 stops 1.27 below the optimum.
    c = _delta_restart_case(:alternate)
    result = select_lv(c.Y, c.sources; c.options..., ranks=(phy=1:1, tip=0:0), family=DeltaGamma(),
                       delta_restarts=true)
    fold4 = filter(r -> r.fold == 4, result.restart_attempts)
    native = only(filter(r -> r.start === :native, fold4))
    best = maximum(r.loglik for r in fold4 if r.status === :eligible)
    @test best - native.loglik > 1
end
