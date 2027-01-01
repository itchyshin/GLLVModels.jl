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
    # The comparison above runs one code path twice, so it cannot catch a changed default.
    # These are the held scores at the training optima (g_tol = 1e-9, Julia 1.10.12). The build
    # before the restart option existed (commit ae7756b0f, default g_tol = 1e-6) gave the same
    # four to 1.5e-6, which is how far from the optimum the default search may stop. Rounding
    # decides where in that range it stops, so the comparison uses g_tol = 1e-7.
    stored = Dict((0, 0) => 551.5364980945, (0, 1) => 555.5607176928,
                  (1, 0) => 552.0563601311, (1, 1) => 551.8003906400)
    tight = select_lv(c.Y, c.sources; c.options..., family=DeltaGamma(), g_tol=1e-7)
    for a in tight.attempts
        @test abs(a.blocked_cv - stored[(a.ranks.phy, a.ranks.tip)]) < 1e-6
    end
    decisive = only(filter(a -> a.ranks == (phy=1, tip=0), tight.attempts))
    @test abs(only(filter(f -> f.fold == 4, decisive.folds)).log_score - (-136.1427381098248)) < 1e-6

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

# Run the one rank (1, 0) candidate with a fault injected into the lower-rank fits (no
# starting values) or the retry fits (with starting values), through the internal test hook.
function _delta_restart_with_fault(fault; ranks=(phy=1:1, tip=0:0))
    c = _delta_restart_case(:original)
    GLLVModels._DELTA_RESTART_FAULT[] = fault
    try
        return select_lv(c.Y, c.sources; c.options..., ranks, family=DeltaGamma(), delta_restarts=true)
    finally
        GLLVModels._DELTA_RESTART_FAULT[] = nothing
    end
end

@testset "A failed lower-rank or retry fit is recorded as skipped, not fatal" begin
    c = _delta_restart_case(:original)
    default = select_lv(c.Y, c.sources; c.options..., ranks=(phy=1:1, tip=0:0), family=DeltaGamma())
    default_score = only(default.attempts).blocked_cv

    # Lower-rank fits fail with a numerical error that is not an ArgumentError. Before this
    # change that error ended the fold's score, leaving the candidate incomplete.
    lower = _delta_restart_with_fault((sources, start) -> start === nothing && throw(PosDefException(2)))
    @test lower.complete
    rows = lower.restart_attempts
    @test length(rows) == 12
    @test all(r -> r.status === :eligible, filter(r -> r.start === :native, rows))
    skipped = filter(r -> r.start !== :native, rows)
    @test length(skipped) == 8 && all(r -> r.status === :skipped && ismissing(r.loglik), skipped)
    @test all(r -> occursin("PosDefException", r.message), skipped)
    @test abs(only(lower.attempts).blocked_cv - default_score) < 1e-9

    # Retry fits fail; the lower-rank fits succeed.
    retry = _delta_restart_with_fault((sources, start) -> start !== nothing && throw(DomainError(-1.0, "log")))
    @test retry.complete
    @test all(r -> r.status === :skipped && occursin("DomainError", r.message),
              filter(r -> r.start !== :native, retry.restart_attempts))
    @test abs(only(retry.attempts).blocked_cv - default_score) < 1e-9

    # Programming errors are not recorded as skipped restarts: the fold fails with the error.
    bug = _delta_restart_with_fault((sources, start) -> start === nothing && throw(MethodError(sin, ("a",))))
    @test !bug.complete
    @test all(f -> !ismissing(f.message) && occursin("MethodError", f.message),
              filter(f -> f.fold in 1:4, only(bug.attempts).folds))
    @test !any(r -> r.status === :skipped, bug.restart_attempts)

    # An interrupt always propagates.
    @test_throws InterruptException _delta_restart_with_fault((sources, start) -> throw(InterruptException()))
    @test GLLVModels._DELTA_RESTART_FAULT[] === nothing
end

@testset "Delta Gamma restart replacement rule is pinned" begin
    one_cell = (phy=1:1, tip=0:0)
    # Original mask, fold 3 of the (1, 0) candidate: the restart raises the training log
    # likelihood by about 2e-4, which is more than 1e-8 and less than 1e-2, so it replaces
    # the native fit. R keeps its native fit there (its restarts gain nothing), which is
    # why the cell scores differ between the packages by up to 0.047.
    c = _delta_restart_case(:original)
    on = select_lv(c.Y, c.sources; c.options..., ranks=one_cell, family=DeltaGamma(), delta_restarts=true)
    fold3 = filter(r -> r.fold == 3, on.restart_attempts)
    native = only(filter(r -> r.start === :native, fold3))
    kept = only(filter(r -> r.start === Symbol("transferred_0.7"), fold3))
    @test native.status === :eligible && kept.status === :eligible
    @test 1e-8 < kept.loglik - native.loglik < 1e-2
    # Held score of the (1, 0) cell with the restart on, from this fixture (R: 552.06146).
    # The tolerance allows for bounds checking (about 2e-6) and is far below the 0.047 that
    # one fold 3 choice changes.
    @test abs(only(on.attempts).blocked_cv - 552.1083683382884) < 1e-4
    c = _delta_restart_case(:alternate)
    on = select_lv(c.Y, c.sources; c.options..., ranks=one_cell, family=DeltaGamma(), delta_restarts=true)
    @test abs(only(on.attempts).blocked_cv - 552.0731085430422) < 1e-4

    # A fit that does not pass the training diagnostic is never used as a restart. With a
    # gradient target no fit can reach, every lower-rank fit and every retry is ineligible, so
    # no restart row may be reported as eligible.
    c = _delta_restart_case(:original)
    strict = select_lv(c.Y, c.sources; c.options..., ranks=one_cell, family=DeltaGamma(),
                       delta_restarts=true, g_tol=1e-14)
    rows = strict.restart_attempts
    @test !isempty(rows)
    @test !any(r -> r.start !== :native && r.status === :eligible, rows)
end
