using GLLVModels, LinearAlgebra, Test

@testset "Shared masked count rank restarts" begin
    G = GLLVModels
    groups = repeat(1:5; inner=2)
    kernel = [0.6^abs(i-j) for i in 1:5, j in 1:5]
    sources = [
        SourceCovariance(kernel; groups, name=:ancestry, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 5, 5); groups, name=:residual, mode=:indep),
    ]
    y = Float64[0 2 3 8 2 12 8 0 1 4; 1 0 8 5 2 1 12 0 5 2; 4 6 0 8 2 8 5 0 3 1]
    mask = trues(size(y))
    mask[1, 1] = false
    ranks = (ancestry=1:1, residual=0:0)
    options = (; ranks, folds=groups, site_groups=groups, mask, criterion=:blocked_cv, count_restarts=true)
    family_error = ArgumentError("count_restarts requires the NB1 or zero-inflated NB2 response family")
    for family in (G.COMPoisson(), G.TweedieED(1.0, 1.5), G.DeltaLogNormal(), G.DeltaGamma(), G.Poisson())
        @test_throws family_error select_lv(y, sources; options..., family)
    end
    @test_throws ArgumentError("supply either count_restarts or nb1_restarts, not both") select_lv(
        y, sources; options..., family=G.NB1(), nb1_restarts=true)
    family = G.zi_nbinom2()
    role_error = ArgumentError("Zero-inflated NB2 restarts require the relatedness source first and the identity source second")
    @test_throws role_error select_lv(y, reverse(sources); options..., family)
    @test_throws ArgumentError select_lv(y, sources; options..., family, iterations=2)
    @test_throws ArgumentError select_lv(y, sources; merge(options,(;site_groups=collect(1:10)))..., family)

    receipts = NamedTuple[]
    function fit_start(start, _, remaining)
        remaining[] -= 1
        loglik = start === nothing ? -1.0 : start
        return (; loglik)
    end
    check_start(_fit) = nothing
    tied = G._choose_count_restart(fit_start, check_start, (-1 + 1e-9, -1 + 9e-9),
        (:pc1, :pc2), 7, receipts, 1, "test")
    @test tied.loglik == -1.0
    @test getproperty.(receipts, :budget) == [3,2,2]
    @test getproperty.(receipts, :iterations) == [1,1,1]

    function fit_bfgs(_, remaining)
        remaining[] -= 1
        return (; loglik=-0.5)
    end
    empty!(receipts)
    best = G._choose_count_restart(fit_start, check_start, (-1.5, -2.0),
        (:pc1, :pc2), 7, receipts, 1, "test"; fit_bfgs)
    @test best.loglik == -0.5
    @test getproperty.(receipts, :start) == [:native, :pc1, :pc2, :bfgs]
    @test getproperty.(receipts, :budget) == [2,2,2,1]
    @test sum(getproperty.(receipts, :iterations)) == 4
    empty!(receipts)
    G._choose_count_restart(fit_start, check_start, (-1.5, -2.0),
        (:pc1, :pc2), 3, receipts, 1, "test"; fit_bfgs)
    @test getproperty.(receipts, :start) == [:native, :pc1, :pc2]

    stopped = select_lv(y, sources; options..., family, iterations=3)
    @test stopped.best === nothing && !stopped.complete
    @test all(attempt -> attempt.iterations <= attempt.budget, stopped.restart_attempts)
    @test any(attempt -> attempt.status === :failed, stopped.restart_attempts)
end
