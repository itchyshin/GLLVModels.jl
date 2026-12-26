module W28OrdinalRankParityTests

using Test, Random
import GLLVModels as G

function fixture(link; converged=true)
    beta = randn(Random.Xoshiro(28031), 3)
    cuts = [[0.0], [0.0, 0.5, 2.0], [0.0, 3.0]]
    parameters = [beta; zeros(3); log.([0.5, 1.5, 3.0])]
    G.OrdinalRankSourcesFit(beta, [zeros(3, 3)], cuts, link, parameters, -12.5,
                            17, converged, 0.0, NamedTuple[])
end

@testset "Structured ordinal rank fit interface" begin
    for (link, ok) in ((G.LogitLink(), true), (G.ProbitLink(), false))
        fit = fixture(link; converged=ok)
        @test G.StatsAPI.coef(fit) == fit.parameters[1:3]
        @test G.StatsAPI.coefnames(fit) == ["beta[1]", "beta[2]", "beta[3]"]
        @test G.StatsAPI.nobs(fit) == 17
        @test G.StatsAPI.dof(fit) == 9
        @test G.StatsAPI.loglikelihood(fit) == -12.5
        @test G.isconverged(fit) === ok
        summary = sprint(show, fit)
        @test summary == sprint(show, MIME"text/plain"(), fit)
        @test summary == "OrdinalRankSourcesFit(link=$(nameof(typeof(link))), traits=3, sources=1, nobs=17, dof=9, logLik=-12.5, converged=$ok)"

        cp = G.extract_cutpoints(fit)
        @test cp.C == [2, 4, 3]
        @test isequal(cp.τ, [0.0 NaN NaN; 0.0 0.5 2.0; 0.0 3.0 NaN])
        cp.τ[2, 2] = 99
        cp.C[1] = 99
        @test fit.cutpoints[2][2] == 0.5
        @test G.extract_cutpoints(fit).C == [2, 4, 3]
    end
end

@testset "Training category map and log spacings" begin
    levels = [2, 4, 3]
    check = G._check_ordinal_rank_cutpoints
    fit = fixture(G.LogitLink())
    @test check(fit, levels) === nothing
    @test_throws r"category map" check(fit, [2, 3, 4])
    for cuts in ([0.1, 0.5, 2.0], [0.0, 0.5, 0.5], [0.0, 0.5, Inf],
                 [0.0, NaN, 2.0], [0.0, 0.5, 2.1])
        bad = fixture(G.LogitLink())
        bad.cutpoints[2] = cuts
        @test_throws r"trait 2" check(bad, levels)
    end
    for spacing in (-1000.0, 1000.0, NaN, log(2.0))
        bad = fixture(G.ProbitLink())
        bad.parameters[end] = spacing
        @test_throws r"trait 3" check(bad, levels)
    end
    resize!(fit.parameters, 5)
    @test_throws r"missing cutpoint parameters" check(fit, levels)
end

@testset "Measured ordinal cells and held columns" begin
    Y = [1.0 2.0 missing; 2.0 1.0 Inf]
    mask = Bool[1 1 0; 1 1 0]
    @test G._ordinal_rank_levels(Y; mask) == [2, 2]
    @test G._ordinal_rank_codes(Y, mask) == [1 2 0; 2 1 0]
    @test_throws r"missing measured" G._ordinal_rank_levels([1 2 missing])
    @test_throws ArgumentError G._ordinal_rank_levels([1, 2])
    @test_throws ArgumentError G._ordinal_rank_levels(zeros(0, 2))
    @test_throws r"Boolean mask" G._ordinal_rank_levels(Y; mask=ones(Int, 2, 3))
    @test_throws r"Boolean mask" G._ordinal_rank_levels(Y; mask=trues(2, 2))
    @test_throws r"contiguous" G._ordinal_rank_levels([1 2 3]; mask=Bool[1 0 1])
    @test_throws r"contiguous" G._ordinal_rank_levels(Y; mask=falses(2, 3))
    for value in (0, -1, 1.5, Inf, NaN)
        @test_throws ArgumentError G._ordinal_rank_levels([1 2 value])
    end

    # These folds must fail before source construction or optimization.
    fold(cols; mask=nothing) = G._structured_ordinal_cv_point(
        [1 2 1 3], cols, (), nothing; mask)
    for cols in (nothing, 1, Int[], [1, 1, 2], [0, 1], [1, 5], [1.5, 2.0], 1:4, trues(3))
        @test_throws ArgumentError fold(cols)
    end
    @test_throws ArgumentError G._structured_ordinal_cv_point([1, 2], 1:1, (), nothing)
    @test_throws r"Boolean mask" fold(1:2; mask=trues(1, 2))
    @test_throws r"held category" fold(Bool[1, 1, 1, 0])
    @test_throws r"held category" fold(1:3)
end

@testset "Ordinal optimizer controls" begin
    controls = G._ordinal_rank_controls
    @test controls(1e-6, 0, nothing) === (0, nothing)
    @test controls(1e-6, 5.0, "LBFGS") === (5, :lbfgs)
    @test controls(1e-6, 5, :BFGS) === controls(1e-6, 5, "bfgs") === (5, :bfgs)
    for tol in (0, -1, NaN, Inf, true, missing, "small")
        @test_throws r"g_tol" controls(tol, 1, nothing)
    end
    for limit in (-1, 0.5, Inf, NaN, false, "1", missing, typemax(UInt))
        @test_throws r"iterations" controls(1e-6, limit, nothing)
    end
    method = G.Optim.BFGS()
    @test last(controls(1e-6, 1, method)) === method
    for optimizer in (:unknown, "newton", 1, missing)
        @test_throws r"optimizer" controls(1e-6, 0, optimizer)
    end
end

@testset "Unit probability and extreme tails" begin
    for link in (G.LogitLink(), G.ProbitLink())
        whole = G._ordinal_rank_cell(-Inf, Inf, link)
        @test all(iszero, values(whole))
        for (lo, hi) in ((-Inf, -1000.0), (1000.0, Inf))
            @test G._ordinal_rank_cell(lo, hi, link) == G._ORDINAL_RANK_SATURATED
        end
    end
end

end
