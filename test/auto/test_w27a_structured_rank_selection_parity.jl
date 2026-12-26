module TestW27AStructuredRankSelectionParity

using GLLVModels, LinearAlgebra, Random, Test

@testset "Structured rank selection parity" begin
    n = 24
    Y = randn(Random.Xoshiro(2701), 3, n)
    source = SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, mode=:indep)
    sources = [source]
    ranks = (tip=[0],)
    opts = (; sigma_eps_fixed=0.2)

    @testset "R match.arg choices and exact precedence" begin
        for (value, expected) in (("A", :aic), (:AiC, :aic), ("bic", :bic),
                                  (:BIC, :bic), ("Bic_s", :bic_sites),
                                  (:bic_sites, :bic_sites), ("bl", :blocked_cv),
                                  (:BLOCKED_CV, :blocked_cv))
            @test GLLVModels._structured_rank_criterion(value) === expected
        end
        for bad in ("", "b", :bi, "aicc", :cv, 1, missing, nothing, [:bic])
            @test_throws ArgumentError select_lv(Y, sources; ranks, criterion=bad)
            @test_throws r"criterion must be .*blocked_cv.*unambiguous" fit_gllvm(Y, sources; ranks, criterion=bad)
        end
    end

    @testset "Named candidates and public entry points" begin
        ref = select_lv(Y, sources; ranks, opts...)
        @test ref.criterion === :bic
        @test ref.best !== nothing
        result = fit_gllvm(Y, [auto_rank(source)]; ranks=Dict("tip" => [0]),
                           criterion="BiC", return_selection=true, opts...)
        @test result.fit === result.selection.best.fit
        @test result.selection.criterion === :bic
        @test result.selection.best.bic ≈ ref.best.bic
        sites = select_lv(Y, sources; ranks=Dict(:tip => [0]), criterion=:BIC_S, opts...)
        @test sites.criterion === :bic_sites
        @test sites.best.bic_sites ≈ ref.best.bic_sites
        @test_throws r"duplicate structured rank term: tip" select_lv(Y, sources;
            ranks=Dict{Any,Any}("tip" => [0], :tip => [1]))
        @test_throws r"unrecognized structured rank term: other" select_lv(Y, sources;
            ranks=Dict("other" => [0]))
        @test_throws r"unrecognized structured rank term: 2" select_lv(Y, sources;
            ranks=Dict{Any,Any}("tip" => [0], 2 => [0]))
        for (values, msg) in ((Int[], r"nonempty integer vector"), ([-1], r"integers in 0:3"),
                              ([4], r"integers in 0:3"), ([true], r"integer ranks"),
                              ([0, 0], r"duplicate candidate rank"))
            @test_throws msg select_lv(Y, sources; ranks=Dict("tip" => values), opts...)
        end
    end

    @testset "Tolerance and fold errors" begin
        for tie_atol in (true, missing, nothing, "0", [0], -1, Inf, NaN)
            @test_throws r"tie_atol must be finite and nonnegative" select_lv(Y, sources; ranks, tie_atol)
        end
        for folds in (nothing, [1, 2], fill(missing, n), fill(NaN, n))
            @test_throws r"one fold label per measurement unit" select_lv(Y, sources;
                ranks, criterion="block", folds, opts...)
        end
        @test_throws r"at least two folds" select_lv(Y, sources; ranks, criterion=:BL,
                                                      folds=ones(Int, n), opts...)
        @test_throws r"fold assignments require" select_lv(Y, sources; ranks,
            criterion="aic", folds=ones(Int, n), opts...)
    end

    @testset "StatsAPI uses the response-scale log likelihood" begin
        sel = select_lv(exp.(Y), sources; ranks, criterion="ai", family=Lognormal(), opts...)
        @test sel.criterion === :aic
        row = only(sel.attempts)
        @test row.fit isa GLLVModels.LognormalSourcesFit
        @test row.loglik ≈ StatsAPI.loglikelihood(row.fit.gaussian_fit) - sum(Y)
        @test StatsAPI.aic(row.fit) ≈ row.aic
        @test StatsAPI.bic(row.fit) ≈ row.bic
    end
end

end
