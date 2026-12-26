using GLLVModels, Test, Random

# An ordinal category below the largest observed code with no observed cell (an interior gap,
# a missing bottom level, or a trait with a single observed level) leaves the cutpoints around
# it unidentified. The fit ran to a boundary and came back with `converged = true` and no
# message. gllvmTMB warns at fit time and names the empty codes (its #1397); this is the twin.
# The fit itself is unchanged.
@testset "ordinal fitters warn about an empty category (f8-25 second pass)" begin
    rx = r"no observations in categor"
    base(seed) = rand(MersenneTwister(seed), 1:4, 4, 60)
    warnings(f) = [l.message for l in Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)[1]
                   if l.level == Base.CoreLogging.Warn]
    empties(f) = filter(m -> occursin(rx, string(m)), warnings(f))

    @testset "per-trait cutpoints" begin
        # a trait with one observed level (2): gllvmTMB "no observations in category 1 of 1..2"
        Y1 = base(1); Y1[1, :] .= 2
        w = empties(() -> fit_ordinal_gllvm_pertrait(Y1; K = 1))
        @test length(w) == 1
        @test occursin("trait 1 has no observations in category 1 of 1..2", w[1])
        @test occursin("fit_ordinal_gllvm_pertrait", w[1])
        # an interior gap on trait 2 (levels 1, 3, 4) and a missing bottom level on trait 3
        Y2 = base(2); Y2[2, Y2[2, :] .== 2] .= 3; Y2[3, Y2[3, :] .== 1] .= 2
        w = empties(() -> fit_ordinal_gllvm_pertrait(Y2; K = 1))
        @test length(w) == 2
        @test any(m -> occursin("trait 2 has no observations in category 2 of 1..4", m), w)
        @test any(m -> occursin("trait 3 has no observations in category 1 of 1..4", m), w)
        # two empty categories on one trait
        Y3 = base(3); Y3[4, :] .= 4; Y3[4, 1:10] .= 1
        w = empties(() -> fit_ordinal_gllvm_pertrait(Y3; K = 1))
        @test length(w) == 1 && occursin("trait 4 has no observations in categories 2, 3 of 1..4", w[1])
        # the public entry point and the probit link give the same warning
        @test_logs (:warn, rx) match_mode = :any fit_gllvm(Y1; family = GLLVModels.Ordinal(), K = 1)
        @test_logs (:warn, rx) match_mode = :any fit_ordinal_gllvm_pertrait(Y1; K = 1, link = GLLVModels.ProbitLink())
        # a cell the mask marks unobserved does not count as an observation of its category
        Y4 = base(4); m = trues(size(Y4)); m[1, :] .= Y4[1, :] .!= 2
        @test any(Y4[1, :] .== 2)
        w = empties(() -> fit_ordinal_gllvm_pertrait(Y4; K = 1, mask = m))
        @test length(w) == 1 && occursin("trait 1 has no observations in category 2 of 1..4", w[1])
        # and `missing` is the same as that mask
        Y4m = Matrix{Union{Missing, Int}}(Y4); Y4m[.!m] .= missing
        w = empties(() -> fit_ordinal_gllvm_pertrait(Y4m; K = 1))
        @test length(w) == 1 && occursin("category 2 of 1..4", w[1])
    end

    @testset "shared cutpoints" begin
        Ys = base(5); Ys[Ys .== 2] .= 3                       # levels 1, 3, 4 on every trait
        w = empties(() -> fit_ordinal_gllvm(Ys; K = 1))
        @test length(w) == 1
        @test occursin("fit_ordinal_gllvm: the response has no observations in category 2 of 1..4", w[1])
        # one trait without a level is fine when another trait has it (cutpoints are shared)
        Yt = base(6); Yt[1, Yt[1, :] .== 2] .= 3
        @test isempty(empties(() -> fit_ordinal_gllvm(Yt; K = 1)))
    end

    @testset "no warning, and the same fit, when every category is observed" begin
        Y = base(7)
        @test all(t -> sort(unique(Y[t, :])) == [1, 2, 3, 4], 1:4)
        @test isempty(empties(() -> fit_ordinal_gllvm_pertrait(Y; K = 1)))
        @test isempty(empties(() -> fit_ordinal_gllvm(Y; K = 1)))
        @test isempty(empties(() -> fit_gllvm(Y; family = GLLVModels.Ordinal(), K = 1)))
        # an unobserved top category is not detectable (the count is the largest code, #1648)
        Ytop = min.(Y, 3)
        @test isempty(empties(() -> fit_ordinal_gllvm_pertrait(Ytop; K = 1)))
        # the warning changes no number
        Yg = base(8); Yg[2, Yg[2, :] .== 2] .= 3
        f1 = fit_ordinal_gllvm_pertrait(Yg; K = 1)
        @test f1.C == [4, 4, 4, 4] && isfinite(f1.loglik)
    end

    # A count fixed with the keyword `C` above the largest observed code asks for the unobserved
    # top category, so it is not reported as empty; a gap below the largest code still is.
    @testset "the keyword C does not turn a requested top category into a warning" begin
        Ytop = min.(base(12), 3)
        @test isempty(empties(() -> fit_ordinal_gllvm_pertrait(Ytop; K = 1, C = 4)))
        @test isempty(empties(() -> fit_ordinal_gllvm_pertrait(Ytop; K = 1, C = [3, 4, 5, 3])))
        @test isempty(empties(() -> fit_ordinal_gllvm(Ytop; K = 1, C = 4)))
        Ygap = copy(Ytop); Ygap[2, Ygap[2, :] .== 2] .= 3
        w = empties(() -> fit_ordinal_gllvm_pertrait(Ygap; K = 1, C = 4))
        @test length(w) == 1 && occursin("trait 2 has no observations in category 2 of 1..3", w[1])
        Ysgap = copy(Ytop); Ysgap[Ysgap .== 2] .= 3
        w = empties(() -> fit_ordinal_gllvm(Ysgap; K = 1, C = 4))
        @test length(w) == 1 && occursin("the response has no observations in category 2 of 1..3", w[1])
    end

    # A bootstrap refit can lose a category that the user's data has once; the user's own
    # data then has no empty category, so the refit must not warn about one.
    @testset "bootstrap refits do not give the warning" begin
        G = GLLVModels
        Y = base(9); Y[2, Y[2, :] .== 2] .= 3; Y[2, 5] = 2          # trait 2 has category 2 once
        Yb = copy(Y); Yb[2, 5] = 3                                  # a draw that lost it
        Ys = base(10); Ys[Ys .== 2] .= 3; Ys[1, 5] = 2              # one cell of the response
        Ysb = copy(Ys); Ysb[1, 5] = 3
        x = reshape(randn(MersenneTwister(11), 60), 60, 1)
        local fp, fs, fx
        @test isempty(empties(() -> (fp = fit_ordinal_gllvm_pertrait(Y; K = 1))))
        @test isempty(empties(() -> (fs = fit_ordinal_gllvm(Ys; K = 1))))
        @test isempty(empties(() -> (fx = fit_ordinal_gllvm(Ys; K = 1, X_lv = x))))
        # the same draws do warn when the user fits them
        @test length(empties(() -> fit_ordinal_gllvm_pertrait(Yb; K = 1))) == 1
        @test length(empties(() -> fit_ordinal_gllvm(Ysb; K = 1))) == 1
        local rp, rs, rx
        @test isempty(empties(() -> (rp = G._family_ci(fp, Y).refit(Yb))))
        @test isempty(empties(() -> (rs = G._family_ci(fs, Ys).refit(Ysb))))
        @test isempty(empties(() -> (rx = G._lv_boot_fns(fx, Ys, x, nothing, nothing)[2](Ysb))))
        # and the refit is the same fit
        @test rp.loglik == fit_ordinal_gllvm_pertrait(Yb; K = 1).loglik
        @test rs.loglik == fit_ordinal_gllvm(Ysb; K = 1).loglik
        @test rx.loglik == fit_ordinal_gllvm(Ysb; K = 1, X_lv = x).loglik
        # through the public interval call
        @test isempty(empties(() -> confint(fp, Y; method = :bootstrap, n_boot = 12, seed = 1)))
        @test isempty(empties(() -> confint(fs, Ys; method = :bootstrap, n_boot = 12, seed = 1)))
    end
end
