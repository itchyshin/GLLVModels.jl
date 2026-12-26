using GLLVModels, Test, Random
const _SA_ORD_MK_1215 = GLLVModels.StatsAPI

# `confint` / `stderror` / `vcov` accept an explicit `mask` for `OrdinalFit` and
# `OrdinalPerTraitFit`. A fit made from a completed `Y` plus `mask = M` and a fit made from
# `Y` with `missing` at the masked cells (no mask) are the same fit, so they must give the
# same table. Before this the explicit mask was refused with an ArgumentError.
@testset "ordinal confint with an explicit mask (Q-F25-7)" begin
    rng = MersenneTwister(1215)
    p, n = 4, 60
    Y = rand(rng, 1:3, p, n)
    M = trues(p, n); M[rand(rng, p, n) .< 0.15] .= false
    @test 0 < count(!, M) < p * n
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!M] .= missing
    lk = GLLVModels.ProbitLink()

    for (name, fitter) in (("OrdinalFit", fit_ordinal_gllvm), ("OrdinalPerTraitFit", fit_ordinal_gllvm_pertrait))
        @testset "$name" begin
            fm = fitter(Y; K = 1, link = lk, mask = M)
            fy = fitter(Ym; K = 1, link = lk)
            @test string(nameof(typeof(fm))) == name
            # wald: same table, to tight tolerance
            a = confint(fm, Y; mask = M)
            b = confint(fy, Ym)
            @test all(isfinite, a.se)
            @test isapprox(a.se, b.se; rtol = 1e-8)
            @test isapprox(a.estimate, b.estimate; rtol = 1e-8)
            @test isapprox(a.lower, b.lower; rtol = 1e-8) && isapprox(a.upper, b.upper; rtol = 1e-8)
            @test isapprox(_SA_ORD_MK_1215.stderror(fm, Y; mask = M), _SA_ORD_MK_1215.stderror(fy, Ym); rtol = 1e-8)
            Va = _SA_ORD_MK_1215.vcov(fm, Y; mask = M)
            @test isapprox(Va, _SA_ORD_MK_1215.vcov(fy, Ym); rtol = 1e-6)
            # the mask changes the answer (it is not ignored)
            @test !isapprox(a.se, confint(fm, Y).se; rtol = 1e-3)
            # explicit mask AND missing cells combine
            M2 = copy(M); M2[1, 1:3] .= false
            Ym2 = copy(Ym); Ym2[1, 1:3] .= missing
            fc = fitter(Ym2; K = 1, link = lk)
            c1 = confint(fc, Ym2)
            @test all(isfinite, c1.se)
            # explicit M2 on a Y with missing at ~M: the union of the two is M2 .& M = M2
            M3 = trues(p, n); M3[1, 1:3] .= false
            c2 = confint(fc, Ym; mask = M3)
            @test isapprox(c1.se, c2.se; rtol = 1e-8)
            c3 = confint(fc, Y; mask = M2)
            @test isapprox(c1.se, c3.se; rtol = 1e-8)
            # all-observed mask is the unmasked call
            @test isequal(confint(fy, Ym; mask = trues(p, n)).se, b.se)
            # bootstrap: runs, keeps replicates, same seed gives the same table
            bm = confint(fm, Y; method = :bootstrap, n_boot = 12, seed = 7, mask = M, parm = a.term[1])
            by = confint(fy, Ym; method = :bootstrap, n_boot = 12, seed = 7, parm = a.term[1])
            @test bm.n_converged >= 6
            @test isequal(bm.lower, by.lower) && isequal(bm.upper, by.upper)
            # wrong-shaped / empty masks still throw
            @test_throws ArgumentError confint(fm, Y; mask = trues(p + 1, n))
            @test_throws ArgumentError confint(fm, Y; mask = falses(p, n))
        end
    end
end
