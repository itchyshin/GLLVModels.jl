# Issue #1153: the single default start of fit_studentt_gllvm can end below the highest
# maximum while reporting converged = true. With the shared scale (disp_group = :shared)
# the seed-2 draw of the issue ends near -234.36; random loading starts reach about -229.2 or higher.
# `n_init` (opt-in, default 1) keeps the best of several starts.
using Test, DelimitedFiles, GLLVModels

@testset "Student-t n_init (#1153)" begin
    Y = readdlm(joinpath(@__DIR__, "..", "fixtures", "studentt_default_start_1153", "Y.csv"), ',', Float64)
    f1 = fit_studentt_gllvm(Y; K = 2)
    f6 = fit_studentt_gllvm(Y; K = 2, n_init = 6)
    # Which maximum a start reaches depends on rounding (Julia version, --check-bounds);
    # six starts reached between -229.52 and -228.84 and one start between -235.25 and
    # -234.35 in the runs on 1.10 and 1.13.
    @test f6.loglik >= -230.0
    @test f6.loglik > f1.loglik + 4
    @test f6.converged
    one = fit_studentt_gllvm(Y; K = 2, n_init = 1)
    @test one.loglik == f1.loglik && one.Λ == f1.Λ
    # the front door (one scale per trait there) passes the keyword on
    g = fit_gllvm(Y; family = StudentTFamily(), K = 2, n_init = 2)
    s2 = fit_studentt_gllvm(Y; K = 2, disp_group = :species, n_init = 2)
    @test g.loglik == s2.loglik
    @test s2.loglik >= -228.1887
    @test_throws ArgumentError fit_studentt_gllvm(Y; K = 2, n_init = 0)

    # A fit flagged only for ν at the Gaussian limit is not passed over for a lower one.
    cand(ll, converged, nu_boundary) = (; loglik = ll, converged, nu_boundary)
    better = GLLVModels._studentt_better_start
    @test better(cand(-228.0, false, true), cand(-234.0, true, false))
    @test !better(cand(-234.0, true, false), cand(-228.0, false, true))
    @test !better(cand(-228.0, false, false), cand(-234.0, true, false))
end
