using GLLVModels, Test, TOML, LinearAlgebra

# fit_truncated_nbinom2_gllvm_pertrait had no Laplace breakdown guard (row Q-F11-2, decided
# 15 Dec). The shared-r fitter caps the site precision eigenvalue from below (`eigmin_floor`)
# and reports a fit that ends within 10% of the floor as not converged, because Optim reports
# converged = true for a fit stalled at the 1e12 wall. The per-trait fitter now does the same.
# Data: the literal audit draws of test/fixtures/truncnb2_laplace_breakdown_audit.toml
# (p = 4, n = 150, K = 1). A floor above the healthy optimum's eigenvalue puts the optimum at
# the guard on any platform, so no optimiser path is pinned.

const _TNB_G = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "truncnb2_laplace_breakdown_audit.toml"))
_tnb_g_data(seed) = reshape(Int.(_TNB_G["seed$seed"]["Y_column_major"]), _TNB_G["p"], _TNB_G["n"])

@testset "per-trait truncated NB2: breakdown guard" begin
    flr = GLLVModels.TRUNCNB2_LAPLACE_EIGMIN_FLOOR
    @test flr == 0.1
    for seed in (104, 106)
        Y = _tnb_g_data(seed)
        fit = @test_logs (:warn, r"fit_truncated_nbinom2_gllvm_pertrait: the optimum sits at the Laplace breakdown guard") match_mode = :any fit_truncated_nbinom2_gllvm_pertrait(Y; K = 1, eigmin_floor = 2.0)
        @test !fit.converged
        # the numbers are kept
        @test isfinite(fit.loglik)
        me = GLLVModels._truncnb2_min_site_eigen(Y, fit.Λ, fit.β, fit.r)
        @test me < 1.1 * 2.0
    end
end

@testset "per-trait truncated NB2: a fit off the guard is unchanged" begin
    # Healthy optimum (smallest site eigenvalue 1.6 on the seed-104 draw): the default floor
    # of 0.1 does not move the verdict, and no breakdown warning is printed.
    Y = _tnb_g_data(104)
    logs = Test.TestLogger()
    fit = Base.CoreLogging.with_logger(logs) do
        fit_truncated_nbinom2_gllvm_pertrait(Y; K = 1)
    end
    @test !any(l -> occursin("Laplace breakdown guard", l.message), logs.logs)
    @test GLLVModels._truncnb2_min_site_eigen(Y, fit.Λ, fit.β, fit.r) > 1.1 * GLLVModels.TRUNCNB2_LAPLACE_EIGMIN_FLOOR
end
