# Issue #1153: the default (ν₀ = 3) start of fit_studentt_gllvm with estimated
# per-species ν stalled 6 logLik units below the optimum while reporting
# converged = true. gllvmTMB student(identity), latent d = 2 reaches -228.1877 on
# this draw (5 species x 30 sites, seed 2). A second start with ν reset to 10 now
# keeps the better optimum. No tolerance is relaxed; the old fit sits at -232 to -234.
# Data, R script and R output: test/fixtures/studentt_default_start_1153/.
using Test, DelimitedFiles, GLLVModels

@testset "Student-t default start reaches the gllvmTMB optimum (#1153)" begin
    Y = readdlm(joinpath(@__DIR__, "..", "fixtures", "studentt_default_start_1153", "Y.csv"), ',', Float64)
    @test size(Y) == (5, 30)
    f = fit_studentt_gllvm(Y; K = 2, nu = nothing, disp_group = :species)
    @test abs(f.loglik + 228.1877) <= 1e-3
    # At least one estimated ν passes 1e6 here, and the Wald route must condition it out.
    # Another ν sits just below 1e6 and is flat too, so the fallback for a Hessian that is
    # not positive definite may drop it as well; that depends on rounding
    # (for example on --check-bounds=yes).
    ci = confint(f, Y; method = :wald)
    flat = ["nu[$i]" for i in findall(>(1e6), f.ν)]
    @test !isempty(flat)
    @test issubset(flat, ci.boundary_terms)
    @test all(startswith("nu["), ci.boundary_terms)
    @test !ci.pd_hessian
end
