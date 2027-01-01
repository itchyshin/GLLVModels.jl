# Issue #1164 (rec A): post-fit coverage pilot for one phylo route, fit_phylo_dep_gllvm.
using Test
using GLLVModels, Random

@testset "#1164 fit_phylo_dep_gllvm post-fit pilot" begin
    Random.seed!(1164)
    phy = augmented_phy("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.1);")
    Y = randn(phy.n_leaves, 15)
    fit = fit_phylo_dep_gllvm(Y, phy; iterations = 60)
    @test fit isa GLLVModels.GllvmFit
    @test size(predict(fit, Y)) == size(Y)
    @test size(getLV(fit, Y)) == (size(Y, 2), 1)
    @test size(residuals(fit, Y)) == size(Y)
    @test_throws ArgumentError simulate(fit, 5)

    # The fit does not store Σ_phy: intervals need it again, and are refused without it.
    Σ_phy = sigma_phy_dense(phy; σ²_phy = 1.0)
    # These responses have no phylogenetic signal, and the two Julia versions draw different
    # ones. On some draws Λ_phy ends at zero: the fit then says it did not converge
    # (refs #1163) and gets no Wald interval (refs #780).
    if fit.converged
        ci = confint(fit, Y; Σ_phy = Σ_phy)
        @test ci.pd_hessian
        @test all(isfinite, ci.se) && all(ci.lower .< ci.estimate .< ci.upper)
        @test stderror(fit, Y; Σ_phy = Σ_phy) ≈ ci.se
    else
        @test convergence_status(fit) === :boundary
        @test_throws ArgumentError confint(fit, Y; Σ_phy = Σ_phy)
        @test_throws ArgumentError stderror(fit, Y; Σ_phy = Σ_phy)
    end
    @test_throws ArgumentError confint(fit, Y)
    @test_throws ArgumentError vcov(fit, Y)
    @test_throws ArgumentError stderror(fit, Y)
end
