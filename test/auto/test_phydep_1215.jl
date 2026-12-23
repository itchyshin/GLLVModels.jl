# fit_phylo_dep_gllvm input checks (row Q-F13-4): sigma^2_phy must be finite and
# positive, and Sigma_phy together with a non-default sigma^2_phy is refused.
using GLLVModels, Test, Random

@testset "fit_phylo_dep_gllvm sigma^2_phy checks (1215)" begin
    phy = augmented_phy("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);")
    p = phy.n_leaves
    Random.seed!(1215)
    y = randn(p, 20)
    Σ = sigma_phy_dense(phy; σ²_phy = 1.0)

    for bad in (-1.0, 0.0, NaN, Inf)
        @test_throws ArgumentError fit_phylo_dep_gllvm(y, phy; σ²_phy = bad)
        @test_throws ArgumentError fit_phylo_dep_gllvm(y, phy; Σ_phy = Σ, σ²_phy = bad)
    end
    @test_throws ArgumentError fit_phylo_dep_gllvm(y, phy; Σ_phy = Σ, σ²_phy = 2.0)
    err = try fit_phylo_dep_gllvm(y, phy; Σ_phy = Σ, σ²_phy = 2.0); nothing catch e; e end
    @test occursin("σ²_phy", sprint(showerror, err))
    @test occursin("Σ_phy", sprint(showerror, err))

    # the message tells a user whose Σ_phy is already scaled not to scale it again
    @test occursin("give only one; if Σ_phy is already scaled, leave σ²_phy out",
                   sprint(showerror, err))

    # accepted calls are unchanged
    f1 = fit_phylo_dep_gllvm(y, phy; σ²_phy = 2.0)
    @test f1 isa GllvmFit
    f2 = fit_phylo_dep_gllvm(y, phy; Σ_phy = Σ)
    @test f2 isa GllvmFit
    # following the message gives the same fit as σ²_phy = 2
    f3 = fit_phylo_dep_gllvm(y, phy; Σ_phy = sigma_phy_dense(phy; σ²_phy = 2.0))
    @test f3.logLik ≈ f1.logLik
end
