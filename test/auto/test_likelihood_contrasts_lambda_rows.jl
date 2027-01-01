using GLLVModels, Test, Random

# `gaussian_marginal_loglik_contrasts` checked `y`, `Λ_phy` and `σ_phy` against the tree
# but not `Λ_B`, which it then read for t in 1:p under `@inbounds`: too few rows was an
# out-of-bounds read (a BoundsError only with --check-bounds=yes), too many a
# DimensionMismatch from inside the product, and a `Λ_B` with no columns and the wrong
# row count was accepted. The dense `gaussian_marginal_loglik` refuses all three.
@testset "contrast-scale likelihood rejects a Λ_B with the wrong row count" begin
    Random.seed!(20261214)
    phy = GLLVModels.augmented_phy("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);")
    p, n = 4, 6
    y = randn(p, n); Λ_B = randn(p, 2); σ_phy = [0.5, 0.8, 0.3, 0.9]

    for kw in ((; σ_phy = σ_phy), (;))        # trait-specific and trait-homogeneous branches
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik_contrasts(
            y, Λ_B[1:2, :], 0.7; tree = phy, kw...)
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik_contrasts(
            y, vcat(Λ_B, Λ_B[1:2, :]), 0.7; tree = phy, kw...)
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik_contrasts(
            y, zeros(3, 0), 0.7; tree = phy, kw...)
    end

    # Correctly sized calls are unchanged and still match the dense path.
    Σ = GLLVModels.sigma_phy_dense(phy)
    @test GLLVModels.gaussian_marginal_loglik_contrasts(y, Λ_B, 0.7; σ_phy = σ_phy, tree = phy) ≈
          GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, Σ_phy = Σ) rtol = 1e-10
    @test GLLVModels.gaussian_marginal_loglik_contrasts(y, zeros(p, 0), 0.7; σ_phy = σ_phy, tree = phy) ≈
          GLLVModels.gaussian_marginal_loglik(y, zeros(p, 0), 0.7; σ_phy = σ_phy, Σ_phy = Σ) rtol = 1e-10
end
