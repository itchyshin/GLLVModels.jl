using GLLVModels, Test, Random, LinearAlgebra

# ∂ℓ/∂σ²_phy was computed as ½⟨P_B, B⟩ / σ²_phy with B = σ²_phy · B₁, which is
# 0/0 = NaN at σ²_phy = 0 (no phylogenetic variance: a boundary value a fit can
# reach, and the null model of a phylogenetic-signal test). The derivative there
# is finite. Reference: central finite difference of the DENSE log-likelihood in
# s, with Σ_phy = s · G_phy (the dense value is defined on both sides of s = 0).
@testset "sparse phylo gradient is finite at σ²_phy = 0" begin
    Random.seed!(20261214)
    p, n = 6, 5
    phy = GLLVModels.random_balanced_tree(p; branch_length = 0.3)
    G_phy = GLLVModels.sigma_phy_dense(phy)
    y = randn(p, n)
    Λ_B = randn(p, 2)
    σ_eps = 0.7
    λ = 0.4 .+ rand(p)
    h = 1e-6
    relerr(a, b) = abs(a - b) / max(1.0, abs(b))

    @testset "$(route)" for route in (:phylo_unique, :phylo_latent)
        # phylo_unique takes the node-frame route, phylo_latent the leaf-block route.
        kw = route === :phylo_unique ? (; σ_phy = λ) : (; Λ_phy = reshape(λ, p, 1))
        dense(s) = GLLVModels.gaussian_marginal_loglik(y, Λ_B, σ_eps; σ_phy = λ,
                                                       Σ_phy = s .* G_phy)
        grad(s) = GLLVModels.sparse_phy_grad(
            GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; phy = phy, σ²_phy = s, kw...))

        g0 = grad(0.0)
        fd0 = (dense(h) - dense(-h)) / (2h)
        @test isfinite(g0.dσ²_phy)
        @test relerr(g0.dσ²_phy, fd0) < 1e-6
        @test isfinite(g0.dσ²_eps)
        @test all(isfinite, g0.dΛ_B)
        # The limit from the interior agrees.
        @test relerr(grad(1e-10).dσ²_phy, g0.dσ²_phy) < 1e-6

        # An interior value is unchanged by the fix (still the finite difference).
        g1 = grad(0.8)
        @test relerr(g1.dσ²_phy, (dense(0.8 + h) - dense(0.8 - h)) / (2h)) < 1e-6
    end
end
