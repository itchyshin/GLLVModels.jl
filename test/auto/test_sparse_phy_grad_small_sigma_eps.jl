using GLLVModels, Test, Random, LinearAlgebra

# The leaf-block gradient route (`Λ_phy`, or `Λ_phy` with `σ_phy`) formed ∂ℓ/∂Λ_phy and
# ∂ℓ/∂σ_phy from a dense C⁻¹ = A⁻¹ − α W·M_sad⁻¹·W'. A⁻¹ is O(1/σ²_eps) and C⁻¹ is
# O(1/(n σ²_phy λ²)), so the difference cancels when σ_eps is small or n·σ²_phy is
# large: the value stayed exact but these two gradient blocks lost most of their digits
# (relative error 3e-3 to 6e-3 at σ_eps = 1e-3, n = 5; 2e-4 at σ_eps = 0.01, n = 100).
# Reference: central difference of the DENSE log-likelihood in BigFloat (step 1e-25),
# which is exact to far below the tolerances used here.
@testset "sparse phylo leaf-block gradient keeps its digits at small σ_eps" begin
    relmax(a, b) = Float64(maximum(abs.(a .- b)) / maximum(abs.(b)))

    function big_fd(f, A)
        h = big(1e-25)
        Ab = big.(A)
        out = similar(Ab)
        for i in eachindex(Ab)
            Ap = copy(Ab); Am = copy(Ab)
            Ap[i] += h; Am[i] -= h
            out[i] = (f(Ap) - f(Am)) / (2h)
        end
        return out
    end

    @testset "σ_eps = $(σ_eps), σ²_phy = $(σ²_phy), n = $(n), K_phy = $(K_phy)" for
            (σ_eps, σ²_phy, n, K_phy, tol) in ((0.7, 1.0, 5, 1, 1e-10),
                                               (1e-2, 1.0, 5, 1, 1e-8),
                                               (1e-3, 1.0, 5, 1, 1e-6),
                                               (1e-2, 1.0, 100, 1, 1e-7),
                                               (0.1, 100.0, 50, 2, 1e-7),
                                               (0.5, 1e4, 5, 1, 1e-8))
        Random.seed!(20261214)
        p = 12
        phy = GLLVModels.random_balanced_tree(p; branch_length = 0.2)
        y = randn(p, n)
        Λ_B = randn(p, 2)
        σ_phy = 0.5 .+ rand(p)
        Λ_phy = randn(p, K_phy)
        Σ_big = big(σ²_phy) .* big.(GLLVModels.sigma_phy_dense(phy))
        yb = big.(y); Λ_Bb = big.(Λ_B)
        dense(Lp, sp) = GLLVModels.gaussian_marginal_loglik(yb, Λ_Bb, big(σ_eps);
                                                            Λ_phy = Lp, σ_phy = sp, Σ_phy = Σ_big)

        # Mixed Λ_phy + σ_phy (K_aug = K_phy + 1).
        st = GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; Λ_phy = Λ_phy, σ_phy = σ_phy,
                                               phy = phy, σ²_phy = σ²_phy)
        g = GLLVModels.sparse_phy_grad(st)
        ref_Λ = big_fd(Lp -> dense(Lp, big.(σ_phy)), Λ_phy)
        ref_σ = big_fd(sp -> dense(big.(Λ_phy), sp), σ_phy)
        @test relmax(g.dΛ_phy, ref_Λ) < tol
        @test relmax(g.dσ_phy, ref_σ) < tol

        # Λ_phy only (K_aug = K_phy): the same route without the phylo-unique column.
        dense_latent(Lp) = GLLVModels.gaussian_marginal_loglik(yb, Λ_Bb, big(σ_eps);
                                                               Λ_phy = Lp, Σ_phy = Σ_big)
        st2 = GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; Λ_phy = Λ_phy,
                                                phy = phy, σ²_phy = σ²_phy)
        g2 = GLLVModels.sparse_phy_grad(st2)
        @test g2.dσ_phy === nothing
        @test relmax(g2.dΛ_phy, big_fd(dense_latent, Λ_phy)) < tol
    end

    # K_aug = 1 with a single Λ_phy column is the same model as phylo-unique, whose
    # gradient takes the node-frame route: the two routes must agree.
    @testset "leaf-block route agrees with the node-frame route" begin
        Random.seed!(20261215)
        p, n = 10, 8
        phy = GLLVModels.random_balanced_tree(p; branch_length = 0.3)
        y = randn(p, n); Λ_B = randn(p, 2); λ = 0.5 .+ rand(p)
        for σ_eps in (0.7, 1e-3)
            g_node = GLLVModels.sparse_phy_grad(
                GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; σ_phy = λ, phy = phy))
            g_leaf = GLLVModels.sparse_phy_grad(
                GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; Λ_phy = reshape(λ, p, 1), phy = phy))
            @test relmax(vec(g_leaf.dΛ_phy), g_node.dσ_phy) < 1e-7
        end
    end
end
