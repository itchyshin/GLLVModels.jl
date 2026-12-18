# Input checks at the sparse phylogeny entry points (rows Q-F14-1, Q-F14-4):
# a negative sigma^2_phy, a non-positive sigma^2_eps in build_node_perspecies,
# and a response with zero sites are refused with an ArgumentError.
using GLLVModels, Test, Random, LinearAlgebra

@testset "sparse phylogeny input checks (1215)" begin
    phy = augmented_phy("(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,(E:0.2,F:0.2):0.1);")
    p = phy.n_leaves
    Random.seed!(1215)
    Λ_B = reshape(randn(p), p, 1)
    σ_phy = fill(0.5, p)
    y = randn(p, 12)
    Σ = sigma_phy_dense(phy; σ²_phy = 1.0)
    ll = GLLVModels.gaussian_marginal_loglik_sparse_phy

    @testset "negative sigma^2_phy refused, zero and positive accepted" begin
        @test_throws ArgumentError ll(y, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = -0.05)
        @test_throws ArgumentError ll(y, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = NaN)
        @test_throws ArgumentError GLLVModels.build_sparse_phy_state(y, Λ_B, 0.5;
            σ_phy = σ_phy, phy = phy, σ²_phy = -0.05)
        @test isfinite(ll(y, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = 0.0))
        @test isfinite(ll(y, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = 0.7))
        err = try ll(y, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = -0.05); nothing
              catch e; e end
        @test occursin("σ²_phy", sprint(showerror, err))
    end

    @testset "build_node_perspecies refuses sigma^2_eps <= 0" begin
        @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, 0.01 .* σ_phy, -0.5)
        @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, 0.01 .* σ_phy, 0.0)
        @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, 0.01 .* σ_phy, NaN)
        st = GLLVModels.build_node_perspecies(phy, 0.3 .* σ_phy, 0.5)
        @test all(isfinite, GLLVModels.grad_node_perspecies(st, y[:, 1], 0.0))
    end

    @testset "zero sites refused" begin
        y0 = zeros(p, 0)
        @test_throws ArgumentError ll(y0, Λ_B, 0.5; σ_phy = σ_phy, phy = phy, σ²_phy = 0.7)
        @test_throws ArgumentError GLLVModels.build_sparse_phy_state(y0, Λ_B, 0.5;
            σ_phy = σ_phy, phy = phy, σ²_phy = 0.7)
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik_contrasts(y0, Λ_B, 0.5;
            σ_phy = ones(p), tree = phy, σ²_phy = 0.7)
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik(y0, Λ_B, 0.5;
            σ_phy = σ_phy, Σ_phy = Σ)
        # no phylogenetic block: dense path is unchanged
        @test GLLVModels.gaussian_marginal_loglik(y0, Λ_B, 0.5) == 0.0
    end
end
