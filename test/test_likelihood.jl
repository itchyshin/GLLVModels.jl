using GLLVModels, Test, Random, LinearAlgebra, Distributions

@testset "likelihood" begin
    @testset "matches direct MvNormal log-pdf" begin
        Random.seed!(123)
        p, K, n = 4, 2, 30
        Λ = randn(p, K)
        # Enforce lower-triangular structure on the top K rows (canonical RR form)
        for i in 1:K, k in 1:K
            if i < k
                Λ[i, k] = 0
            end
        end
        σ = 0.7
        Σ_y = Λ * Λ' + σ^2 * I
        d   = MvNormal(zeros(p), Symmetric(Σ_y))
        y   = rand(d, n)                 # p × n
        # direct:
        ll_direct = sum(logpdf(d, y[:, s]) for s in 1:n)
        # ours:
        ll_ours   = GLLVModels.gaussian_marginal_loglik(y, Λ, σ)
        @test ll_ours ≈ ll_direct rtol=1e-10
    end

    @testset "scales correctly with σ → large" begin
        # As σ grows, Σ_y ≈ σ² I and loglik should approach Gaussian iid noise
        Random.seed!(2)
        p, K, n = 3, 1, 10
        Λ = reshape([0.1, 0.0, 0.0], p, K)
        y = randn(p, n)
        ll_big = GLLVModels.gaussian_marginal_loglik(y, Λ, 100.0)
        ll_iid = sum(logpdf(Normal(0.0, 100.0), y[i, s]) for i in 1:p, s in 1:n)
        @test ll_big ≈ ll_iid rtol=1e-3
    end

    @testset "AD-friendly" begin
        using ForwardDiff
        Random.seed!(3)
        p_local, K_local, n = 5, 2, 20
        Λ = randn(p_local, K_local)
        for i in 1:K_local, k in 1:K_local
            if i < k
                Λ[i, k] = 0
            end
        end
        σ = 0.5
        y = randn(p_local, n)
        params = [log(σ); GLLVModels.pack_lambda(Λ)]
        g = ForwardDiff.gradient(prm -> GLLVModels.gaussian_nll_packed(prm, y, p_local, K_local), params)
        @test all(isfinite, g)
        @test length(g) == 1 + GLLVModels.rr_theta_len(p_local, K_local)
    end
end

# The sparse phylogenetic paths index their per-trait inputs by `t in 1:p` under
# `@inbounds`. A short input was read out of bounds and a long one was truncated,
# both returning a finite but wrong log-likelihood; the dense twin
# `gaussian_marginal_loglik` rejects the same inputs with an ArgumentError.
@testset "sparse phylo paths reject mis-sized inputs" begin
    Random.seed!(20261214)
    phy = GLLVModels.augmented_phy("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);")
    p, n = 4, 6
    y = randn(p, n)
    Λ_B = randn(p, 2)
    σ_phy = [0.5, 0.8, 0.3, 0.9]
    sparse_ll(; kw...) =
        GLLVModels.gaussian_marginal_loglik_sparse_phy(y, Λ_B, 0.7; phy = phy, kw...)
    state(; kw...) = GLLVModels.build_sparse_phy_state(y, Λ_B, 0.7; phy = phy, kw...)

    # Correctly sized inputs still agree with the dense path.
    Σ = GLLVModels.sigma_phy_dense(phy)
    dB = fill(0.1, p); dW = [0.2, 0.1, 0.3, 0.05]
    @test sparse_ll(; σ_phy = σ_phy, σ²_B = dB, σ²_W = dW) ≈
          GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, σ²_B = dB,
                                              σ²_W = dW, Σ_phy = Σ) rtol = 1e-10
    @test GLLVModels.sparse_phy_value(state(; σ_phy = σ_phy)) ≈
          GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, Σ_phy = Σ) rtol = 1e-10

    @testset "wrong length $bad" for bad in (2, 9)
        @test_throws ArgumentError sparse_ll(; σ_phy = σ_phy, σ²_B = fill(0.1, bad))
        @test_throws ArgumentError sparse_ll(; σ_phy = σ_phy, σ²_W = fill(0.1, bad))
        @test_throws ArgumentError sparse_ll(; Λ_phy = fill(0.5, bad, 1))
        @test_throws ArgumentError sparse_ll(; σ_phy = fill(0.5, bad))
        @test_throws ArgumentError sparse_ll(; σ_phy = σ_phy, Λ_W = fill(0.5, bad, 1))
        @test_throws ArgumentError GLLVModels.gaussian_marginal_loglik_sparse_phy(
            y, fill(0.5, bad, 2), 0.7; phy = phy, σ_phy = σ_phy)
        @test_throws ArgumentError state(; Λ_phy = fill(0.5, bad, 1))
        @test_throws ArgumentError state(; σ_phy = fill(0.5, bad))
        @test_throws ArgumentError GLLVModels.build_sparse_phy_state(
            y, fill(0.5, bad, 2), 0.7; phy = phy, σ_phy = σ_phy)
    end
end
