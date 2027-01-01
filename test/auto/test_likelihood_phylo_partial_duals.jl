using GLLVModels, Test, Random, ForwardDiff

# In the phylogenetic branch of the dense `gaussian_marginal_loglik`, the site covariance
# `A = Λ_U Λ_U' + diag(d_total)` was built with the element type of `Λ_U`, while `d_total`
# carries the promoted type that also covers Σ_phy, Λ_phy, σ_phy, σ²_B and σ²_W. Taking a
# ForwardDiff derivative in those parameters ONLY (Λ_B, y and σ_eps plain numbers) then
# failed with a raw `MethodError: no method matching Float64(::ForwardDiff.Dual…)`.
# `gaussian_marginal_loglik_edge_phy` delegates here, so its derivative in σ²_phy alone
# failed the same way. Reference: central finite differences of the same function.
@testset "dense phylo likelihood differentiates in the phylo parameters alone" begin
    Random.seed!(20261214)
    nw = "((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);"
    phy = GLLVModels.augmented_phy(nw)
    Σ = GLLVModels.sigma_phy_dense(phy)
    p, n = 4, 6
    y = randn(p, n); Λ_B = randn(p, 2); σ_phy = [0.5, 0.8, 0.3, 0.9]
    Λ_phy = randn(p, 1); σ²_B = [0.2, 0.1, 0.3, 0.4]; σ²_W = [0.1, 0.2, 0.1, 0.3]
    ll(; σ_phy = σ_phy, Λ_phy = Λ_phy, s = 1.0, σ²_B = σ²_B, σ²_W = σ²_W) =
        GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, Λ_phy = Λ_phy,
                                            Σ_phy = s .* Σ, σ²_B = σ²_B, σ²_W = σ²_W)
    function fd_grad(f, x; h = 1e-6)
        g = similar(x, Float64)
        for i in eachindex(x)
            xp = copy(x); xm = copy(x); xp[i] += h; xm[i] -= h
            g[i] = (f(xp) - f(xm)) / (2h)
        end
        return g
    end
    h = 1e-6

    @test ForwardDiff.derivative(s -> ll(s = s), 1.0) ≈ (ll(s = 1 + h) - ll(s = 1 - h)) / (2h) rtol = 1e-6
    @test ForwardDiff.gradient(v -> ll(σ_phy = v), σ_phy) ≈ fd_grad(v -> ll(σ_phy = v), σ_phy) rtol = 1e-6
    @test ForwardDiff.gradient(L -> ll(Λ_phy = L), Λ_phy) ≈ fd_grad(L -> ll(Λ_phy = L), Λ_phy) rtol = 1e-6
    @test ForwardDiff.gradient(v -> ll(σ²_B = v), σ²_B) ≈ fd_grad(v -> ll(σ²_B = v), σ²_B) rtol = 1e-6
    @test ForwardDiff.gradient(v -> ll(σ²_W = v), σ²_W) ≈ fd_grad(v -> ll(σ²_W = v), σ²_W) rtol = 1e-6

    # The derivative in σ²_phy must match the analytic sparse gradient of the same model.
    st = GLLVModels.build_sparse_phy_state(y, Λ_B, 0.7; σ_phy = σ_phy, phy = phy)
    d_dense = ForwardDiff.derivative(
        s -> GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, Σ_phy = s .* Σ), 1.0)
    @test d_dense ≈ GLLVModels.sparse_phy_grad(st).dσ²_phy rtol = 1e-9

    # Edge-incidence path: AD in σ²_phy alone (its documented use).
    ep = GLLVModels.edge_phy(nw)
    edge(s) = GLLVModels.gaussian_marginal_loglik_edge_phy(y, Λ_B, 0.7; σ_phy = σ_phy, phy = ep, σ²_phy = s)
    @test ForwardDiff.derivative(edge, 1.0) ≈ d_dense rtol = 1e-9

    # Plain Float64 evaluation and all-parameter AD are unchanged.
    @test ll() isa Float64
    g_all = ForwardDiff.gradient(
        v -> GLLVModels.gaussian_marginal_loglik(y, reshape(v[1:8], p, 2), v[9]; σ_phy = v[10:13], Σ_phy = Σ),
        vcat(vec(Λ_B), 0.7, σ_phy))
    @test g_all[10:13] ≈ ForwardDiff.gradient(
        v -> GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = v, Σ_phy = Σ), σ_phy) rtol = 1e-10
end
