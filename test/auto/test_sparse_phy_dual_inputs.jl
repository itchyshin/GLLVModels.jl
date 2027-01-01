using GLLVModels, Test, Random, ForwardDiff

# The sparse phylogenetic path is evaluation-only (CHOLMOD is Float64-only; documented
# in `gaussian_marginal_loglik_sparse_phy`). Calling it under ForwardDiff used to fail
# with a raw `MethodError: no method matching Float64(::ForwardDiff.Dual…)` from inside
# the body. It now throws an ArgumentError that names the limitation and points to the
# analytic gradient, which is checked below for every parameter the message names.
@testset "sparse phylo path refuses ForwardDiff duals with a clear error" begin
    Random.seed!(20261214)
    phy = GLLVModels.augmented_phy("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);")
    p, n = 4, 6
    y = randn(p, n); Λ_B = randn(p, 2); σ_phy = [0.5, 0.8, 0.3, 0.9]
    sparse_ll(; y = y, Λ_B = Λ_B, σ_eps = 0.7, σ_phy = σ_phy, σ²_phy = 1.0) =
        GLLVModels.gaussian_marginal_loglik_sparse_phy(y, Λ_B, σ_eps; σ_phy = σ_phy,
                                                       phy = phy, σ²_phy = σ²_phy)
    state(; Λ_B = Λ_B, σ_eps = 0.7, σ_phy = σ_phy, σ²_phy = 1.0, Λ_phy = nothing) =
        GLLVModels.build_sparse_phy_state(y, Λ_B, σ_eps; Λ_phy = Λ_phy, σ_phy = σ_phy, phy = phy,
                                          σ²_phy = σ²_phy)

    @test_throws ArgumentError ForwardDiff.derivative(s -> sparse_ll(σ_eps = s), 0.7)
    @test_throws ArgumentError ForwardDiff.derivative(s -> sparse_ll(σ²_phy = s), 1.0)
    @test_throws ArgumentError ForwardDiff.gradient(s -> sparse_ll(σ_phy = s), σ_phy)
    @test_throws ArgumentError ForwardDiff.gradient(L -> sparse_ll(Λ_B = L), Λ_B)
    @test_throws ArgumentError ForwardDiff.gradient(Y -> sparse_ll(y = Y), y)
    @test_throws ArgumentError ForwardDiff.derivative(
        s -> GLLVModels.sparse_phy_value(state(σ_eps = s)), 0.7)
    @test_throws ArgumentError ForwardDiff.derivative(
        s -> GLLVModels.sparse_phy_value(state(σ²_phy = s)), 1.0)
    @test_throws ArgumentError ForwardDiff.gradient(
        s -> GLLVModels.sparse_phy_value(state(σ_phy = s)), σ_phy)

    msg = try
        ForwardDiff.derivative(s -> sparse_ll(σ_eps = s), 0.7)
    catch err
        sprint(showerror, err)
    end
    @test occursin("evaluation-only", msg) && occursin("sparse_phy_grad", msg)
    # The message promises only the route that is checked below.
    @test !occursin("gaussian_marginal_loglik`", msg) && !occursin("edge_phy", msg)

    # Float64 evaluation is unchanged, and the analytic gradient is the supported route.
    Σ = GLLVModels.sigma_phy_dense(phy)
    @test sparse_ll() ≈ GLLVModels.gaussian_marginal_loglik(y, Λ_B, 0.7; σ_phy = σ_phy, Σ_phy = Σ) rtol = 1e-10
    @test GLLVModels.sparse_phy_value(state()) ≈ sparse_ll() rtol = 1e-12
    # The advice in the message: `sparse_phy_grad` against central differences of the value.
    value(; k...) = GLLVModels.sparse_phy_value(state(; k...))
    h = 1e-5
    fd(f, x::Real) = (f(x + h) - f(x - h)) / (2h)
    fd(f, x::AbstractArray) = [(e = zeros(size(x)); e[i] = h; (f(x .+ e) - f(x .- e)) / (2h))
                               for i in CartesianIndices(x)]
    g = GLLVModels.sparse_phy_grad(state())
    @test g.dσ²_phy ≈ fd(s -> value(σ²_phy = s), 1.0) rtol = 1e-6
    @test g.dσ²_eps ≈ fd(v -> value(σ_eps = sqrt(v)), 0.7^2) rtol = 1e-6
    @test g.dσ_phy ≈ fd(s -> value(σ_phy = s), σ_phy) rtol = 1e-6
    @test g.dΛ_B ≈ fd(L -> value(Λ_B = L), Λ_B) rtol = 1e-6
    Λ_phy = randn(p, 1)
    gl = GLLVModels.sparse_phy_grad(state(Λ_phy = Λ_phy))
    @test gl.dΛ_phy ≈ fd(L -> value(Λ_phy = L), Λ_phy) rtol = 1e-6
    @test gl.dσ_phy ≈ fd(s -> value(Λ_phy = Λ_phy, σ_phy = s), σ_phy) rtol = 1e-6
end
