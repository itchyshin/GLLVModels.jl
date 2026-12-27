using GLLVModels, Test, Random, LinearAlgebra

# Q-F14-5: the sparse phylo likelihood returns a Float64 for every input eltype
# (CHOLMOD runs in Float64). The docstring says so; this pins the behaviour.
@testset "sparse phylo likelihood returns Float64 for BigFloat inputs" begin
    rng = MersenneTwister(1215)
    phy = GLLVModels.augmented_phy("(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1);")
    p, n, K = 8, 5, 1
    Λ = 0.6 .* randn(rng, p, K)
    σ = 0.4 .+ rand(rng, p)
    y = randn(rng, p, n)
    ll64 = gaussian_marginal_loglik_sparse_phy(y, Λ, 0.7; σ_phy = σ, phy = phy)
    llbig = gaussian_marginal_loglik_sparse_phy(big.(y), big.(Λ), big(0.7); σ_phy = big.(σ), phy = phy)
    @test ll64 isa Float64
    @test llbig isa Float64
    @test isfinite(ll64)
    @test llbig ≈ ll64 rtol = 1e-12
end
