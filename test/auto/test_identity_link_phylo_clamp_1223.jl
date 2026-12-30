# Identity link, phylogenetic and coevolution GLMs: the linear predictor is the mean, so it
# must not be capped at 30. With no random effect the marginal is the sum of the independent
# Poisson log-densities at mean β.
using Test, Random, LinearAlgebra
using GLLVModels
using Distributions: Poisson, logpdf

@testset "identity link: phylo and coevolution GLMs do not cap means at 30" begin
    G = GLLVModels
    idl = G.IdentityLink()
    rng = MersenneTwister(1223)
    β = [80.0, 60.0, 45.0, 90.0]
    p, n = 4, 30
    Y = float.([rand(rng, Poisson(β[t])) for t in 1:p, s in 1:n])
    N = ones(p, n)
    indep = sum(logpdf(Poisson(β[t]), Y[t, s]) for t in 1:p, s in 1:n)

    phy = G.augmented_phy("((a:1,b:1):1,(c:1,d:1):1);")
    @test phylo_glm_marginal_loglik(Poisson(), Y, N, β, 1e-10, phy; link = idl) ≈ indep rtol = 1e-6

    Ks = Matrix{Float64}(I, n, n)
    @test coevolution_glm_marginal_loglik(Poisson(), Y, N, β, zeros(p, 1), 1.0, Ks; link = idl) ≈
          indep rtol = 1e-10
end
