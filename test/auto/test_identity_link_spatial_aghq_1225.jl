# Identity link: the linear predictor is the mean, so the spatial latent, AGHQ and
# phylogenetic kernels must not cap it at 30. With no random effect each marginal is the
# sum of the independent Poisson log-densities at mean β.
using Test, Random, LinearAlgebra, SparseArrays
using GLLVModels
using Distributions: Poisson, logpdf

@testset "identity link: spatial, AGHQ, score SD and phylo mode search do not cap means at 30" begin
    G = GLLVModels
    idl = G.IdentityLink()
    rng = MersenneTwister(1225)
    β = [80.0, 60.0, 45.0, 90.0]
    p, n = 4, 12
    Y = float.([rand(rng, Poisson(β[t])) for t in 1:p, s in 1:n])
    N = ones(p, n)
    indep(s) = sum(logpdf(Poisson(β[t]), Y[t, s]) for t in 1:p)

    A = sparse(1.0I, n, n)
    Q = sparse(1.0I, n, n)
    @test G.spde_latent_marginal_loglik(Poisson(), Y, N, zeros(p, 1), β, idl, A, Q) ≈
          sum(indep, 1:n) rtol = 1e-10
    for k in (1, 3)
        @test G.aghq_stage1a_loglik_site(Poisson(), Y[:, 1], N[:, 1], zeros(p, 1), β, idl; k = k) ≈
              indep(1) rtol = 1e-10
    end

    # The conditional SD of the score uses the curvature Σ λ²/μ + 1 at the uncapped mean.
    Λ = fill(0.5, p, 1)
    P = G._laplace_re_precision_site(Poisson(), Y[:, 1], N[:, 1], Λ, β, idl, [0.0]; hessian = :fisher)
    @test P[1, 1] ≈ 1 + sum(0.25 ./ β) rtol = 1e-10

    # Phylogenetic mode search from intercepts away from the data: the step control must
    # score a step at the same uncapped mean, so the returned point is a stationary one.
    phy = G.augmented_phy("((a:1,b:1):1,(c:1,d:1):1);")
    Qp, leaf = G._phylo_qcond(phy)
    β0 = β .- 10
    u, _ = G._phylo_glm_mode(Poisson(), Y, N, β0, idl, Qp ./ 25.0, leaf, size(Qp, 1))
    μ = β0 .+ u[leaf]
    g = -(Qp ./ 25.0) * u
    for t in 1:p
        g[leaf[t]] += sum(Y[t, s] / μ[t] - 1 for s in 1:n)
    end
    @test maximum(abs, g) < 1e-6
end
