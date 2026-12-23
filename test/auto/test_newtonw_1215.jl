using GLLVModels, Test, Random, Distributions, StableRNGs

# Q-F13-3: the Newton mode search of the Gamma and Beta phylo x predictor-informed-latent
# (xlv) Laplace marginals used the Fisher weight. When y is far from mu the Fisher curvature
# is too small, the loop crawls, and at the default maxiter = 80 the marginal came back as
# -Inf where maxiter = 500 finds the mode. The search now uses max(observed, Fisher) as the
# NB2 route does (#1125). The mode, and so the marginal, does not depend on the weight; the
# reference values below are the main-branch values at maxiter = 500.
const _NW15_TREE = "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);"

function _nw15_data(seed, fam)
    rng = StableRNG(seed)      # the same data on every Julia version
    p, n, K, q = 6, 40, 2, 1
    X = randn(rng, n, q)
    Lam = 0.4 .* randn(rng, p, K)
    alpha = 0.3 .* randn(rng, q, K)
    Z = X * alpha .+ randn(rng, n, K)
    if fam === :gamma
        beta = fill(log(100.0), p)
        eta = beta .+ Lam * transpose(Z)
        Y = [rand(rng, Gamma(2.0, exp(eta[t, s]) / 2.0)) for t in 1:p, s in 1:n]
    else
        beta = fill(log(0.9 / 0.1), p)
        eta = beta .+ Lam * transpose(Z)
        Y = [clamp(rand(rng, Beta(20 / (1 + exp(-eta[t, s])), 20 / (1 + exp(eta[t, s])))), 1e-6, 1 - 1e-6)
             for t in 1:p, s in 1:n]
    end
    return Y, beta, Lam, alpha, X
end

@testset "Gamma and Beta xlv mode search finds the mode at the default maxiter" begin
    phy = GLLVModels.augmented_phy(_NW15_TREE)

    # Gamma, mean near 100 (on main: -Inf at maxiter = 80, -1337.1414256265384 at 500)
    Y, beta, Lam, alpha, X = _nw15_data(2, :gamma)
    g80 = GLLVModels._phylo_gamma_xlv_marginal_loglik(Y, beta, Lam, alpha, 2.0, 0.5, phy, X)
    g500 = GLLVModels._phylo_gamma_xlv_marginal_loglik(Y, beta, Lam, alpha, 2.0, 0.5, phy, X; maxiter = 500)
    @test isfinite(g80)
    @test g80 ≈ g500 rtol = 1e-8
    @test g80 ≈ -1337.1414256265384 rtol = 1e-6

    # Beta, mean near 0.9 (on main: -Inf at maxiter = 80, 334.4634793190537 at 500)
    Y, beta, Lam, alpha, X = _nw15_data(21, :beta)
    b80 = GLLVModels._phylo_beta_xlv_marginal_loglik(Y, beta, Lam, alpha, 20.0, 0.5, phy, X)
    b500 = GLLVModels._phylo_beta_xlv_marginal_loglik(Y, beta, Lam, alpha, 20.0, 0.5, phy, X; maxiter = 500)
    @test isfinite(b80)
    @test b80 ≈ b500 rtol = 1e-8
    @test b80 ≈ 334.4634793190537 rtol = 1e-6
end
