using GLLVModels, LinearAlgebra, Random, Test

# #1163: default start can stall at Λ_phy ≈ 0 with Optim converged=true while an
# interior start reaches a substantially higher log-likelihood. Assert the
# boundary stall is labeled, not an absolute log-likelihood gap (#505 / #1163).

const _NW_1163 = "((((t11:1.2854931105799,((t12:0.3252299389332,t5:0.3252299389332):0.3939704613692,((t6:0.2460238332159,t8:0.2460238332159):0.3551003455321,(t10:0.2887053781474,t7:0.2887053781474):0.3124188006006):0.1180762215544):0.5662927102775):0.5165334328704,t3:1.8020265434503):0.5102632290564,((t9:0.5005865681419,t2:0.5005865681419):0.5126771867901,t1:1.0132637549321):1.2990260175747):0.3904911086323,t4:2.7027808811391);"

@testset "phylo_dep 1163 zero Lambda_phy stall verdict" begin
    phy = augmented_phy(_NW_1163)
    p = phy.n_leaves
    Σ = sigma_phy_dense(phy; σ²_phy = 1.0)
    ds = 3
    Y = 0.8 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(ds), p)) .+
        0.5 .* randn(MersenneTwister(ds + 10), p, 20)
    f = @test_logs (:warn, r"phylogenetic effect ended at zero \(Λ_phy\)") match_mode = :any fit_phylo_dep_gllvm(Y, phy)
    f0 = fit_gaussian_gllvm(Y; K = 1)
    @test GLLVModels._gaussian_phy_at_boundary(f.pars, Σ)
    @test f.logLik ≈ f0.logLik atol = 1e-8
    @test !f.converged
    @test f.convergence.status === :boundary
    @test f.convergence.status !== :converged
    # PD flag is the measured one: the boundary verdict returns before the Hessian is evaluated.
    @test !f.convergence.pd_hessian
end

# X_lv path: a near-null kernel (Σ_phy = 1e-8 I) leaves the phylogenetic loadings
# unidentified (Λ_phy only enters through diag(Λ_phy Λ_phyᵀ) * 1e-8; |Λ_phy| runs to
# ~1e3 and the Hessian at the returned point is indefinite). The X_lv route skipped the
# Hessian check and reported converged = true.
@testset "phylo X_lv near-null kernel is not reported converged" begin
    decay_corr(p, d) = [exp(-d * abs(i - j)) for i in 1:p, j in 1:p]
    Random.seed!(11)
    p_H, p_P = 6, 6
    p, n = p_H + p_P, 300
    W = [exp(-abs(i - j) / 3) for i in 1:p_H, j in 1:p_P]
    Kstar = Symmetric(Matrix(make_cross_kernel(decay_corr(p_H, 0.5), decay_corr(p_P, 0.4), W; rho = 0.5)) + 1e-8I)
    Λ_phy_t = 0.8 .* randn(p, 1) .+ 0.5
    Λ_B_t = 0.6 .* randn(p, 1)
    shift = (cholesky(Kstar).L * randn(p)) .* Λ_phy_t[:, 1]
    Y = zeros(p, n)
    for s in 1:n
        Y[:, s] = Λ_B_t * randn(1) .+ shift .+ 0.3 .* randn(p)
    end
    Xlv = randn(n, 1)
    Σnull = Symmetric(1e-8 .* Matrix(1.0I, p, p))
    f = fit_gaussian_gllvm(Y; K = 1, K_phy = 1, has_phy_unique = false, Σ_phy = Σnull, X_lv = Xlv)
    @test !f.converged
    @test f.convergence.status in (:not_converged, :degenerate)
end


# The curvature check takes a full Hessian, about as costly as the fit. Above
# `_GAUSSIAN_STOP_GAIN_DENSE_MAX` parameters it is skipped, and the stop alone decides.
@testset "phylogenetic loadings: no full Hessian above the parameter limit" begin
    model = GLLVModels.GllvmModel(60, 1, 0, false, 1, false)
    pars = (Λ = ones(60, 1), Λ_W = nothing, σ_eps = 1.0, Λ_phy = ones(60, 1), σ_phy = nothing)
    Σ = Matrix(1.0I, 60, 60)
    res = GLLVModels.Optim.optimize(x -> sum(abs2, x), [1.0], GLLVModels.Optim.LBFGS())
    calls = Ref(0)
    nll(x) = (calls[] += 1; sum(abs2, x))
    flat(x) = (calls[] += 1; 0.0 * sum(x))
    conv, record = GLLVModels._gaussian_limit_verdict(model, pars, -1.0, res, true, Σ, flat,
                                                      zeros(121), ())
    @test conv
    @test record.status === :converged
    @test !record.pd_hessian        # not measured, so not claimed
    @test calls[] == 0
    conv, record = @test_logs (:warn, r"not positive") GLLVModels._gaussian_limit_verdict(
        model, pars, -1.0, res, true, Σ, flat, zeros(3), ())
    @test !conv
    @test record.status === :degenerate
    conv, record = GLLVModels._gaussian_limit_verdict(model, pars, -1.0, res, true, Σ, nll,
                                                      zeros(3), ())
    @test conv
    @test record.pd_hessian
end
