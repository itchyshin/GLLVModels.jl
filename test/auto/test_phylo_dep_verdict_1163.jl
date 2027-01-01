using GLLVModels, LinearAlgebra, Random, Test

# #1163: default start can stall at Λ_phy ≈ 0 with Optim converged=true while an
# interior start reaches a substantially higher log-likelihood. The fit restarts
# from nonzero loadings; a stall from an explicit start is labelled (#505).

const _NW_1163 = "((((t11:1.2854931105799,((t12:0.3252299389332,t5:0.3252299389332):0.3939704613692,((t6:0.2460238332159,t8:0.2460238332159):0.3551003455321,(t10:0.2887053781474,t7:0.2887053781474):0.3124188006006):0.1180762215544):0.5662927102775):0.5165334328704,t3:1.8020265434503):0.5102632290564,((t9:0.5005865681419,t2:0.5005865681419):0.5126771867901,t1:1.0132637549321):1.2990260175747):0.3904911086323,t4:2.7027808811391);"

@testset "phylo_dep 1163 zero Lambda_phy stall restart" begin
    phy = augmented_phy(_NW_1163)
    p = phy.n_leaves
    Σ = sigma_phy_dense(phy; σ²_phy = 1.0)
    ds = 3
    Y = 0.8 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(ds), p)) .+
        0.5 .* randn(MersenneTwister(ds + 10), p, 20)
    f0 = fit_gaussian_gllvm(Y; K = 1)

    # The default start walks to Λ_phy = 0 and is restarted from there.
    f = fit_phylo_dep_gllvm(Y, phy)
    g = fit_gaussian_gllvm(Y; K = 1, K_phy = p, Σ_phy = Σ,
        λ_phy_init = 0.5 .* tril(ones(p, p)))
    @test !GLLVModels._gaussian_lambda_phy_at_boundary(f.pars)
    @test f.logLik >= g.logLik - 1e-4
    @test f.logLik > f0.logLik + 30

    # n_iter counts every run once, the accepted restart included.
    h = fit_gaussian_gllvm(
        0.8 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(2), p)) .+
        0.5 .* randn(MersenneTwister(12), p, 20); K = 1, K_phy = 1, Σ_phy = Σ)
    for fit in (f, h)
        stages = GLLVModels.optimizer_info(fit).stages
        @test any(s -> s.name === :phy_boundary_restart && s.accepted, stages)
        @test fit.n_iter == sum(GLLVModels.Optim.iterations(s.result) for s in stages)
    end

    # Same when the response is in other units.
    fs = fit_phylo_dep_gllvm(1000 .* Y, phy)
    @test fs.logLik + length(Y) * log(1000) >= g.logLik - 1e-4

    # The restart starts do not depend on the units, at rank 1 too.
    r1 = fit_gaussian_gllvm(Y; K = 1, K_phy = 1, Σ_phy = Σ)
    r1s = fit_gaussian_gllvm(1000 .* Y; K = 1, K_phy = 1, Σ_phy = Σ)
    @test r1.logLik > f0.logLik + 20
    @test !GLLVModels._gaussian_lambda_phy_at_boundary(r1s.pars)
    @test r1s.logLik + length(Y) * log(1000) ≈ r1.logLik atol = 1e-4

    # Here the best point found has loadings of mixed sign: restarts from all-equal
    # loadings stop 9 log-likelihood units below it and report convergence.
    Y2 = 0.8 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(2), p)) .+
         0.5 .* randn(MersenneTwister(12), p, 20)
    mixed = fit_gaussian_gllvm(Y2; K = 1, K_phy = 1, Σ_phy = Σ,
        λ_phy_init = 0.3 .* ones(p, 1))
    @test h.logLik >= mixed.logLik - 1e-4

    # The same at rank 2, where those restarts stop 44 units below.
    Y7 = 1.5 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(7), p)) .+
         0.5 .* randn(MersenneTwister(17), p, 20)
    r2 = fit_gaussian_gllvm(Y7; K = 1, K_phy = 2, Σ_phy = Σ)
    σ7 = GLLVModels.ppca_init(Y7, 1)[2]
    tri = [Float64(i >= k) for i in 1:p, k in 1:2]
    ref = fit_gaussian_gllvm(Y7; K = 1, K_phy = 2, Σ_phy = Σ,
        λ_phy_init = σ7 .* [sum(view(Y7, i, :)) < 0 ? -2.0 : 2.0 for i in 1:p] .* tri)
    @test r2.logLik >= ref.logLik - 1e-4

    # An explicit start is not restarted, and a stall there is still labelled.
    z = @test_logs (:warn, r"phylogenetic effect ended at zero \(Λ_phy\)") match_mode = :any fit_gaussian_gllvm(
        Y; K = 1, K_phy = p, Σ_phy = Σ, λ_phy_init = zeros(p, p))
    @test GLLVModels._gaussian_lambda_phy_at_boundary(z.pars)
    @test GLLVModels._gaussian_phy_at_boundary(z.pars, Σ)
    @test z.logLik ≈ f0.logLik atol = 1e-8
    @test !z.converged
    @test z.convergence.status === :boundary
    # PD flag is the measured one: the boundary verdict returns before the Hessian is evaluated.
    @test !z.convergence.pd_hessian
end

# With every trait's mean over sites at zero, the effect shared across sites explains nothing,
# so zero phylogenetic loadings are the best point: the restarts run and are not kept.
@testset "phylo 1163 restart keeps zero loadings when they are best" begin
    phy = augmented_phy(_NW_1163)
    p = phy.n_leaves
    Σ = sigma_phy_dense(phy; σ²_phy = 1.0)
    Y = 0.8 .* (cholesky(Symmetric(Σ)).L * randn(MersenneTwister(3), p)) .+
        0.5 .* randn(MersenneTwister(13), p, 20)
    Y0 = Y .- sum(Y; dims = 2) ./ size(Y, 2)
    restarts(fit) = filter(s -> s.name === :phy_boundary_restart,
                           GLLVModels.optimizer_info(fit).stages)

    f = fit_gaussian_gllvm(Y0; K = 1, K_phy = 1, Σ_phy = Σ)
    @test length(restarts(f)) == 4
    @test !any(s -> s.accepted, restarts(f))
    @test GLLVModels._gaussian_lambda_phy_at_boundary(f.pars)
    @test !f.converged
    @test f.convergence.status === :boundary

    # A `has_phy_unique` fit is not restarted.
    u = fit_gaussian_gllvm(Y0; K = 1, K_phy = 1, has_phy_unique = true, Σ_phy = Σ)
    @test GLLVModels._gaussian_lambda_phy_at_boundary(u.pars)
    @test isempty(restarts(u))

    # Nor is `iterations = 0`, which asks for the start itself. In these units the start's
    # loadings are already below the zero test.
    z = fit_gaussian_gllvm(1e-8 .* Y; K = 1, K_phy = 1, Σ_phy = Σ, iterations = 0)
    @test GLLVModels._gaussian_lambda_phy_at_boundary(z.pars)
    @test isempty(restarts(z))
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


# The curvature and Newton-step checks of `K_phy > 0` fits have no parameter-count limit, and
# bootstrap refits get them too.
@testset "phylogenetic loadings: curvature is checked at every size and in refits" begin
    p, n = 60, 80
    rng = MersenneTwister(5)
    Σ = [0.5^abs(i - j) for i in 1:p, j in 1:p]
    Y = randn(rng, p, 1) .* randn(rng, 1, n) .+
        cholesky(Symmetric(Σ)).L * randn(rng, p, 1) .+ 0.5 .* randn(rng, p, n)
    for flag in (true, false)
        f = fit_gaussian_gllvm(Y; K = 1, K_phy = 1, Σ_phy = Σ, _flag_limits = flag)
        @test length(f.pars.θ_packed) > GLLVModels._GAUSSIAN_STOP_GAIN_DENSE_MAX
        # measured, not skipped
        f.converged && @test f.convergence.pd_hessian
    end
end
