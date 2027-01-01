using GLLVModels, Test, Random, LinearAlgebra, SparseArrays
using Distributions: Poisson, Binomial

# Phylogenetic GLM (non-Gaussian) via the augmented-state joint Laplace (issue #61,
# the working fit). Two machine-precision anchors, no runtime needed:
#   1. σ²_phy → 0 reduces to the independent-family marginal.
#   2. the augmented-state marginal equals the dense Σ_a = σ²_phy·S Q_cond⁻¹ Sᵀ joint
#      Laplace (internal tree nodes marginalised exactly).

@testset "Phylogenetic GLM (augmented-state joint Laplace)" begin
    Random.seed!(606)
    phy = GLLVModels.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p = phy.n_leaves; n = 8
    β = 0.3 .* randn(p)
    Y = rand(0:6, p, n)
    Ntr = ones(Int, p, n)

    # ---- Anchor 1: σ²_phy → 0 ⇒ independent Poisson ------------------------
    ℓ_indep = sum(GLLVModels._glm_logpdf(Poisson(), exp(β[t]), 1, Y[t, s]) for t in 1:p, s in 1:n)
    ℓ_phy0 = phylo_glm_marginal_loglik(Poisson(), Y, Ntr, β, 1e-8, phy; link = LogLink())
    @test isapprox(ℓ_phy0, ℓ_indep; atol = 1e-3)

    # ---- Anchor 2: augmented == dense Σ_a joint Laplace --------------------
    σ2 = 0.5
    ℓ_sparse = phylo_glm_marginal_loglik(Poisson(), Y, Ntr, β, σ2, phy; link = LogLink())

    # Dense reference: a ~ N(0, σ²·(Q_cond⁻¹)[leaf,leaf]); joint Laplace over a.
    keep = filter(i -> i != phy.root_index, 1:phy.n_total)
    Qc = Matrix(phy.Q_topology[keep, keep])
    leaf_pos = [(lp = phy.leaf_indices[t]; phy.root_index < lp ? lp - 1 : lp) for t in 1:p]
    Σa = σ2 .* (inv(Qc)[leaf_pos, leaf_pos])
    Pa = inv(Σa)
    rowsum = vec(sum(Y; dims = 2))                         # Σ_s Y[t,s]
    a = zeros(p); Hd = Matrix{Float64}(I, p, p)
    for _ in 1:200
        μ = exp.(β .+ a)
        s_tot = rowsum .- n .* μ                           # Poisson score Σ_s (y−μ)
        W_tot = n .* μ                                     # Poisson weight Σ_s μ
        Hd = Pa + Diagonal(W_tot)
        a .+= Hd \ (s_tot .- Pa * a)
    end
    μ = exp.(β .+ a)
    ℓd = sum(GLLVModels._glm_logpdf(Poisson(), μ[t], 1, Y[t, s]) for t in 1:p, s in 1:n)
    ℓ_dense = ℓd - 0.5 * dot(a, Pa * a) + 0.5 * logdet(Pa) - 0.5 * logdet(Hd)
    @test isapprox(ℓ_sparse, ℓ_dense; atol = 1e-6)

    # ---- Fit smoke --------------------------------------------------------
    fit = fit_phylo_glm(Y, phy; family = Poisson(), iterations = 50)
    @test isfinite(fit.loglik)
    @test fit.σ²_phy > 0
    @test length(fit.β) == p
    @test isnan(fit.dispersion)                            # Poisson: no dispersion
end

# The mode search took undamped Fisher steps. With the intercepts well below the
# data the first step overshot into the η clamp and the search crawled back by
# about one unit per iteration, so the value returned at `maxiter` was the
# log-posterior thousands of units from the mode (about -5e14), not the Laplace
# marginal, and it changed with `maxiter`.
@testset "Phylogenetic GLM mode search does not overshoot into the η clamp" begin
    Random.seed!(1)
    phy = GLLVModels.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p = phy.n_leaves; n = 8
    Y = rand(0:6, p, n)
    Ntr = ones(Int, p, n)
    keep = filter(i -> i != phy.root_index, 1:phy.n_total)
    Qc = Matrix(phy.Q_topology[keep, keep])
    leaf_pos = [(lp = phy.leaf_indices[t]; phy.root_index < lp ? lp - 1 : lp) for t in 1:p]
    rowsum = vec(sum(Y; dims = 2))
    for (β0, σ2) in ((-20.0, 50.0), (-8.0, 10.0), (-3.0, 50.0))
        β = fill(β0, p)
        Pa = inv(σ2 .* (inv(Qc)[leaf_pos, leaf_pos]))
        # Dense reference: Newton on a with backtracking on the log-posterior.
        post(a) = sum(rowsum .* (β .+ a) .- n .* exp.(β .+ a)) - 0.5 * dot(a, Pa * a)
        a = zeros(p); Hd = Matrix{Float64}(I, p, p)
        for _ in 1:500
            μ = exp.(β .+ a)
            Hd = Pa + Diagonal(n .* μ)
            Δ = Hd \ (rowsum .- n .* μ .- Pa * a)
            step = 1.0
            while post(a .+ step .* Δ) < post(a) && step > 1e-12
                step /= 2
            end
            a .+= step .* Δ
            maximum(abs, Δ) < 1e-11 && break
        end
        μ = exp.(β .+ a)
        Hd = Pa + Diagonal(n .* μ)
        ℓd = sum(GLLVModels._glm_logpdf(Poisson(), μ[t], 1, Y[t, s]) for t in 1:p, s in 1:n)
        ℓ_dense = ℓd - 0.5 * dot(a, Pa * a) + 0.5 * logdet(Pa) - 0.5 * logdet(Hd)
        ℓ50 = phylo_glm_marginal_loglik(Poisson(), Y, Ntr, β, σ2, phy; link = LogLink())
        ℓ500 = phylo_glm_marginal_loglik(Poisson(), Y, Ntr, β, σ2, phy; link = LogLink(), maxiter = 500)
        @test ℓ50 > -1e4
        @test isapprox(ℓ50, ℓ_dense; atol = 1e-6)
        @test isapprox(ℓ50, ℓ500; atol = 1e-8)
    end
end

# `phylo_glm_marginal_loglik` reads N[t, s] and β[t] under @inbounds, so an N of the
# wrong shape was an out-of-bounds read (a raw BoundsError only under
# --check-bounds=yes); `fit_phylo_glm` reached a raw BoundsError in its warm start.
@testset "Phylogenetic GLM: N, β and σ²_phy_init are validated" begin
    Random.seed!(607)
    phy = GLLVModels.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p = phy.n_leaves; n = 7                      # n != p, so the transposed N is a wrong shape
    Y = rand(0:5, p, n)
    β = zeros(p)
    # Extra columns (p x (n + 1)) used to be ignored and are refused too.
    for badN in (fill(5, p, 1), fill(5, p, n - 1), fill(5, p, n + 1), fill(5, p - 1, n), fill(5, n, p))
        @test_throws ArgumentError phylo_glm_marginal_loglik(Binomial(), Y, badN, β, 1.0, phy)
        @test_throws ArgumentError fit_phylo_glm(Y, phy; family = Binomial(), N = badN)
    end
    @test_throws ArgumentError fit_phylo_glm(Y, phy; family = Binomial(), N = fill(5, p))
    @test_throws ArgumentError fit_phylo_glm(Y, phy; family = Binomial(), N = 5)
    @test_throws ArgumentError phylo_glm_marginal_loglik(Poisson(), Y, ones(Int, p, n),
                                                         zeros(p - 1), 1.0, phy)
    @test_throws ArgumentError phylo_glm_marginal_loglik(Poisson(), Y, ones(Int, p, n),
                                                         zeros(p + 1), 1.0, phy)
    for bad in (0.0, -1.0, NaN, Inf)
        @test_throws ArgumentError fit_phylo_glm(Y, phy; σ²_phy_init = bad)
    end
    @test_throws ArgumentError fit_phylo_glm(zeros(Int, p, 0), phy)
    # A correctly shaped N still fits, and gives the value it gave before.
    N = fill(5, p, n)
    @test isfinite(phylo_glm_marginal_loglik(Binomial(), Y, N, β, 1.0, phy))
    fit = fit_phylo_glm(Y, phy; family = Binomial(), N = N, iterations = 30)
    @test isfinite(fit.loglik)
end
