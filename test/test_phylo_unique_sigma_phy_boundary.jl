# Issue #1179: a phylogenetic effect that ends at zero (`em_fit_phylo`, `em_fit_phylo_squarem`,
# and `fit_gaussian_gllvm` with `has_phy_unique = true`). A larger start is tried once, the
# better fit is kept, and a fit that stays at zero is not reported as converged.

using GLLVModels, Test, Random, LinearAlgebra, Statistics

function _issue1179_rand_tree(nt, seed, c = 1.0)
    rng = MersenneTwister(seed)
    nodes = [("t$i", 0.0) for i in 1:nt]
    while length(nodes) > 1
        a = splice!(nodes, rand(rng, 1:length(nodes)))
        b = splice!(nodes, rand(rng, 1:length(nodes)))
        h = max(a[2], b[2]) + 0.1 + rand(rng) * 0.5
        push!(nodes, ("(" * a[1] * ":" * string(round(c * (h - a[2]), digits = 13)) * "," *
                     b[1] * ":" * string(round(c * (h - b[2]), digits = 13)) * ")", h))
    end
    nodes[1][1] * ";"
end

_issue1179_y(S, ds, n = 30) =
    0.8 .* (cholesky(Symmetric(S)).L * randn(MersenneTwister(ds), size(S, 1))) .+
    0.5 .* randn(MersenneTwister(ds + 10), size(S, 1), n)

_issue1179_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

@testset "phylogenetic effect that ends at zero (#1179)" begin
    phy = augmented_phy(_issue1179_rand_tree(12, 5, 0.25))
    S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
    Y = _issue1179_y(S0, 3)
    S = 0.25 .* S0
    f0 = fit_gaussian_gllvm(Y; K = 1)
    s0 = 0.5 / sqrt(mean(diag(S)))

    @testset "a better fit away from zero is found" begin
        e = em_fit_phylo(Y, 1, S; tol = 1e-10, max_iter = 5000)
        g = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S)
        g_best = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = S,
                                    σ_phy_init = s0)
        @test g_best.logLik > f0.logLik + 1.0
        @test maximum(abs.(g_best.pars.σ_phy)) > 0.05
        @test abs(g.logLik - g_best.logLik) < 0.5
        @test maximum(abs.(g.pars.σ_phy)) > 0.05
        @test g.converged
        @test e.logLik > f0.logLik + 1.0
        @test !e.sigma_phy_boundary
        # The start that frees it (#2067) follows the height of the tree.
        for h in (1e-4, 1e4)
            gh = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = h .* S)
            @test gh.converged
            @test abs(gh.logLik - g.logLik) < 1e-3
            @test sqrt(h) .* abs.(gh.pars.σ_phy) ≈ abs.(g.pars.σ_phy) rtol = 1e-2
        end
    end

    @testset "a tiny start alone still ends at zero, and says so" begin
        Λ0, σ0 = GLLVModels.ppca_init(Y, 1)
        # A start small enough that one EM step is a no-op.
        start = (λ_init = Matrix{Float64}(Λ0), σ_eps_init = σ0, σ_phy_init = fill(1e-9, 12))
        stuck = _issue1179_quiet() do
            em_fit_phylo(Y, 1, S; start..., _restart_zero = false)
        end
        @test stuck.sigma_phy_boundary
        @test !stuck.converged
        @test isfinite(stuck.logLik)
        freed = em_fit_phylo(Y, 1, S; start..., tol = 1e-10, max_iter = 5000)
        @test freed.logLik > stuck.logLik + 1.0
        @test !freed.sigma_phy_boundary
        raw = @test_logs (:warn, r"em_fit_phylo_squarem: the phylogenetic effect ended at zero") match_mode = :any em_fit_phylo_squarem(
            Y, 1, S; start..., safety_check = false)
        @test raw.sigma_phy_boundary
        @test !raw.converged
        safe = em_fit_phylo_squarem(Y, 1, S; start...)
        @test safe.logLik > stuck.logLik + 1.0
        @test !safe.sigma_phy_boundary
    end

    @testset "the units of the data and of the tree do not matter" begin
        big, small = 1e4, 1e-4
        pars(a, b) = (Λ = a .* ones(4, 1), σ_eps = a, Λ_phy = nothing,
                      σ_phy = b .* ones(4))
        Σ = Matrix(1.0I, 4, 4)
        at0 = GLLVModels._gaussian_phy_at_boundary
        for u in (1.0, big, small), h in (1.0, big, small)
            @test at0(pars(u, u * 1e-6 / sqrt(h)), h .* Σ)
            @test !at0(pars(u, u * 1e-2 / sqrt(h)), h .* Σ)
        end
    end
end
