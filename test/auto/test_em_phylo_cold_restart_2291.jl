# refs #2291, #1179: after the σ_phy boundary restart of #2258, em_fit_phylo and
# em_fit_phylo_squarem left the origin but settled in a local optimum in the
# 25-tip, data-seed-3 cases (logLik about -574.13, against -519.83 from the
# gradient fit). A cold restart from the PPCA trait loadings closes that gap.
# Same original unscaled tree as test_phylo_unique_sigma_phy_boundary_1179.jl.
using GLLVModels, Test, Random, LinearAlgebra, Statistics

function _issue2291_rand_tree(nt, seed)
    rng = MersenneTwister(seed)
    nodes = [("t$i", 0.0) for i in 1:nt]
    while length(nodes) > 1
        a = splice!(nodes, rand(rng, 1:length(nodes)))
        b = splice!(nodes, rand(rng, 1:length(nodes)))
        h = max(a[2], b[2]) + 0.1 + rand(rng) * 0.5
        push!(nodes, ("(" * a[1] * ":" * string(round(h - a[2], digits = 13)) * "," *
                     b[1] * ":" * string(round(h - b[2], digits = 13)) * ")", h))
    end
    nodes[1][1] * ";"
end

_issue2291_simY(S, ds, n = 30) =
    0.8 .* (cholesky(Symmetric(S)).L * randn(MersenneTwister(ds), size(S, 1))) .+
    0.5 .* randn(MersenneTwister(ds + 10), size(S, 1), n)

@testset "EM phylo_unique cold restart after origin stall (#2291)" begin
    # The three 25-tip seed-3 cases of #2291, plus the other #1179 cases where
    # the #2258 restart also stopped short of the gradient optimum.
    cases = [(25, 25, 3, 0.25), (25, 25, 3, 1.0), (25, 25, 3, 4.0),
             (25, 25, 4, 0.25), (25, 25, 4, 1.0), (25, 25, 4, 4.0),
             (12, 5, 3, 0.25), (12, 5, 3, 1.0)]
    for (nt, ts, ds, c) in cases
        phy = augmented_phy(_issue2291_rand_tree(nt, ts))
        S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
        Y = _issue2291_simY(S0, ds)
        S = c .* S0
        g = fit_gaussian_gllvm(Y; K = 1, Σ_phy = S, has_phy_unique = true)
        @testset "tips=$(nt) data=$(ds) c=$(c)" begin
            @test g.converged && isfinite(g.logLik)
            # The cold-start EM path is slow near the optimum (about 1,200 to 1,500
            # iterations), so allow enough iterations for the increment test.
            for fit in (em_fit_phylo(Y, 1, S; tol = 1e-10, max_iter = 5000),
                        em_fit_phylo_squarem(Y, 1, S; max_iter = 5000))
                @test isfinite(fit.logLik)
                # EM must reach the gradient optimum (small tolerance for EM's stop).
                @test fit.logLik >= g.logLik - 1e-3
                # ... and never beat it by more than that tolerance.
                @test fit.logLik <= g.logLik + 1e-3
                @test fit.converged
                @test !fit.sigma_phy_boundary
                @test maximum(abs.(fit.σ_phy)) > 1e-6
            end
            # Same answer through the sparse tree path.
            fs = em_fit_phylo(Y, 1, S0; tol = 1e-10, max_iter = 5000, phy = phy)
            c == 1.0 && @test fs.logLik >= g.logLik - 1e-3
            # The default call converges too: the cold restart has its own budget
            # of 2 * 1000 iterations.
            for fit in (em_fit_phylo(Y, 1, S), em_fit_phylo_squarem(Y, 1, S))
                @test isfinite(fit.logLik) && abs(fit.logLik - g.logLik) <= 1e-3
                @test fit.converged
                @test fit.n_iter <= 2000
            end
            if c == 1.0
                # Same through the sparse tree path, with default settings.
                fd = em_fit_phylo(Y, 1, S0; phy = phy)
                @test isfinite(fd.logLik) && abs(fd.logLik - g.logLik) <= 1e-3
                @test fd.converged
            end
            # Results are deterministic.
            @test em_fit_phylo(Y, 1, S).logLik == em_fit_phylo(Y, 1, S).logLik
        end
    end
end

@testset "EM cold restart respects phy_unique_boundary_restart = false (#2291)" begin
    phy = augmented_phy(_issue2291_rand_tree(25, 25))
    S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
    Y = _issue2291_simY(S0, 3)
    for fitter in (em_fit_phylo, em_fit_phylo_squarem)
        fit = fitter(Y, 1, S0; tol = 1e-10, max_iter = 5000,
                     phy_unique_boundary_restart = false)
        @test maximum(abs.(fit.σ_phy)) < 1e-6
        @test fit.sigma_phy_boundary
        @test !fit.converged
    end
end

@testset "EM cold restart iteration budget is bounded (#2291)" begin
    phy = augmented_phy(_issue2291_rand_tree(25, 25))
    S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
    Y = _issue2291_simY(S0, 3)

    # The initial fit still stops at the caller's max_iter.
    off = em_fit_phylo(Y, 1, S0; max_iter = 5, phy_unique_boundary_restart = false)
    @test off.n_iter == 5
    @test !off.converged

    # A caller limit below the iterations needed: the cold restart stops at twice
    # that limit and honestly reports that it has not converged.
    for fitter in (em_fit_phylo, em_fit_phylo_squarem)
        fit = fitter(Y, 1, S0; max_iter = 600)
        @test fit.n_iter == 1200
        @test !fit.converged
        @test isapprox(fit.logLik, -519.8328; atol = 1e-3)
    end
end
