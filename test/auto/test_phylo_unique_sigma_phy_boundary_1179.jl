# refs #1179: em_fit_phylo / em_fit_phylo_squarem stalled at σ_phy = 0 and
# reported converged = true. This is the original unscaled tree from the issue;
# only the model's covariance is scaled by c.
using GLLVModels, Test, Random, LinearAlgebra, Statistics

function _issue1179_rand_tree(nt, seed)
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

_issue1179_simY(S, ds, n = 30) =
    0.8 .* (cholesky(Symmetric(S)).L * randn(MersenneTwister(ds), size(S, 1))) .+
    0.5 .* randn(MersenneTwister(ds + 10), size(S, 1), n)

@testset "EM phylo_unique σ_phy origin stall (#1179)" begin
    # The eight cases in #1179 where the default EM fits collapsed.
    cases = [(12, 5, 3, 0.25), (12, 5, 3, 1.0),
             (25, 25, 3, 0.25), (25, 25, 3, 1.0), (25, 25, 3, 4.0),
             (25, 25, 4, 0.25), (25, 25, 4, 1.0), (25, 25, 4, 4.0)]
    for (nt, ts, ds, c) in cases
        phy = augmented_phy(_issue1179_rand_tree(nt, ts))
        S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
        Y = _issue1179_simY(S0, ds)
        S = c .* S0
        # Log-likelihoods of the previously collapsed EM fits on these data.
        collapsed = nt == 12 ? -303.609 : (ds == 3 ? -574.584 : -596.494)
        @testset "tips=$(nt) data=$(ds) c=$(c)" begin
            fits = [
                em_fit_phylo(Y, 1, S; tol = 1e-10, max_iter = 5000),
                em_fit_phylo_squarem(Y, 1, S),
            ]
            if nt == 12 && c == 0.25
                push!(fits, em_fit_phylo_squarem(Y, 1, S; safety_check = false))
            end
            for fit in fits
                stalled = maximum(abs.(fit.σ_phy)) < 1e-6
                @test !stalled
                # The restart leaves the origin, although EM can still end in a local optimum.
                @test isfinite(fit.logLik) && fit.logLik > collapsed + 1e-3
                @test !stalled || !fit.converged
                @test hasproperty(fit, :sigma_phy_boundary) && !fit.sigma_phy_boundary
            end
        end
    end
end

for (idx, fitter) in enumerate((em_fit_phylo, em_fit_phylo_squarem))
    @testset "EM phylo_unique boundary restart disabled (#1179), fitter $idx" begin
        phy = augmented_phy(_issue1179_rand_tree(12, 5))
        S0 = Matrix(sigma_phy_dense(phy; σ²_phy = 1.0))
        Y = _issue1179_simY(S0, 3)
        S = 0.25 .* S0
        fit = fitter(Y, 1, S; tol = 1e-10, max_iter = 5000,
                     phy_unique_boundary_restart = false)
        @test maximum(abs.(fit.σ_phy)) < 1e-6
        @test fit.sigma_phy_boundary
        @test !fit.converged
    end
end
