# refs #1218 (D-388, item 22): the check of a tree precision's log-determinant allows the rounding
# error that the tree's shortest branch makes unavoidable, and still refuses a wrong value.
using GLLVModels, Test, Random, LinearAlgebra, SparseArrays

# A tree of 6 tips and height 2 with one pair of tips on branches of length `e`.
_tl_tree(e) = "(((a:$e,b:$e):$(1.0 - e),(c:0.4,d:0.4):0.6):1.0,(f:1.2,g:1.2):0.8);"
_tl_phy(e) = GLLVModels._phylo_latent_tree_precision(_tl_tree(e))[1]
_tl_with(phy, log_det) = PrecisionPhy{Float64}(phy.n_leaves, phy.n_aug, phy.Q, log_det, phy.scale,
                                               phy.species_aug_id, phy.node_labels)

# Correlation of the tips, from the depth at which each pair splits.
function _tl_corr(e)
    C = Matrix(1.0I, 6, 6)
    C[1, 2] = C[2, 1] = (2 - e) / 2
    for (i, j) in ((1, 3), (1, 4), (2, 3), (2, 4)); C[i, j] = C[j, i] = 0.5; end
    C[3, 4] = C[4, 3] = 0.8
    C[5, 6] = C[6, 5] = 0.4
    return C
end

@testset "limit grows with the rounding error, and not for ordinary trees" begin
    for e in (0.5, 1e-3, 1e-6, 1e-8, 1e-9, 1e-10, 1e-11)
        phy = _tl_phy(e)
        admitted = GLLVModels._validate_precision_fit_input(phy)
        @test admitted.log_det == phy.log_det
        bound = 2eps() * dot(diag(phy.Q), diag(inv(Symmetric(Matrix(phy.Q)))))
        limit = clamp(bound, 1e-8, 1e-4)
        # The same limit through the bridge payload.
        @test GLLVModels.admit_phylo_precision_payload(
            GLLVModels.phylo_precision_payload(phy)).log_det == phy.log_det
        # A wrong log_det is refused as soon as it is off by a few times that limit.
        for off in (4 * limit, -4 * limit, 0.1)
            bad = _tl_with(phy, phy.log_det + off)
            @test_throws r"GJL-GATE-PRECISION-FIT-LOGDET" GLLVModels._validate_precision_fit_input(bad)
            @test_throws r"GJL-GATE-PHYLO-PAYLOAD-LOGDET" GLLVModels.admit_phylo_precision_payload(
                GLLVModels.phylo_precision_payload(bad))
        end
        e >= 1e-6 && @test limit == 1e-8
    end
    @test !GLLVModels._precision_logdet_agrees(_tl_phy(0.5).Q, NaN)
    @test !GLLVModels._precision_logdet_agrees(_tl_phy(0.5).Q, 2e-8)     # no rounding excuse
end

@testset "a newly admitted tree gives the right log-likelihood" begin
    rng = MersenneTwister(1218)
    m = 24
    tips = ["a", "b", "c", "d", "f", "g"]
    obs = repeat(1:6, inner = 4)
    Y = randn(rng, 3, m)
    for e in (1e-9, 1e-10, 1e-11)
        fit = fit_phylo_latent_gllvm(Y, tips[obs]; d = 1, tree = _tl_tree(e))
        # The same model written as one dense normal density at the fitted values.
        C = _tl_corr(e)[obs, obs]
        V = kron(C, fit.loading * fit.loading') + kron(I(m), Diagonal(fit.residual_variance))
        r = vec(Y .- fit.beta)
        F = cholesky(Symmetric(Matrix(V)))
        dense = -0.5 * (length(r) * log(2π) + logdet(F) + dot(r, F \ r))
        @test fit.loglik ≈ dense atol = 1e-4
    end
    @test_throws r"GJL-GATE-PHYLO-TREE-PRECISION-FLOAT64" fit_phylo_latent_gllvm(
        Y, tips[obs]; d = 1, tree = _tl_tree(1e-14))
end
