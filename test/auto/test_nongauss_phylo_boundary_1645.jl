using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Poisson

# Issue #1645: a Poisson phylogenetic fit to data with no phylogenetic signal ended at
# σ²_phy near 1e-13 with converged = true. It is now a boundary, and the numbers are kept.

const _NB1645_NEWICK = "((((t11:1.2854931105799,((t12:0.3252299389332,t5:0.3252299389332):0.3939704613692,((t6:0.2460238332159,t8:0.2460238332159):0.3551003455321,(t10:0.2887053781474,t7:0.2887053781474):0.3124188006006):0.1180762215544):0.5662927102775):0.5165334328704,t3:1.8020265434503):0.5102632290564,((t9:0.5005865681419,t2:0.5005865681419):0.5126771867901,t1:1.0132637549321):1.2990260175747):0.3904911086323,t4:2.7027808811391);"

@testset "non-Gaussian phylo σ²_phy / Λ boundary (#1645)" begin
    @testset "the rule" begin
        newick = "((A:0.3,B:0.3):0.7,(C:0.5,D:0.5):0.5);"          # height 1
        phy = augmented_phy(newick)
        zero_var = GLLVModels._phylo_variance_at_zero
        @test zero_var(2.1e-13, phy)
        @test zero_var(0.0, phy)
        @test !zero_var(1e-4, phy)
        @test !zero_var(0.5, phy)
        @test !zero_var(-0.1, phy)
        @test !zero_var(NaN, phy)
        # The height of the tree counts, not σ²_phy alone: a tree in years needs a small rate.
        years = augmented_phy("((A:3e7,B:3e7):7e7,(C:5e7,D:5e7):5e7);")
        @test !zero_var(1e-8, years)                                # a variance of 1 at the tips
        @test zero_var(1e-15, years)
        # A Normal response is compared with its residual variance.
        @test !zero_var(1e-9, phy; reference = 1e-8)
        @test zero_var(1e-2, phy; reference = 1e6)

        verdict(v, conv) = GLLVModels._phylo_zero_variance_verdict("f", v, phy, -12.0, conv, 1e-8)
        boundary = @test_logs (:warn, r"f: the phylogenetic variance ended at zero") verdict(2.1e-13, true)
        @test !boundary.converged
        @test boundary.convergence.status === :boundary
        @test boundary.convergence.boundary_params == ["σ²_phy"]
        @test boundary.convergence.logLik == -12.0
        interior = @test_logs verdict(0.4, true)
        @test interior.converged
        @test interior.convergence.status === :converged
        @test isempty(interior.convergence.boundary_params)
        stalled = @test_logs verdict(2.1e-13, false)
        @test !stalled.converged
        @test stalled.convergence.status === :not_converged
        @test isempty(stalled.convergence.boundary_params)
    end

    @testset "eight-argument PhyloGLMFit still builds" begin
        legacy = PhyloGLMFit(zeros(2), 0.2, NaN, LogLink(), Poisson(), -1.0, true, 3)
        @test legacy.converged
        @test legacy.σ²_phy == 0.2
        @test length(legacy.β) == 2
    end

    @testset "issue repro: Poisson phylo GLM with no phylogenetic signal" begin
        phy = augmented_phy(_NB1645_NEWICK)
        p = phy.n_leaves
        Y = Float64.(rand(MersenneTwister(1), Poisson(3.0), p, 20))
        f = @test_logs (:warn, r"fit_phylo_glm: the phylogenetic variance ended at zero") match_mode = :any fit_phylo_glm(
            Y, phy; family = Poisson())
        @test GLLVModels._phylo_variance_at_zero(f.σ²_phy, phy)
        @test !f.converged
        @test f.convergence.status === :boundary
        @test f.convergence.boundary_params == ["σ²_phy"]
        @test f.convergence.boundary_check_available
        @test occursin("NOT CONVERGED", sprint(show, f))
        @test occursin("boundary", sprint(show, f))
        @test isfinite(f.loglik)
    end

    @testset "phylo latent loading collapse uses stopping_reason :boundary" begin
        phy = PrecisionPhy(random_balanced_tree(2; branch_length = 0.5))
        Y = [1.0 3.0; 2.0 4.0]
        D = [1.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 1.0]
        names = Union{String,Symbol}["trait1", "trait2"]
        function hand(loading, converged, reason)
            return PrecisionMultivariateFit([1.0, 2.0], loading,
                nothing, [0.3, 0.4], :barelowrank, 1, phy, [1, 2], zeros(4),
                -11.0, converged, 1e-8, 0.2, true, 4.0, 3, reason,
                Y, D, size(Y), names)
        end
        collapsed = GLLVModels._phylo_latent_apply_loading_boundary(
            hand(reshape([1e-12, 1e-12], 2, 1), true, :converged))
        @test !collapsed.converged
        @test collapsed.stopping_reason === :boundary
        kept = GLLVModels._phylo_latent_apply_loading_boundary(
            hand(reshape([0.5, 0.2], 2, 1), true, :converged))
        @test kept.converged
        @test kept.stopping_reason === :converged
        already = GLLVModels._phylo_latent_apply_loading_boundary(
            hand(reshape([1e-12, 1e-12], 2, 1), false, :gradient_not_converged))
        @test !already.converged
        @test already.stopping_reason === :gradient_not_converged
    end

    @testset "Poisson X_lv return carries the same boundary record" begin
        phy = augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
        p = phy.n_leaves
        n = 4
        X_lv = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
        Y = Float64.(rand(MersenneTwister(2), Poisson(2.0), p, n))
        fit = GLLVModels._fit_phylo_poisson_xlv(Y, phy; K = 1, X_lv = X_lv,
            sigma2_phy_init = 1e-16, iterations = 1)
        @test fit.convergence.boundary_check_available
        # One iteration is not a finished search: that reason comes before the boundary.
        @test !fit.converged
        @test fit.convergence.status in (:boundary, :not_converged)
        @test fit.convergence.boundary_params ==
              (fit.convergence.status === :boundary ? ["σ²_phy"] : String[])
    end
end
