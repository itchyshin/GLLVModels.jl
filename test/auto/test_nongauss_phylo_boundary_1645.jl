using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Poisson

# Issue #1645. On origin/main a Poisson phylo GLM with no phylogenetic signal
# returned converged = true at σ²_phy ~ 1e-13, and PhyloGLMFit had no
# convergence record. The same scale-relative rule now labels that stall
# :boundary. The helper tests do not fit; the Poisson block is the issue repro.

const _NB1645_NEWICK = "((((t11:1.2854931105799,((t12:0.3252299389332,t5:0.3252299389332):0.3939704613692,((t6:0.2460238332159,t8:0.2460238332159):0.3551003455321,(t10:0.2887053781474,t7:0.2887053781474):0.3124188006006):0.1180762215544):0.5662927102775):0.5165334328704,t3:1.8020265434503):0.5102632290564,((t9:0.5005865681419,t2:0.5005865681419):0.5126771867901,t1:1.0132637549321):1.2990260175747):0.3904911086323,t4:2.7027808811391);"

@testset "non-Gaussian phylo σ²_phy / Λ boundary (#1645)" begin
    @testset "scale-relative rule" begin
        @test GLLVModels._nongauss_phylo_variance_at_boundary(2.1e-13)
        @test GLLVModels._nongauss_phylo_variance_at_boundary(0.0)
        @test !GLLVModels._nongauss_phylo_variance_at_boundary(1e-4)
        @test !GLLVModels._nongauss_phylo_variance_at_boundary(0.5)
        @test GLLVModels._nongauss_phylo_variance_at_boundary(1e-4; scale = 1e6)
        @test !GLLVModels._nongauss_phylo_variance_at_boundary(-0.1)
        @test !GLLVModels._nongauss_phylo_variance_at_boundary(NaN)

        boundary = GLLVModels._nongauss_phylo_sigma2_convergence(2.1e-13, -12.0, true, 1e-8)
        @test !boundary.converged
        @test boundary.convergence.status === :boundary
        @test boundary.convergence.boundary_params == ["σ²_phy"]
        @test boundary.convergence.boundary_check_available

        interior = GLLVModels._nongauss_phylo_sigma2_convergence(0.4, -12.0, true, 1e-8)
        @test interior.converged
        @test interior.convergence.status === :converged
        @test isempty(interior.convergence.boundary_params)

        stalled = GLLVModels._nongauss_phylo_sigma2_convergence(2.1e-13, -12.0, false, 1.0)
        @test !stalled.converged
        @test stalled.convergence.status === :not_converged
        @test isempty(stalled.convergence.boundary_params)

        @test GLLVModels._nongauss_phylo_loading_at_boundary([1e-12, 1e-12])
        @test !GLLVModels._nongauss_phylo_loading_at_boundary([0.5, 0.2])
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
        f = fit_phylo_glm(Y, phy; family = Poisson())
        @test GLLVModels._nongauss_phylo_variance_at_boundary(f.σ²_phy;
            scale = GLLVModels._nongauss_phylo_reference_scale(f.β))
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
        @test hasproperty(fit, :convergence)
        @test fit.convergence.boundary_check_available
        if GLLVModels._nongauss_phylo_variance_at_boundary(fit.sigma2_phy;
                scale = GLLVModels._nongauss_phylo_reference_scale(fit.beta))
            @test !fit.converged
            @test fit.convergence.status in (:boundary, :not_converged)
            if fit.convergence.status === :boundary
                @test fit.convergence.boundary_params == ["σ²_phy"]
            end
        end
    end
end
