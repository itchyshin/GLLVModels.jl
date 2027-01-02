using Test, GLLVModels, Random, LinearAlgebra, Statistics, SparseArrays, StableRNGs, ForwardDiff

# REML for the one-trait tree fitters, `fit_phylo_gaussian` and `fit_branch_re` (issue #2172):
# y ~ N(μ, σ² C + σ²_eps I). The oracle below is the restricted likelihood written from C.

const _T1 = GLLVModels

function _t1_dense(y, C, s, e)
    V = cholesky(Symmetric(s .* C + e * I))
    one_ = ones(length(y))
    a = dot(one_, V \ one_)
    r = y .- dot(one_, V \ y) / a
    return -0.5 * ((length(y) - 1) * log(2π) + logdet(V) + log(a) + dot(r, V \ r))
end

# A random binary tree with branch lengths in [0.1, 1.1], so it is not ultrametric.
function _t1_tree(rng, p)
    act = ["t$i" for i in 1:p]
    len() = round(0.1 + rand(rng); digits = 2)
    while length(act) > 1
        a = popat!(act, rand(rng, 1:length(act)))
        b = popat!(act, rand(rng, 1:length(act)))
        push!(act, "($a:$(len()),$b:$(len()))")
    end
    return only(act) * ";"
end

_t1_draw(rng, C, s, e) = 1 .+ cholesky(Symmetric(s .* C + e * I)).L * randn(rng, size(C, 1))

_t1_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

@testset "REML for one trait on a tree" begin
    rng = StableRNG(2172)
    nwk = _t1_tree(rng, 30)
    phy, edge = augmented_phy(nwk), edge_phy(nwk)
    C = sigma_phy_dense(phy)
    y = _t1_draw(rng, C, 1.0, 1.0)
    f = fit_phylo_gaussian(phy, y; reml = true)
    s, e = f.Σ[1][1], f.sigma_eps^2

    @testset "the restricted likelihood" begin
        @test f isa GLLVModels.GaussianREMLTermsFit && f.model === :phylo
        @test f.status === :interior && f.converged
        @test f.reml_loglik ≈ _t1_dense(y, C, s, e) atol = 1e-8
        for (a, b) in ((1.001, 1), (0.999, 1), (1, 1.001), (1, 0.999))
            @test _t1_dense(y, C, a * s, b * e) < f.reml_loglik
        end
        V = Symmetric(s .* C + e * I)
        @test f.β[1] ≈ sum(V \ y) / sum(V \ ones(30))
        @test stderror(f)[1] ≈ sqrt(1 / sum(V \ ones(30)))
        @test dof(f) == 3 && nobs(f) == 30
        @test extract_Sigma(f; level = :phylo).Sigma[1, 1] == s
        @test extract_Sigma(f; level = :residual).Sigma[1, 1] ≈ e
        # Observed information of the dense likelihood.
        H = ForwardDiff.hessian(x -> -_t1_dense(y, C, x[1], x[2]), [s, e])
        @test f.se_Σ[1][1] ≈ sqrt(inv(H)[1, 1]) rtol = 1e-4
    end

    @testset "tips listed in another order than the nodes" begin
        pp = PrecisionPhy(phy)
        o = randperm(StableRNG(3), 30)
        moved = PrecisionPhy(pp.n_leaves, pp.n_aug, pp.Q, pp.log_det, pp.scale,
            pp.species_aug_id[o], pp.node_labels)
        g = fit_phylo_gaussian(moved, y[o]; reml = true)
        @test g.reml_loglik ≈ f.reml_loglik atol = 1e-8
        @test g.Σ[1][1] ≈ s rtol = 1e-5
    end

    @testset "every tree type and both searches" begin
        for g in (fit_branch_re(edge, y; reml = true),
                fit_phylo_gaussian(PrecisionPhy(phy), y; reml = true),
                fit_phylo_gaussian(nwk, y; reml = true),
                fit_phylo_gaussian(phy, y; reml = true, algorithm = :lbfgs),
                fit_branch_re(edge, y; reml = true, algorithm = :lbfgs))
            @test g.reml_loglik ≈ f.reml_loglik atol = 1e-7
            @test g.Σ[1][1] ≈ s rtol = 1e-4
            @test g.sigma_eps^2 ≈ e rtol = 1e-4
            @test f.reml_loglik >= g.reml_loglik - 1e-7
        end
        @test fit_phylo_gaussian(phy, y; reml = true, algorithm = :lbfgs).algorithm === :lbfgs
        @test fit_branch_re(edge, y; reml = true, algorithm = :lbfgs).algorithm === :lbfgs
        unit = augmented_phy("((a:1,b:1):2,(c:2,(d:1,e:1):1):1);"; correlation = true)
        x = [1.0, 2.0, 0.0, 3.0, 2.5]
        g = _t1_quiet(() -> fit_phylo_gaussian(unit, x; reml = true))
        @test g.reml_loglik ≈ _t1_dense(x, sigma_phy_dense(unit), g.Σ[1][1], g.sigma_eps^2) atol = 1e-6
    end

    @testset "data where one start misses the maximum" begin
        # With one start the search ends at an interior point, lower by about 0.017.
        cases = [
            ("((t1:0.14,t6:0.25):1.03,(t8:0.93,(t4:0.79,((t2:0.17,(t7:0.28,t3:0.14):0.63):0.66," *
             "t5:1.0):0.19):0.45):1.08);",
             [0.466, -0.35, 0.767, 1.282, 0.189, -0.684, -0.189, -0.613], -8.436943373425),
            ("(t4:0.69,(((t3:0.24,t2:1.03):0.37,t6:0.36):0.15,(t5:0.25,t1:0.35):0.44):0.44);",
             [0.709, 0.729, 1.913, -0.973, 0.667, 0.45], -7.566293056171),
            ("(t7:0.32,(((t6:0.94,t3:0.59):0.3,t8:0.67):0.63,(t4:0.67,((t1:0.55,t2:0.11):0.95," *
             "t5:0.35):0.66):0.49):0.97);",
             [0.232, 2.388, 1.78, 0.859, -0.824, 2.092, 0.801, 1.629], -11.433015913727),
        ]
        for (tree, x, best) in cases
            for g in (_t1_quiet(() -> fit_phylo_gaussian(augmented_phy(tree), x; reml = true)),
                    _t1_quiet(() -> fit_branch_re(edge_phy(tree), x; reml = true)))
                @test g.status === :boundary
                @test g.reml_loglik ≈ best atol = 1e-6
            end
        end
    end

    @testset "a variance at zero" begin
        # no signal: σ² = 0, and the fit is the ordinary mean and variance
        x = [0.232, 2.388, 1.78, 0.859, -0.824, 2.092, 0.801, 1.629]
        tree = "(t7:0.32,(((t6:0.94,t3:0.59):0.3,t8:0.67):0.63,(t4:0.67,((t1:0.55,t2:0.11):0.95," *
               "t5:0.35):0.66):0.49):0.97);"
        g = @test_logs (:warn, r"variance at zero") fit_phylo_gaussian(augmented_phy(tree), x; reml = true)
        @test g.status === :boundary && !g.converged
        @test g.Σ[1][1] == 0 && g.boundary == ["ψ²[phylo]"]
        @test g.sigma_eps^2 ≈ var(x) rtol = 1e-6
        @test g.β[1] ≈ mean(x)
        # no residual: σ² has the closed form of the contrasts
        t6 = "(t4:0.69,(((t3:0.24,t2:1.03):0.37,t6:0.36):0.15,(t5:0.25,t1:0.35):0.44):0.44);"
        x6 = [0.709, 0.729, 1.913, -0.973, 0.667, 0.45]
        h = _t1_quiet(() -> fit_phylo_gaussian(augmented_phy(t6), x6; reml = true))
        C6 = sigma_phy_dense(augmented_phy(t6))
        μ = sum(C6 \ x6) / sum(C6 \ ones(6))
        @test h.status === :boundary && "σ_eps" in h.boundary
        @test h.β[1] ≈ μ rtol = 1e-5
        @test h.Σ[1][1] ≈ dot(x6 .- μ, C6 \ (x6 .- μ)) / 5 rtol = 1e-5
    end

    @testset "tips of almost no length" begin
        tree = "((a:1e-8,b:1e-8):1,((c:0.5,d:1.5):0.5,(e:1,f:0.3):0.2):0.4);"
        x = [2.0, 2.3, -0.4, 0.9, 0.1, 0.6]
        for g in (_t1_quiet(() -> fit_phylo_gaussian(augmented_phy(tree), x; reml = true)),
                _t1_quiet(() -> fit_branch_re(edge_phy(tree), x; reml = true)))
            @test g.reml_loglik ≈ _t1_dense(x, sigma_phy_dense(augmented_phy(tree)),
                g.Σ[1][1], g.sigma_eps^2) atol = 1e-6
        end
        # A length of exactly zero is refused when the tree is read.
        @test_throws "branch length must be > 0" augmented_phy("((a:0,b:1):1,c:1);")
        @test_throws "branch length must be > 0" edge_phy("((a:0,b:1):1,c:1);")
    end

    @testset "two and three species, stars" begin
        @test_throws ArgumentError fit_phylo_gaussian(augmented_phy("(a:1,b:2);"), [0.0, 1.0]; reml = true)
        @test_throws ArgumentError fit_branch_re(edge_phy("(a:1,b:2);"), [0.0, 1.0]; reml = true)
        three = augmented_phy("((a:1,b:1):1,c:2);")
        g = _t1_quiet(() -> fit_phylo_gaussian(three, [0.0, 0.4, 2.0]; reml = true))
        @test g.status in (:interior, :boundary)
        @test g.reml_loglik ≈ _t1_dense([0.0, 0.4, 2.0], sigma_phy_dense(three),
            g.Σ[1][1], g.sigma_eps^2) atol = 1e-6
        # a star: the tips are the only nodes
        star(l) = PrecisionPhy(length(l), length(l), sparse(Diagonal(1 ./ l)), -sum(log, l), 1.0,
            collect(eachindex(l)), ["s$i" for i in eachindex(l)])
        x = [0.3, -1.0, 0.8, 2.0, 0.1, -0.4]
        equal = star(ones(6))
        @test_throws ArgumentError fit_phylo_gaussian(equal, x; reml = true)
        unequal = star([0.1, 0.5, 1.0, 1.5, 2.0, 3.0])
        h = _t1_quiet(() -> fit_phylo_gaussian(unequal, x; reml = true))
        @test h.status in (:interior, :boundary)
        @test h.reml_loglik ≈ _t1_dense(x, Diagonal([0.1, 0.5, 1.0, 1.5, 2.0, 3.0]),
            h.Σ[1][1], h.sigma_eps^2) atol = 1e-6
    end

    @testset "units" begin
        for (cy, cl) in ((1e-6, 1.0), (1e6, 1.0), (1.0, 1e-6), (1.0, 1e6))
            tree = replace(nwk, r":([0-9.]+)" => m -> ":$(parse(Float64, m[2:end]) * cl)")
            for g in (fit_phylo_gaussian(augmented_phy(tree), cy .* y; reml = true),
                    fit_branch_re(edge_phy(tree), cy .* y; reml = true))
                @test g.status === :interior
                @test g.Σ[1][1] * cl / cy^2 ≈ s rtol = 1e-5
                @test g.sigma_eps^2 / cy^2 ≈ e rtol = 1e-5
                @test g.reml_loglik ≈ f.reml_loglik - 29 * log(cy) atol = 1e-6
            end
        end
        g = fit_phylo_gaussian(phy, y .+ 1e4; reml = true)
        @test g.Σ[1][1] ≈ s rtol = 1e-5
        @test g.β[1] - 1e4 ≈ f.β[1] atol = 1e-6
    end

    @testset "a known residual variance" begin
        g = fit_branch_re(edge, y; reml = true, fix_σ²_eps = 0.4)
        @test g.sigma_fixed && g.sigma_eps^2 ≈ 0.4 && dof(g) == 2
        @test g.reml_loglik ≈ _t1_dense(y, C, g.Σ[1][1], 0.4) atol = 1e-8
        for a in (1.001, 0.999)
            @test _t1_dense(y, C, a * g.Σ[1][1], 0.4) < g.reml_loglik
        end
        for bad in (0.0, -1.0, NaN, Inf, 1e-14)
            @test_throws ArgumentError fit_branch_re(edge, y; reml = true, fix_σ²_eps = bad)
        end
    end

    @testset "many species, and a comb tree" begin
        for tree in (_t1_tree(StableRNG(5), 2000),
                foldl((t, i) -> "($t:1,t$i:1)", 2:2000; init = "t1") * ";")
            big = augmented_phy(tree)
            x = randn(StableRNG(6), 2000)
            g = _t1_quiet(() -> fit_phylo_gaussian(big, x; reml = true))
            @test g.status in (:interior, :boundary)
            @test nobs(g) == 2000
        end
    end

    @testset "same model as DRModels.jl" begin
        # Stored from DRModels (DRM.jl main 05c664577), y ~ 1 + phylo(1 | species) on the same
        # tree; it scales the tree covariance to a correlation, h is the tree height.
        tree = "((((t1:0.2,t2:0.2):0.4,(t3:0.3,t4:0.3):0.3):0.9,((t5:0.5,t6:0.5):0.5," *
               "(t7:0.1,t8:0.1):0.9):0.5):0.5,((t9:0.6,t10:0.6):0.8,((t11:0.4,t12:0.4):0.4," *
               "(t13:0.7,t14:0.7):0.1):0.6):0.6);"
        x = [-0.118, 0.771, 0.229, -0.194, 0.877, 0.823, -0.754, 0.731, 3.591, 2.619, 1.596,
             0.78, 2.374, 1.411]
        h = 2.0
        g = fit_phylo_gaussian(augmented_phy(tree), x; reml = true)
        @test g.reml_loglik ≈ -18.479154208526 atol = 1e-8
        @test g.β[1] ≈ 1.2271850188 atol = 1e-5
        @test sqrt(g.Σ[1][1] * h) ≈ 1.0004491967 rtol = 1e-4
        @test log(g.sigma_eps) ≈ -0.5990143865 atol = 1e-4
    end

    @testset "what REML does not take, and maximum likelihood is unchanged" begin
        for kw in ((; profile_mu = false), (; μ0 = 0.0), (; logσ²phy0 = 0.0), (; logσ²eps0 = 0.0),
                (; g_tol = 1e-8))
            @test_throws "not used with reml = true" fit_phylo_gaussian(phy, y; reml = true, kw...)
        end
        for kw in ((; σ²_init = 1.0), (; σ²_eps_init = 1.0), (; tol = 1e-8))
            @test_throws "not used with reml = true" fit_branch_re(edge, y; reml = true, kw...)
        end
        @test_throws "needs reml = true" fit_phylo_gaussian(phy, y; algorithm = :lbfgs)
        @test_throws "needs reml = true" fit_phylo_gaussian(PrecisionPhy(phy), y; algorithm = :lbfgs)
        @test_throws "needs reml = true" fit_branch_re(edge, y; algorithm = :lbfgs)
        @test_throws "fit_branch_re: max_iter must be at least 1" fit_branch_re(edge, y;
            reml = true, max_iter = 0)
        for fit in (x -> fit_phylo_gaussian(phy, x; reml = true), x -> fit_branch_re(edge, x; reml = true))
            @test_throws "missing values" fit(vcat(missing, y[2:end]))
            @test_throws "non-finite" fit(vcat(NaN, y[2:end]))
            @test_throws "constant" fit(fill(1.0, 30))
        end
        @test_throws "not available for a fit of fit_phylo_gaussian" extract_phylo_signal(f)
        for read in (predict, fitted, residuals, coef_table)
            @test_throws ArgumentError read(f)
        end
        a, b = fit_phylo_gaussian(phy, y), fit_phylo_gaussian(phy, y; reml = false)
        @test a isa GLLVModels.PhyloGaussianFit
        @test (a.μ, a.σ²_phy, a.σ²_eps, a.negll) == (b.μ, b.σ²_phy, b.σ²_eps, b.negll)
        c, d = fit_branch_re(edge, y), fit_branch_re(edge, y; reml = false)
        @test c isa GLLVModels.BranchREFit
        @test (c.μ, c.σ², c.σ²_eps, c.negll) == (d.μ, d.σ², d.σ²_eps, d.negll)
    end
end

# L-BFGS can run a residual SD down to where nothing can be computed. The fit then failed with a
# log-likelihood of -Inf, depending on rounding (so on the units of y).
@testset "L-BFGS runs the residual SD too low" begin
    # One start: the residual SD is put back at the floor.
    z = [0.8699, 0.7251, 0.0232, 0.02072, -0.07772, -0.02202, 0.3928, -0.04952, -12.98, 0.8113]
    y = [-0.216, 0.1573, 0.02559, 0.01774, -0.0928, 0.02324, -0.1732, 0.05911, -4.75, -2.139]
    slopes(c, algorithm) = _t1_quiet(() -> fit_per_trait_random_slope_gaussian(
        reshape(c .* y, 1, 10), collect(1:10), reshape(z, 10, 1); reml = true, algorithm))
    best = slopes(1.0, :ai_reml).reml_loglik
    # Many units: which ones stopped short depended on rounding and the Julia version.
    for c in exp10.(range(-5, 5; length = 41))
        f = slopes(c, :lbfgs)
        @test f.status === :boundary
        @test f.reml_loglik + 9 * log(c) ≈ best atol = 1e-4
    end
    # A tree, from the first of several starts.
    tree = "(t4:1.69,((t3:0.88,t5:0.88):0.48,(t1:0.19,t2:0.19):1.17):0.34);"
    x = [1.636, 0.771, 1.68, 0.073, 0.227]
    g = _t1_quiet(() -> fit_phylo_gaussian(augmented_phy(tree), 1e-4 .* x; reml = true,
        algorithm = :lbfgs))
    @test g.status === :boundary
    @test g.reml_loglik + 4 * log(1e-4) ≈ -4.166714 atol = 1e-4
end
