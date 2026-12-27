using Test, Random, LinearAlgebra, SparseArrays, GLLVModels
using Distributions: Poisson, Normal, quantile

const W40_TREE = "((a:0.4,b:0.4):0.6,(c:0.3,d:0.3):0.7,e:1);"

function w40_joint_data()
    rng = MersenneTwister(2)
    tips = ["s" * lpad(i, 2, '0') for i in 1:20]
    K = [0.86^abs(i-j) for i in 1:20, j in 1:20]
    species_id = repeat(1:20; outer = 7)
    sites = repeat(1:7; inner = 20)
    phy = cholesky(Symmetric(K)).L * randn(rng, 20)
    ordinary = randn(rng, 20)
    site_effect = randn(rng, 7)
    y = [0.3 + 1.1 * phy[s] + 0.6 * ordinary[s] + 0.45 * site_effect[g] + 0.35 * randn(rng)
         for (s, g) in zip(species_id, sites)]
    return y, K, tips, species_id, sites
end

@testset "Wave 40 phylogenetic post-fit and precision parity" begin
    @testset "Gaussian posterior, unique component and simulation" begin
        species = ["a", "c", "b", "c", "d", "a"]
        Y = [0.2 -0.1 0.9 0.5 -0.7 0.1; -0.3 0.8 0.1 0.9 0.2 -0.4;
             0.1 0.4 0.2 0.45 -0.2 0.05]
        X = hcat(repeat(Matrix{Float64}(I, 3, 3), 6, 1), repeat((0:5) ./ 5; inner = 3))
        start = [0.15, -0.2, 0.35, -0.1, 0.9, -0.65, 0.4,
                 log(0.3), log(0.4), log(0.2), log(0.5)]
        fit = fit_phylo_latent_gllvm(Y, species; tree = W40_TREE, X, d = 1,
            unique = true, start, iterations = 0)
        nodes = fit.phy.species_aug_id[fit.species_id]
        K = inv(Matrix(fit.phy.Q))[nodes, nodes]
        traitcov = fit.loading * fit.loading' + Diagonal(fit.phylo_unique_variance)
        Vphy = kron(K, traitcov)
        V = Vphy + kron(Matrix{Float64}(I, 6, 6), Diagonal(fit.residual_variance))
        popmean = reshape(X * fit.beta, size(Y))
        alpha = V \ vec(Y - popmean)
        fitted_oracle = popmean + reshape(Vphy * alpha, size(Y))
        scores_oracle = K * (reshape(alpha, size(Y))' * fit.loading)
        @test predict(fit) ≈ popmean
        @test predict(fit, X) ≈ popmean
        @test fitted(fit) ≈ popmean
        @test residuals(fit) ≈ Y - popmean
        @test predict(fit; type = :link, conditional = true) ≈ fitted_oracle atol = 1e-11
        @test fitted(fit; conditional = true) ≈ fitted_oracle atol = 1e-11
        @test residuals(fit; conditional = true) ≈ Y - fitted_oracle atol = 1e-11
        @test residuals(fit; type = :dunnsmyth) ≈
            (Y - fitted_oracle) ./ sqrt.(fit.residual_variance) atol = 1e-11
        @test getLV(fit; rotate = false) ≈ scores_oracle atol = 1e-11
        @test getLV(fit, Y) ≈ scores_oracle * rotation(fit) atol = 1e-11
        @test getLV(fit)[1, :] == getLV(fit)[6, :]
        @test_throws DimensionMismatch getLV(fit, Y[:, 1:3])
        @test_throws ArgumentError predict(fit; type = :variance)

        rng = MersenneTwister(2)
        conditional_draw = fitted_oracle + sqrt.(fit.residual_variance) .* randn(rng, size(Y))
        @test simulate(fit, size(Y, 2); condition_on_RE = true, rng = MersenneTwister(2)) ≈
            conditional_draw atol = 1e-11
        @test size(simulate(fit; nsim = 3, rng = MersenneTwister(5))) == (length(Y), 3)
        @test_throws ArgumentError simulate(fit, 1)
        @test_throws ArgumentError simulate(fit; nsim = 0)
        # Recover the full draw covariance deterministically, using each standard
        # basis vector once. The sparse triangular permutation must be undone.
        F = cholesky(Symmetric(fit.phy.Q))
        Uinv = F.UP \ Matrix{Float64}(I, fit.phy.n_aug, fit.phy.n_aug)
        @test (Uinv * Uinv')[nodes,nodes] ≈ K atol = 1e-12
        rng = MersenneTwister(5)
        invperm_nodes = invperm(F.p)[nodes]
        U = cholesky(Symmetric(Matrix(fit.phy.Q)[F.p, F.p])).U
        shared = (U \ randn(rng, fit.phy.n_aug, fit.rank))[invperm_nodes, :]
        unique = (U \ randn(rng, fit.phy.n_aug, size(Y, 1)))[invperm_nodes, :]
        expected = popmean + fit.loading * shared' +
            sqrt.(fit.phylo_unique_variance) .* unique' +
            sqrt.(fit.residual_variance) .* randn(rng, size(Y))
        @test simulate(fit, size(Y, 2); rng = MersenneTwister(5)) ≈ expected atol = 1e-12

        @test_throws ArgumentError confint(fit; method = :profile)
        unavailable = confint(fit; parm = :beta)
        @test unavailable.term == ["beta[1]", "beta[2]", "beta[3]", "beta[4]"]
        @test !unavailable.pd_hessian
        @test all(==(:not_converged), unavailable.status)
    end

    @testset "Poisson training modes, rates and draws" begin
        Y = [0 1 4 0 2 1; 2 1 0 3 1 1]
        species = ["b", "d", "a", "d", "c", "b"]
        fit = fit_phylo_latent_poisson_gllvm(Y, species; d = 2, tree = W40_TREE,
            start = [0.1, -0.1, 0.5, 0.3, -0.4], iterations = 0)
        mu = predict(fit, Y; tree = W40_TREE)
        eta = predict(fit, Y; tree = W40_TREE, type = :link)
        scores = getLV(fit, Y; tree = W40_TREE, rotate = false)
        @test scores[2, :] == scores[4, :]
        @test eta ≈ fit.beta .+ fit.Lambda * scores'
        @test mu ≈ exp.(eta)
        @test fitted(fit, Y; tree = W40_TREE) ≈ mu
        @test fitted(fit) ≈ repeat(exp.(fit.beta), 1, length(species))
        @test residuals(fit, Y; tree = W40_TREE, type = :pearson) ≈ (Y - mu) ./ sqrt.(mu)
        @test all(isfinite, residuals(fit, Y; tree = W40_TREE, rng = MersenneTwister(10)))
        @test getLV(fit, Y; tree = W40_TREE) ≈ scores * rotation(fit)
        @test_throws ArgumentError getLV(fit, Y; tree = replace(W40_TREE, "e:1" => "f:1"))
        @test_throws ArgumentError getLV(fit, -Y; tree = W40_TREE)
        @test_throws DimensionMismatch getLV(fit, Y[:, 1:4]; tree = W40_TREE)
        @test_throws ArgumentError simulate(fit; tree = W40_TREE, condition_on_RE = true)

        phy, tips = GLLVModels._phylo_latent_tree_precision(W40_TREE)
        selection = [Float64(phy.species_aug_id[findfirst(==(s), tips)] == j)
            for s in species, j in 1:phy.n_aug]
        A = kron(selection, fit.Lambda)
        prior = kron(Matrix(phy.Q), Matrix{Float64}(I, fit.d, fit.d))
        prior_cov = inv(prior)
        score = A' * vec(Y - mu)
        @test vec(eta .- fit.beta) ≈ A * (prior_cov * score) atol = 1e-10

        draw = simulate(fit; tree = W40_TREE, nsim = 3, rng = MersenneTwister(54))
        @test size(draw) == (length(Y), 3)
        @test all(>=(0), draw)
        @test vec(simulate(fit, length(species); tree = W40_TREE, rng = MersenneTwister(54))) ==
            draw[:, 1]
        rng = MersenneTwister(7)
        conditional_draw = map(rate -> rand(rng, Poisson(rate)), mu)
        @test simulate(fit, length(species); Y, tree = W40_TREE, condition_on_RE = true,
            rng = MersenneTwister(7)) == conditional_draw
        intervals = confint(fit, Y; tree = W40_TREE)
        @test intervals.term == ["beta[1]", "beta[2]", "Lambda[1,1]", "Lambda[2,2]", "Lambda[2,1]"]
        @test all(==(:not_converged), intervals.status)
    end

    @testset "Independent log-det on short-branch precision" begin
        for exponent in (27, 33)
            e = 2.0^-exponent
            tree = "((a:$e,b:$e):$(1-e),c:1);"
            phy, _ = GLLVModels._phylo_latent_tree_precision(tree)
            exact_for_stored_Q = setprecision(BigFloat, 256) do
                Float64(logdet(cholesky(Symmetric(BigFloat.(Matrix(phy.Q))))))
            end
            recomputed, shipped, error = precision_logdet_check(phy)
            @test GLLVModels._phylo_forest_logdet(phy.Q) ≈ exact_for_stored_Q atol = 1e-13 rtol = 0
            fast = invoke(precision_logdet_check, Tuple{PrecisionPhy}, phy)
            expected = fast[3] <= 1e-8 ? fast[1] : exact_for_stored_Q
            @test recomputed ≈ expected atol = 1e-13 rtol = 0
            @test shipped ≈ -2log(e) - log1p(-e) atol = 1e-13 rtol = 0
            @test error <= 1e-8
            @test GLLVModels._validate_precision_fit_input(phy).log_det == shipped
            Y = [0.1 0.2 0.17 0.21 -0.7 -0.8; -0.2 -0.25 -0.18 -0.33 0.5 0.6]
            fit = fit_phylo_latent_gllvm(Y, ["a", "b", "b", "a", "c", "c"]; d = 1,
                tree, start = [0.0, 0.0, 0.8, -0.5, log(0.3)], iterations = 0)
            @test isfinite(loglikelihood(fit))
            rows, cols, values = findnz(phy.Q)
            corrupt = PrecisionPhy(rows, cols, values, phy.n_aug, phy.n_leaves,
                phy.node_labels, shipped + 0.01, phy.scale, phy.species_aug_id)
            @test precision_logdet_check(corrupt)[3] ≈ 0.01 atol = 1e-8
            @test_throws ArgumentError GLLVModels._validate_precision_fit_input(corrupt)
        end
        phy, _ = GLLVModels._phylo_latent_tree_precision(W40_TREE)
        @test precision_logdet_check(phy) ==
            invoke(precision_logdet_check, Tuple{PrecisionPhy}, phy)
    end

    @testset "Joint phylogenetic signal uses the species partition" begin
        y, K, tips, species_id, sites = w40_joint_data()
        phy = GLLVModels._phylo_latent_dense_precision(K, tips, tips)
        terms = [GroupingTerm(:cluster; mode = :indep, common = false),
                 GroupingTerm(:unit; mode = :indep, common = false)]
        fit = GLLVModels.fit_joint_phylo_grouped_gaussian(reshape(y, 1, :), phy;
            rank = 1, terms, cluster = reverse(tips)[species_id], unit = sites,
            species_id)
        signal = extract_phylo_signal(fit; species_level = :cluster)
        a = only(diag(fit.phylo_covariance))
        u = only(diag(fit.ordinary_covariances[1]))
        @test all(>(0), [a, u, only(diag(fit.ordinary_covariances[2]))])
        @test signal.V_eta ≈ [a + u]
        @test signal.H2 ≈ [a / (a + u)]
        @test signal.Psi ≈ [u / (a + u)]
        @test signal.C2_non == [0.0]
        @test_throws ArgumentError extract_phylo_signal(fit; species_level = :unit)
        @test_throws ArgumentError extract_phylo_signal(fit; species_level = :cluster, ci = true)

        # gllvmTMB 0.9.3 on the same one-trait crossed panel and dense kernel.
        # One trait makes the Julia and R residual parameterizations identical.
        # R formula: y ~ 1 + phylo_latent(species, d=1, vcv=K, unique=FALSE) +
        # indep(0 + trait | species) + indep(0 + trait | site), ML.
        @test fit.converged
        @test fit.loglik ≈ -98.146879407523954 atol = 1e-7 rtol = 0
        @test only(signal.H2) ≈ 0.50717113204927955 atol = 1e-5 rtol = 0
        @test only(signal.Psi) ≈ 0.4928288679507204 atol = 1e-5 rtol = 0
        @test only(signal.V_eta) ≈ 1.1319298855661244 atol = 1e-5 rtol = 0

        # Independent delta method on logit(H2) = 2log|loading| - 2log(sd_species).
        # The covariance includes the residual and site variances as nuisances.
        joint_ci = joint_phylo_grouped_intervals(fit)
        @test joint_ci.status == :available
        dlogit = [0, 2 / only(fit.loading), 0, -2, 0]
        se_logit = sqrt(dot(dlogit, joint_ci.covariance * dlogit))
        eta = log(a / u)
        logit_ci = eta .+ [-1, 1] .* quantile(Normal(), 0.975) .* se_logit
        h2_ci = 1 ./ (1 .+ exp.(-logit_ci))
        @test h2_ci ≈ [0.0043488709680296316, 0.99589261822453456] atol = 1e-5 rtol = 0
    end

    @testset "Gaussian Wald interval on a stationary fit" begin
        y, K, tips, species_id, _ = w40_joint_data()
        fit = fit_phylo_latent_gllvm(reshape(y, 1, :), tips[species_id]; d = 1,
            vcv = K, tip_labels = tips)
        @test fit.converged
        ci = confint(fit; parm = "beta[1]", level = 0.9)
        delta = quantile(Normal(), 0.95) * only(GLLVModels.StatsAPI.stderror(fit))
        @test ci.status == [:available]
        @test ci.estimate ≈ fit.beta
        @test ci.lower ≈ fit.beta .- delta
        @test ci.upper ≈ fit.beta .+ delta
    end

    @testset "Poisson conditional rates and Wald intervals against R" begin
        fixtures = joinpath(@__DIR__, "..", "fixtures")
        rows = split.(readlines(joinpath(fixtures, "phylo_latent_poisson_data.csv"))[2:end], ',')
        species = [strip(row[2], '"') for row in rows]
        Y = reduce(hcat, [parse.(Int, row[3:end]) for row in rows])
        tree = strip(read(joinpath(fixtures, "phylo_latent_poisson_tree.nwk"), String))
        fit = fit_phylo_latent_poisson_gllvm(Y, species; tree)
        rates = predict(fit, Y; tree)
        ci = confint(fit, Y; tree, parm = :beta)
        # gllvmTMB 0.9.3, fitted on the scorecard tree and response. Rate
        # vector is for the first site in trait order. CIs are on the log scale.
        @test fit.converged
        @test rates[:, 1] ≈ [3.42228384049745, 3.26017042590672, 3.17853310105046,
            2.93972035861274] atol = 3e-4 rtol = 0
        @test all(==(:available), ci.status)
        @test ci.lower ≈ [0.56900465904787645, 0.96453963086748018,
            0.67358675353342423, 0.69365427015261982] atol = 1e-4 rtol = 0
        @test ci.upper ≈ [1.8328090585130887, 1.4082359108498195,
            1.5982560715302916, 1.4326376403143906] atol = 1e-4 rtol = 0
    end
end
