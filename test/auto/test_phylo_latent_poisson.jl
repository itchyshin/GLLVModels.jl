using Test, GLLVModels, LinearAlgebra, SparseArrays, Distributions, DelimitedFiles

# fit_phylo_latent_poisson_gllvm: multi-trait Poisson phylo_latent (scorecard row
# str_phylo_latent_poisson). The R reference (gllvmTMB 0.9.0, phylo_latent(species,
# d = 1, tree, unique = FALSE), poisson()) is test/fixtures/phylo_latent_poisson_R_reference.csv,
# produced by gen_phylo_latent_poisson_R_reference.R on the scorecard data set.

const _PLP_FIX = joinpath(@__DIR__, "..", "fixtures")

function _plp_load()
    raw, hdr = readdlm(joinpath(_PLP_FIX, "phylo_latent_poisson_data.csv"), ','; header = true)
    ycols = findall(h -> occursin(r"^y\d+$", String(h)), vec(hdr))
    species = String.(raw[:, 2])
    Y = Matrix{Float64}(transpose(Float64.(raw[:, ycols])))       # traits x species
    nwk = strip(read(joinpath(_PLP_FIX, "phylo_latent_poisson_tree.nwk"), String))
    ref = Dict{String,Float64}()
    rr, _ = readdlm(joinpath(_PLP_FIX, "phylo_latent_poisson_R_reference.csv"), ','; header = true)
    for i in 1:size(rr, 1)
        ref[String(rr[i, 1])] = Float64(rr[i, 2])
    end
    return Y, species, String(nwk), ref
end

# Dense reference for the Laplace marginal at fixed (beta, Lambda): Newton on the
# tip-level fields g (T tips x K) with prior covariance A (internal nodes
# marginalised exactly), log p ~= q(g_hat) - (1/2) logdet(A_K) - (1/2) logdet(H).
function _plp_dense_loglik(Y, species, beta, Lambda, A, tip_index)
    T, n = size(Y)
    K = size(Lambda, 2)
    m = size(A, 1) * K
    Ainv = kron(inv(A), Matrix(1.0I, K, K))
    g = zeros(m)
    eta(g) = [beta[t] + sum(Lambda[t, k] * g[(tip_index[species[o]] - 1) * K + k] for k in 1:K) for t in 1:T, o in 1:n]
    function q(g)
        e = eta(g)
        return -0.5 * dot(g, Ainv * g) + sum(logpdf(Poisson(exp(e[t, o])), Int(Y[t, o])) for t in 1:T, o in 1:n)
    end
    local H
    for _ in 1:100
        e = eta(g)
        grad = -(Ainv * g)
        H = copy(Ainv)
        for o in 1:n, t in 1:T
            b = (tip_index[species[o]] - 1) * K
            mu = exp(e[t, o])
            for k in 1:K
                grad[b + k] += Lambda[t, k] * (Y[t, o] - mu)
                for j in 1:K
                    H[b + k, b + j] += mu * Lambda[t, k] * Lambda[t, j]
                end
            end
        end
        delta = H \ grad
        step = 1.0
        while q(g .+ step .* delta) < q(g) && step > 1e-8
            step /= 2
        end
        g .+= step .* delta
        maximum(abs, step .* delta) < 1e-11 && break
    end
    # recompute H at the mode
    e = eta(g)
    H = copy(Ainv)
    for o in 1:n, t in 1:T
        b = (tip_index[species[o]] - 1) * K
        mu = exp(e[t, o])
        for k in 1:K, j in 1:K
            H[b + k, b + j] += mu * Lambda[t, k] * Lambda[t, j]
        end
    end
    return q(g) - 0.5 * K * logdet(A) - 0.5 * logdet(H)
end

@testset "fit_phylo_latent_poisson_gllvm" begin
    Y, species, nwk, ref = _plp_load()
    T, n = size(Y)
    @test (T, n) == (4, 40)

    @testset "Laplace marginal equals the dense tip-level Laplace" begin
        phy, tips = GLLVModels._phylo_latent_tree_precision(nwk)
        # Tip covariance A from the root-dropped augmented precision.
        Afull = Matrix(inv(Matrix(phy.Q)))
        A = Afull[phy.species_aug_id, phy.species_aug_id]
        tip_index = Dict(t => i for (i, t) in enumerate(tips))
        node_of_obs = [phy.species_aug_id[tip_index[s]] for s in species]
        logdetQ = logdet(cholesky(Symmetric(Matrix(phy.Q))))
        for (beta, Lambda) in (([1.0, 1.1, 1.2, 1.0], reshape([0.5, -0.1, 0.4, 0.3], 4, 1)),
                               ([1.0, 1.1, 1.2, 1.0], [0.5 0.0; -0.1 0.3; 0.4 -0.2; 0.3 0.1]))
            ll = GLLVModels._plp_marginal_loglik(Y, beta, Lambda, phy.Q, logdetQ, node_of_obs)
            ll_dense = _plp_dense_loglik(Y, species, beta, Lambda, A, tip_index)
            @test isapprox(ll, ll_dense; atol = 1e-7)
        end
        # Counts 20 times larger: the full Newton step from g = 0 overshoots, so the search must halve.
        beta, Lambda = zeros(4), reshape([0.8, 0.5, 0.6, 0.4], 4, 1)
        ll = GLLVModels._plp_marginal_loglik(20 .* Y, beta, Lambda, phy.Q, logdetQ, node_of_obs)
        @test isapprox(ll, _plp_dense_loglik(20 .* Y, species, beta, Lambda, A, tip_index); atol = 1e-6)
    end

    @testset "Lambda = 0 reduces to independent Poisson" begin
        phy, tips = GLLVModels._phylo_latent_tree_precision(nwk)
        tip_index = Dict(t => i for (i, t) in enumerate(tips))
        node_of_obs = [phy.species_aug_id[tip_index[s]] for s in species]
        logdetQ = logdet(cholesky(Symmetric(Matrix(phy.Q))))
        beta = [1.0, 1.1, 1.2, 1.0]
        ll = GLLVModels._plp_marginal_loglik(Y, beta, zeros(4, 1), phy.Q, logdetQ, node_of_obs)
        @test isapprox(ll, sum(logpdf(Poisson(exp(beta[t])), Int(Y[t, o])) for t in 1:T, o in 1:n); atol = 1e-9)
    end

    @testset "matches gllvmTMB (R) on the scorecard data" begin
        fit = fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk)
        @test fit isa PhyloLatentPoissonFit
        @test fit.converged
        # Observed on Totoro (Julia 1.10): |dlogLik| 1.4e-8, max |dbeta| 7e-6, max |dSigma_phy| 2.5e-5.
        # Tolerances leave at least one order of magnitude for BLAS / platform noise and the
        # R optimiser's own stopping rule: logLik 1e-6 relative, beta 1e-4, Sigma_phy 1e-3 (absolute).
        @test isapprox(fit.loglik, ref["logLik"]; rtol = 1e-6)
        for t in 1:T
            @test isapprox(fit.beta[t], ref["beta_t$t"]; atol = 1e-4)
        end
        for i in 1:T, j in i:T
            @test isapprox(fit.Sigma_phy[i, j], ref["Sigma_phy_$(i)_$(j)"]; atol = 1e-3)
        end
        @test fit.Sigma_phy ≈ fit.Lambda * fit.Lambda'
    end

    @testset "refusals" begin
        @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 1)
        @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 5, tree = nwk)
        @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y .+ 0.5, species; d = 1, tree = nwk)
        @test_throws DimensionMismatch fit_phylo_latent_poisson_gllvm(Y, species[1:10]; d = 1, tree = nwk)
        @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, fill("not_a_tip", n); d = 1, tree = nwk)
    end
end

@testset "fit_phylo_latent_poisson_gllvm: remaining refusals and edge inputs" begin
    Y, species, nwk, ref = _plp_load()
    T, n = size(Y)
    # remaining argument checks
    @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 0, tree = nwk)
    @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk, g_tol = 0.0)
    @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk, g_tol = NaN)
    @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk, start = zeros(3))
    Yneg = copy(Y); Yneg[1, 1] = -1.0
    @test_throws ArgumentError fit_phylo_latent_poisson_gllvm(Yneg, species; d = 1, tree = nwk)

    # a user-supplied start of the right length is used: starting at the optimum returns
    # the same Laplace marginal at once
    fit = fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk)
    fit2 = fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk, start = fit.parameters)
    @test fit2.converged
    @test isapprox(fit2.loglik, fit.loglik; atol = 1e-6)
    @test fit2.tip_labels == fit.tip_labels

    # fewer observed species than tips: the unobserved tips stay in the tree and the fit runs
    keep = findall(s -> s in unique(species)[1:30], species)
    fitk = fit_phylo_latent_poisson_gllvm(Y[:, keep], species[keep]; d = 1, tree = nwk)
    @test isfinite(fitk.loglik)
    @test fitk.species == species[keep]
    @test length(fitk.tip_labels) >= 30
end

# At the field mode a Newton step changes q by less than its rounding error, so a strict
# `q1 >= q0` line search refused all 30 halvings, the marginal became -Inf and the outer
# search stopped early: on this data set the fit reported converged = true with logLik
# -189.797 where gllvmTMB reaches -189.689 (refs #1658).
# Data: one draw from the same model (R seed 9006; 30 species, 4 traits, weak signal).
# R reference: gllvmTMB 0.9.3 (R 4.6.1), phylo_latent(species, d = 1, tree, unique = FALSE), poisson(),
# polished by Newton steps on R's own objective to a largest gradient of 2e-12.
@testset "fit_phylo_latent_poisson_gllvm: inner line search tolerates rounding at the mode" begin
    Y = Float64[4 0 0 3 1 2 0 0 0 0 3 0 3 2 2 2 1 1 0 3 0 0 3 0 2 4 1 1 1 1
                1 2 2 2 5 0 1 2 3 2 1 1 2 1 1 3 1 2 1 1 0 1 2 0 0 3 4 3 5 4
                1 3 1 1 2 1 2 0 3 1 2 2 2 1 4 3 0 2 3 2 3 3 1 2 3 0 0 3 2 3
                2 2 1 5 2 1 3 0 2 1 0 0 0 4 3 2 0 1 2 1 3 2 2 1 1 2 2 3 2 0]
    species = ["sp$i" for i in 1:30]
    nwk = "(((sp4:0.01558389383,sp19:0.01558389383):0.331750979,((sp13:0.01411714162," *
          "(sp14:0.005705024013,(sp29:0.001690395864," *
          "sp23:0.001690395864):0.004014628148):0.008412117606):0.2456206376," *
          "((sp25:0.1119592405,(((sp1:0.05035531755,((sp26:0.01454619485,(sp30:0.001374076779," *
          "sp17:0.001374076779):0.01317211807):0.009454862939," *
          "sp10:0.02400105779):0.02635425976):0.02026818087,sp20:0.07062349842):0.01891049383," *
          "sp15:0.08953399225):0.02242524823):0.05673899727,((((sp6:0.006334629131," *
          "sp3:0.006334629131):0.02115310683,(sp9:0.01209434161," *
          "sp8:0.01209434161):0.01539339435):0.002286224031," *
          "sp21:0.02977395999):0.0001917339492,(sp11:0.00948916885," *
          "sp7:0.00948916885):0.02047652509):0.1387325438):0.09103954141):0.08759709363):0.6526651272," *
          "(((sp24:0.005530876545,sp18:0.005530876545):0.05208392219,((sp27:0.006477974057," *
          "(sp12:0.001355952442,sp28:0.001355952442):0.005122021615):0.02216780739," *
          "sp5:0.02864578145):0.02896901729):0.05709848522,((sp2:9.492081027e-05," *
          "sp16:9.492081027e-05):0.001608922252," *
          "sp22:0.001703843063):0.1130094409):0.885286716);"

    # The mode exists at every parameter value, so the marginal must be finite around the optimum.
    phy, tips = GLLVModels._phylo_latent_tree_precision(nwk)
    node_of_obs = [phy.species_aug_id[findfirst(==(s), tips)] for s in species]
    logdetQ = logdet(cholesky(Symmetric(phy.Q)))
    theta_R = [0.13264450, 0.64638568, 0.64566304, 0.51318172,
               0.37628876, -0.11122085, -0.10639167, -0.00952977]   # R: [beta; Lambda]
    n_failed = count(1:200) do i
        beta, Lambda = GLLVModels._plp_unpack(theta_R .+ 0.02 .* sin.(i .* (1:8)), 4, 1)
        !isfinite(GLLVModels._plp_marginal_loglik(Y, beta, Lambda, phy.Q, logdetQ, node_of_obs))
    end
    @test n_failed == 0

    fit = fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree = nwk)
    @test fit.converged
    @test isapprox(fit.loglik, -189.688688707; rtol = 1e-6)
    @test isapprox(fit.beta, theta_R[1:4]; atol = 1e-4)
    @test isapprox(fit.Sigma_phy, theta_R[5:8] * theta_R[5:8]'; atol = 1e-4)

    @testset "the default starts avoid a lower optimum" begin
        # Same tree, counts of 0 to 4: from the fixed start alone the search ends at a lower
        # optimum (logLik -136.7017) and reports convergence. R reference made as above.
        Y2 = Float64[1 0 1 1 1 0 0 0 0 0 0 1 1 0 0 2 1 1 0 0 3 0 2 0 0 0 1 1 0 1
                    2 0 0 0 0 0 1 0 1 1 1 0 1 1 0 2 1 0 1 1 0 3 0 1 0 0 0 0 0 1
                    1 1 3 2 2 3 1 4 1 1 4 3 1 1 0 1 1 2 3 1 2 0 3 0 1 2 1 0 2 3
                    4 1 0 1 0 0 1 0 0 0 0 0 1 1 1 0 0 0 0 1 0 3 0 0 0 0 0 1 0 0]
        theta_R2 = [-0.51621444, -0.57491890, 0.42557709, -0.93998604,
                    -0.08883654, 1.40298772, -0.79079881, 2.28881853]
        fit2 = fit_phylo_latent_poisson_gllvm(Y2, species; d = 1, tree = nwk)
        @test fit2.converged
        @test isapprox(fit2.loglik, -135.671947128; rtol = 1e-6)
        @test isapprox(fit2.beta, theta_R2[1:4]; atol = 1e-3)
        @test isapprox(fit2.Sigma_phy, theta_R2[5:8] * theta_R2[5:8]'; atol = 1e-3)
    end
end
