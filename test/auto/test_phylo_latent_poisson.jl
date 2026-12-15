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
        # Observed on Totoro (Julia 1.10): |dlogLik| 1.4e-8, max |dbeta| 4e-6, max |dSigma_phy| 2.5e-5.
        # Tolerances leave about two orders of magnitude for BLAS / platform noise and the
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
