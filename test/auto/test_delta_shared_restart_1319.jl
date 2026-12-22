using Test, GLLVModels, Random, LinearAlgebra

# refs #1319. With `predictor = :shared` and responses near 1e-6 or 1e-8 the search could
# stop far below the optimum and still report `converged = true`. The four data sets below
# are ones where that happened. Log-likelihoods before the restart was added: -4697.4,
# 2486.7, 2109.1 and -4494.7. With it: 2731.9, 3718.6, 3707.2 and 3374.5.
#
# The reference is a point of the same model with zero loadings, the shared predictor at
# the empirical occurrence logit and the sdlog that is best for that predictor. Its
# log-likelihood is a plain sum over cells, written out here without the package. A
# maximum-likelihood fit cannot be below it.
@testset "DeltaLogNormal :shared, tiny responses: the fit is not below a known point (#1319)" begin
    function sim(seed, p, n, K, scale, pocc)
        rng = MersenneTwister(seed)
        L = 0.6 .* randn(rng, p, K); b = randn(rng, p); s = 0.3 .+ rand(rng, p); Z = randn(rng, K, n)
        [rand(rng) < pocc ? scale * exp(b[t] + dot(L[t, :], Z[:, i]) + s[t] * randn(rng)) : 0.0
         for t in 1:p, i in 1:n]
    end
    function loglik_reference(Y)
        p, n = size(Y)
        ll = 0.0
        for t in 1:p
            pos = [log(y) for y in view(Y, t, :) if y > 0]
            pr = clamp((length(pos) + 0.5) / (n + 1), 1e-3, 1 - 1e-3)
            β = log(pr / (1 - pr))
            σ = sqrt(sum(abs2, pos .- β) / length(pos))
            ll += (n - length(pos)) * log1p(-pr)
            for ly in pos
                ll += log(pr) - ly - log(σ) - 0.5 * log(2π) - 0.5 * ((ly - β) / σ)^2
            end
        end
        return ll
    end
    for (scale, seed) in ((1e-6, 23), (1e-8, 2), (1e-8, 15), (1e-8, 16))
        Y = sim(seed, 5, 80, 1, scale, 0.7)
        f = fit_delta_lognormal_gllvm(Y; K = 1, predictor = :shared)
        @test f.converged
        @test f.loglik > loglik_reference(Y)
    end
    # The reference really is a point of the fitted model: the package's own marginal at
    # zero loadings gives the same number.
    Y = sim(23, 5, 80, 1, 1e-6, 0.7)
    pr = [clamp((count(>(0), view(Y, t, :)) + 0.5) / 81, 1e-3, 1 - 1e-3) for t in 1:5]
    β = log.(pr ./ (1 .- pr))
    σ = [sqrt(sum(abs2, [log(y) - β[t] for y in view(Y, t, :) if y > 0]) / count(>(0), view(Y, t, :))) for t in 1:5]
    @test delta_lognormal_marginal_loglik_laplace(Y, zeros(5, 1), β, β, σ; Λz = zeros(5, 1)) ≈
          loglik_reference(Y) rtol = 1e-10
end

@testset "DeltaLogNormal :shared: a good first search is kept, and the anchored sdlog (#1319)" begin
    function sim(seed, p, n, K, scale, pocc)
        rng = MersenneTwister(seed)
        L = 0.6 .* randn(rng, p, K); b = randn(rng, p); s = 0.3 .+ rand(rng, p); Z = randn(rng, K, n)
        [rand(rng) < pocc ? scale * exp(b[t] + dot(L[t, :], Z[:, i]) + s[t] * randn(rng)) : 0.0
         for t in 1:p, i in 1:n]
    end
    # Large responses: the first search ends above the reference, and a search from the
    # reference ends lower, so the first result must be returned.
    f = fit_delta_lognormal_gllvm(sim(211, 5, 80, 1, 1e6, 0.7); K = 1, predictor = :shared)
    @test f.converged
    @test f.loglik > -5425      # -5420.3 when kept; -5433.0 from the reference
    # Anchored sdlog: root mean square of log y - β - offset, per species and pooled.
    Y = [1.0 0.0 exp(2.0); exp(1.0) exp(3.0) 0.0]; O = [0.5 0.0 0.0; 0.0 1.0 0.0]; β = [0.2, -0.1]
    r1 = [-0.7, 1.8]; r2 = [1.1, 2.1]
    @test GLLVModels._dln_shared_occ_logσ(Y, β, O, zeros(2), :species) ≈
          [log(sqrt(sum(abs2, r1) / 2)), log(sqrt(sum(abs2, r2) / 2))]
    @test GLLVModels._dln_shared_occ_logσ(Y, β, O, zeros(1), :shared) ≈
          [log(sqrt((sum(abs2, r1) + sum(abs2, r2)) / 4))]
end
