# Q-F13-1: the Beta, Poisson and ordinal phylo xlv point fits return `stop_reason`,
# as the binomial, NB2 and Gamma fits do, and it agrees with `converged`.
using GLLVModels, Test, Random
using Distributions: Poisson, Beta

@testset "phylo xlv Beta / Poisson / ordinal: stop_reason" begin
    phy = GLLVModels.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p, n = phy.n_leaves, 14
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rng = MersenneTwister(3)
    eta = 0.3 .* randn(rng, p) .+ 0.4 .* randn(rng, p) * (X' .* 0.5 .+ 0.3 .* randn(rng, 1, n))
    Ypois = [rand(rng, Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
    mu = 1 ./ (1 .+ exp.(-eta))
    Ybeta = [clamp(rand(rng, Beta(4 * mu[t, s], 4 * (1 - mu[t, s]))), 1e-3, 1 - 1e-3) for t in 1:p, s in 1:n]
    Yord = [1 + (eta[t, s] > -0.2) + (eta[t, s] > 0.0) + (eta[t, s] > 0.25) for t in 1:p, s in 1:n]
    @test length(unique(Yord)) == 4
    vocabulary = (:converged, :not_converged, :objective_failure)
    for iters in (2, 60)
        fits = (GLLVModels._fit_phylo_beta_xlv(Ybeta, phy; K = 1, X_lv = X, iterations = iters),
                GLLVModels._fit_phylo_poisson_xlv(Ypois, phy; K = 1, X_lv = X, iterations = iters),
                GLLVModels._fit_phylo_ordinal_xlv(Yord, phy; K = 1, X_lv = X, iterations = iters))
        for fit in fits
            @test hasproperty(fit, :stop_reason)
            hasproperty(fit, :stop_reason) || continue
            @test fit.stop_reason in vocabulary
            @test fit.converged == (fit.stop_reason === :converged)
            iters == 2 && @test fit.stop_reason !== :converged   # cut off after 2 iterations
        end
    end
end
