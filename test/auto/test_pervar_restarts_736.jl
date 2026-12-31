# Per-variable Gaussian fit: a second optimum above the one the PPCA start reaches (refs #736).
#
# On some data the search from the one start ends at a lower optimum, with a unique variance at
# zero. The fit is then also started from seeded random points, and the higher log-likelihood is
# kept. The bounds below are the single-start values plus most of the measured gain.

using GLLVModels, Test, Random, LinearAlgebra, Statistics, StableRNGs

function _pervar736_data(seed)
    r = StableRNG(seed)
    p, n, K = 6, 60, 2
    L = 0.8 .* randn(r, p, K)
    ψ = 0.2 .+ 0.8 .* rand(r, p)
    return L * randn(r, K, n) .+ sqrt.(ψ) .* randn(r, p, n)
end

@testset "pervar fit reaches the higher optimum (#736)" begin
    # (data seed, log-likelihood of the single-start fit)
    for (seed, single) in ((82, -459.014), (162, -472.037))
        Y = _pervar736_data(seed)
        fit = fit_gaussian_pervar_gllvm(Y; K = 2)
        @test fit.loglik > single + 0.9
        Yc = Y .- mean(Y, dims = 2)
        @test gaussian_pervar_marginal_loglik(Yc, fit.Λ, fit.φ²) ≈ fit.loglik atol = 1e-6
    end
end
