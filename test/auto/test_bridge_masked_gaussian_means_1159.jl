# Issue #1159: the bridge fixed each trait mean of a masked Gaussian fit at its mean over the
# observed cells, so its log-likelihood was below the maximum. The means are now estimated
# together with the loadings.
using GLLVModels, Test, Random, LinearAlgebra, Distributions
import Statistics

# Exact log-likelihood of the observed cells, written out independently of the package.
function _bm_loglik(Y, M, alpha, Λ, σ)
    Σ = Λ * Λ' + σ^2 * I
    sum(axes(Y, 2)) do s
        o = findall(@view M[:, s])
        isempty(o) ? 0.0 : logpdf(MvNormal(alpha[o], Symmetric(Matrix(Σ[o, o]))), Y[o, s])
    end
end

@testset "masked Gaussian bridge fit: maximum-likelihood trait means (#1159)" begin
    rng = MersenneTwister(1); p, n = 5, 80
    Y = 0.7 .* randn(rng, p) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ 0.3 .* randn(rng, p)
    M = trues(p, n); M[randperm(rng, p * n)[1:60]] .= false
    for shift in (0.0, 1e4)                              # large means do not matter
        b = GLLVModels.bridge_fit(; y = Y .+ shift, family = "gaussian", d = 1, mask = M)
        @test b.converged
        @test isfinite(b.gradient_max) && b.gradient_max < 1e-3
        at(alpha) = _bm_loglik(Y .+ shift, M, alpha, b.loadings, b.sigma_eps)
        @test at(b.alpha) ≈ b.loglik atol = 1e-5
        # No other mean gives a higher value: not the observed-cell means, not a small step.
        observed = [Statistics.mean((Y .+ shift)[t, M[t, :]]) for t in 1:p]
        @test at(observed) < b.loglik - 1e-3
        for t in 1:p, h in (-0.01, 0.01)
            @test at(b.alpha .+ h .* (1:p .== t)) < b.loglik + 1e-6
        end
        @test size(b.scores) == (n, 1) || size(b.scores) == (1, n)
    end
    # The masked values themselves do not matter.
    Yg = copy(Y); Yg[.!M] .= 999.0
    a = GLLVModels.bridge_fit(; y = Y, family = "gaussian", d = 1, mask = M)
    g = GLLVModels.bridge_fit(; y = Yg, family = "gaussian", d = 1, mask = M)
    @test g.loglik == a.loglik && g.alpha == a.alpha
    # Complete data: the ML means are the row means, as before.
    full = GLLVModels.bridge_fit(; y = Y, family = "gaussian", d = 1)
    @test full.alpha ≈ vec(Statistics.mean(Y; dims = 2)) atol = 1e-12
end
