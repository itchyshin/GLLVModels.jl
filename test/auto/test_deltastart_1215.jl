using GLLVModels, Test, Random, Distributions

# Q-F7-6: `predictor = :shared` of the delta-Gamma and delta-lognormal fitters started at the
# midpoint of the occurrence-logit and positive-log-mean intercepts. With positives near e^16
# the midpoint is near 8, where the Gamma score is of order e^8 per cell: the site searches
# fail and L-BFGS stops at once (log-likelihood about -6e5 where a start at the positive-part
# intercept reaches about -3.8e3). The start is now the positive-part intercept.
function _ds15_data(p, n, mu0; seed)
    rng = MersenneTwister(seed)
    Y = zeros(p, n)
    z = randn(rng, n)
    lam = [0.4, -0.3, 0.2, 0.5, -0.2, 0.3][1:p]
    for t in 1:p, j in 1:n
        eta = mu0 + lam[t] * z[j]
        pz = 1 / (1 + exp(-(0.5 + 0.3 * lam[t] * z[j])))
        Y[t, j] = rand(rng) < pz ? rand(rng, Gamma(5.0, exp(eta) / 5.0)) : 0.0
    end
    return Y
end

@testset "shared-predictor delta fits start at the positive-part intercept" begin
    @testset "delta-Gamma, positives near e^16, seed $seed" for seed in (2, 4)
        f = fit_delta_gamma_gllvm(_ds15_data(4, 60, 16.0; seed = seed); K = 1, predictor = :shared)
        @test isfinite(f.loglik)
        @test f.loglik > -5000          # main: -5.6e5 (seed 2), -7.9e5 (seed 4)
    end
    @testset "delta-lognormal, positives near e^16" begin
        f = fit_delta_lognormal_gllvm(_ds15_data(4, 60, 16.0; seed = 4); K = 1, predictor = :shared)
        @test isfinite(f.loglik)
        @test f.loglik > -5000
    end
    @testset "unit scale is unchanged" begin
        Y = _ds15_data(4, 60, 2.0; seed = 4)
        # main: -612.0764520 and -612.3227465; the start only moves the path
        @test fit_delta_gamma_gllvm(Y; K = 1, predictor = :shared).loglik ≈ -612.07645 atol = 1e-3
        @test fit_delta_lognormal_gllvm(Y; K = 1, predictor = :shared).loglik ≈ -612.32275 atol = 1e-3
    end
end
