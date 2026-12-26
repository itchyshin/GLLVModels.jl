using GLLVModels, Test, StableRNGs

# fit_twolevel_gaussian can stop at a worse local optimum from one start and still report
# converged = true. It now also runs from three fixed starts on traits divided by their root
# mean square, so that the benefit does not depend on the units of any trait.
#
# Seeds 70, 114 and 125 (p = 4, 40 individuals x 3 observations, small between-level unique
# variances): the single default start stopped 1.09, 1.65 and 5.05 log-likelihood units below
# the best of twelve starts.
function _twolevel_starts_data(seed; r = 3, p = 4, L = 40, healthy = false)
    rng = StableRNG(seed)
    lb = [0.9, 0.7, 0.5, 0.4]
    lw = healthy ? [0.5, -0.4, 0.3, 0.4] : [0.1, -0.2, -0.25, 0.15]
    sb = healthy ? fill(0.3, p) : [0.01, 0.02, 0.01, 0.01]
    sw = healthy ? fill(0.3, p) : [0.3, 0.3, 0.35, 0.5]
    Y = zeros(p, L * r); c = 0
    for i in 1:L
        b = lb .* randn(rng) .+ sqrt.(sb) .* randn(rng, p)
        for _ in 1:r
            c += 1
            Y[:, c] = b .+ lw .* randn(rng) .+ sqrt.(sw) .* randn(rng, p)
        end
    end
    return Y, repeat(1:L, inner = r)
end

# best log-likelihood over twelve starts, measured with one start per fit
const _TWOLEVEL_BEST = Dict(70 => -507.96498969, 114 => -503.38171281, 125 => -490.76497852)

@testset "fit_twolevel_gaussian: extra starts keep the best optimum in any units" begin
    for scale in ([1.0, 1.0, 1.0, 1.0], fill(1e3, 4), fill(1e-3, 4),
                  [1e3, 1.0, 1e-3, 30.0])
        for (seed, ll_best) in _TWOLEVEL_BEST
            Y, ind = _twolevel_starts_data(seed)
            Ys = scale .* Y
            fit = fit_twolevel_gaussian(Ys, ind; K_B = 1, K_W = 1)
            # log-likelihood mapped back to unit scale
            @test fit.loglik + size(Y, 2) * sum(log, scale) > ll_best - 1e-4
            @test fit.converged
            # the returned parameters have the reported log-likelihood
            Yc = Ys .- sum(Ys; dims = 2) ./ size(Ys, 2)
            @test isapprox(twolevel_marginal_loglik(Yc, ind, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W),
                           fit.loglik; atol = 1e-6)
        end
    end
end

@testset "fit_twolevel_gaussian: extra starts leave a well-behaved fit alone" begin
    for seed in (1, 2, 3)
        Y, ind = _twolevel_starts_data(seed; healthy = true)
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
        @test fit.converged
        for (a, b) in ((0.01, 0.3), (0.3, 0.01), (0.9, 0.1))
            other = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, σ²_B_init = a, σ²_W_init = b)
            @test isapprox(fit.loglik, other.loglik; atol = 1e-6)
            @test isapprox(fit.Σ_B, other.Σ_B; atol = 1e-3)
            @test isapprox(fit.Σ_W, other.Σ_W; atol = 1e-3)
        end
    end
end

@testset "fit_twolevel_gaussian: which run is returned" begin
    # an unconverged run never replaces a converged one
    @test !GLLVModels._twolevel_replaces((10.0, false), (0.0, true), 1000)
    @test GLLVModels._twolevel_replaces((10.0, true), (0.0, true), 1000)
    @test !GLLVModels._twolevel_replaces((1e-8, true), (0.0, true), 1000)
    @test GLLVModels._twolevel_replaces((0.0, true), (0.0, false), 1000)
    @test GLLVModels._twolevel_replaces((1.0, false), (0.0, false), 1000)
    @test !GLLVModels._twolevel_replaces((1.0, false), (0.0, false), 999)
    # with a small `iterations` the caller's start is what comes back
    Y, ind = _twolevel_starts_data(70)
    for it in (0, 1, 5)
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, σ²_B_init = 0.7,
                                    σ²_W_init = 0.2, iterations = it)
        @test !fit.converged
        it == 0 && @test fit.σ²_B ≈ fill(0.7, 4) && fit.σ²_W ≈ fill(0.2, 4)
    end
end
