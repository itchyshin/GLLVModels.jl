using GLLVModels, Test, StableRNGs

# refs #2116: on small data with unique variances between individuals, the default
# `fit_twolevel_gaussian` could stop more than 1e-6 log-likelihood units below a
# multi-start search and still report `converged = true`. After the first three extra
# starts, remaining cases included design A seed 31, design C seeds 7/13/17/22 and
# design E seed 10 (StableRNG, 4 traits, 40 individuals, one factor per level).
function _TL2116_sim(seed; r, design = :A)
    rng = StableRNG(seed)
    p, L = 4, 40
    if design === :E
        lb = [0.8, 0.6, -0.5, 0.4]
        lw = [0.15, -0.25, 0.2, -0.1]
        sb = [0.02, 0.01, 0.015, 0.01]
        sw = [0.25, 0.3, 0.4, 0.35]
    else
        lb = [0.9, 0.7, 0.5, 0.4]
        lw = [0.1, -0.2, -0.25, 0.15]
        sb = [0.01, 0.02, 0.01, 0.01]
        sw = [0.3, 0.3, 0.35, 0.5]
    end
    Y = zeros(p, L * r)
    c = 0
    for i in 1:L
        b = lb .* randn(rng) .+ sqrt.(sb) .* randn(rng, p)
        for _ in 1:r
            c += 1
            Y[:, c] = b .+ lw .* randn(rng) .+ sqrt.(sw) .* randn(rng, p)
        end
    end
    return Y, repeat(1:L, inner = r)
end

function _TL2116_healthy(seed; r = 3)
    rng = StableRNG(seed)
    p, L = 4, 40
    lb = [0.9, 0.7, 0.5, 0.4]
    lw = [0.5, -0.4, 0.3, 0.4]
    Y = zeros(p, L * r)
    c = 0
    for i in 1:L
        b = lb .* randn(rng) .+ sqrt(0.3) .* randn(rng, p)
        for _ in 1:r
            c += 1
            Y[:, c] = b .+ lw .* randn(rng) .+ sqrt(0.3) .* randn(rng, p)
        end
    end
    return Y, repeat(1:L, inner = r)
end

# Best log-likelihood from a 12-start unit-free search, measured on origin/main.
const _TL2116_BEST = (
    (:A, 3, 31, -507.30962512),
    (:C, 2, 7, -347.67550752),
    (:C, 2, 13, -358.56211459),
    (:C, 2, 17, -335.89740426),
    (:C, 2, 22, -355.39400869),
    (:E, 3, 10, -478.67694463),
)

@testset "fit_twolevel_gaussian: remaining small-unique-variance starts (refs #2116)" begin
    scales = ([1.0, 1.0, 1.0, 1.0], fill(1e3, 4), fill(1e-3, 4), [1e3, 1.0, 1e-3, 30.0])
    for (design, r, seed, ll_best) in _TL2116_BEST
        Y, ind = _TL2116_sim(seed; r = r, design = design)
        for scale in scales
            Ys = scale .* Y
            fit = fit_twolevel_gaussian(Ys, ind; K_B = 1, K_W = 1)
            @test fit.loglik + size(Y, 2) * sum(log, scale) > ll_best - 1e-4
            @test fit.converged
            Yc = Ys .- sum(Ys; dims = 2) ./ size(Ys, 2)
            @test isapprox(twolevel_marginal_loglik(Yc, ind, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W),
                           fit.loglik; atol = 1e-6)
        end
    end
end

@testset "fit_twolevel_gaussian: extra starts still leave a healthy fit alone (refs #2116)" begin
    for seed in (1, 2, 8)
        Y, ind = _TL2116_healthy(seed)
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
        @test fit.converged
        other = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, σ²_B_init = 0.3, σ²_W_init = 0.3)
        @test isapprox(fit.loglik, other.loglik; atol = 1e-6)
        @test isapprox(fit.Σ_B, other.Σ_B; atol = 1e-3)
        @test isapprox(fit.Σ_W, other.Σ_W; atol = 1e-3)
    end
end
