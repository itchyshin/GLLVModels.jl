# The random-slope fitters depended on the origin and the units of a slope covariate. With an
# intercept in `Z` and a full Σ_b, x → c x + s only changes the coefficients:
# b₀ + b₁ x = (b₀ - s b₁ / c) + (b₁ / c)(c x + s). With x a calendar year (mean 2000, SD 10) every
# fit tried stopped below the maximum, by up to 113 log-likelihood units (Gaussian) and 21
# (Poisson), with `converged = true`. With x in units of 1e4 (values near 1e-4) most did too.
using Test, GLLVModels, LinearAlgebra, Random, Distributions

function _rso_data(seed)
    rng = Xoshiro(seed)
    p, G, m = 4, 20, 5
    n = G * m
    g = repeat(1:G; inner = m)
    x = randn(rng, n)
    b = randn(rng, 2, G) .* [0.8, 0.5]
    η = [b[1, g[i]] + b[2, g[i]] * x[i] for _ in 1:p, i in 1:n] .+
        0.6 .* randn(rng, p) * randn(rng, 1, n)
    return (; g, x, n, Y = η .+ 0.5 .* randn(rng, p, n),
        C = [rand(rng, Poisson(exp(clamp(0.5 + 0.5e, -5, 4)))) for e in η],
        T = (0.7 .* randn(rng, p, G))[:, g] .+ (0.5 .* randn(rng, p, G))[:, g] .* x' .+
            0.5 .* randn(rng, p, n))
end

const _RSO_CHANGES = ((1.0, 100.0), (1.0, -2000.0), (10.0, 2000.0), (1e-4, 0.0), (1e4, 0.0))
_rso_map(c, s) = [1 -s / c; 0 1 / c]                          # coefficients of x to those of c x + s

@testset "random slopes: origin and units of the covariate" begin
    @testset "gaussian, seed $seed" for seed in 1:4
        d = _rso_data(seed)
        Z = [ones(d.n) d.x]
        a = fit_gaussian_random_slope(d.Y, d.g, Z; K = 1)
        ca = slope_sd_ci(a, d.Y, d.g, Z)
        @test a.converged && all(r -> r.pd_hessian, ca)
        for (c, s) in _RSO_CHANGES
            Zc = [ones(d.n) c .* d.x .+ s]
            b = fit_gaussian_random_slope(d.Y, d.g, Zc; K = 1)
            T = _rso_map(c, s)
            @test b.converged
            @test b.loglik ≈ a.loglik atol = 1e-6
            @test b.σ_eps ≈ a.σ_eps rtol = 1e-5
            @test b.Σ_b ≈ T * a.Σ_b * T' rtol = 1e-3
            # The interval of the slope SD changes only by the unit.
            cb = slope_sd_ci(b, d.Y, d.g, Zc)
            @test cb[2].pd_hessian
            @test [cb[2].lower, cb[2].upper] .* c ≈ [ca[2].lower, ca[2].upper] rtol = 1e-3
            @test cb[1].estimate ≈ sqrt(b.Σ_b[1, 1]) rtol = 1e-8
        end
        # The constant column may come second and need not be 1.
        b = fit_gaussian_random_slope(d.Y, d.g, [d.x .+ 500 fill(-2.0, d.n)]; K = 1)
        @test b.loglik ≈ a.loglik atol = 1e-6
        @test b.Σ_b[1, 1] ≈ a.Σ_b[2, 2] rtol = 1e-3
        @test b.Σ_b[2, 2] ≈ ([1 -500] * a.Σ_b * [1, -500])[1] / 4 rtol = 1e-3
    end

    @testset "poisson" begin
        d = _rso_data(1)
        a = fit_poisson_random_slope(d.C, d.g, [ones(d.n) d.x]; K = 1)
        for (c, s) in _RSO_CHANGES[3:4]
            b = fit_poisson_random_slope(d.C, d.g, [ones(d.n) c .* d.x .+ s]; K = 1)
            T = _rso_map(c, s)
            @test b.converged == a.converged
            @test b.loglik ≈ a.loglik atol = 1e-4
            @test b.β ≈ a.β atol = 1e-2
            @test b.Σ_b[2, 2] ≈ (T * a.Σ_b * T')[2, 2] rtol = 1e-2
        end
    end

    @testset "without an intercept: units do not matter, the origin does" begin
        d = _rso_data(2)
        slope(z) = fit_gaussian_random_slope(d.Y, d.g, reshape(z, :, 1); K = 1)
        a = slope(d.x)
        for c in (1e-4, 1e4)
            b = slope(c .* d.x)
            @test b.loglik ≈ a.loglik atol = 1e-6
            @test b.Σ_b .* c^2 ≈ a.Σ_b rtol = 1e-3
        end
        @test abs(slope(d.x .+ 3).loglik - a.loglik) > 0.1
    end

    @testset "per-trait slopes: origin and units of a fixed covariate" begin
        d = _rso_data(3)
        Z = [ones(d.n) d.x]
        fit(X) = fit_per_trait_random_slope_gaussian(d.T, d.g, Z; X = X)
        a = fit(reshape(d.x, :, 1))
        for (c, s) in _RSO_CHANGES
            b = fit(reshape(c .* d.x .+ s, :, 1))
            @test b.converged
            @test b.loglik ≈ a.loglik atol = 1e-6
            @test b.sigma ≈ a.sigma rtol = 1e-3
            @test b.beta .* c ≈ a.beta rtol = 1e-3
            @test b.intercepts .+ b.beta .* s ≈ a.intercepts atol = 1e-4
            @test all(isapprox(u.upper, v.upper; rtol = 1e-3)
                      for (u, v) in zip(slope_sd_ci(b), slope_sd_ci(a)))
        end
    end
end
