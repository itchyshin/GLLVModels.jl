# Regression test (lane f8-03-1214): the profile CI of a derived quantity must not
# depend on the units of the data or on how small its standard error is.
#
# `profile_ci_derived` enforced g(θ) = c with a penalty of FIXED weight 1e6, searched
# with an absolute first step of at least 0.01 and stopped the bisection at an absolute
# width of 1e-4. For a quantity that carries the units of the data (a total variance,
# a raw loading) this gave, for the same data multiplied by 1e-3, a loading interval of
# about [-35, 31] (in units of the scale) where [0.76, 0.98] is right, and for the data
# multiplied by 1e3 a total-variance interval of [1.354, 1.401] where [1.139, 1.684] is
# right. A scale-free quantity with a small standard error (many sites) was too wide.

using Test
using GLLVModels
using Random
using LinearAlgebra

@testset "profile CI of derived quantities is unit- and SE-scale free (f8-03)" begin
    rng = MersenneTwister(1)
    p, n = 5, 200
    Λ = reshape([1.0, 0.8, 0.6, -0.5, 0.4], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    @test fit.converged

    tv1 = profile_ci_total_variance(fit, 1; y = y)
    lp1 = GLLVModels.loading_profile_exploratory(fit, 2, 1; y = y)
    @test tv1.method === :profile && lp1.method === :profile
    @test tv1.lower < tv1.estimate < tv1.upper
    @test lp1.lower < lp1.estimate < lp1.upper

    # A bound must agree with the unit-scale bound to 3% of that bound's distance
    # from the estimate (the search enforces the constraint to 1% of it).
    close_to(b, ref, est) = isapprox(b, ref; atol = 0.03 * abs(ref - est))

    @testset "data scaled by $s" for s in (1e-3, 1e3)
        ys = s .* y
        f = fit_gaussian_gllvm(ys; K = 1)
        @test f.converged
        tv = profile_ci_total_variance(f, 1; y = ys)
        @test tv.method === :profile
        @test !tv.boundary
        @test isapprox(tv.estimate / s^2, tv1.estimate; rtol = 1e-6)
        @test close_to(tv.lower / s^2, tv1.lower, tv1.estimate)
        @test close_to(tv.upper / s^2, tv1.upper, tv1.estimate)
        lp = GLLVModels.loading_profile_exploratory(f, 2, 1; y = ys)
        @test lp.method === :profile
        @test close_to(lp.lower / s, lp1.lower, lp1.estimate)
        @test close_to(lp.upper / s, lp1.upper, lp1.estimate)
    end

    @testset "constrained refit reaches its target in small units" begin
        s = 1e-3
        ys = s .* y
        f = fit_gaussian_gllvm(ys; K = 1)
        spec = GLLVModels._derived_spec(f)
        g = θ -> GLLVModels._total_variance_packed(θ, spec, 1)
        g_hat = g(f.pars.θ_packed)
        c = 1.1 * g_hat
        ll, ok, _, g_at = GLLVModels._derived_refit_with_fixed(f, g, c, ys, nothing, nothing)
        @test ok
        @test isfinite(ll)
        @test ll < f.logLik
        @test abs(g_at - c) ≤ 0.0101 * abs(c - g_hat)
    end

    @testset "bisection tolerance is relative to the distance from the estimate" begin
        cutoff = 3.841458820694124
        # bound 1.96e-4 from the estimate: an absolute 1e-4 bracket is half of it
        b = GLLVModels._derived_bisect_side(x -> (x / 1e-4)^2, 0.0, 0.01, cutoff)
        @test isapprox(b, sqrt(cutoff) * 1e-4; rtol = 5e-3)
        # bound 1.96e5 from the estimate: not bisected down to an absolute 1e-4
        calls = Ref(0)
        D = x -> (calls[] += 1; ((x - 1e6) / 1e5)^2)
        b2 = GLLVModels._derived_bisect_side(D, 1e6, 5e4, cutoff)
        @test isapprox(b2 - 1e6, sqrt(cutoff) * 1e5; rtol = 5e-3)
        @test calls[] < 25
        # a bound of order 0.1 from the estimate keeps the absolute 1e-4 width
        b3 = GLLVModels._derived_bisect_side(x -> (x / 0.05)^2, 0.0, 0.01, cutoff)
        @test abs(b3 - sqrt(cutoff) * 0.05) < 1e-4
    end

    @testset "small standard error (many sites): profile agrees with Wald" begin
        rng2 = MersenneTwister(3)
        n2 = 20_000
        y2 = Λ * randn(rng2, 1, n2) .+ 0.5 .* randn(rng2, p, n2)
        f2 = fit_gaussian_gllvm(y2; K = 1)
        spec2 = GLLVModels._derived_spec(f2)
        fc = θ -> GLLVModels._communality_packed(θ, spec2, 3)
        pc = GLLVModels.profile_ci_derived(f2, fc; y = y2, bounds = (0, 1))
        wc = GLLVModels.communality_wald_ci(f2, 3; y = y2)
        @test pc.method === :profile
        hw = (wc.upper - wc.lower) / 2
        @test abs(pc.lower - wc.lower) < 0.04 * hw
        @test abs(pc.upper - wc.upper) < 0.04 * hw
    end
end
