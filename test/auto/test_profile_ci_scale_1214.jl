using GLLVModels, Test, Random, Distributions

# profile_ci must not depend on the units of a covariate or of the response. The
# bracket step had an absolute floor (1e-3) and the root finder an absolute x
# tolerance (1e-4), so a parameter whose SE is far below 1e-4 got a wrong interval
# labelled :profile.
@testset "profile_ci is invariant to the scale of X and y" begin
    rng = MersenneTwister(21)
    p, n = 5, 80
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    X = randn(rng, p, n, 2)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ 0.7 .* X[:, :, 1] .- 0.4 .* X[:, :, 2]
    cutoff = quantile(Chisq(1), 0.95)

    f1 = fit_gaussian_gllvm(y; K = 1, X = X)
    r1 = profile_ci(f1, "beta[1]"; y = y, X = X)
    @test r1.method === :profile
    @test r1.lower < f1.pars.β[1] < r1.upper

    @testset "covariate × $s" for s in (1e2, 1e3, 1e4, 1e5)
        Xs = copy(X)
        Xs[:, :, 1] .*= s
        fs = fit_gaussian_gllvm(y; K = 1, X = Xs)
        @test isapprox(fs.pars.β[1] * s, f1.pars.β[1]; rtol = 1e-3)
        rs = profile_ci(fs, "beta[1]"; y = y, X = Xs)
        @test rs.method === :profile
        @test isapprox(rs.lower * s, r1.lower; rtol = 5e-3)
        @test isapprox(rs.upper * s, r1.upper; rtol = 5e-3)
        # the bounds sit on the deviance cutoff of the scaled fit itself
        i = findfirst(==("beta[1]"), confint(fs, y; X = Xs).term)
        for b in (rs.lower, rs.upper)
            ll, ok, _ = GLLVModels._profile_refit_with_fixed(fs, i, b, y, Xs, nothing;
                                                             g_tol = 1e-8, iterations = 2000)
            @test ok
            @test isapprox(2 * (fs.logLik - ll), cutoff; atol = 0.05)
        end
    end

    @testset "response × $s" for s in (1e-3, 1e-5)
        y0 = Λ * randn(MersenneTwister(3), 1, n) .+ 0.5 .* randn(MersenneTwister(4), p, n)
        f0 = fit_gaussian_gllvm(y0; K = 1)
        r0 = profile_ci(f0, "Lambda_B[2,1]"; y = y0)
        fs = fit_gaussian_gllvm(y0 .* s; K = 1)
        rs = profile_ci(fs, "Lambda_B[2,1]"; y = y0 .* s)
        @test rs.method === :profile
        @test isapprox(rs.lower / s, r0.lower; rtol = 5e-3)
        @test isapprox(rs.upper / s, r0.upper; rtol = 5e-3)
        # the SD is profiled on the log scale and was already invariant
        q0 = profile_ci(f0, "sigma_eps"; y = y0)
        qs = profile_ci(fs, "sigma_eps"; y = y0 .* s)
        @test isapprox(qs.lower / s, q0.lower; rtol = 5e-3)
        @test isapprox(qs.upper / s, q0.upper; rtol = 5e-3)
    end

    # the trace of tmbprofile_wrapper starts at the same scale-aware step
    Xs = copy(X)
    Xs[:, :, 1] .*= 1e4
    fs = fit_gaussian_gllvm(y; K = 1, X = Xs)
    tr = tmbprofile_wrapper(fs, "beta[1]"; y = y, X = Xs)
    @test length(tr.theta) >= 3
    @test maximum(tr.theta) - minimum(tr.theta) < 20 * (tr.upper - tr.lower)

    # step and tolerance rule: unchanged at ordinary scales
    @test GLLVModels._profile_step_init(cutoff, 5, 0.1) == sqrt(cutoff) * 0.1
    @test GLLVModels._profile_tolerances(cutoff, 0.196) == (1e-4, 1e-3)
    @test GLLVModels._profile_step_init(cutoff, 5, 1e-7) == sqrt(cutoff) * 1e-7
    @test GLLVModels._profile_step_init(cutoff, NaN, 0.1) == 1e-3
    @test GLLVModels._profile_tolerances(cutoff, 2e-7)[1] ≈ 2e-10
end
