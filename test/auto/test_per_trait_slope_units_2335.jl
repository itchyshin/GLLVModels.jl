using Test, GLLVModels, Random, LinearAlgebra

# The per-trait random-slope fit must not depend on the units of Y: with Y multiplied by s,
# every estimate is multiplied by s and loglik + length(Y) * log(s) is unchanged. At extreme
# units the fit used to stop below the optimum and report converged = true (#2335).
@testset "per-trait random slope does not depend on the units of Y (#2335)" begin
    rng = MersenneTwister(3)
    p = 3
    g = repeat(1:30, inner = 6)
    n = length(g)
    x = randn(rng, n)
    Z = [ones(n) x]
    a = randn(rng, p, 30)
    b = randn(rng, p, 30)
    Y = [0.5t + 0.6a[t, g[i]] + 0.4b[t, g[i]] * x[i] + 0.6randn(rng) for t in 1:p, i in 1:n]

    ref = fit_per_trait_random_slope_gaussian(Y, g, Z)
    ref_ci = slope_sd_ci(ref)
    @test ref.converged
    @testset "s = $s" for s in (1e-9, 1e-7, 1e-4, 1e4, 1e8)
        r = fit_per_trait_random_slope_gaussian(Y .* s, g, Z)
        @test r.converged
        @test r.loglik + length(Y) * log(s) ≈ ref.loglik atol = 1e-4
        @test r.sigma ./ s ≈ ref.sigma rtol = 1e-3
        @test r.sigma_eps / s ≈ ref.sigma_eps rtol = 1e-3
        @test r.intercepts ./ s ≈ ref.intercepts rtol = 1e-3
        @test r.Y == Y .* s
        ci = slope_sd_ci(r)
        @test all(row -> row.pd_hessian, ci)
        @test [row.lower / s for row in ci] ≈ [row.lower for row in ref_ci] rtol = 1e-2
        @test [row.upper / s for row in ci] ≈ [row.upper for row in ref_ci] rtol = 1e-2
    end
end
