using Test, GLLVModels, Random, LinearAlgebra, StableRNGs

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

# 3 traits, 30 groups of 6, design [1 x], plus a fixed-effect covariate w.
function _units_2335_sim(seed; sa = 0.6, sb = 0.4, se = 0.6)
    rng = StableRNG(seed)
    p = 3
    g = repeat(1:30, inner = 6)
    n = length(g)
    x = randn(rng, n)
    w = randn(rng, n)
    a = randn(rng, p, 30)
    b = randn(rng, p, 30)
    Y = [0.5 + sa * a[t, g[i]] + sb * b[t, g[i]] * x[i] + se * randn(rng) for t in 1:p, i in 1:n]
    return Y, g, [ones(n) x], w
end

# Shifting Y by a multiple of a column of X only moves beta, so the likelihood, the SDs and
# the verdict must stay, however large the shift is next to the residual.
@testset "a large fixed effect does not change the per-trait slope fit (#2335)" begin
    Y, g, Z, w = _units_2335_sim(1)
    X = reshape(w, :, 1)
    ref = fit_per_trait_random_slope_gaussian(Y, g, Z; X = X)
    @test ref.converged
    @testset "beta = $b" for b in (100.0, 300.0, 1000.0)
        r = fit_per_trait_random_slope_gaussian(Y .+ b .* w', g, Z; X = X)
        @test r.converged
        @test r.loglik ≈ ref.loglik atol = 1e-4
        @test r.sigma ≈ ref.sigma rtol = 1e-3
        @test r.sigma_eps ≈ ref.sigma_eps rtol = 1e-3
    end
    @testset "beta = 100, s = 1e-9" begin
        s = 1e-9
        r = fit_per_trait_random_slope_gaussian(s .* (Y .+ 100 .* w'), g, Z; X = X)
        @test r.converged
        @test r.loglik + length(Y) * log(s) ≈ ref.loglik atol = 1e-4
        @test r.sigma ./ s ≈ ref.sigma rtol = 1e-3
        @test all(row -> row.pd_hessian, slope_sd_ci(r))
    end
end

# A slope SD near zero beside large intercept SDs must not blank the whole interval table.
@testset "a near-zero slope SD keeps the intervals of large-unit data (#2335)" begin
    # Seeds whose smallest slope SD stayed clear of zero on every processor tried. In 30 and 38 it is
    # about 6e-7, below 1e-8 times the unit of `Y` (256) and above 1e-8.
    @testset "seed = $seed" for seed in (19, 23, 30, 38)
        Y, g, Z, _ = _units_2335_sim(seed; sa = 300.0, sb = 0.01, se = 1.0)
        ci = slope_sd_ci(fit_per_trait_random_slope_gaussian(Y, g, Z))
        @test count(row -> row.pd_hessian, ci) == 6
    end
end
