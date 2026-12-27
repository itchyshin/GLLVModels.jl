# Issue #1490: ordination_uncertainty had no bootstrap method for Gaussian
# GllvmFit. Default closed-form covariance stays; n_boot / rng use the same
# conditional bootstrap contract as the non-Gaussian families.
using Test, Random, Statistics, LinearAlgebra
using GLLVModels

const I1490_Y = Float64.([25 0 15 2 1 0 2 0 1 3 15 16;
                          10 2 20 6 20 6 7 11 1 0 1 13])

function i1490_fit_issue_gaussian()
    return fit_gaussian_gllvm(I1490_Y; K = 1, iterations = 60)
end

function i1490_simulate_gaussian(rng, p, n, K; σ_eps = 0.45)
    Λ = 0.8 .* randn(rng, p, K)
    Z = randn(rng, n, K)
    return Λ * Z' .+ σ_eps .* randn(rng, p, n)
end

@testset "#1490 GllvmFit ordination_uncertainty bootstrap contract" begin
    fit = i1490_fit_issue_gaussian()
    @test fit isa GllvmFit

    o = ordination(fit, I1490_Y)
    @test size(o.sites) == (12, 1)
    Z = getLV(fit, I1490_Y)
    @test size(Z) == (12, 1)

    # Default call remains the closed-form Gaussian covariance.
    u_cf = ordination_uncertainty(fit, I1490_Y)
    @test keys(u_cf) == (:scores, :se, :cov, :level, :parm_uncertainty)
    @test u_cf.level === :unit
    @test size(u_cf.scores) == (12, 1)
    @test all(isfinite, u_cf.se)

    # Issue repro: n_boot and rng must dispatch, not MethodError.
    u = ordination_uncertainty(fit, I1490_Y; n_boot = 10, rng = MersenneTwister(1))
    @test keys(u) == (:scores, :se, :lower, :upper, :level, :n_boot)
    @test size(u.scores) == (12, 1)
    @test size(u.se) == (12, 1)
    @test size(u.lower) == (12, 1)
    @test size(u.upper) == (12, 1)
    @test all(isfinite, u.scores)
    @test all(isfinite, u.se)
    @test all(isfinite, u.lower)
    @test all(isfinite, u.upper)
    @test all(u.se .>= 0)
    @test all(u.lower .<= u.upper)
    @test u.level == 0.95
    @test u.n_boot == 10
    @test u.scores ≈ getLV(fit, I1490_Y; rotate = true) atol = 1e-10

    u_again = ordination_uncertainty(fit, I1490_Y; n_boot = 10, rng = MersenneTwister(1))
    @test u_again.se == u.se
    @test u_again.lower == u.lower
    @test u_again.upper == u.upper
end

@testset "#1490 GllvmFit bootstrap matches Poisson kwargs and refusals" begin
    rng = MersenneTwister(1490)
    p, n, K = 5, 24, 2
    y = i1490_simulate_gaussian(rng, p, n, K)
    fit = fit_gaussian_gllvm(y; K = K)
    @test fit isa GllvmFit

    u90 = ordination_uncertainty(fit, y; n_boot = 16, level = 0.90,
                                 rotate = false, rng = MersenneTwister(5))
    u99 = ordination_uncertainty(fit, y; n_boot = 16, level = 0.99,
                                 rotate = false, rng = MersenneTwister(5))
    @test size(u90.scores) == (n, K)
    @test u90.scores ≈ getLV(fit, y; rotate = false) atol = 1e-10
    @test mean(u99.upper .- u99.lower) > mean(u90.upper .- u90.lower)

    u_rng = ordination_uncertainty(fit, y; rng = MersenneTwister(3), n_boot = 12)
    @test u_rng.n_boot == 12
    @test u_rng.level == 0.95

    @test_throws ArgumentError ordination_uncertainty(fit, y; n_boot = 1,
                                                      rng = MersenneTwister(1))
    @test_throws ArgumentError ordination_uncertainty(fit, y; n_boot = 8,
                                                      level = 1.5,
                                                      rng = MersenneTwister(1))
    err_seed = nothing
    try
        ordination_uncertainty(fit, y; n_boot = 8, seed = 1)
    catch e
        err_seed = e
    end
    @test err_seed isa ArgumentError
    @test occursin("seed", err_seed.msg)
    @test occursin("rng", err_seed.msg)

    @test_throws ArgumentError ordination_uncertainty(fit, y; n_boot = 8,
                                                      not_a_keyword = 1)
    @test_throws ArgumentError ordination_uncertainty(fit, y[1:p-1, :]; n_boot = 8)
end

@testset "#1490 GllvmFit bootstrap with X and has_diag" begin
    rng = MersenneTwister(14901)
    p, n, K = 5, 20, 1
    x = randn(rng, n)
    X = zeros(p, n, 1)
    for s in 1:n
        X[:, s, 1] .= x[s]
    end
    y = i1490_simulate_gaussian(rng, p, n, K)
    for s in 1:n, t in 1:p
        y[t, s] += 0.7 * X[t, s, 1]
    end
    fit = fit_gaussian_gllvm(y; K = K, X = X)
    u = ordination_uncertainty(fit, y; X = X, n_boot = 10, rotate = false,
                               rng = MersenneTwister(2))
    @test size(u.scores) == (n, K)
    @test all(isfinite, u.se)
    @test all(u.lower .<= u.upper)
    @test u.scores ≈ getLV(fit, y; X = X, rotate = false) atol = 1e-10

    y2 = i1490_simulate_gaussian(MersenneTwister(14902), p, n, K)
    fit2 = fit_gaussian_gllvm(y2; K = K, has_diag = true)
    u2 = ordination_uncertainty(fit2, y2; n_boot = 10, rng = MersenneTwister(4))
    @test fit2.model.has_diag
    @test size(u2.se) == (n, K)
    @test all(isfinite, u2.se)
    @test all(u2.lower .<= u2.upper)
end
