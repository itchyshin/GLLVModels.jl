# refs #828: POST-SIMULATE-DEFAULT Monte-Carlo twin is seed-sensitive.
# Auto-discovered; do not add a runtests.jl include.
#
# Diagnosis on the recorded fixture (Poisson, p = 5, n = 60, K = 1):
#   * Julia `simulate(fit, n)` redraws z ~ N(0, I) and matches the
#     Poisson-lognormal moments of that fitted model.
#   * R's default `simulate(..., condition_on_RE = FALSE)` is the same
#     unconditional redraw (`rpois(exp(eta))` after fresh latent scores).
#   * The stored R sample (`simulate(..., nsim = 400, seed = 77)`) sits
#     several Monte-Carlo standard errors above those analytic moments on
#     several trait means and covariances. Comparing every Julia seed with
#     that one R draw is what makes the original N4 twin seed-sensitive.
# The original N4 rule, seed, fixture and tolerances in
# `test/test_mc_simulate_p1.jl` are unchanged.
#
# ANALYTIC TWIN RULE (stated here before the assertions):
#   B = 2000 independent default `simulate` data sets. Moments are the same
#   25 statistics as the P1 twin (trait means, covariance upper triangle,
#   paired within-cell variances). For moment k,
#     |m_J,k - m_analytic,k| <= z * s_J,k / sqrt(B_k),
#   z = quantile(Normal(), 1 - 0.01 / (2 * 25)), familywise alpha 0.01.
#   Pass when every moment is inside the bound. Discrimination control:
#   Poisson draws at the fitted Laplace response means (conditional on the
#   training Y) must fail the same rule on at least one moment.

using GLLVModels, Test, Random, Statistics, LinearAlgebra, TOML, Distributions

include(joinpath(@__DIR__, "..", "mc_simulate_helpers_p1.jl"))

const I828_B = 2000
const I828_B_COND = 400
const I828_ALPHA = 0.01
const I828_SEEDS = (828_000, 828_010, 828_020)

i828_fixture() = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "mc_simulate_p1.toml"))["simulate_default"]

function i828_fit(fx)
    Y = reshape(Int.(fx["y"]), fx["p"], fx["n"])
    fit = fit_gllvm(Y; family = Poisson(), K = 1)
    return Y, fit
end

# Poisson-lognormal moments of y_t | z ~ Poisson(exp(β_t + λ_t z)), z ~ N(0, 1).
function i828_analytic_moments(fit)
    β = fit.β
    λ = vec(fit.Λ)
    p = length(β)
    μ = exp.(β .+ 0.5 .* λ .^ 2)
    Σ = [μ[i] * μ[j] * (exp(λ[i] * λ[j]) - 1) + (i == j ? μ[i] : 0.0) for i in 1:p, j in 1:p]
    return (m1 = vcat(μ, mc_upper(Σ)), m2 = [Σ[t, t] for t in 1:p])
end

function i828_default_sims(fit, n::Integer, B::Integer, seed::Integer)
    rng = Xoshiro(seed)
    return [simulate(fit, n; rng = rng) for _ in 1:B]
end

# Conditional control: residual Poisson noise at the fitted response means.
function i828_conditional_sims(fit, Y, B::Integer, seed::Integer)
    μhat = Matrix{Float64}(predict(fit, Y; type = :response))
    rng = Xoshiro(seed)
    return [rand.(rng, Poisson.(μhat)) for _ in 1:B]
end

function i828_analytic_rule(j, analytic, z)
    d1 = abs.(j.m1.mean .- analytic.m1)
    t1 = z .* (j.m1.sd ./ sqrt.(j.m1.n))
    d2 = abs.(j.m2.mean .- analytic.m2)
    t2 = z .* (j.m2.sd ./ sqrt.(j.m2.n))
    return vcat(d1, d2), vcat(t1, t2)
end

@testset "issue 828 simulate twin (refs #828)" begin
    fx = i828_fixture()
    Y, fit = i828_fit(fx)
    analytic = i828_analytic_moments(fit)
    z = mc_z(I828_ALPHA, fx["K"])
    n = fx["n"]

    @testset "fixture fit matches the recorded P1 log-likelihood" begin
        @test fit.converged
        @test isapprox(GLLVModels.loglikelihood(fit), fx["loglik"]; atol = 1e-4)
        @test size(fit.Λ) == (fx["p"], 1)
    end

    @testset "default simulate is seed-reproducible and redraws latents" begin
        a = simulate(fit, n; rng = Xoshiro(828_100))
        b = simulate(fit, n; rng = Xoshiro(828_100))
        c = simulate(fit, n; rng = Xoshiro(828_101))
        @test a == b
        @test a != c
        @test size(a) == (fx["p"], n)
        @test eltype(a) <: Integer && all(a .>= 0)
    end

    @testset "default simulate matches Poisson-lognormal moments" begin
        @test isapprox(z, mc_z(I828_ALPHA, 25); atol = 1e-12)
        for seed in I828_SEEDS
            sims = i828_default_sims(fit, n, I828_B, seed)
            j = mc_sd_moments(sims)
            diff, tol = i828_analytic_rule(j, analytic, z)
            @test length(diff) == 25
            @test all(diff .<= tol)
        end
    end

    @testset "conditional draws at fitted means fail the analytic rule" begin
        sims = i828_conditional_sims(fit, Y, I828_B_COND, 828_001)
        j = mc_sd_moments(sims)
        diff, tol = i828_analytic_rule(j, analytic, z)
        @test any(diff .> tol)
        # Unconditional Poisson-lognormal variances exceed the fitted-mean
        # residual variances; the control is the variance gap, not a mean shift.
        @test all(analytic.m2 .> 1.05 .* j.m2.mean)
    end
end
