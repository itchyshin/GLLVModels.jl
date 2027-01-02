# Issue #1238: fit_roweffect_gllvm and fit_row_random_gllvm with family = NB1()
# finished optimisation and then failed constructing RowEffectFit / RowRandomFit
# with MethodError (cannot convert NB1 to Distribution). Both fit structs now
# accept NB1 alongside Distributions markers, and all post-fit methods work.
using Test, GLLVModels, Random, LinearAlgebra
using Distributions: NegativeBinomial

function _nb1_row_1238_sim(rng::AbstractRNG, p::Int, n::Int, K::Int; φ::Float64 = 0.8)
    β = range(-0.2, 0.5; length = p) |> collect
    ρ = vcat(0.0, 0.35 .* randn(rng, n - 1))
    Λ = 0.4 .* randn(rng, p, K)
    Z = randn(rng, K, n)
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n, t in 1:p
        μ = exp(β[t] + ρ[s] + dot(Λ[t, :], Z[:, s]))
        Y[t, s] = rand(rng, NegativeBinomial(μ / φ, 1 / (1 + φ)))
    end
    return Y
end

@testset "row-effect and row-random fits with NB1() (#1238)" begin
    rng = MersenneTwister(1238)
    p, n, K = 4, 16, 1
    Y = _nb1_row_1238_sim(rng, p, n, K; φ = 0.8)
    rr = GLLVModels.rr_theta_len(p, K)

    @testset "row_random_marginal_loglik_laplace with NB1()" begin
        # No `default_link` for NB1: it would open phylo and coevolution fits by default.
        @test !applicable(GLLVModels.default_link, NB1())
        β = zeros(p)
        Λ = fill(0.2, p, K)
        ll_rr = row_random_marginal_loglik_laplace(NB1(0.8), Y, ones(Int, p, n), Λ, β, 0.0)
        ll_base = nb1_marginal_loglik_laplace(Y, Λ, β, 0.8)
        @test ll_rr ≈ ll_base atol = 1e-10
    end

    @testset "fit_roweffect_gllvm with family = NB1()" begin
        fit = fit_roweffect_gllvm(Y; family = NB1(), K = K, iterations = 500)
        @test fit.converged
        @test fit isa RowEffectFit
        @test fit.family isa NB1
        @test fit.link isa LogLink
        @test isfinite(fit.loglik)
        @test isfinite(fit.dispersion) && fit.dispersion >= 0
        @test length(fit.β) == p && all(isfinite, fit.β)
        @test length(fit.ρ) == n && fit.ρ[1] == 0.0 && all(isfinite, fit.ρ)
        @test size(fit.Λ) == (p, K) && all(isfinite, fit.Λ)

        # Standard post-fit and StatsAPI methods
        expected_dof = p + (n - 1) + rr + 1
        @test loglikelihood(fit) == fit.loglik
        @test dof(fit) == expected_dof
        @test aic(fit) ≈ 2 * expected_dof - 2 * fit.loglik
        @test nobs(fit) == p * n
        @test nobs(fit, Y) == p * n
        @test bic(fit, Y) ≈ expected_dof * log(p * n) - 2 * fit.loglik
        @test coef(fit) == fit.β
        @test deviance(fit) ≈ -2 * fit.loglik

        lv = getLV(fit, Y)
        @test size(lv) == (n, K) && all(isfinite, lv)
        η = predict(fit, Y; type = :link)
        μ = predict(fit, Y; type = :response)
        @test size(η) == (p, n) && all(isfinite, η)
        @test size(μ) == (p, n) && all(>(0), μ) && all(isfinite, μ)
        @test fitted(fit, Y) ≈ μ
        @test row_effects(fit, Y) == fit.ρ

        rp = residuals(fit, Y; type = :pearson)
        @test rp ≈ (Y .- μ) ./ sqrt.(μ .* (1 + fit.dispersion)) atol = 1e-10
        rd1 = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(11))
        rd2 = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(11))
        @test size(rd1) == (p, n) && all(isfinite, rd1)
        @test rd1 == rd2

        ord = ordination(fit, Y)
        @test size(ord.sites) == (n, K) && size(ord.species) == (p, K)
        @test occursin("NB1", sprint(show, fit))
        @test !isempty(summary(fit))

        V = vcov(fit, Y)
        @test size(V) == (expected_dof, expected_dof)
        ci = confint(fit, Y; method = :wald)
        @test length(ci.term) == expected_dof

        # Missing-value mask path on RowEffectFit with NB1()
        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[1, 2] = missing
        fm = fit_roweffect_gllvm(Ym; family = NB1(), K = K, iterations = 40)
        @test fm isa RowEffectFit && fm.family isa NB1 && isfinite(fm.loglik)
        @test all(isfinite, fitted(fm, Ym))
    end

    @testset "fit_row_random_gllvm with family = NB1()" begin
        fit = fit_row_random_gllvm(Y; family = NB1(), K = K, iterations = 500)
        @test fit.converged
        @test fit isa RowRandomFit
        @test fit.family isa NB1
        @test fit.link isa LogLink
        @test isfinite(fit.loglik)
        @test isfinite(fit.σ_row) && fit.σ_row >= 0
        @test isfinite(fit.dispersion) && fit.dispersion >= 0
        @test length(fit.β) == p && all(isfinite, fit.β)
        @test size(fit.Λ) == (p, K) && all(isfinite, fit.Λ)

        # Standard post-fit and StatsAPI methods
        expected_dof = p + rr + 1 + 1
        @test loglikelihood(fit) == fit.loglik
        @test dof(fit) == expected_dof
        @test aic(fit) ≈ 2 * expected_dof - 2 * fit.loglik
        @test nobs(fit, Y) == p * n
        @test bic(fit, Y) ≈ expected_dof * log(p * n) - 2 * fit.loglik
        @test coef(fit) == fit.β
        @test deviance(fit) ≈ -2 * fit.loglik

        lv = getLV(fit, Y)
        @test size(lv) == (n, K) && all(isfinite, lv)
        ρ̂ = row_effects(fit, Y)
        @test length(ρ̂) == n && all(isfinite, ρ̂)
        @test predict(fit, Y; type = :roweffect) ≈ ρ̂
        η = predict(fit, Y; type = :link)
        μ = predict(fit, Y; type = :response)
        @test size(η) == (p, n) && all(isfinite, η)
        @test size(μ) == (p, n) && all(>(0), μ) && all(isfinite, μ)
        @test fitted(fit, Y) ≈ μ

        rp = residuals(fit, Y; type = :pearson)
        @test rp ≈ (Y .- μ) ./ sqrt.(μ .* (1 + fit.dispersion)) atol = 1e-10
        rd1 = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(19))
        rd2 = residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(19))
        @test size(rd1) == (p, n) && all(isfinite, rd1)
        @test rd1 == rd2

        ord = ordination(fit, Y)
        @test size(ord.sites) == (n, K) && size(ord.species) == (p, K)
        @test occursin("NB1", sprint(show, fit))
        @test !isempty(summary(fit))

        V = vcov(fit, Y)
        @test size(V) == (expected_dof, expected_dof)
        ci = confint(fit, Y; method = :wald)
        @test length(ci.term) == expected_dof
        @test "phi" in ci.term
    end
end
