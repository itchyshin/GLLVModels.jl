using GLLVModels, Test, Random, Distributions, Statistics, LinearAlgebra

# Procrustes correlation between two n×K score sets: centre both, best orthogonal
# alignment of A onto B, then correlation of the aligned coordinates. Used here to
# score how well an ordination recovers the true latent configuration (invariant
# to the K×K rotation/reflection that loadings/scores are identified only up to).
function _procrustes_cor(A::AbstractMatrix, B::AbstractMatrix)
    Ac = A .- mean(A; dims = 1)
    Bc = B .- mean(B; dims = 1)
    F = svd(Bc' * Ac)
    R = F.V * F.U'
    return cor(vec(Ac * R), vec(Bc))
end

@testset "ordination types: run + recover structure" begin
    # (A) Each ordination variant must (i) return a finite, converged fit and
    #     (ii) recover the true latent configuration up to rotation (procrustes
    #     correlation high). One simulation per variant.

    @testset "unconstrained (Poisson)" begin
        Random.seed!(101)
        p, K, n = 8, 2, 150
        β = log.(fill(5.0, p)); Λt = 0.5 .* randn(p, K); Zt = randn(n, K)
        η = β .+ Λt * Zt'
        Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K)
        @test fit.converged
        @test isfinite(fit.loglik)
        S = getLV(fit, Y; rotate = false)
        @test all(isfinite, S)
        @test _procrustes_cor(S, Zt) > 0.9
    end

    @testset "constrained RRR (Poisson, deterministic z = B'x)" begin
        Random.seed!(102)
        p, n, q, K = 8, 120, 2, 2
        β = log.(fill(5.0, p)); Λt = 0.7 .* randn(p, K); Bt = 0.8 .* randn(q, K)
        X = randn(n, q)
        Zt = (Bt' * X')'                          # deterministic latent axes
        η = β .+ Λt * Zt'
        Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
        fit = fit_rrr_gllvm(Y; family = Poisson(), X = X, K = K)
        @test fit.converged
        @test isfinite(fit.loglik)
        S = getLV(fit, X; rotate = false)
        @test all(isfinite, S)
        @test _procrustes_cor(S, Zt) > 0.85
    end

    @testset "concurrent (Poisson, z = B'x + residual)" begin
        Random.seed!(103)
        p, n, q, K = 8, 120, 2, 2
        β = log.(fill(5.0, p)); Λt = 0.7 .* randn(p, K); Bt = 0.8 .* randn(q, K)
        X = randn(n, q)
        Ztrue = Matrix{Float64}(undef, n, K)
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n
            z = Bt' * X[s, :] .+ randn(K)
            Ztrue[s, :] = z
            ηs = β .+ Λt * z
            for t in 1:p
                Y[t, s] = rand(Poisson(exp(clamp(ηs[t], -10, 10))))
            end
        end
        fit = fit_concurrent_gllvm(Y; family = Poisson(), X = X, K = K)
        @test fit.converged
        @test isfinite(fit.loglik)
        S = getLV(fit, Y, X; rotate = false)
        @test all(isfinite, S)
        @test _procrustes_cor(S, Ztrue) > 0.85
    end

    @testset "quadratic-response (Poisson, K=1 optima/tolerances)" begin
        Random.seed!(104)
        p, K, n = 8, 1, 120
        β = log.(fill(6.0, p)); Λt = 0.6 .* randn(p, K)
        Dt = reshape(-0.12 .* (0.5 .+ rand(p)), p, K)
        Ztrue = randn(n, K)
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            ηts = β[t] + Λt[t, 1] * Ztrue[s, 1] + Dt[t, 1] * Ztrue[s, 1]^2
            Y[t, s] = rand(Poisson(exp(clamp(ηts, -10, 10))))
        end
        fit = fit_quadratic_gllvm(Y; family = Poisson(), K = K, iterations = 300)
        @test fit.converged
        @test isfinite(fit.loglik)
        S = getLV(fit, Y; rotate = false)
        @test all(isfinite, S)
        @test _procrustes_cor(S, Ztrue) > 0.85
    end
end

@testset "ordination_uncertainty: per-site score intervals" begin
    # (B) The score-uncertainty function returns finite per-site intervals on a
    #     fitted model, ordered lower ≤ scores ≤ upper, with statistically
    #     sensible behaviour (SE shrinks as more species sharpen the per-site mode).

    @testset "Poisson fit: shapes, finiteness, ordering" begin
        Random.seed!(201)
        p, K, n = 6, 2, 80
        β = log.(fill(5.0, p)); Λt = 0.5 .* randn(p, K); Zt = randn(n, K)
        η = β .+ Λt * Zt'
        Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K)
        u = ordination_uncertainty(fit, Y; n_boot = 80, rng = MersenneTwister(7))

        @test size(u.scores) == (n, K)
        @test size(u.se) == (n, K)
        @test size(u.lower) == (n, K)
        @test size(u.upper) == (n, K)
        @test all(isfinite, u.scores)
        @test all(isfinite, u.se)
        @test all(isfinite, u.lower)
        @test all(isfinite, u.upper)
        @test all(u.se .>= 0)
        @test all(u.lower .<= u.upper)
        @test u.level == 0.95
        @test u.n_boot == 80
        # reference scores are the rotate=true getLV (the canonical point cloud)
        @test u.scores ≈ getLV(fit, Y; rotate = true) atol = 1e-10
    end

    @testset "interval width tracks coverage level" begin
        Random.seed!(202)
        p, K, n = 6, 2, 60
        β = log.(fill(5.0, p)); Λt = 0.6 .* randn(p, K); Zt = randn(n, K)
        η = β .+ Λt * Zt'
        Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K)
        u90 = ordination_uncertainty(fit, Y; n_boot = 80, level = 0.90,
                                     rng = MersenneTwister(5))
        u99 = ordination_uncertainty(fit, Y; n_boot = 80, level = 0.99,
                                     rng = MersenneTwister(5))
        @test mean(u99.upper .- u99.lower) > mean(u90.upper .- u90.lower)
    end

    @testset "SE shrinks as p (number of species) grows" begin
        function mean_se(p; K = 2, n = 60, seed = 11)
            Random.seed!(seed)
            β = log.(fill(5.0, p)); Λt = 0.6 .* randn(p, K); Zt = randn(n, K)
            η = β .+ Λt * Zt'
            Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
            fit = fit_poisson_gllvm(Y; K = K)
            u = ordination_uncertainty(fit, Y; n_boot = 60, rng = MersenneTwister(3))
            return mean(u.se)
        end
        @test mean_se(20) < mean_se(5)
    end

    @testset "Binomial fit with trial counts" begin
        Random.seed!(203)
        p, K, n = 6, 2, 70
        β = fill(0.0, p); Λt = 0.8 .* randn(p, K); Zt = randn(n, K)
        η = β .+ Λt * Zt'
        Ntr = fill(8, p, n)
        Y = [rand(Binomial(Ntr[t, s], 1 / (1 + exp(-clamp(η[t, s], -10, 10)))))
             for t in 1:p, s in 1:n]
        fit = fit_binomial_gllvm(Y; K = K, N = Ntr)
        u = ordination_uncertainty(fit, Y; n_boot = 60, N = Ntr,
                                   rng = MersenneTwister(9))
        @test size(u.scores) == (n, K)
        @test all(isfinite, u.se)
        @test all(u.lower .<= u.upper)
    end

    @testset "argument validation" begin
        Random.seed!(204)
        p, K, n = 5, 2, 40
        β = log.(fill(5.0, p)); Λt = 0.5 .* randn(p, K)
        η = β .+ Λt * randn(K, n)
        Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K)
        @test_throws ArgumentError ordination_uncertainty(fit, Y; level = 1.5)
        @test_throws ArgumentError ordination_uncertainty(fit, Y; n_boot = 1)
    end
end

# Closed-form Gaussian conditional covariance of the latent scores,
# (I + Λ' Σ_ε^{-1} Λ)^{-1}, with Σ_ε = Diagonal(ψ) and
# ψ = σ²_eps (+ σ²_B + σ²_W when has_diag).
function _gaussian_score_cov_oracle(fit)
    Λ = fit.pars.Λ
    p, K = size(Λ)
    ψ = fill(fit.pars.σ_eps^2, p)
    if fit.model.has_diag
        ψ .+= fit.pars.σ²_B .+ fit.pars.σ²_W
    end
    M = I(K) + Λ' * (Λ ./ ψ)
    return Matrix(Symmetric(inv(Symmetric(M))))
end

function _simulate_gaussian(rng, p, n, K; σ_eps = 0.45, x = nothing, hetero = false)
    Λ = 0.8 .* randn(rng, p, K)
    Z = randn(rng, n, K)
    y = Λ * Z'
    if x !== nothing
        β = 0.7 .* randn(rng, size(x, 3))
        for s in 1:n, t in 1:p, k in 1:size(x, 3)
            y[t, s] += x[t, s, k] * β[k]
        end
    end
    if hetero
        scale = 0.3 .+ 0.5 .* rand(rng, p)
        y .+= scale .* randn(rng, p, n)
    else
        y .+= σ_eps .* randn(rng, p, n)
    end
    return y
end

function _assert_gaussian_ou(u, fit, y; X = nothing, parm = false)
    n, K = size(y, 2), fit.model.K
    @test u.level === :unit
    @test u.parm_uncertainty == parm
    @test size(u.scores) == (n, K)
    @test size(u.se) == (n, K)
    @test size(u.cov) == (K, K, n)
    @test all(isfinite, u.scores)
    @test all(isfinite, u.se)
    @test all(isfinite, u.cov)
    @test u.scores ≈ getLV(fit, y; X = X, rotate = false) atol = 1e-10
    V = _gaussian_score_cov_oracle(fit)
    Σy = Symmetric(sigma_y_site(fit))
    Vwood = Matrix(Symmetric(I(K) - fit.pars.Λ' * (Σy \ fit.pars.Λ)))
    @test V ≈ Vwood atol = 1e-8
    sd = latent_score_sd(fit, y; X = X, rotate = false)
    for s in 1:n
        block = u.cov[:, :, s]
        @test block ≈ transpose(block) atol = 1e-10
        @test minimum(eigvals(Symmetric(block))) >= -1e-10
        @test u.se[s, :] ≈ sqrt.(diag(block)) atol = 1e-12
        if !parm
            @test block ≈ V atol = 1e-10
            @test u.se[s, :] ≈ sd[s, :] atol = 1e-8
        else
            gap = Symmetric(block - V)
            @test minimum(eigvals(gap)) >= -1e-6
        end
    end
    return V
end

@testset "ordination_uncertainty: Gaussian GllvmFit" begin
    @testset "K = 1, parameters fixed" begin
        rng = MersenneTwister(301)
        p, n, K = 5, 24, 1
        y = _simulate_gaussian(rng, p, n, K)
        fit = fit_gaussian_gllvm(y; K = K)
        u = ordination_uncertainty(fit, y)
        _assert_gaussian_ou(u, fit, y)
        @test all(u.cov[:, :, 1] .≈ u.cov[:, :, n])
    end

    @testset "K = 2, parameters fixed" begin
        rng = MersenneTwister(302)
        p, n, K = 6, 30, 2
        y = _simulate_gaussian(rng, p, n, K)
        fit = fit_gaussian_gllvm(y; K = K)
        u = ordination_uncertainty(fit, y; parm_uncertainty = false, rotate = :none,
                                   level = :unit)
        _assert_gaussian_ou(u, fit, y)
        @test u.cov[:, :, 1] ≈ u.cov[:, :, 2] atol = 1e-12
    end

    @testset "K = 2 with X" begin
        rng = MersenneTwister(303)
        p, n, K = 5, 28, 2
        x = randn(rng, n)
        X = zeros(p, n, 1)
        for s in 1:n
            X[:, s, 1] .= x[s]
        end
        y = _simulate_gaussian(rng, p, n, K; x = X)
        fit = fit_gaussian_gllvm(y; K = K, X = X)
        u = ordination_uncertainty(fit, y; X = X, rotate = false)
        _assert_gaussian_ou(u, fit, y; X = X)
        @test_throws ArgumentError ordination_uncertainty(fit, y)
    end

    @testset "K = 1 with has_diag" begin
        rng = MersenneTwister(304)
        p, n, K = 5, 26, 1
        y = _simulate_gaussian(rng, p, n, K; hetero = true)
        fit = fit_gaussian_gllvm(y; K = K, has_diag = true)
        u = ordination_uncertainty(fit, y; level = "unit", rotate = "none")
        _assert_gaussian_ou(u, fit, y)
        @test fit.model.has_diag
        @test any(abs.(fit.pars.σ²_B) .+ abs.(fit.pars.σ²_W) .> 0)
    end

    @testset "fit_gllvm Normal() intercepts" begin
        rng = MersenneTwister(305)
        p, n, K = 5, 22, 1
        y = _simulate_gaussian(rng, p, n, K) .+ 1.25
        fit = fit_gllvm(y; family = Normal(), K = K)
        @test fit isa GllvmFit
        u = ordination_uncertainty(fit, y)
        _assert_gaussian_ou(u, fit, y)
    end

    @testset "parameter uncertainty dominates the fixed-parameter covariance" begin
        rng = MersenneTwister(306)
        p, n, K = 6, 36, 2
        y = _simulate_gaussian(rng, p, n, K; σ_eps = 0.35)
        fit = fit_gaussian_gllvm(y; K = K, g_tol = 1e-7)
        u0 = ordination_uncertainty(fit, y; parm_uncertainty = false)
        u1 = ordination_uncertainty(fit, y; parm_uncertainty = true)
        V = _assert_gaussian_ou(u0, fit, y; parm = false)
        _assert_gaussian_ou(u1, fit, y; parm = true)
        @test u1.scores ≈ u0.scores atol = 1e-12
        traces = [tr(u1.cov[:, :, s] - V) for s in 1:n]
        @test all(traces .>= -1e-8)
        @test maximum(traces) > 1e-6
    end

    @testset "invalid arguments" begin
        rng = MersenneTwister(307)
        p, n = 5, 16
        y = _simulate_gaussian(rng, p, n, 1)
        fit = fit_gaussian_gllvm(y; K = 1)
        @test_throws r"rotate = :none" ordination_uncertainty(fit, y; rotate = :varimax)
        @test_throws r"rotate = :none" ordination_uncertainty(fit, y; rotate = true)
        @test_throws r"rotate = :none" ordination_uncertainty(fit, y; rotate = :promax)
        @test_throws r"level = :unit" ordination_uncertainty(fit, y; level = :unit_obs)
        @test_throws r"level = :unit" ordination_uncertainty(fit, y; level = 0.95)
        @test_throws r"does not take n_boot" ordination_uncertainty(fit, y; n_boot = 20)
        @test_throws r"K ≥ 1" ordination_uncertainty(
            GllvmFit(GllvmModel(p, 0), (;), 0.0, 0, false, nothing, 0.0), y)
        @test_throws r"K_W" ordination_uncertainty(
            GllvmFit(GllvmModel(p, 1, 1, false), (;), 0.0, 0, false, nothing, 0.0), y)
        @test_throws r"phylogenetic" ordination_uncertainty(
            GllvmFit(GllvmModel(p, 1, 0, false, 1, false), (;), 0.0, 0, false, nothing, 0.0), y)
        @test_throws r"X_lv" ordination_uncertainty(
            GllvmFit(GllvmModel(p, 1), (alpha_lv = ones(1, 1),), 0.0, 0, false, nothing, 0.0), y)
        @test_throws r"traits" ordination_uncertainty(fit, y[1:p-1, :])
    end
end
