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

# Fixed p × n data built without random numbers, so every Julia version sees
# the same matrix. gllvmTMB was fitted to exactly this matrix for the pinned
# standard errors in the gllvmTMB testset below.
function _gaussian_ou_fixed_data(p, n)
    y = Matrix{Float64}(undef, p, n)
    for s in 1:n, t in 1:p
        z = sin(1.3 * s) + 0.5 * cos(2.9 * s)
        e = sin(7.1 * t + 3.7 * s * t + 0.9 * s^2)
        y[t, s] = 0.3 * t + (0.4 + 0.15 * t) * z + (0.25 + 0.1 * t) * e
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
        u = ordination_uncertainty(fit, y; parm_uncertainty = false)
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
        u = ordination_uncertainty(fit, y; X = X, rotate = false,
                                   parm_uncertainty = false)
        _assert_gaussian_ou(u, fit, y; X = X)
        ud = ordination_uncertainty(fit, y; X = X, rotate = false)
        _assert_gaussian_ou(ud, fit, y; X = X, parm = true)
        @test_throws ArgumentError ordination_uncertainty(fit, y)
    end

    @testset "K = 1 with has_diag" begin
        rng = MersenneTwister(304)
        p, n, K = 5, 26, 1
        y = _simulate_gaussian(rng, p, n, K; hetero = true)
        fit = fit_gaussian_gllvm(y; K = K, has_diag = true)
        u = ordination_uncertainty(fit, y; level = "unit", rotate = "none",
                                   parm_uncertainty = false)
        _assert_gaussian_ou(u, fit, y)
        @test fit.model.has_diag
        @test any(abs.(fit.pars.σ²_B) .+ abs.(fit.pars.σ²_W) .> 0)
        u1 = ordination_uncertainty(fit, y; parm_uncertainty = true)
        _assert_gaussian_ou(u1, fit, y; parm = true)
    end

    @testset "fit_gllvm Normal() intercepts" begin
        rng = MersenneTwister(305)
        p, n, K = 5, 22, 1
        y = _simulate_gaussian(rng, p, n, K) .+ 1.25
        fit = fit_gllvm(y; family = Normal(), K = K)
        @test fit isa GllvmFit
        u = ordination_uncertainty(fit, y; parm_uncertainty = false)
        _assert_gaussian_ou(u, fit, y)
        ud = ordination_uncertainty(fit, y)
        _assert_gaussian_ou(ud, fit, y; parm = true)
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

    @testset "default propagates parameter uncertainty and matches gllvmTMB" begin
        p, n, K = 5, 40, 1
        y = _gaussian_ou_fixed_data(p, n)
        X = zeros(p, n, p)
        for t in 1:p
            X[t, :, t] .= 1
        end
        # ordination_uncertainty(fit)$se from gllvmTMB 0.9.3 on R 4.6.1, default
        # control, for the long form of `y` and the formula
        # value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = <has_diag>)
        # with unique = FALSE (plain) and unique = TRUE (diag).
        r_se = (
            plain = [
                0.288250999, 0.309606931, 0.327426115, 0.301052106, 0.288872166,
                0.310369561, 0.292746694, 0.312384735, 0.295719848, 0.289777461,
                0.337472821, 0.288728189, 0.287483262, 0.317814825, 0.329058744,
                0.295331637, 0.285738309, 0.311794044, 0.286814856, 0.295995227,
                0.292219975, 0.290462219, 0.320681347, 0.285877318, 0.287757968,
                0.320394774, 0.315247832, 0.291215345, 0.287218555, 0.323315205,
                0.287900615, 0.306293583, 0.308874998, 0.288059849, 0.333214119,
                0.286062707, 0.304636886, 0.315744590, 0.329716615, 0.288622622,
            ],
            diag = [
                0.299329871, 0.320069602, 0.328670005, 0.328162054, 0.296778945,
                0.315950367, 0.308390371, 0.328879143, 0.305233233, 0.296398398,
                0.340985842, 0.304335670, 0.304794682, 0.332282889, 0.341138117,
                0.317673074, 0.297326596, 0.324724229, 0.297577137, 0.318631014,
                0.318283654, 0.298666947, 0.328861480, 0.299884872, 0.308230082,
                0.339742408, 0.317624323, 0.308156513, 0.304281812, 0.332389341,
                0.303709902, 0.315432288, 0.322891824, 0.302763386, 0.348878145,
                0.298012998, 0.308030089, 0.340048406, 0.330932198, 0.297601159,
            ],
        )
        for (has_diag, se_r) in ((false, r_se.plain), (true, r_se.diag))
            fit = fit_gaussian_gllvm(y; K = K, X = X, has_diag = has_diag)
            u = ordination_uncertainty(fit, y; X = X)
            u1 = ordination_uncertainty(fit, y; X = X, parm_uncertainty = true)
            u0 = ordination_uncertainty(fit, y; X = X, parm_uncertainty = false)
            _assert_gaussian_ou(u, fit, y; X = X, parm = true)
            @test u.parm_uncertainty === true
            @test u.se == u1.se
            @test u.cov == u1.cov
            # Tolerance for the R comparison: 1e-6 absolute plus 1e-4 relative.
            tol = 1e-6 .+ 1e-4 .* max.(abs.(u.se[:, 1]), abs.(se_r))
            @test all(abs.(u.se[:, 1] .- se_r) .<= tol)
            # The fixed-parameter standard errors are smaller than R's.
            @test all(u0.se[:, 1] .< se_r .- tol)
        end
    end

    @testset "K = 2 default matches gllvmTMB, with the cross-axis covariance" begin
        p, n, K = 6, 40, 2
        y = Matrix{Float64}(undef, p, n)
        for s in 1:n, t in 1:p
            z1 = sin(1.3 * s) + 0.5 * cos(2.9 * s)
            z2 = cos(0.7 * s) + 0.5 * sin(4.1 * s)
            e = sin(7.1 * t + 3.7 * s * t + 0.9 * s^2)
            y[t, s] = 0.3 * t + (0.4 + 0.15 * t) * z1 + (1.1 - 0.3 * t) * z2 +
                      (0.35 + 0.1 * t) * e
        end
        X = zeros(p, n, p)
        for t in 1:p
            X[t, :, t] .= 1
        end
        # Sites 1 to 8 from ordination_uncertainty(fit) in gllvmTMB 0.9.3 on
        # R 4.6.1, nlminb rel.tol = 1e-14, for the long form of `y` and
        # value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE).
        # cov12_r is for positive Λ[1, 1] and Λ[2, 2].
        se_r = [0.443115456 0.330098991; 0.453392157 0.384500844
                0.453698955 0.376819872; 0.475783517 0.482924815
                0.445432843 0.368728221; 0.461660909 0.371186004
                0.444124154 0.336120058; 0.450572795 0.346085697]
        cov12_r = [-0.054235070, -0.059170983, -0.058443535, -0.037075070,
                   -0.048556469, -0.045858420, -0.054376560, -0.052642204]
        fit = fit_gaussian_gllvm(y; K = K, X = X)
        u = ordination_uncertainty(fit, y; X = X)
        _assert_gaussian_ou(u, fit, y; X = X, parm = true)
        flip = sign(fit.pars.Λ[1, 1]) * sign(fit.pars.Λ[2, 2])
        near(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
        @test all(near.(u.se[1:8, :], se_r))
        @test all(near.(flip .* u.cov[1, 2, 1:8], cov12_r))
    end

    @testset "information not positive definite: NaN and a warning every time" begin
        rng = MersenneTwister(308)
        y = _simulate_gaussian(rng, 5, 30, 1)
        fit = fit_gaussian_gllvm(y; K = 1)
        # Zero loadings with the fitted σ_eps: a saddle of the likelihood.
        pars = merge(fit.pars, (Λ = zeros(5, 1),
                                θ_packed = vcat(log(fit.pars.σ_eps), zeros(5))))
        bad = GllvmFit(fit.model, pars, fit.logLik, 0, false, nothing, 0.0)
        # Both calls share one logger: `maxlog` is counted per logger, so two
        # separate @test_logs would not notice a warning limited to once.
        us = @test_logs (:warn, r"not positive definite") (:warn, r"not positive definite") [
            ordination_uncertainty(bad, y) for _ in 1:2]
        for u in us
            @test all(isnan, u.se)
            @test all(isnan, u.cov)
            @test all(isfinite, u.scores)
        end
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
        u_boot = ordination_uncertainty(fit, y; n_boot = 20, rng = MersenneTwister(1))
        @test size(u_boot.scores) == (n, 1)
        @test size(u_boot.se) == (n, 1)
        @test all(isfinite, u_boot.se)
        @test all(u_boot.lower .<= u_boot.upper)
        @test u_boot.n_boot == 20
        @test u_boot.level == 0.95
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

@testset "ordination_uncertainty: replicates keep their absolute position (W7G-12)" begin
    # Each replicate used to be centred across sites and procrustes-aligned to the
    # reference scores, even with `rotate = false`. That erased any shift common to
    # the sites (reference (-1, 1) and replicate (0, 2) aligned to the same (-1, 1))
    # and, for a one-site score matrix, mapped every replicate onto the reference so
    # the reported SE was zero. The fitted loadings are frozen, so the replicates
    # already share one frame and the spread is that of the raw replicate scores.
    Random.seed!(201)
    p, K, n = 6, 2, 40
    β = log.(fill(5.0, p)); Λt = 0.5 .* randn(p, K); Zt = randn(n, K)
    η = β .+ Λt * Zt'
    Y = [rand(Poisson(exp(clamp(η[t, s], -10, 10)))) for t in 1:p, s in 1:n]
    fit = fit_poisson_gllvm(Y; K = K)
    μ̂ = predict(fit, Y; type = :response)
    B = 60

    for rot in (false, true)
        u = ordination_uncertainty(fit, Y; n_boot = B, rotate = rot,
                                   rng = MersenneTwister(7))
        # Same RNG stream, scores taken straight from getLV in the same frame.
        rng = MersenneTwister(7)
        reps = [getLV(fit, GLLVModels._resample_at_mean(fit, μ̂, rng); rotate = rot)
                for _ in 1:B]
        raw_se = [std([r[s, k] for r in reps]) for s in 1:n, k in 1:K]
        @test u.n_boot == B
        @test u.se ≈ raw_se rtol = 1e-10
        @test u.lower ≈ [quantile([r[s, k] for r in reps], 0.025) for s in 1:n, k in 1:K] rtol = 1e-10
        @test u.upper ≈ [quantile([r[s, k] for r in reps], 0.975) for s in 1:n, k in 1:K] rtol = 1e-10
    end

    # rotate = true is rotate = false under the one rotation fixed by the fitted Λ.
    u_nat = ordination_uncertainty(fit, Y; n_boot = B, rotate = false,
                                   rng = MersenneTwister(7))
    u_rot = ordination_uncertainty(fit, Y; n_boot = B, rotate = true,
                                   rng = MersenneTwister(7))
    @test u_rot.scores ≈ u_nat.scores * GLLVModels.rotation(fit) rtol = 1e-8

    # One site: the score still varies between replicates, so the SE is positive
    # and the interval has width (it was exactly the reference point).
    u1 = ordination_uncertainty(fit, Y[:, 1:1]; n_boot = B, rotate = false,
                                rng = MersenneTwister(1))
    @test size(u1.se) == (1, K)
    @test all(u1.se .> 1e-3)
    @test all(u1.upper .- u1.lower .> 1e-3)
end
