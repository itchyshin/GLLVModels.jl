# Parity and analytic validation tests for `fit_per_trait_random_slope_gaussian`,
# `PerTraitRandomSlopeFit`, and `slope_sd_ci` (refs #1649, ext_slope_sd_ci / _seed2).
using GLLVModels
using Test
using LinearAlgebra
using Random
using Statistics
using Distributions: Normal, quantile

function _dense_per_trait_ll(Y, group_idx, X, Z, α, β, σe, σ)
    p, _ = size(Y)
    q = size(Z, 2)
    m = size(X, 2)
    ll = 0.0
    for idx in group_idx
        ng = length(idx)
        Zg = Z[idx, :]
        Xg = X[idx, :]
        for t in 1:p
            μ = fill(α[t], ng)
            if m > 0
                μ .+= Xg * β[t, :]
            end
            r = vec(Y[t, idx]) .- μ
            V = (σe^2) * Matrix(I, ng, ng) + Zg * Diagonal(σ[t, :] .^ 2) * Zg'
            cV = cholesky(Symmetric(V))
            ll += -0.5 * (ng * log(2π) + logdet(cV) + dot(r, cV \ r))
        end
    end
    return ll
end

function _central_fd_hessian(f, x; h = 1e-5)
    d = length(x)
    H = zeros(Float64, d, d)
    f0 = f(x)
    for i in 1:d
        ei = zeros(d); ei[i] = h
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / (h^2)
        for j in (i + 1):d
            ej = zeros(d); ej[j] = h
            hij = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h^2)
            H[i, j] = hij
            H[j, i] = hij
        end
    end
    return H
end

@testset "per-trait diagonal random-slope fitter and slope_sd_ci parity" begin
    @testset "exports and StatsAPI surface" begin
        @test :PerTraitRandomSlopeFit in names(GLLVModels)
        @test :fit_per_trait_random_slope_gaussian in names(GLLVModels)
        @test :slope_sd_ci in names(GLLVModels)
    end

    @testset "exact Woodbury marginal matches independent dense MVN across designs" begin
        rng = MersenneTwister(101)
        # Unbalanced groups: sizes 1..7 across 12 groups
        group_sizes = [1, 2, 3, 4, 5, 6, 7, 2, 4, 5, 3, 6]
        n = sum(group_sizes)
        grp = vcat([fill(g, group_sizes[g]) for g in eachindex(group_sizes)]...)
        group_idx = [findall(==(g), grp) for g in 1:length(group_sizes)]

        for (p, m, q) in ((1, 0, 1), (3, 1, 2), (2, 2, 3))
            Y = randn(rng, p, n)
            X = m == 0 ? zeros(n, 0) : randn(rng, n, m)
            Z = q == 1 ? ones(n, 1) : hcat(ones(n), randn(rng, n, q - 1))
            α = randn(rng, p)
            β = m == 0 ? zeros(p, 0) : randn(rng, p, m)
            σe = 0.45
            σ = 0.2 .+ 0.6 .* rand(rng, p, q)

            caches = GLLVModels._build_per_trait_group_cache(Y, X, Z, group_idx)
            θ = GLLVModels._per_trait_pack_theta(α, β, σe, σ)
            ll_wood = GLLVModels._per_trait_random_slope_loglik(θ, caches, p, m, q)
            ll_dense = _dense_per_trait_ll(Y, group_idx, X, Z, α, β, σe, σ)
            @test isapprox(ll_wood, ll_dense; rtol = 1e-12, atol = 1e-12)
        end
    end

    @testset "closed-form balanced 1-way random-intercept MLE and analytic Wald SE" begin
        # For p = 1, q = 1, Z = ones, X = nothing, balanced L groups of size m:
        # exact MLEs and exact observed-information SE(log σ_0) have closed forms.
        rng = MersenneTwister(202)
        L = 60; m_obs = 6; n = L * m_obs
        grp = repeat(1:L, inner = m_obs)
        u = 0.7 .* randn(rng, L)
        y = 0.5 .+ u[grp] .+ 0.4 .* randn(rng, n)
        Y = reshape(y, 1, n)
        Z = ones(n, 1)

        fit = fit_per_trait_random_slope_gaussian(Y, grp, Z)
        @test fit isa PerTraitRandomSlopeFit
        @test fit.converged
        @test fit.term_names == ["intercept"]
        @test fit.trait_names == ["t1"]
        @test size(fit.beta) == (1, 0)
        @test loglikelihood(fit) == fit.loglik
        @test nobs(fit) == n
        @test dof(fit) == 3
        @test occursin("PerTraitRandomSlopeFit", sprint(show, fit))

        # Analytic balanced 1-way ML formulas
        ybar = mean(y)
        gmeans = [mean(y[grp .== g]) for g in 1:L]
        ss_w = sum((y[i] - gmeans[grp[i]])^2 for i in 1:n)
        ss_b = m_obs * sum((gmeans[g] - ybar)^2 for g in 1:L)
        ms_w = ss_w / (L * (m_obs - 1))
        ms_b = ss_b / L
        @test ms_b > ms_w   # interior MLE
        σe_exact = sqrt(ms_w)
        σ0_exact = sqrt((ms_b - ms_w) / m_obs)
        ll_exact = -0.5 * (n * log(2π) + L * (m_obs - 1) * (log(ms_w) + 1) + L * (log(ms_b) + 1))

        @test isapprox(fit.intercepts[1], ybar; atol = 1e-7)
        @test isapprox(fit.sigma_eps, σe_exact; rtol = 1e-7)
        @test isapprox(fit.sigma[1, 1], σ0_exact; rtol = 1e-7)
        @test isapprox(fit.loglik, ll_exact; rtol = 1e-11)

        # Analytic observed-information SE of log(σ_0) via delta method on (λ_1, λ_2)
        var_σ0sq = (2 * ms_b^2 / L + 2 * ms_w^2 / (L * (m_obs - 1))) / (m_obs^2)
        se_log_exact = sqrt(var_σ0sq) / (2 * σ0_exact^2)

        ci95 = slope_sd_ci(fit; level = 0.95)
        @test length(ci95) == 1
        r = ci95[1]
        @test r.trait == "t1" && r.term == "intercept"
        @test r.pd_hessian == true && r.method === :transformed_wald && r.transform === :log
        @test isapprox(r.estimate, σ0_exact; rtol = 1e-7)
        @test isapprox(r.se_transformed, se_log_exact; rtol = 1e-6)
        z95 = quantile(Normal(), 0.975)
        @test isapprox(r.lower, exp(log(r.estimate) - z95 * r.se_transformed); rtol = 1e-12)
        @test isapprox(r.upper, exp(log(r.estimate) + z95 * r.se_transformed); rtol = 1e-12)
    end

    @testset "multi-trait random slopes: FD Hessian, 1-arg vs 4-arg, and recovery" begin
        rng = MersenneTwister(703)
        ni = 120; no = 8; n = ni * no
        g = repeat(1:ni, inner = no)
        x = randn(rng, n)
        α_true = [0.2, -0.1, 0.4]
        β_true = [0.3, -0.2, 0.0]
        s0_true = [0.8, 0.5, 0.6]
        s1_true = [0.5, 0.3, 0.7]
        σe_true = 0.4

        Y = Matrix{Float64}(undef, 3, n)
        for j in 1:3
            b0 = s0_true[j] .* randn(rng, ni)
            b1 = s1_true[j] .* randn(rng, ni)
            for i in 1:n
                Y[j, i] = α_true[j] + b0[g[i]] + (β_true[j] + b1[g[i]]) * x[i] + σe_true * randn(rng)
            end
        end
        Z = hcat(ones(n), x)
        Xm = reshape(x, n, 1)

        fit = fit_per_trait_random_slope_gaussian(Y, g, Z; X = Xm)
        @test fit.converged
        @test fit.trait_names == ["t1", "t2", "t3"]
        @test fit.term_names == ["intercept", "slope"]
        @test dof(fit) == 3 * (1 + 1 + 2) + 1

        # Parameter recovery on well-powered DGP (L=120, n_per=8)
        @test isapprox(fit.sigma_eps, σe_true; rtol = 0.08)
        for j in 1:3
            @test abs(fit.intercepts[j] - α_true[j]) < 0.25
            @test abs(fit.beta[j, 1] - β_true[j]) < 0.20
            @test isapprox(fit.sigma[j, 1], s0_true[j]; rtol = 0.25)
            @test isapprox(fit.sigma[j, 2], s1_true[j]; rtol = 0.25)
        end

        # Verify ForwardDiff observed Hessian against independent central-FD Hessian of dense MVN NLL
        group_idx = [findall(==(k), g) for k in 1:ni]
        θ̂ = GLLVModels._per_trait_pack_theta(fit.intercepts, fit.beta, fit.sigma_eps, fit.sigma)
        dense_nll = θ -> begin
            α, β, σe, σ = GLLVModels._per_trait_unpack_theta(θ, 3, 1, 2)
            -_dense_per_trait_ll(Y, group_idx, Xm, Z, α, β, σe, σ)
        end
        H_fd = _central_fd_hessian(dense_nll, θ̂; h = 1e-5)
        Σ_fd = inv(Symmetric((H_fd + H_fd') / 2))

        for lv in (0.95, 0.80, 0.90)
            ci1 = slope_sd_ci(fit; level = lv)
            ci4 = slope_sd_ci(fit, Y, g, Z; X = Xm, level = lv)
            @test length(ci1) == 6
            @test length(ci4) == 6
            z = quantile(Normal(), 0.5 + lv / 2)
            slope_rows = filter(r -> r.term == "slope", ci1)
            @test length(slope_rows) == 3

            for (r1, r4) in zip(ci1, ci4)
                @test r1.trait == r4.trait && r1.term == r4.term
                @test r1.pd_hessian == true && r1.method === :transformed_wald
                @test isapprox(r1.estimate, r4.estimate; rtol = 1e-14)
                @test isapprox(r1.se_transformed, r4.se_transformed; rtol = 1e-12)
                @test isapprox(r1.lower, r4.lower; rtol = 1e-12)
                @test isapprox(r1.upper, r4.upper; rtol = 1e-12)
                @test 0 < r1.lower < r1.estimate < r1.upper

                t = findfirst(==(r1.trait), fit.trait_names)
                k = findfirst(==(r1.term), fit.term_names)
                idx = 3 * (1 + 1) + 1 + (k - 1) * 3 + t
                se_fd = sqrt(Σ_fd[idx, idx])
                @test isapprox(r1.se_transformed, se_fd; rtol = 1e-4)
                @test isapprox(r1.lower, exp(log(r1.estimate) - z * r1.se_transformed); rtol = 1e-12)
                @test isapprox(r1.upper, exp(log(r1.estimate) + z * r1.se_transformed); rtol = 1e-12)
            end
        end

        # 80% CI is strictly nested inside 95% CI
        ci95 = slope_sd_ci(fit; level = 0.95)
        ci80 = slope_sd_ci(fit; level = 0.80)
        for (r95, r80) in zip(ci95, ci80)
            @test r95.lower < r80.lower < r80.estimate < r80.upper < r95.upper
            @test isapprox(r95.se_transformed, r80.se_transformed; rtol = 1e-14)
        end

        # Vector X matches Matrix X, and string/non-contiguous grouping labels match
        fit_vec = fit_per_trait_random_slope_gaussian(Y, ["u$(10 * k)" for k in g], Z;
                                                      X = x,
                                                      trait_names = ["a", "b", "c"],
                                                      term_names = ["int", "slp"])
        @test isapprox(fit_vec.loglik, fit.loglik; rtol = 1e-11)
        @test fit_vec.trait_names == ["a", "b", "c"]
        @test fit_vec.term_names == ["int", "slp"]
        ci_vec = slope_sd_ci(fit_vec, Y, ["u$(10 * k)" for k in g], Z; X = x)
        @test all(r -> r.pd_hessian && r.method === :transformed_wald, ci_vec)
        @test isapprox(ci_vec[2].se_transformed, ci95[2].se_transformed; rtol = 1e-7)
    end

    @testset "term naming for non-intercept and multi-slope Z" begin
        rng = MersenneTwister(303)
        ni = 30; no = 6; n = ni * no
        g = repeat(1:ni, inner = no)
        x1 = randn(rng, n); x2 = randn(rng, n)
        Y = randn(rng, 2, n)

        f_no_int1 = fit_per_trait_random_slope_gaussian(Y, g, reshape(x1, n, 1))
        @test f_no_int1.term_names == ["slope"]

        f_no_int2 = fit_per_trait_random_slope_gaussian(Y, g, hcat(x1, x2))
        @test f_no_int2.term_names == ["slope1", "slope2"]

        f_int3 = fit_per_trait_random_slope_gaussian(Y, g, hcat(ones(n), x1, x2))
        @test f_int3.term_names == ["intercept", "slope1", "slope2"]
    end

    @testset "boundary SDs, non-PD Hessian, and input validation" begin
        rng = MersenneTwister(404)
        ni = 25; no = 6; n = ni * no
        g = repeat(1:ni, inner = no)
        x = randn(rng, n)
        Z = hcat(ones(n), x)
        Xm = reshape(x, n, 1)
        Y = randn(rng, 2, n) .+ 0.6 .* randn(rng, 2, ni)[:, g] .+ (0.5 .* randn(rng, 2, ni)[:, g]) .* x'
        fit = fit_per_trait_random_slope_gaussian(Y, g, Z; X = Xm)

        mk(σ, σe) = PerTraitRandomSlopeFit(
            fit.intercepts, fit.beta, σ, σe,
            fit.trait_names, fit.term_names, fit.nlevels, fit.q,
            fit.loglik, true, fit.iterations, fit._y, fit._X, fit._Z, fit._group_idx)

        # Exact zero SD -> failed rows, no DomainError
        σ_zero = copy(fit.sigma); σ_zero[1, 2] = 0.0
        r_zero = slope_sd_ci(mk(σ_zero, fit.sigma_eps))
        @test length(r_zero) == 4
        @test all(r -> r.method === :failed && r.pd_hessian == false && isnan(r.lower) && isnan(r.upper) && isnan(r.se_transformed), r_zero)
        @test r_zero[2].estimate == 0.0

        # Non-positive sigma_eps -> failed rows, no DomainError
        r_neg_eps = slope_sd_ci(mk(fit.sigma, 0.0))
        @test all(r -> r.method === :failed && r.pd_hessian == false && isnan(r.lower), r_neg_eps)

        # Collapsed tiny SD (<= 1e-8) -> that row fails cleanly (never bogus huge interval)
        σ_tiny = copy(fit.sigma); σ_tiny[2, 2] = 1e-10
        r_tiny = slope_sd_ci(mk(σ_tiny, fit.sigma_eps))
        @test r_tiny[4].method === :failed && isnan(r_tiny[4].lower) && isnan(r_tiny[4].upper)

        # Non-PD point (shifted intercepts far from MLE with σ_eps > σ gives negative
        # curvature ∂²(-ℓ)/∂(log σ)² < 0, i.e. indefinite observed Hessian) -> failed rows
        fit_nonpd = PerTraitRandomSlopeFit(
            fit.intercepts .+ 50.0, fit.beta, fill(0.5, 2, 2), 5.0,
            fit.trait_names, fit.term_names, fit.nlevels, fit.q,
            fit.loglik, false, fit.iterations, fit._y, fit._X, fit._Z, fit._group_idx)
        r_nonpd = slope_sd_ci(fit_nonpd)
        @test all(r -> r.method === :failed && r.pd_hessian == false && isnan(r.lower) && isnan(r.upper), r_nonpd)

        # Invalid level
        @test_throws ArgumentError slope_sd_ci(fit; level = 0.0)
        @test_throws ArgumentError slope_sd_ci(fit; level = 1.0)
        @test_throws ArgumentError slope_sd_ci(fit; level = NaN)

        # 4-arg validation errors
        @test_throws ArgumentError slope_sd_ci(fit, Y[1:1, :], g, Z; X = Xm)
        @test_throws ArgumentError slope_sd_ci(fit, Y, g[1:(n - 1)], Z; X = Xm)
        @test_throws ArgumentError slope_sd_ci(fit, Y, g, Z[1:(n - 1), :]; X = Xm)
        @test_throws ArgumentError slope_sd_ci(fit, Y, g, Z[:, 1:1]; X = Xm)
        @test_throws ArgumentError slope_sd_ci(fit, Y, g, Z)   # missing X when fit has m = 1
        @test_throws ArgumentError slope_sd_ci(fit, Y, g, Z; X = zeros(n, 2))
        @test_throws ArgumentError slope_sd_ci(fit, Y, min.(g, ni - 1), Z; X = Xm)

        # Fitter input validation (NaN, Inf, missing, dimensions, bad keywords)
        Y_nan = copy(Y); Y_nan[1, 2] = NaN
        Y_inf = copy(Y); Y_inf[2, 3] = Inf
        Y_miss = Matrix{Union{Missing, Float64}}(Y); Y_miss[1, 1] = missing
        Z_nan = copy(Z); Z_nan[3, 2] = NaN
        X_inf = copy(Xm); X_inf[4, 1] = -Inf
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y_nan, g, Z; X = Xm)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y_inf, g, Z; X = Xm)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y_miss, g, Z; X = Xm)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z_nan; X = Xm)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; X = X_inf)
        @test_throws DimensionMismatch fit_per_trait_random_slope_gaussian(Y, g[1:(n - 1)], Z; X = Xm)
        @test_throws DimensionMismatch fit_per_trait_random_slope_gaussian(Y, g, Z[1:(n - 1), :]; X = Xm)
        @test_throws DimensionMismatch fit_per_trait_random_slope_gaussian(Y, g, Z; X = zeros(n - 1, 1))
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; trait_names = ["only_one"])
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; term_names = ["only_one"])
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; σ_b_init = 0.0)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; g_tol = -1.0)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, g, Z; iterations = 0)
    end

    @testset "GaussianRandomSlopeFit slope_sd_ci defensive σ_eps guard" begin
        rng = MersenneTwister(505)
        p = 3; L = 15; per = 6; n = L * per
        grp = repeat(1:L, inner = per)
        Z = hcat(ones(n), randn(rng, n))
        y = randn(rng, p, n)
        fs = fit_gaussian_random_slope(y, grp, Z; K = 1, iterations = 40)
        f_bad_eps = GaussianRandomSlopeFit(fs.Λ, 0.0, Matrix(1.0I, 2, 2), fs.nlevels, fs.q, fs.loglik, true, fs.iterations)
        r = slope_sd_ci(f_bad_eps, y, grp, Z)
        @test length(r) == 2
        @test all(x -> x.method === :failed && x.pd_hessian == false && isnan(x.lower) && isnan(x.upper), r)
    end
end
