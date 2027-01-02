using Test, Random, LinearAlgebra, Statistics, Distributions, ForwardDiff, StableRNGs, Logging
using GLLVModels

# Per-trait diagonal Gaussian random slopes (diag_B_slope) and slope_sd_ci.
# Y is p × n, the same orientation as fit_gaussian_random_slope.

function _dense_block_loglik(Y, grouping, Z, intercepts, beta, sigma, sigma_eps, X)
    p = size(Y, 1)
    ll = 0.0
    for t in 1:p
        for g in unique(grouping)
            idx = findall(==(g), grouping)
            m = length(idx)
            Zg = Z[idx, :]
            V = sigma_eps^2 * Matrix{Float64}(I, m, m) + Zg * Diagonal(sigma[t, :] .^ 2) * Zg'
            mu = fill(intercepts[t], m)
            if X !== nothing && size(X, 2) > 0
                mu += X[idx, :] * vec(beta[t, :])
            end
            ll += logpdf(MvNormal(mu, Symmetric(V)), Vector{Float64}(Y[t, idx]))
        end
    end
    return ll
end

function _simulate_ptr(rng, sizes, intercepts, beta, sigma, sigma_eps)
    p, q = size(sigma)
    n = sum(sizes)
    grouping = Int[]
    for (g, m) in enumerate(sizes)
        append!(grouping, fill(g, m))
    end
    Z = ones(n, q)
    for k in 2:q
        Z[:, k] = randn(rng, n)
    end
    r = size(beta, 2)
    X = r == 0 ? nothing : randn(rng, n, r)
    Y = Matrix{Float64}(undef, p, n)
    for t in 1:p, g in eachindex(sizes)
        b = sigma[t, :] .* randn(rng, q)
        for i in findall(==(g), grouping)
            μ = intercepts[t] + dot(@view(Z[i, :]), b)
            if X !== nothing
                μ += dot(@view(X[i, :]), @view(beta[t, :]))
            end
            Y[t, i] = μ + sigma_eps * randn(rng)
        end
    end
    return Y, grouping, Z, X
end

function _packed_nll(θ, Y, grouping, Z, p, r, q, X)
    intercepts = θ[1:p]
    beta = reshape(@view(θ[(p + 1):(p + p * r)]), p, r)
    sigma = exp.(reshape(@view(θ[(p + p * r + 1):(length(θ) - 1)]), p, q))
    sigma_eps = exp(θ[end])
    return -GLLVModels.per_trait_random_slope_marginal_loglik(
        Y, grouping, Z, intercepts, sigma, sigma_eps; X = X, beta = beta)
end

@testset "per-trait diagonal random slopes and slope_sd_ci" begin
    @testset "marginal loglik matches dense block MVN" begin
        rng = MersenneTwister(11)
        intercepts = [0.2, -0.4, 1.1]
        sigma = [0.8 0.5; 0.4 0.9; 1.2 0.3]
        sigma_eps = 0.45
        designs = [
            ("balanced, no X", fill(4, 6), zeros(3, 0)),
            ("unbalanced, no X", [1, 5, 2, 8, 3, 4, 6], zeros(3, 0)),
            ("balanced, with X", fill(5, 5), [0.3 -0.2; -0.1 0.4; 0.5 0.1]),
            ("unbalanced, with X", [2, 1, 7, 3, 4, 5], [0.3 -0.2; -0.1 0.4; 0.5 0.1]),
        ]
        for (label, sizes, beta) in designs
            Y, grouping, Z, X = _simulate_ptr(rng, sizes, intercepts, beta, sigma, sigma_eps)
            fast = GLLVModels.per_trait_random_slope_marginal_loglik(
                Y, grouping, Z, intercepts, sigma, sigma_eps; X = X,
                beta = size(beta, 2) == 0 ? nothing : beta)
            dense = _dense_block_loglik(Y, grouping, Z, intercepts, beta, sigma, sigma_eps, X)
            @test fast ≈ dense atol = 1e-11 rtol = 0
        end
    end

    @testset "groups with no more rows than random terms (q = 2, $m rows, residual SD $se)" for
            (m, se) in ((2, 0.5), (2, 0.2), (2, 0.05), (1, 0.05))
        # The likelihood used to lose every digit as sigma_eps -> 0 in such groups, and the
        # fitter returned that false maximum, often with converged = true.
        rng = StableRNG(21)
        intercepts = [0.2, -0.4, 1.1]
        sigma = [0.8 0.5; 0.4 0.9; 1.0 0.3]
        for rep in 1:10
            # one group in three has 3 rows when the others have one: sigma_eps needs them
            # and at a residual SD of 0.05 the estimate can be zero with only 30 groups
            sizes = m == 1 ? repeat([1, 1, 3], 12) : fill(m, se < 0.1 ? 100 : 30)
            Y, grouping, Z, _ = _simulate_ptr(rng, sizes, intercepts, zeros(3, 0), sigma, se)
            fit = fit_per_trait_random_slope_gaussian(Y, grouping, Z)
            @test fit.converged
            @test se / 3 < fit.sigma_eps < 3 * se
            @test fit.loglik ≈ _dense_block_loglik(Y, grouping, Z, fit.intercepts, fit.beta,
                fit.sigma, fit.sigma_eps, nothing) rtol = 1e-8
            @test fit.loglik >= _dense_block_loglik(Y, grouping, Z, intercepts, zeros(3, 0),
                sigma, se, nothing) - 1e-6
        end
        # exact in the limit too: sigma_eps far below the random-effect SDs
        Y, grouping, Z, _ = _simulate_ptr(rng, fill(2, 6), intercepts, zeros(3, 0), sigma, se)
        @test GLLVModels.per_trait_random_slope_marginal_loglik(Y, grouping, Z, intercepts, sigma, 1e-10) ≈
              _dense_block_loglik(Y, grouping, Z, intercepts, zeros(3, 0), sigma, 1e-10, nothing) rtol = 1e-8
    end

    @testset "small samples: the best maximum, and no converged fit without a residual SD" begin
        intercepts = [0.2, -0.4, 1.1]
        sigma = [0.8 0.5; 0.4 0.9; 1.0 0.3]
        nzero = 0
        # seed 453: the moment start alone converges to logLik -87.76, below the -85.14 of the
        # true parameters; the maximum is -79.26.
        for (L, se, seeds) in ((15, 0.2, [1:59; 453]), (30, 0.02, 1:60)), seed in seeds
            Y, grouping, Z, _ = _simulate_ptr(StableRNG(seed), fill(2, L), intercepts, zeros(3, 0), sigma, se)
            fit = with_logger(() -> fit_per_trait_random_slope_gaussian(Y, grouping, Z), NullLogger())
            @test fit.loglik >= _dense_block_loglik(Y, grouping, Z, intercepts, zeros(3, 0), sigma, se, nothing) - 1e-6
            @test fit.converged == (fit.sigma_eps > 1e-3)
            nzero += fit.sigma_eps <= 1e-3
        end
        @test 0 < nzero < 60          # both outcomes occur in this set
    end

    @testset "designs that cannot separate the residual SD are refused" begin
        rng = StableRNG(22)
        L = 20
        Y1 = randn(rng, 2, L); x1 = randn(rng, L)
        Y2 = randn(rng, 2, 2L); g2 = repeat(1:L, inner = 2)
        pm = repeat([-1.0, 1.0], L); d01 = repeat([0.0, 1.0], L)
        refused(Y, g, Z) = try
            fit_per_trait_random_slope_gaussian(Y, g, Z); false
        catch e
            e isa ArgumentError && occursin("cannot be separated", e.msg)
        end
        @test refused(Y1, 1:L, ones(L, 1))                    # intercept, one row per group
        @test refused(Y1, 1:L, [ones(L) x1])                  # intercept and slope, one row
        @test refused(Y2, g2, [ones(2L) pm])                  # x = -1, 1: 11' + xx' = 2 I
        @test !refused(Y2, g2, [ones(2L) d01])                # x = 0, 1 is enough
        @test !refused(Y2, g2, ones(2L, 1))                   # replicated intercept
        @test !refused(Y1, 1:L, reshape(x1, :, 1))            # slope alone, |x| varies
        g3 = [1; 1; 2:(L - 1)]                                # one group with two rows
        @test !refused(Y1, g3, ones(L, 1))
    end

    @testset "a residual SD that runs to zero is not reported as converged" begin
        # Rows at x = 0 and x = 1, with a within-group covariance above the variance at x = 0:
        # no positive residual variance fits better than zero.
        rng = StableRNG(23)
        L = 40
        b = randn(rng, L)
        Y = reshape(collect(Iterators.flatten(zip(b, 2 .* b .+ 0.5 .* randn(rng, L)))), 1, :)
        grouping = repeat(1:L, inner = 2)
        Z = [ones(2L) repeat([0.0, 1.0], L)]
        fit = @test_logs (:warn, r"residual SD ran to zero") fit_per_trait_random_slope_gaussian(Y, grouping, Z)
        @test !fit.converged
        @test fit.sigma_eps < 1e-2
        @test isfinite(fit.loglik)
        # No residual variation at all: the likelihood has no maximum.
        Yexact = reshape(repeat(b, inner = 3), 1, :)
        fex = @test_logs (:warn, r"residual SD ran to zero") match_mode = :any fit_per_trait_random_slope_gaussian(
            Yexact, repeat(1:L, inner = 3), ones(3L, 1))
        @test !fex.converged
    end

    @testset "ForwardDiff gradient matches a central difference" begin
        rng = MersenneTwister(12)
        p, q, r = 2, 2, 1
        intercepts = [0.1, -0.3]
        beta = reshape([0.4, -0.2], p, r)
        sigma = [0.7 0.4; 0.5 0.8]
        sigma_eps = 0.35
        Y, grouping, Z, X = _simulate_ptr(rng, fill(4, 6), intercepts, beta, sigma, sigma_eps)
        θ = vcat(intercepts, vec(beta), vec(log.(sigma)), log(sigma_eps))
        nll = θ -> _packed_nll(θ, Y, grouping, Z, p, r, q, X)
        g_ad = ForwardDiff.gradient(nll, θ)
        g_fd = zeros(length(θ))
        ε = 1e-6
        for i in eachindex(θ)
            θp = copy(θ); θm = copy(θ)
            θp[i] += ε; θm[i] -= ε
            g_fd[i] = (nll(θp) - nll(θm)) / (2ε)
        end
        @test g_ad ≈ g_fd atol = 1e-5 rtol = 1e-5
    end

    @testset "parameter recovery and Wald algebra" begin
        rng = StableRNG(13)         # the same data on every Julia version
        p, q = 3, 2
        intercepts = [0.3, -0.5, 0.8]
        sigma = [0.9 0.55; 0.6 0.4; 1.1 0.75]
        sigma_eps = 0.4
        # 400 and 360 groups: with a tenth as many, the limits below, which are on the
        # norm of a whole vector or matrix of errors, held for fewer than half of the seeds.
        Y, grouping, Z, X = _simulate_ptr(rng, fill(8, 400), intercepts, zeros(p, 0), sigma, sigma_eps)
        fit = fit_per_trait_random_slope_gaussian(Y, grouping, Z)
        @test fit.converged
        @test fit.nlevels == 400
        @test fit.q == 2
        @test fit.term_names == ["intercept", "slope"]
        @test fit.trait_names == ["trait1", "trait2", "trait3"]
        truth_ll = GLLVModels.per_trait_random_slope_marginal_loglik(
            Y, grouping, Z, intercepts, sigma, sigma_eps)
        @test fit.loglik >= truth_ll - 1e-3
        # Fixed intercepts are grand means. With a random intercept, the sampling
        # SE is sqrt((σ_{t,1}^2 + σ_eps^2 / m) / G). Three SE is the recovery bound.
        m_obs, G = 8, 400
        for t in 1:p
            se_μ = sqrt((sigma[t, 1]^2 + sigma_eps^2 / m_obs) / G)
            @test abs(fit.intercepts[t] - intercepts[t]) < 3 * se_μ
        end
        @test fit.sigma ≈ sigma atol = 0.25
        @test fit.sigma_eps ≈ sigma_eps atol = 0.1

        ci = slope_sd_ci(fit)
        ci2 = slope_sd_ci(fit, Y, grouping, Z)
        @test length(ci) == p * q
        @test ci == ci2
        z = quantile(Normal(), 0.975)
        row = 1
        for t in 1:p, k in 1:q
            r = ci[row]
            @test r.trait == "trait$t"
            @test r.term == (k == 1 ? "intercept" : "slope")
            @test r.transform === :log
            @test r.pd_hessian
            @test r.method === :transformed_wald
            @test r.estimate ≈ fit.sigma[t, k] rtol = 1e-10
            @test 0 < r.lower < r.estimate < r.upper
            @test log(r.upper / r.estimate) ≈ z * r.se_transformed atol = 1e-8
            @test log(r.estimate / r.lower) ≈ z * r.se_transformed atol = 1e-8
            row += 1
        end
        cil = slope_sd_ci(fit; scale = :log)
        @test length(cil) == length(ci)
        for (a, b) in zip(ci, cil)
            @test b.estimate ≈ log(a.estimate) atol = 1e-10
            @test b.lower ≈ log(a.lower) atol = 1e-10
            @test b.upper ≈ log(a.upper) atol = 1e-10
            @test b.se_transformed ≈ a.se_transformed atol = 1e-10
            @test b.transform === :log
            @test b.pd_hessian && b.method === :transformed_wald
            @test b.upper - b.estimate ≈ z * b.se_transformed atol = 1e-8
        end

        # Fixed-effect columns. The stored X is used by the one-argument CI.
        beta = [0.25 -0.15; -0.4 0.2; 0.1 0.35]
        Yx, gx, Zx, Xx = _simulate_ptr(rng, fill(6, 360), intercepts, beta, sigma, sigma_eps)
        fitx = fit_per_trait_random_slope_gaussian(Yx, gx, Zx; X = Xx,
            terms = ["intercept", "slope"], trait_names = ["a", "b", "c"])
        @test fitx.converged
        @test size(fitx.beta) == (p, 2)
        @test fitx.intercepts ≈ intercepts atol = 0.3
        @test fitx.beta ≈ beta atol = 0.35
        @test fitx.sigma ≈ sigma atol = 0.3
        @test fitx.sigma_eps ≈ sigma_eps atol = 0.12
        cix = slope_sd_ci(fitx; level = 0.9)
        cix2 = slope_sd_ci(fitx, Yx, gx, Zx; level = 0.9, X = Xx)
        @test cix == cix2
        @test all(r -> r.pd_hessian && r.method === :transformed_wald && r.lower < r.estimate < r.upper, cix)
        @test cix[1].trait == "a" && cix[1].term == "intercept"
        z90 = quantile(Normal(), 0.95)
        @test log(cix[1].upper / cix[1].estimate) ≈ z90 * cix[1].se_transformed atol = 1e-8
    end

    @testset "Wald intervals cover the true SDs on a fixed simulation" begin
        rng = MersenneTwister(14)
        p, q = 2, 2
        intercepts = [0.2, -0.2]
        sigma = [0.8 0.5; 0.55 0.7]
        sigma_eps = 0.35
        nrep = 12
        covered = 0
        total = 0
        nconv = 0
        for _ in 1:nrep
            Y, grouping, Z, _ = _simulate_ptr(rng, fill(6, 28), intercepts, zeros(p, 0), sigma, sigma_eps)
            fit = fit_per_trait_random_slope_gaussian(Y, grouping, Z; iterations = 400)
            fit.converged || continue
            nconv += 1
            ci = slope_sd_ci(fit)
            row = 1
            for t in 1:p, k in 1:q
                total += 1
                r = ci[row]
                if r.method === :transformed_wald && r.lower < sigma[t, k] < r.upper
                    covered += 1
                end
                row += 1
            end
        end
        @test nconv == nrep
        @test total == nrep * p * q
        @test covered / total >= 0.80
    end

    @testset "collapsed SD and a non-positive-definite Hessian return failed rows" begin
        rng = MersenneTwister(15)
        Y = randn(rng, 2, 12)
        Z = hcat(ones(12), randn(rng, 12))
        grouping = repeat(1:4, inner = 3)
        sigma = [0.5 0.4; 0.3 0.6]
        sigma[1, 1] = 1e-12
        base = PerTraitRandomSlopeFit(
            zeros(2), zeros(2, 0), sigma, 0.4, 4, 2, -1.0, true, 1,
            Y, collect(grouping), Z, zeros(12, 0), ["intercept", "slope"], ["trait1", "trait2"])
        ci = slope_sd_ci(base)
        @test length(ci) == 4
        for r in ci
            @test r.method === :failed
            @test r.pd_hessian == false
            @test r.transform === :log
            @test isnan(r.lower) && isnan(r.upper) && isnan(r.se_transformed)
        end
        @test ci[1].estimate ≈ 1e-12 rtol = 1e-8
        @test isfinite(ci[2].estimate) && ci[2].estimate > 0

        # A zero slope column drops that SD out of V, so the observed Hessian
        # has a zero eigenvalue for log σ_slope.
        Z0 = copy(Z)
        Z0[:, 2] .= 0
        sigma_ok = [0.5 0.4; 0.3 0.6]
        flat = PerTraitRandomSlopeFit(
            zeros(2), zeros(2, 0), sigma_ok, 0.4, 4, 2, -1.0, true, 1,
            Y, collect(grouping), Z0, zeros(12, 0), ["intercept", "slope"], ["trait1", "trait2"])
        cif = slope_sd_ci(flat)
        @test all(r -> r.method === :failed && r.pd_hessian == false, cif)
        @test all(r -> isnan(r.lower) && isnan(r.upper), cif)
        @test all(r -> isfinite(r.estimate) && r.estimate > 0, cif)
    end

    @testset "ArgumentError validation" begin
        rng = MersenneTwister(16)
        Y, grouping, Z, X = _simulate_ptr(rng, fill(4, 8), [0.1, -0.2],
            zeros(2, 0), [0.6 0.4; 0.5 0.3], 0.4)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, grouping[1:end-1], Z)
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, grouping, Z[1:end-1, :])
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, grouping, zeros(size(Y, 2), 0))
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Y, grouping, Z; X = X === nothing ? randn(3, 1) : X)
        Ynan = copy(Y); Ynan[1, 1] = NaN
        @test_throws ArgumentError fit_per_trait_random_slope_gaussian(Ynan, grouping, Z)
        err = try
            fit_per_trait_random_slope_gaussian(Y, grouping[1:end-1], Z)
        catch e
            e
        end
        @test err isa ArgumentError && startswith(err.msg, "fit_per_trait_random_slope_gaussian: ")

        fit = fit_per_trait_random_slope_gaussian(Y, grouping, Z; iterations = 50)
        @test_throws ArgumentError slope_sd_ci(fit; level = 1.2)
        @test_throws ArgumentError slope_sd_ci(fit; scale = :variance)
        @test_throws ArgumentError slope_sd_ci(fit, Y, grouping[1:end-1], Z)
        @test_throws ArgumentError slope_sd_ci(fit, Y, grouping, Z[:, 1:1])
        @test_throws ArgumentError slope_sd_ci(fit, Y[1:1, :], grouping, Z)
        @test_throws ArgumentError slope_sd_ci(fit, Y, grouping, Z; X = randn(size(Y, 2), 1))
        errci = try
            slope_sd_ci(fit, Y, grouping[1:end-1], Z)
        catch e
            e
        end
        @test errci isa ArgumentError && startswith(errci.msg, "slope_sd_ci: ")

        # String labels code to the same groups as the stored integer codes.
        glabel = ["g" * string(g) for g in grouping]
        ci_lab = slope_sd_ci(fit, Y, glabel, Z)
        @test ci_lab == slope_sd_ci(fit)
    end

    @testset "no method ambiguity with GaussianRandomSlopeFit" begin
        ambs = detect_ambiguities(GLLVModels)
        hit = filter(ambs) do pair
            any(m -> m.name === :slope_sd_ci ||
                     m.name === :fit_per_trait_random_slope_gaussian, pair)
        end
        @test isempty(hit)
        @test length(methods(slope_sd_ci, (PerTraitRandomSlopeFit,))) == 1
        @test length(methods(slope_sd_ci,
            (PerTraitRandomSlopeFit, Matrix{Float64}, Vector{Int}, Matrix{Float64}))) == 1
        @test length(methods(slope_sd_ci,
            (GaussianRandomSlopeFit, Matrix{Float64}, Vector{Int}, Matrix{Float64}))) == 1
    end
end
