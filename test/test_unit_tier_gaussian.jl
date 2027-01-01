using GLLVModels
using Test
using Random
using LinearAlgebra
using Distributions
using StableRNGs

const ForwardDiff = GLLVModels.ForwardDiff

function _dense_unit_loglik(Y, unit, mu, Sigma_B, sigma_eps)
    p, n = size(Y)
    N = p * n
    V = zeros(N, N)
    σ2 = sigma_eps^2
    for i in 1:n
        sl = (i - 1) * p + 1:i * p
        for t in 1:p
            V[sl[t], sl[t]] += σ2
        end
    end
    codes, _ = GLLVModels._code_grouping(unit)
    for j in 1:n, i in 1:n
        codes[i] == codes[j] || continue
        rows = (i - 1) * p + 1:i * p
        cols = (j - 1) * p + 1:j * p
        V[rows, cols] .+= Sigma_B
    end
    r = vec(Y .- mu)
    C = cholesky(Symmetric((V .+ V') ./ 2))
    return -0.5 * (N * log(2π) + logdet(C) + dot(r, C \ r)), Symmetric(V)
end

function _mu_of(intercepts, beta, X, n)
    p = length(intercepts)
    mu = repeat(intercepts, 1, n)
    if X !== nothing
        mu .+= beta * X'
    end
    return mu
end

function _sim_unit_tier(rng, intercepts, beta, X, Sigma_B, sigma, unit)
    p = length(intercepts)
    n = length(unit)
    codes, _ = GLLVModels._code_grouping(unit)
    G = maximum(codes)
    L = cholesky(Symmetric(Matrix{Float64}(Sigma_B))).L
    U = L * randn(rng, p, G)
    Y = Matrix{Float64}(undef, p, n)
    for i in 1:n
        mu = copy(intercepts)
        if X !== nothing
            mu .+= beta * X[i, :]
        end
        Y[:, i] = mu .+ U[:, codes[i]] .+ sigma .* randn(rng, p)
    end
    return Y
end

function _assert_loglik_matches_dense(Y, unit, Sigma_B, sigma; intercepts, beta=nothing, X=nothing)
    mu = _mu_of(intercepts, beta === nothing ? zeros(length(intercepts), 0) : beta, X, size(Y, 2))
    ll = unit_tier_gaussian_loglik(Y, unit, Sigma_B, sigma; intercepts = intercepts,
                                   beta = beta, X = X)
    ll_dense, V = _dense_unit_loglik(Y, unit, mu, Matrix{Float64}(Sigma_B), sigma)
    @test isfinite(ll)
    @test abs(ll - ll_dense) < 1e-11
    ll_mv = logpdf(MvNormal(vec(mu), Symmetric((V .+ V') ./ 2)), vec(Y))
    @test abs(ll - ll_mv) < 1e-11
    return ll
end

@testset "replicated unit-tier Gaussian dep and indep" begin
    @testset "dispatch leaves the one-argument dep method in place" begin
        @test hasmethod(fit_dep_gllvm, Tuple{Matrix{Float64}})
        @test hasmethod(fit_dep_gllvm, Tuple{Matrix{Float64}, Vector{Int}})
        @test hasmethod(fit_indep_gllvm, Tuple{Matrix{Float64}, Vector{Int}})
    end

    @testset "exact marginal loglik matches dense normal" begin
        rng = MersenneTwister(20261216)
        for (label, balanced) in (("balanced", true), ("unbalanced", false))
            for (kind, make_sigma) in (
                    (:dep, p -> begin
                        A = 0.7 .* randn(rng, p, p)
                        A * A' + 0.35I
                    end),
                    (:indep, p -> Diagonal(0.35 .+ rand(rng, p))))
                p = 3
                sizes = balanced ? fill(4, 5) : [1, 2, 5, 3, 4]
                unit = vcat((fill(g, m) for (g, m) in enumerate(sizes))...)
                n = length(unit)
                Sigma_B = Matrix{Float64}(make_sigma(p))
                sigma = 0.55
                Y = randn(rng, p, n)
                intercepts = randn(rng, p)
                @testset "$kind $label without X" begin
                    _assert_loglik_matches_dense(Y, unit, Sigma_B, sigma; intercepts = intercepts)
                end
                X = randn(rng, n, 2)
                beta = randn(rng, p, 2)
                @testset "$kind $label with X" begin
                    _assert_loglik_matches_dense(Y, unit, Sigma_B, sigma; intercepts = intercepts,
                                                 beta = beta, X = X)
                end
            end
        end

        @testset "p = 1 unbalanced" begin
            rng = MersenneTwister(7)
            unit = [1, 1, 2, 3, 3, 3]
            Y = randn(rng, 1, length(unit))
            for Sigma_B in (fill(0.8, 1, 1),)
                _assert_loglik_matches_dense(Y, unit, Sigma_B, 0.4; intercepts = [0.3])
            end
        end

        @testset "string labels and within-unit order" begin
            rng = MersenneTwister(9)
            p, m, G = 2, 3, 4
            unit = repeat(1:G, inner = m)
            labels = repeat(["u$g" for g in 1:G], inner = m)
            Sigma_B = [1.2 0.3; 0.3 0.7]
            sigma = 0.5
            intercepts = [0.2, -0.4]
            Y = randn(rng, p, length(unit))
            ll_int = unit_tier_gaussian_loglik(Y, unit, Sigma_B, sigma; intercepts = intercepts)
            ll_lab = unit_tier_gaussian_loglik(Y, labels, Sigma_B, sigma; intercepts = intercepts)
            @test abs(ll_int - ll_lab) < 1e-11
            perm = vcat((m * (g - 1) .+ [2, 3, 1] for g in 1:G)...)
            ll_perm = unit_tier_gaussian_loglik(Y[:, perm], unit, Sigma_B, sigma; intercepts = intercepts)
            @test abs(ll_int - ll_perm) < 1e-11
        end
    end

    @testset "packed gradient matches central differences" begin
        rng = MersenneTwister(11)
        p, n = 2, 12
        unit = repeat(1:4, inner = 3)
        Y = randn(rng, p, n)
        X = randn(rng, n, 1)
        ind_idx, _ = GLLVModels._unit_tier_group_index(unit, n, "test")
        cases = (
            (:dep, X, [0.2, -0.1, 0.3, -0.2, log(0.4), log(0.7), 0.15, log(0.5)]),
            (:indep, nothing, [0.2, -0.1, log(0.4), log(0.6), log(0.8)]),
        )
        for (kind, XX, θ) in cases
            nll = z -> GLLVModels._unit_tier_packed_nll(z, Y, ind_idx, kind, XX)
            g_ad = ForwardDiff.gradient(nll, θ)
            h = 1e-6
            g_fd = similar(θ)
            for i in eachindex(θ)
                θp = copy(θ); θp[i] += h
                θm = copy(θ); θm[i] -= h
                g_fd[i] = (nll(θp) - nll(θm)) / (2h)
            end
            @test maximum(abs.(g_ad .- g_fd)) ≤ 1e-6
        end
    end

    @testset "input validation" begin
        Y = randn(MersenneTwister(3), 3, 6)
        unit = [1, 1, 1, 2, 2, 2]
        @test_throws ArgumentError fit_dep_gllvm(Y, 1:5)
        @test_throws ArgumentError fit_indep_gllvm(Y, 1:5)
        @test_throws ArgumentError fit_dep_gllvm(Y, fill(1, 6))
        @test_throws ArgumentError fit_indep_gllvm(randn(2, 4), 1:4)
        Ynan = copy(Y); Ynan[1, 2] = NaN
        @test_throws ArgumentError fit_dep_gllvm(Ynan, unit)
        Yinf = copy(Y); Yinf[2, 3] = Inf
        @test_throws ArgumentError fit_indep_gllvm(Yinf, unit)
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[1, 1] = missing
        @test_throws ArgumentError fit_dep_gllvm(Ym, unit)
        @test_throws ArgumentError fit_dep_gllvm(Y, unit; X = ones(6, 1))
        @test_throws ArgumentError fit_indep_gllvm(Y, unit; X = randn(5, 1))
        Xnan = randn(6, 1); Xnan[2] = NaN
        @test_throws ArgumentError fit_indep_gllvm(Y, unit; X = Xnan)
        @test_throws ArgumentError fit_dep_gllvm(Y, unit; family = Poisson())
        @test_throws ArgumentError fit_indep_gllvm(Y, unit; family = Poisson())
        @test_throws ArgumentError unit_tier_gaussian_loglik(Y, unit, Matrix(I, 3, 3), 0.0;
                                                            intercepts = zeros(3))
        @test_throws ArgumentError unit_tier_gaussian_loglik(Y, 1:4, Matrix(I, 3, 3), 0.4;
                                                            intercepts = zeros(3))
    end

    @testset "parameter recovery" begin
        function check_recovery(kind, with_x)
            # StableRNG gives the same data on every Julia version. With 160 units the
            # sampling SD of an intercept (about 0.09) was too large for the limits below.
            rng = StableRNG(kind === :dep ? (with_x ? 21 : 22) : (with_x ? 23 : 24))
            p = 3
            n_units, m = 1600, 5
            unit = repeat(1:n_units, inner = m)
            n = length(unit)
            intercepts = [0.4, -0.25, 0.15]
            if kind === :dep
                L = [1.0 0.0 0.0; 0.45 0.85 0.0; -0.25 0.30 0.75]
                Sigma_B = L * L'
            else
                Sigma_B = Matrix(Diagonal([0.9, 1.2, 0.55]))
            end
            sigma = 0.65
            X = with_x ? randn(rng, n, 2) : nothing
            beta = with_x ? [0.35 -0.25; 0.15 0.45; -0.55 0.2] : zeros(p, 0)
            Y = _sim_unit_tier(rng, intercepts, beta, X, Sigma_B, sigma, unit)
            fit = kind === :dep ? fit_dep_gllvm(Y, unit; X = X) :
                                  fit_indep_gllvm(Y, unit; X = X)
            @test fit isa UnitTierGaussianFit
            @test fit.kind === kind
            @test fit.converged
            @test fit.gradient_norm <= 1e-6
            @test fit.n_units == n_units
            @test fit.n_obs == n
            @test nobs(fit) == p * n
            @test dof(fit) == (kind === :dep ? p + p * size(beta, 2) + 1 + p * (p + 1) ÷ 2 :
                                               p + p * size(beta, 2) + 1 + p)
            @test length(coef(fit)) == dof(fit)
            @test length(stderror(fit)) == dof(fit)
            @test length(fit.parameter_names) == dof(fit)
            @test all(isfinite, stderror(fit))
            @test all(stderror(fit) .> 0)
            @test fit.hessian_positive_definite
            V = vcov(fit)
            @test V ≈ V'
            @test sqrt.(diag(V)) ≈ stderror(fit) atol = 1e-10
            ci = confint(fit)
            @test size(ci) == (dof(fit), 2)
            @test all(ci[:, 1] .< coef(fit) .< ci[:, 2])
            @test fit.aic ≈ 2 * dof(fit) - 2 * fit.loglik
            @test fit.bic ≈ dof(fit) * log(nobs(fit)) - 2 * fit.loglik
            @test aic(fit) == fit.aic
            @test bic(fit) == fit.bic
            @test loglikelihood(fit) == fit.loglik
            ll_ref = unit_tier_gaussian_loglik(Y, unit, fit.Sigma_B, fit.sigma_eps;
                                               intercepts = fit.intercepts,
                                               beta = size(fit.beta, 2) == 0 ? nothing : fit.beta,
                                               X = X)
            @test abs(ll_ref - fit.loglik) < 1e-8
            @test maximum(abs.(fit.intercepts .- intercepts)) <= 0.16
            @test fit.sigma_eps ≈ sigma atol = 0.06
            @test fit.Sigma_B ≈ fit.Sigma_B'
            if kind === :indep
                @test all(fit.Sigma_B[i, j] == 0.0 for i in 1:p, j in 1:p if i != j)
                @test diag(fit.Sigma_B) ≈ diag(Sigma_B) atol = 0.2
            else
                @test fit.Sigma_B ≈ Sigma_B atol = 0.22
                @test abs(fit.Sigma_B[1, 2]) > 0.15
            end
            if with_x
                @test maximum(abs.(fit.beta .- beta)) <= 0.12
            else
                @test size(fit.beta) == (p, 0)
            end
            return fit
        end
        check_recovery(:dep, false)
        check_recovery(:dep, true)
        check_recovery(:indep, false)
        check_recovery(:indep, true)
    end
end
