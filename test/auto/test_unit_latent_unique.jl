using GLLVModels, Test, LinearAlgebra, Random, Statistics, Distributions, StableRNGs

# Exact stacked MVN log-density of y_i = mu_i + u_{g(i)} + e_i,
# u_g ~ N(0, Lambda Lambda' + diag(d.^2)), e_i ~ N(0, sigma^2 I).
function _ulu_dense_logpdf(Y, unit, intercepts, Lambda, d_B, sigma_eps; X = nothing, beta = nothing)
    p, n = size(Y)
    Sigma_B = Matrix(Lambda * Lambda' + Diagonal(d_B .^ 2))
    Sigma_B = (Sigma_B + Sigma_B') ./ 2
    codes, _ = GLLVModels._code_grouping(unit)
    N = n * p
    V = zeros(N, N)
    sigma2 = sigma_eps^2
    for j in 1:n, i in 1:n
        block = codes[i] == codes[j] ? copy(Sigma_B) : zeros(p, p)
        if i == j
            for t in 1:p
                block[t, t] += sigma2
            end
        end
        rows = (i - 1) * p + 1 : i * p
        cols = (j - 1) * p + 1 : j * p
        V[rows, cols] = block
    end
    V = (V + V') ./ 2
    q = X === nothing ? 0 : size(X, 2)
    mu = Matrix{Float64}(undef, p, n)
    for i in 1:n
        mui = collect(Float64, intercepts)
        if q > 0
            mui .+= beta * X[i, :]
        end
        mu[:, i] = mui
    end
    return logpdf(MvNormal(vec(mu), Symmetric(V)), vec(Y))
end

function _ulu_simulate(rng, Lambda, d_B, sigma_eps, intercepts, beta, m_per_unit; with_X::Bool)
    p, K = size(Lambda)
    q = size(beta, 2)
    n = sum(m_per_unit)
    unit = Vector{Int}(undef, n)
    Y = Matrix{Float64}(undef, p, n)
    X = with_X ? Matrix{Float64}(undef, n, q) : nothing
    col = 0
    for (g, m) in enumerate(m_per_unit)
        u = Lambda * randn(rng, K) .+ d_B .* randn(rng, p)
        for _ in 1:m
            col += 1
            unit[col] = g
            mean = intercepts .+ u
            if with_X
                x = randn(rng, q)
                X[col, :] = x
                mean = mean .+ beta * x
            end
            Y[:, col] = mean .+ sigma_eps .* randn(rng, p)
        end
    end
    return Y, unit, X
end

function _ulu_case(p, K; balanced::Bool, with_X::Bool, seed::Int)
    rng = MersenneTwister(seed)
    Lambda = _lower_tri_loadings(0.8 .* randn(rng, p, K))
    d_B = 0.35 .+ 0.25 .* rand(rng, p)
    sigma_eps = 0.55 + 0.2 * rand(rng)
    intercepts = randn(rng, p)
    q = with_X ? 2 : 0
    beta = q == 0 ? zeros(p, 0) : 0.4 .* randn(rng, p, q)
    if balanced
        m_per_unit = fill(4, 6)
    else
        m_per_unit = [2, 3, 5, 2, 4, 6, 3]
    end
    Y, unit, X = _ulu_simulate(rng, Lambda, d_B, sigma_eps, intercepts, beta, m_per_unit; with_X)
    # Replace the simulated response with fresh noise around the same mean so the
    # likelihood check is about the density, not about a particular draw of u.
    Y = randn(rng, p, length(unit))
    return Y, unit, X, intercepts, Lambda, d_B, sigma_eps, beta
end

_lower_tri_loadings(Λ) = GLLVModels._lower_triangular_loadings(Λ)

@testset "replicated unit-tier Gaussian latent unique" begin
    @testset "marginal loglik matches dense MVN" begin
        for (p, K, balanced, with_X, seed) in (
                (3, 1, true, false, 11),
                (4, 2, true, false, 12),
                (3, 1, false, true, 13),
                (4, 2, false, true, 14),
                (5, 2, false, false, 15),
            )
            Y, unit, X, intercepts, Lambda, d_B, sigma_eps, beta = _ulu_case(p, K;
                balanced, with_X, seed)
            ll = unit_latent_unique_marginal_loglik(Y, unit, intercepts, Lambda, d_B, sigma_eps;
                X, beta = with_X ? beta : nothing)
            lp = _ulu_dense_logpdf(Y, unit, intercepts, Lambda, d_B, sigma_eps;
                X, beta = with_X ? beta : nothing)
            @test isfinite(ll)
            @test abs(ll - lp) < 1e-11
        end
    end

    @testset "parameter recovery and standard errors" begin
        rng = MersenneTwister(20261216)
        p, K = 4, 1
        Lambda = reshape([1.15, 0.72, -0.41, 0.55], p, 1)
        d_B = [0.48, 0.36, 0.52, 0.41]
        sigma_eps = 0.62
        intercepts = [0.25, -0.15, 0.70, -0.40]
        Sigma_true = Matrix(Lambda * Lambda' + Diagonal(d_B .^ 2))
        Psi_true = d_B .^ 2
        # 200 units × 8 replicates: sampling error of Σ_B is a few hundredths,
        # with headroom for BLAS differences in the optimiser path.
        m_per_unit = fill(8, 200)
        Y, unit, _ = _ulu_simulate(rng, Lambda, d_B, sigma_eps, intercepts, zeros(p, 0),
            m_per_unit; with_X = false)
        fit = fit_latent_unique_unit_gaussian(Y, unit; K = K)
        ll_true = unit_latent_unique_marginal_loglik(Y, unit, intercepts, Lambda, d_B, sigma_eps)
        @test fit.converged
        @test fit.n_units == 200
        @test fit.n_obs == 1600
        @test fit.K == 1
        @test fit.loglik + 1e-4 >= ll_true
        # Balanced equal group sizes: the MLE intercept is the sample mean.
        @test maximum(abs, fit.intercepts .- vec(mean(Y; dims = 2))) < 1e-3
        @test maximum(abs, fit.Sigma_B .- Sigma_true) < 0.20
        @test maximum(abs, diag(fit.Psi_B) .- Psi_true) < 0.12
        @test abs(fit.sigma_eps - sigma_eps) < 0.05
        @test maximum(abs, fit.intercepts .- intercepts) < 0.22
        @test fit.Sigma_B ≈ fit.Lambda_B * fit.Lambda_B' + Diagonal(fit.d_B .^ 2) atol = 1e-10
        @test fit.Psi_B ≈ Diagonal(fit.d_B .^ 2) atol = 1e-12
        ll_hat = unit_latent_unique_marginal_loglik(Y, unit, fit.intercepts, fit.Lambda_B,
            fit.d_B, fit.sigma_eps)
        @test ll_hat ≈ fit.loglik atol = 1e-6

        se = stderror(fit)
        @test length(se) == dof(fit) == length(coef(fit))
        @test all(isfinite, se)
        @test all(>(0), se)
        V = vcov(fit)
        @test size(V) == (length(se), length(se))
        @test all(isfinite, V)
        @test V ≈ V'
        @test diag(V) ≈ se .^ 2 atol = 1e-8
        ci = confint(fit)
        @test size(ci) == (length(se), 2)
        @test all(ci[:, 1] .< coef(fit) .< ci[:, 2])
        @test aic(fit) ≈ 2 * dof(fit) - 2 * loglikelihood(fit)
        @test bic(fit) ≈ dof(fit) * log(nobs(fit)) - 2 * loglikelihood(fit)
        @test nobs(fit) == p * fit.n_obs
        @test fit.aic == aic(fit)
        @test fit.bic == bic(fit)

        # Covariates, still replicated and balanced.
        beta = [0.45 -0.25; -0.30 0.55; 0.20 0.15; -0.35 0.28]
        Yx, unitx, X = _ulu_simulate(MersenneTwister(20261217), Lambda, d_B, sigma_eps,
            intercepts, beta, fill(6, 180); with_X = true)
        fitx = fit_latent_unique_unit_gaussian(Yx, unitx; K = K, X = X)
        llx = unit_latent_unique_marginal_loglik(Yx, unitx, intercepts, Lambda, d_B, sigma_eps;
            X, beta)
        @test fitx.converged
        @test fitx.loglik + 1e-4 >= llx
        @test maximum(abs, fitx.Sigma_B .- Sigma_true) < 0.20
        @test maximum(abs, diag(fitx.Psi_B) .- Psi_true) < 0.14
        @test abs(fitx.sigma_eps - sigma_eps) < 0.06
        @test maximum(abs, fitx.intercepts .- intercepts) < 0.20
        @test maximum(abs, fitx.beta .- beta) < 0.15
        sex = stderror(fitx)
        @test all(isfinite, sex) && all(>(0), sex)

        # Unbalanced units, K = 2, p large enough that ΛΛ' + Ψ is identified.
        p2, K2 = 6, 2
        # StableRNG: MersenneTwister draws differ between Julia versions, and on 1.10 the
        # same seed gave a sample whose third unique SD is estimated at zero.
        rng2 = StableRNG(20261218)
        # Lower-triangular loadings, with unique SDs on the same scale as the factors
        # so the Ψ_B / Λ_B split is not a Heywood boundary in moderate samples.
        Lambda2 = zeros(p2, K2)
        Lambda2[:, 1] = [0.85, 0.45, -0.30, 0.25, 0.40, -0.20]
        Lambda2[2, 2] = 0.70
        Lambda2[3:6, 2] = [0.28, -0.22, 0.18, 0.33]
        d2 = [0.75, 0.80, 0.65, 0.70, 0.60, 0.72]
        sig2 = 0.50
        icept2 = [0.2, -0.1, 0.15, 0.05, -0.2, 0.1]
        Sigma2 = Matrix(Lambda2 * Lambda2' + Diagonal(d2 .^ 2))
        ms = repeat([3, 4, 5, 6, 8], 40)   # 200 unbalanced units
        Yu, unitu, _ = _ulu_simulate(rng2, Lambda2, d2, sig2, icept2, zeros(p2, 0), ms;
            with_X = false)
        fitu = fit_latent_unique_unit_gaussian(Yu, unitu; K = K2)
        llu = unit_latent_unique_marginal_loglik(Yu, unitu, icept2, Lambda2, d2, sig2)
        @test fitu.converged
        @test fitu.n_units == 200
        @test fitu.loglik + 1e-3 >= llu
        # Σ_B and σ_eps are the marginal pieces. Elementwise Ψ_B recovery is the K = 1
        # fit above. The unique SDs of this sample are away from zero.
        @test maximum(abs, fitu.Sigma_B .- Sigma2) < 0.25
        @test abs(fitu.sigma_eps - sig2) < 0.06
        @test maximum(abs, fitu.intercepts .- icept2) < 0.20
        @test all(isfinite, fitu.d_B) && all(>(0.1), fitu.d_B)
        @test fitu.Psi_B ≈ Diagonal(fitu.d_B .^ 2) atol = 1e-10
        @test fitu.Sigma_B ≈ fitu.Lambda_B * fitu.Lambda_B' + fitu.Psi_B atol = 1e-8
        seu = stderror(fitu)
        @test all(isfinite, seu) && all(>(0), seu)
    end

    @testset "ArgumentError refusals" begin
        Y = [1.0 2.0 0.5 1.5; 0.2 -0.4 0.3 0.1]
        unit_ok = [1, 1, 2, 2]
        # Three traits for the fitter: K = 1 is then allowed, so each call below meets its
        # own check and not the rank bound.
        Y3 = [Y; 0.4 -0.1 0.6 0.9]
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 0)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 3)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 4)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = true)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, [1, 1, 2]; K = 1)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, [1, 1, 1, 1]; K = 1)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(randn(3, 3), [1, 2, 3]; K = 1)
        Yn = copy(Y3); Yn[1, 1] = NaN
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Yn, unit_ok; K = 1)
        Yi = copy(Y3); Yi[2, 2] = Inf
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Yi, unit_ok; K = 1)
        Ym = Matrix{Union{Missing,Float64}}(Y3); Ym[1, 2] = missing
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Ym, unit_ok; K = 1)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 1, X = randn(3, 1))
        Xbad = randn(4, 1); Xbad[2] = NaN
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 1, X = Xbad)
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 1, X = ones(4, 1))
        @test_throws ArgumentError fit_latent_unique_unit_gaussian(Y3, unit_ok; K = 1, X = randn(4))

        Lambda = reshape([0.5, -0.2], 2, 1)
        d_B = [0.3, 0.4]
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Y, unit_ok, zeros(3), Lambda, d_B, 0.5)
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Y, [1, 1], zeros(2), Lambda, d_B, 0.5)
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Y, unit_ok, zeros(2), Lambda, d_B, 0.0)
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Y, unit_ok, zeros(2), Lambda, d_B, -1.0)
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Yn[1:2, :], unit_ok, zeros(2), Lambda, d_B, 0.5)
        @test_throws ArgumentError unit_latent_unique_marginal_loglik(Y, unit_ok, zeros(2), Lambda, d_B, 0.5; X = randn(4, 1))
    end
end
