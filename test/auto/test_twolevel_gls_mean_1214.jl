using GLLVModels, Test, Random, LinearAlgebra, ForwardDiff, StableRNGs

# Unequal group sizes (lane f8-16-1214, 14 Dec 2026). The per-trait mean μ is a
# free parameter of the model. Its maximum likelihood value is the GLS mean
# (Σ_i n_i M_i⁻¹)⁻¹ Σ_i n_i M_i⁻¹ m_i, M_i = Σ_W + n_i Σ_B, which equals the
# plain mean of all observations only when every individual has the same number
# of observations. The fitter used to subtract the plain mean once and hold
# μ = 0, so on unbalanced data it returned a point below the maximum
# (0.41 log-likelihood units here) with shifted variance components, and
# disagreed with gllvmTMB, which estimates the trait means jointly.
@testset "two-level fit profiles the trait means (unequal group sizes)" begin
    rng = StableRNG(20261214)
    p = 3
    sizes = vcat(fill(1, 30), fill(2, 10), fill(12, 6))
    ind = reduce(vcat, [fill(i, s) for (i, s) in enumerate(sizes)])
    ntot = length(ind)
    lb = [1.2, 0.9, -0.7]; lw = [0.5, -0.4, 0.3]
    Y = zeros(p, ntot)
    for i in eachindex(sizes)
        b = lb .* randn(rng) .+ sqrt(0.3) .* randn(rng, p)
        for j in findall(==(i), ind)
            Y[:, j] = [2.0, -1.0, 0.5] .+ b .+ lw .* randn(rng) .+ sqrt(0.2) .* randn(rng, p)
        end
    end
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test fit.converged

    # Dense oracle: the stacked N(1 ⊗ μ, Σ) log-density with Σ built block by
    # block from the fitted Σ_B, Σ_W, maximised over μ in closed form.
    function dense_profile_loglik(Y, ind, ΣB, ΣW)
        p, ntot = size(Y)
        V = zeros(p * ntot, p * ntot)
        for a in 1:ntot, b in 1:ntot
            ind[a] == ind[b] || continue
            blk = a == b ? ΣB .+ ΣW : ΣB
            V[((a - 1) * p + 1):(a * p), ((b - 1) * p + 1):(b * p)] .= blk
        end
        X = repeat(Matrix{Float64}(I, p, p), ntot)
        C = cholesky(Symmetric(V))
        μ = (X' * (C \ X)) \ (X' * (C \ vec(Y)))
        r = vec(Y) .- X * μ
        return -0.5 * (p * ntot * log(2π) + logdet(C) + dot(r, C \ r)), μ
    end
    ll_dense, μ_gls = dense_profile_loglik(Y, ind, fit.Σ_B, fit.Σ_W)
    @test isapprox(fit.loglik, ll_dense; atol = 1e-8)
    # The GLS mean is not the plain mean here (the test would be vacuous otherwise).
    ybar = vec(sum(Y, dims = 2)) ./ ntot
    @test maximum(abs, μ_gls .- ybar) > 1e-2

    # The reported point is a stationary point of the joint likelihood in
    # (μ, covariance parameters): no further gain from freeing μ.
    θ̂ = GLLVModels._twolevel_theta_at_mle(fit)
    joint_nll = par -> begin
        Λ_B, σ²_B, Λ_W, σ²_W = GLLVModels._twolevel_unpack(par[(p + 1):end], p, 1, 1)
        -twolevel_marginal_loglik(Y .- par[1:p], ind, Λ_B, σ²_B, Λ_W, σ²_W)
    end
    @test isapprox(-joint_nll(vcat(μ_gls, θ̂)), fit.loglik; atol = 1e-8)
    @test norm(ForwardDiff.gradient(joint_nll, vcat(μ_gls, θ̂)), Inf) < 1e-4

    # gllvmTMB 0.9.0 on the same data (value ~ 0 + trait + latent + unique at
    # unit and unit_obs, d = 1 per tier; R 4.6.1 on Totoro, pdHess TRUE, logLik and diag ratios printed to 8 decimals).
    @test isapprox(fit.loglik, -419.17465873; atol = 1e-5)
    @test isapprox(repeatability(fit), [0.80304607, 0.69226138, 0.71630684]; rtol = 1e-4)

    # center = false still means "y is already centred": μ is held at 0.
    Yc = Y .- ybar
    fit0 = fit_twolevel_gaussian(Yc, ind; K_B = 1, K_W = 1, center = false)
    θ0 = GLLVModels._twolevel_theta_at_mle(fit0)
    Λ_B, σ²_B, Λ_W, σ²_W = GLLVModels._twolevel_unpack(θ0, p, 1, 1)
    @test isapprox(fit0.loglik, twolevel_marginal_loglik(Yc, ind, Λ_B, σ²_B, Λ_W, σ²_W); atol = 1e-8)
    @test fit0.loglik < fit.loglik - 1e-3

    # Equal group sizes: the GLS mean is the plain mean, so profiling changes nothing.
    indb = repeat(1:12, inner = 4)
    Yb = Y[:, 1:48] .- vec(sum(Y[:, 1:48], dims = 2)) ./ 48
    idxb = [findall(==(g), indb) for g in 1:12]
    plain = GLLVModels._twolevel_loglik(Yb, idxb, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W)
    prof = GLLVModels._twolevel_loglik(Yb, idxb, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W;
                                       profile_mean = true)
    @test isapprox(plain, prof; atol = 1e-9)

    # The Wald interval is built on the same profiled objective: its Hessian is
    # taken at a stationary point, so the interval exists and brackets R_t.
    ci = repeatability_wald_ci(fit, Y, ind)
    @test all(r -> r.method === :transformed_wald, ci)
    @test all(r -> r.lower < r.estimate < r.upper, ci)
end
