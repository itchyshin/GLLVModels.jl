# refs #935: grouped Wald adapters for NB1 / Beta / Gamma / BetaBinomial / Tweedie
# now carry an exact gradient of nll, so the Wald Hessian is the O(m) gradient
# difference instead of the O(m²) `_fd_hessian`. NB2 covariate adapters already
# carried that gradient (#552); this file also checks the NB2 covariate gradient
# still matches a finite difference of its objective.
using Test, GLLVModels, Random, Distributions, LinearAlgebra, ForwardDiff

const _I935 = GLLVModels

function _i935_nb_data(rng, p, n, K; r = 2.5)
    Λ = 0.45 .* randn(rng, p, K)
    β = 0.7 .+ 0.25 .* randn(rng, p)
    Z = randn(rng, K, n)
    Y = [rand(rng, NegativeBinomial(r, r / (r + exp(β[t] + dot(Λ[t, :], Z[:, s])))))
         for t in 1:p, s in 1:n]
    W = randn(rng, n)
    X = zeros(p, n, 1)
    @inbounds for t in 1:p, s in 1:n
        X[t, s, 1] = W[s]
    end
    return Y, X
end

function _i935_check_adapter(ad; hess_rtol = 1e-4, se_rtol = 1e-3)
    @test ad.grad !== nothing
    g = ad.grad(ad.θ)
    @test g !== nothing
    @test all(isfinite, g)
    Hg = _I935._grad_fd_hessian(ad.grad, ad.θ)
    Hf = _I935._fd_hessian(ad.nll, ad.θ)
    @test Hg !== nothing
    @test maximum(abs.(Hg .- Hf)) <= hess_rtol * max(maximum(abs.(Hf)), 1.0)
    sel = collect(eachindex(ad.θ))
    ref = _I935._family_wald(ad, sel, 0.95; hessian = Hf)
    boom = _I935._FamilyCI(ad.θ, θ -> error("nll called"), ad.names, ad.kinds,
                           ad.simulate, ad.refit, ad.boundary, ad.grad)
    got = _I935._family_wald(boom, sel, 0.95)
    ok = isfinite.(ref.se)
    @test ok == isfinite.(got.se)
    @test any(ok)
    @test isapprox(got.se[ok], ref.se[ok]; rtol = se_rtol)
    return Hg, Hf
end

@testset "refs #935 NB1 grouped Wald Hessian from exact gradient" begin
    rng = MersenneTwister(9351)
    p, n, K = 4, 36, 1
    Y, X = _i935_nb_data(rng, p, n, K)
    Yf = Float64.(Y)
    grp = collect(1:p)
    fit = fit_nb1_gllvm_grouped(Y; K = K, group = grp)
    ad = _I935._family_ci(fit, Yf)
    _i935_check_adapter(ad)
    fitx = fit_nb1_gllvm_grouped_cov(Y; X = X, K = K, group = grp)
    adx = _I935._family_ci(fitx, Yf; X = X)
    _i935_check_adapter(adx)
end

@testset "refs #935 Beta grouped Wald Hessian from exact gradient" begin
    rng = MersenneTwister(9352)
    p, n, K = 4, 60, 1
    Y = clamp.(0.25 .+ 0.4 .* rand(rng, p, n), 0.05, 0.95)
    W = randn(rng, n)
    X = zeros(p, n, 1)
    @inbounds for t in 1:p, s in 1:n
        X[t, s, 1] = W[s]
    end
    grp = collect(1:p)
    fit = fit_beta_gllvm_grouped(Y; K = K, group = grp)
    ad = _I935._family_ci(fit, Y)
    _i935_check_adapter(ad)
    fitx = fit_beta_gllvm_grouped_cov(Y; X = X, K = K, group = grp)
    adx = _I935._family_ci(fitx, Y; X = X)
    _i935_check_adapter(adx)
end

@testset "refs #935 Gamma grouped Wald Hessian from exact gradient" begin
    rng = MersenneTwister(9353)
    p, n, K = 4, 48, 1
    Y = [rand(rng, Gamma(2.0, 0.7)) for _ in 1:p, _ in 1:n]
    W = randn(rng, n)
    X = zeros(p, n, 1)
    @inbounds for t in 1:p, s in 1:n
        X[t, s, 1] = W[s]
    end
    grp = collect(1:p)
    fit = fit_gamma_gllvm_grouped(Y; K = K, group = grp)
    ad = _I935._family_ci(fit, Y)
    _i935_check_adapter(ad)
    fitx = fit_gamma_gllvm_grouped_cov(Y; X = X, K = K, group = grp)
    adx = _I935._family_ci(fitx, Y; X = X)
    _i935_check_adapter(adx)
end

@testset "refs #935 BetaBinomial grouped Wald Hessian from exact gradient" begin
    rng = MersenneTwister(9354)
    p, n, K = 4, 60, 1
    N = fill(20, p, n)
    φtrue = 6.0
    Y = Matrix{Int}(undef, p, n)
    @inbounds for t in 1:p, s in 1:n
        μ = 0.45
        pr = clamp(rand(rng, Beta(μ * φtrue, (1 - μ) * φtrue)), 1e-6, 1 - 1e-6)
        Y[t, s] = rand(rng, Binomial(N[t, s], pr))
    end
    W = randn(rng, n)
    X = zeros(p, n, 1)
    @inbounds for t in 1:p, s in 1:n
        X[t, s, 1] = W[s]
    end
    grp = collect(1:p)
    Yf = Float64.(Y)
    fit = fit_beta_binomial_gllvm_grouped(Y; K = K, N = N, group = grp)
    ad = _I935._family_ci(fit, Yf; N = N)
    _i935_check_adapter(ad)
    fitx = fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = K, N = N, group = grp)
    adx = _I935._family_ci(fitx, Yf; X = X, N = N)
    _i935_check_adapter(adx)
end

@testset "refs #935 BetaBinomial gradient keeps negative observed weights (#1209)" begin
    # Counts far from their fitted mean: the log-likelihood curves upwards in some cells,
    # so a floored weight would differentiate a different function from the objective.
    p, n = 3, 12
    N = fill(20, p, n)
    Y = [isodd(t * s + s ÷ 3) ? 20 : 0 for t in 1:p, s in 1:n]
    Λ = reshape([0.9, 0.7, -0.5], p, 1); β = [0.1, -0.2, 0.3]; φ = [6.0, 9.0, 4.0]
    @test first(_I935._bb_negative_weight_cells(Y, N, Λ, β, φ)) > 0
    θ = vcat(β, _I935.pack_lambda(Λ), log.(φ))
    nll(θv) = -_I935.betabinomial_grouped_marginal_loglik_laplace(Y, N,
        _I935.unpack_lambda(θv[4:6], p, 1), θv[1:3], exp.(θv[7:9]); link = LogitLink())
    g = _I935._bb_grouped_cov_negll_grad(Y, N, zeros(p, n, 0), θ, p, 0, 1, 3, 3, collect(1:p),
                                         LogitLink(), nothing, 100, 1e-9)
    @test g !== nothing
    h = 1e-5
    fd = [(nll(θ .+ h .* (1:9 .== i)) - nll(θ .- h .* (1:9 .== i))) / 2h for i in 1:9]
    # `g` is the gradient of the negative log-likelihood, as `nll` is.
    @test isapprox(g, fd; rtol = 1e-5)
end

@testset "refs #935 Tweedie grouped Wald Hessian from exact gradient" begin
    rng = MersenneTwister(9355)
    p, n, K = 4, 48, 1
    Y = [rand(rng) < 0.25 ? 0.0 : rand(rng, Gamma(2.0, 0.8)) for _ in 1:p, _ in 1:n]
    grp = collect(1:p)
    fit = fit_tweedie_gllvm_grouped(Y; K = K, group = grp, power = 1.5)
    ad = _I935._family_ci(fit, Y)
    _i935_check_adapter(ad)
end

@testset "refs #935 NB2 covariate gradient matches finite differences" begin
    rng = MersenneTwister(9356)
    p, n, K = 4, 48, 1
    Y, X = _i935_nb_data(rng, p, n, K)
    Yf = Float64.(Y)
    fit = fit_nb_gllvm_grouped_cov(Y; X = X, K = K, group = collect(1:p), starts = :default)
    ad = _I935._family_ci(fit, Yf; X = X)
    @test ad.grad !== nothing
    g = ad.grad(ad.θ)
    @test g !== nothing
    h = 1e-6
    fd = similar(ad.θ)
    @inbounds for i in eachindex(ad.θ)
        θp = copy(ad.θ); θm = copy(ad.θ)
        θp[i] += h; θm[i] -= h
        fd[i] = (ad.nll(θp) - ad.nll(θm)) / (2h)
    end
    @test maximum(abs.(g .- fd)) <= 1e-4 * max(maximum(abs.(fd)), 1.0)
    _i935_check_adapter(ad)
    # Fitted log-likelihood stays finite and the Wald route uses the gradient.
    @test isfinite(fit.loglik)
    ci = confint(fit, Yf; method = :wald, X = X)
    @test any(isfinite, ci.se)
end

@testset "refs #935 Dual-friendly markers keep Float64 public constructors" begin
    @test _I935.NB1(1.5).φ === 1.5
    @test _I935.TweedieED(1.2, 1.5).φ === 1.2
    @test _I935.BetaBinom(8.0).φ === 8.0
    φ = ForwardDiff.Dual{:i935}(1.5, 1.0)
    @test _I935.NB1(φ).φ isa ForwardDiff.Dual
    @test _I935.TweedieED(φ, 1.5).φ isa ForwardDiff.Dual
    y = 2.0
    @test isfinite(_I935.tweedie_logpdf(y, 1.3, φ, 1.5))
end

@testset "refs #935 dispersion markers still store Float64" begin
    for φ in (2, 2//1, 2.0f0, big"2.0", 2.0)
        @test _I935.NB1(φ).φ === 2.0
        @test _I935.BetaBinom(φ).φ === 2.0
    end
end
