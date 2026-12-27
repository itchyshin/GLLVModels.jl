using Random, Distributions, Statistics, Test
using GLLVModels

@testset "issue #1473 OrderedBeta post-fit" begin
    Random.seed!(1473)
    Y = clamp.(rand(Beta(2, 2), 3, 40), 0.01, 0.99)
    fit = fit_ordered_beta_gllvm(Y; K = 1, iterations = 120)
    @test fit.converged
    @test GLLVModels.fitted(fit, Y) ≈ predict(fit, Y; type = :response)
    @test size(GLLVModels.residuals(fit, Y)) == size(Y)
    Ysim = simulate(fit, 40)
    @test size(Ysim) == (3, 40)
    @test all(0 .<= Ysim .<= 1)

    # OrderedBetaFit joined AnyGllvmFit: the information criteria must not become
    # ambiguous, and the latent-score extractor must reach the fit's own getLV.
    @test GLLVModels.StatsAPI.loglikelihood(fit) == fit.loglik
    k = 3 + 3 + 3                       # β, Λ, and c0, c1, φ
    @test GLLVModels.StatsAPI.dof(fit) == k
    @test GLLVModels.StatsAPI.nobs(fit, Y) == 120
    @test GLLVModels.StatsAPI.aic(fit) ≈ 2k - 2 * fit.loglik
    @test GLLVModels.StatsAPI.bic(fit, 40) ≈ k * log(40) - 2 * fit.loglik
    @test GLLVModels.StatsAPI.bic(fit, Y) ≈ k * log(120) - 2 * fit.loglik
    @test extract_latent_scores(fit, Y) ≈ getLV(fit, Y; rotate = false)
end

# Ordered-beta law (ordered_beta_logp): p0 = σ(c0−η), p1 = σ(η−c1),
# p_mid = σ(η−c0)−σ(η−c1), interior Beta(μφ, (1−μ)φ) with μ = σ(η).
# E[Y] = p_mid·μ + p1, E[Y²] = p_mid·(μ² + μ(1−μ)/(1+φ)) + p1.
function _ob1473_mixture_moments(η, c0, c1, φ)
    ηc = GLLVModels._clamp_eta(η)
    μ = clamp(GLLVModels._ob_logistic(ηc), GLLVModels._OB_MU_LO, GLLVModels._OB_MU_HI)
    p1 = GLLVModels._ob_logistic(ηc - c1)
    loga = GLLVModels._ob_logsigmoid(ηc - c0)
    logb = GLLVModels._ob_logsigmoid(ηc - c1)
    p_mid = exp(loga + GLLVModels._ob_log1mexp(logb - loga))
    ey = p_mid * μ + p1
    ey2 = p_mid * (μ^2 + μ * (1 - μ) / (1 + φ)) + p1
    return ey, max(ey2 - ey^2, 0.0)
end

@testset "OrderedBeta Pearson residuals use mixture moments" begin
    β = [0.2, -0.4]
    Λ = reshape([0.7, -0.5], :, 1)
    c0, c1, φ = -0.7, 1.1, 6.0
    fit = OrderedBetaFit(β, Λ, c0, c1, φ, -1.0, true, 1)
    Y = [0.0 0.35 1.0 0.2; 1.0 0.15 0.0 0.8]

    η = predict(fit, Y; type = :link)
    μ = predict(fit, Y; type = :mean)
    # Public predict/fitted stay the interior Beta mean.
    @test GLLVModels.fitted(fit, Y) ≈ predict(fit, Y; type = :response)
    @test predict(fit, Y; type = :response) ≈ μ
    @test μ ≈ GLLVModels._ob_logistic.(GLLVModels._clamp_eta.(η))

    ey = similar(μ)
    scale = similar(μ)
    for i in eachindex(μ)
        e, v = _ob1473_mixture_moments(η[i], c0, c1, φ)
        ey[i] = e
        scale[i] = sqrt(max(v, 1e-12))
    end
    R = GLLVModels.residuals(fit, Y; type = :pearson)
    interior_bernoulli = (Y .- μ) ./ sqrt.(max.(μ .* (1 .- μ), 1e-12))
    @test maximum(abs, R .- interior_bernoulli) > 0.2
    @test R ≈ (Y .- ey) ./ scale

    # Λ = 0 keeps η = β, so simulate's marginal moments are the mixture moments.
    fit0 = OrderedBetaFit(β, zeros(2, 1), c0, c1, φ, -1.0, true, 1)
    n = 50_000
    Random.seed!(147301)
    Ys = simulate(fit0, n)
    for t in 1:2
        e, v = _ob1473_mixture_moments(β[t], c0, c1, φ)
        row = Ys[t, :]
        @test abs(mean(row) - e) < 4 * sqrt(v / n)
        ey2 = e^2 + v
        @test abs(mean(row .^ 2) - ey2) < 4 * sqrt(ey2 / n)
    end
    Rs = GLLVModels.residuals(fit0, Ys)
    @test abs(mean(Rs)) < 4 / sqrt(length(Rs))
end