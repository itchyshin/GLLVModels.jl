# The Laplace kernels in src/families/laplace.jl used the link-blind `_clamp_eta(η)`,
# which caps the linear predictor at ±30 for every link. `fit_poisson_gllvm` accepts
# `link = IdentityLink()`, where the predictor is the mean itself, so every trait with a
# mean above 30 was fitted against a mean capped at 30: wrong logLik, loadings near 0 and
# `converged = true`. The link-aware clamp (#1154) leaves identity-link predictors alone.
using Test, GLLVModels, Random, Statistics, Distributions, LinearAlgebra

@testset "Poisson identity link: means above 30 are not capped (f8-24)" begin
    rng = MersenneTwister(20261214)
    p, n = 4, 1500     # at n = 300 the sampling error of a loading alone can pass 1
    β = [80.0, 60.0, 12.0, 45.0]
    Λ = reshape([3.0, -2.0, 2.5, 1.5], p, 1)
    Y = rand.(rng, Poisson.(max.(β .+ Λ * randn(rng, 1, n), 0.5)))
    link = IdentityLink()

    # With zero loadings the latent integrates out exactly: the marginal is the sum of the
    # independent Poisson log-densities at mean β.
    indep = sum(logpdf(Poisson(β[t]), Y[t, s]) for t in 1:p, s in 1:n)
    @test GLLVModels.poisson_marginal_loglik_laplace(Y, zeros(p, 1), β, link) ≈ indep rtol = 1e-10

    # K = 1 marginal at the generating parameters against direct quadrature over z.
    zs = range(-9, 9; length = 3601); h = step(zs)
    function quad_site(y)
        f = [exp(sum(logpdf(Poisson(max(β[t] + Λ[t, 1] * z, 1e-12)), y[t]) for t in 1:p) -
                 0.5 * z^2 - 0.5 * log(2π)) for z in zs]
        return log(h * (sum(f) - 0.5 * (f[1] + f[end])))
    end
    exact = sum(quad_site(view(Y, :, s)) for s in 1:n)
    lap = GLLVModels.poisson_marginal_loglik_laplace(Y, Λ, β, link)
    @test isfinite(lap)
    @test abs(lap - exact) < 0.01 * n          # Laplace error only, not a capped mean
    @test lap > indep                            # the latent factor explains real covariance

    fit = fit_poisson_gllvm(Y; K = 1, link = link)
    @test fit.converged
    @test fit.loglik >= lap - 1e-3               # at least as good as the generating values
    @test maximum(abs.(fit.β .- vec(mean(Y; dims = 2)))) < 1.0
    @test maximum(abs.(abs.(vec(fit.Λ)) .- abs.(vec(Λ)))) < 0.8
    @test abs(dot(vec(fit.Λ), vec(Λ))) / (norm(fit.Λ) * norm(Λ)) > 0.95

    # Parametric-bootstrap simulator behind confint(fit, Y; method = :bootstrap).
    Yb = GLLVModels._family_ci(fit, Y).simulate(MersenneTwister(5))
    @test maximum(abs.(vec(mean(Yb; dims = 2)) .- fit.β)) < 1.5

    # Log link: unchanged. A predictor above 30 is still capped there.
    Yl = rand.(MersenneTwister(1), Poisson.(fill(3.0, 2, 6)))
    @test GLLVModels.poisson_marginal_loglik_laplace(Yl, zeros(2, 1), [31.0, 1.0], LogLink()) ==
          GLLVModels.poisson_marginal_loglik_laplace(Yl, zeros(2, 1), [30.0, 1.0], LogLink())
end

# The kernels are family-generic, so the same cap hit every family fitted with the identity
# link (Gamma, NB2, NB1, Tweedie, GP-1, the row-effect fitters, `fit_gllvm`).
@testset "identity link, other families: zero-loading closed form above 30 (f8-24)" begin
    rng = MersenneTwister(77)
    p, n = 3, 40
    β = [75.0, 40.0, 9.0]
    Λ0 = zeros(p, 1)
    link = IdentityLink()
    Yg = [rand(rng, Gamma(20.0, β[t] / 20.0)) for t in 1:p, s in 1:n]
    @test GLLVModels.gamma_marginal_loglik_laplace(Yg, Λ0, β, 20.0; link = link) ≈
          sum(logpdf(Gamma(20.0, β[t] / 20.0), Yg[t, s]) for t in 1:p, s in 1:n) rtol = 1e-10
    Yn = [rand(rng, NegativeBinomial(8.0, 8.0 / (8.0 + β[t]))) for t in 1:p, s in 1:n]
    @test GLLVModels.nb_marginal_loglik_laplace(Yn, Λ0, β, 8.0; link = link) ≈
          sum(logpdf(NegativeBinomial(8.0, 8.0 / (8.0 + β[t])), Yn[t, s]) for t in 1:p, s in 1:n) rtol = 1e-10

    # A Gamma fit recovers the loadings instead of returning Λ = 0.
    Λ = reshape([3.0, -2.0, 1.0], p, 1)
    M = max.(β .+ Λ * randn(rng, 1, 250), 0.5)
    Y = [rand(rng, Gamma(20.0, m / 20.0)) for m in M]
    fit = fit_gamma_gllvm(Y; K = 1, link = link)
    @test fit.converged
    @test maximum(abs.(fit.β .- vec(mean(Y; dims = 2)))) < 1.5
    @test norm(fit.Λ) > 1.5
    @test fit.loglik > GLLVModels.gamma_marginal_loglik_laplace(Y, Λ0, vec(mean(Y; dims = 2)), fit.α; link = link)
end
