# refs #1547 — ZiFit post-fit API (predict, confint, aic, simulate, …).
using Test, GLLVModels, Random, Distributions, StableRNGs
using GLLVModels: predict, fitted, confint, aic, simulate, getLV, vcov, nobs

@testset "ZiFit post-fit (#1547)" begin
    Random.seed!(11270401)
    N, p, n = 4, 3, 35
    Y = rand(0:N, p, n)

    fit = fit_zi_gllvm(Y; family = ZiBinomial(), K = 1, trials = N, iterations = 80)
    @test fit isa ZiFit
    @test fit.eigmin_floor == ZI_LAPLACE_EIGMIN_FLOOR

  @test size(predict(fit, Y)) == (p, n)
  @test size(fitted(fit, Y)) == (p, n)
  @test all(isfinite, predict(fit, Y))
  @test isfinite(aic(fit))
  @test nobs(fit, Y) == p * n
  @test size(getLV(fit, Y)) == (n, 1)

  # `Y` is noise, so this fit is not reported as converged and has no Wald interval (#1608).
  @test !fit.converged
  @test_throws "did not converge" confint(fit, Y; method = :wald, parm = "betac[1]")
  # Data with an axis and structural zeros, enough of them for a fit that converges.
  rng = StableRNG(1); p2, n2, N2 = 6, 150, 10
  z = randn(rng, n2)
  lam = [0.8 * (-1)^t * (0.6 + 0.1t) for t in 1:p2]
  Y2 = [rand(rng) < 0.25 ? 0 : sum(rand(rng) < inv(1 + exp(-(0.4 + lam[t] * z[i]))) for _ in 1:N2)
        for t in 1:p2, i in 1:n2]
  fit2 = fit_zi_gllvm(Y2; family = ZiBinomial(), K = 1, trials = N2)
  @test fit2.converged
  ci = confint(fit2, Y2; method = :wald, parm = "betac[1]")
  @test ci.method == :wald
  @test ci.term == ["betac[1]"]
  @test ci.lower[1] < fit2.β[1] < ci.upper[1]

  Ys = simulate(fit, 12; rng = MersenneTwister(47))
  @test size(Ys) == (p, 12)
  @test all(0 .<= Ys .<= N)
end

# Regressions from the #1557 audit: binomial predict size, coef/Wald order, eigmin_floor.
@testset "ZiFit audit regressions (#1557)" begin
    # 1. A one-column Y must not broadcast one site's binomial mean across every
    #    training column of the fitted trials matrix.
    p, n = 2, 4
    trials = [2 5 3 8; 4 6 9 3]
    Y = [1.0 0.0 2.0 1.0; 0.0 2.0 1.0 3.0]
    β = [0.2, -0.4]
    Λ = reshape([0.5, 0.3], p, 1)
    lz = [-1.2, -0.3]
    zi = @. inv(1 + exp(-lz))
    fitb = ZiFit(:zi_binomial, β, Λ, lz, zi, Float64[], trials, 0.0, true, 1, 1.0,
                 ZI_LAPLACE_EIGMIN_FLOOR)
    @test size(predict(fitb, Y; type = :mean)) == (p, n)
    @test size(predict(fitb, Y; type = :response)) == (p, n)
    Y1 = Y[:, 1:1]
    @test size(predict(fitb, Y1; type = :zeroinfl)) == (p, 1)
    # The latent mode uses the stored trials too, so everything built on it refuses a Y
    # that is not the training size (Y[:, 4:4] would be read against site 1's trials).
    for Yk in (Y1, Y[:, 4:4])
        @test_throws DimensionMismatch predict(fitb, Yk; type = :link)
        @test_throws DimensionMismatch getLV(fitb, Yk)
        @test_throws DimensionMismatch extract_latent_scores(fitb, Yk)
        @test_throws DimensionMismatch residuals(fitb, Yk)
    end
    @test_throws DimensionMismatch predict(fitb, Y1; type = :mean)
    @test_throws DimensionMismatch predict(fitb, Y1; type = :response)
    # A trials matrix that really is one column still predicts one column.
    fit1 = ZiFit(:zi_binomial, β, Λ, lz, zi, Float64[], trials[:, 1:1], 0.0, true, 1, 1.0,
                 ZI_LAPLACE_EIGMIN_FLOOR)
    μ1 = predict(fit1, Y1; type = :mean)
    @test size(μ1) == (p, 1)
    @test all(isfinite, μ1)
    # Poisson has no trials matrix; a one-column Y stays one column.
    fitp = ZiFit(:zi_poisson, β, Λ, lz, zi, Float64[], nothing, 0.0, true, 1, 1.0,
                 ZI_LAPLACE_EIGMIN_FLOOR)
    @test size(predict(fitp, Y1; type = :mean)) == (p, 1)
    @test size(predict(fitp, Y1; type = :response)) == (p, 1)
    @test predict(fitp, Y[:, 4:4]; type = :link) ≈ predict(fitp, Y; type = :link)[:, 4:4]

    # The field list before `eigmin_floor` (11 positional values) still builds a fit,
    # which carries the default floor.
    fit11 = ZiFit(:zi_poisson, β, Λ, lz, zi, Float64[], nothing, 0.0, true, 1, 1.0)
    @test fit11.eigmin_floor == ZI_LAPLACE_EIGMIN_FLOOR
    # extract_latent_scores takes a ZiFit: the unrotated getLV scores.
    @test extract_latent_scores(fitb, Y) == getLV(fitb, Y; rotate = false)
    @test size(extract_latent_scores(fitp, Y)) == (n, 1)

    # 2. coef lists zero-inflation intercepts before count intercepts. The Wald
    #    working vector (and therefore vcov / stderror) must use that same order,
    #    or position i pairs a coefficient with the other component's covariance.
    c = coef(fitb)
    @test c == vcat(lz, β)
    ad = GLLVModels._family_ci(fitb, Y)
    @test ad.θ[1:length(c)] == c
    @test ad.names[1:p] == ["betaz[$t]" for t in 1:p]
    @test ad.names[(p + 1):(2p)] == ["betac[$t]" for t in 1:p]
    @test ad.θ[1] == lz[1]
    @test ad.θ[p + 1] == β[1]
    phi = [1.5, 0.7]
    fitnb = ZiFit(:zi_nbinom2, β, Λ, lz, zi, phi, nothing, 0.0, true, 1, 1.0,
                  ZI_LAPLACE_EIGMIN_FLOOR)
    adnb = GLLVModels._family_ci(fitnb, Y)
    @test adnb.θ[1:length(coef(fitnb))] == coef(fitnb)
    @test adnb.names[1:p] == ["betaz[$t]" for t in 1:p]
    @test adnb.names[(p + 1):(2p)] == ["betac[$t]" for t in 1:p]
    @test adnb.names[end - 1:end] == ["phi[1]", "phi[2]"]
    @test adnb.θ[end - 1:end] ≈ log.(phi)

    # 3. A fit accepted under a floor below the default must rebuild that same
    #    likelihood. At this point the default floor (0.1) rejects the Laplace
    #    precision and the CI objective used to return the 1e12 penalty.
    Yz = zeros(2, 1)
    βz = [2.0, 2.0]
    Λz = reshape([2.5, -2.5], 2, 1)
    lzz = [-1.0, -1.0]
    ziz = @. inv(1 + exp(-lzz))
    ll_low = zi_marginal_loglik_laplace(ZiPoisson(), Yz, Λz, βz, lzz; eigmin_floor = 0.0)
    ll_default = zi_marginal_loglik_laplace(ZiPoisson(), Yz, Λz, βz, lzz;
                                            eigmin_floor = ZI_LAPLACE_EIGMIN_FLOOR)
    @test isfinite(ll_low)
    @test !isfinite(ll_default)
    fitz = ZiFit(:zi_poisson, βz, Λz, lzz, ziz, Float64[], nothing, ll_low, true, 0, 0.012, 0.0)
    adz = GLLVModels._family_ci(fitz, Yz)
    @test adz.nll(adz.θ) ≈ -ll_low
    @test adz.nll(adz.θ) < 1e6
    # The guard still applies when the fit itself used the default floor.
    fitg = ZiFit(:zi_poisson, βz, Λz, lzz, ziz, Float64[], nothing, ll_low, true, 0, 0.012,
                 ZI_LAPLACE_EIGMIN_FLOOR)
    adg = GLLVModels._family_ci(fitg, Yz)
    @test adg.nll(adg.θ) == 1e12
end