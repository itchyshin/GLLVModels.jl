using GLLVModels, Test, Random, LinearAlgebra, Statistics, StableRNGs

# Gaussian `bridge_fit(...; X_lv)` with a predictor whose mean is not 0
# (lane f8-16-1214, 14 Dec 2026). The route centred Y on its trait means and
# fitted the zero-intercept model y_s = Λ(Bᵀx_s + e_s) + ε_s with the X_lv it
# was given. The ML trait intercept is ȳ − ΛBᵀx̄, so that is the ML fit only
# when the X_lv columns have mean 0. With x̄ = 2.9 the bridge returned a
# log-likelihood 15.0 below the maximum and lv_effects ten times too small,
# and disagreed with gllvmTMB, which estimates the intercepts jointly.
@testset "Gaussian X_lv bridge: predictor mean does not change the fit" begin
    rng = StableRNG(11)
    p, n, K = 4, 80, 1
    x = 3.0 .+ randn(rng, n)
    Λ = [1.0, 0.8, -0.6, 0.5]; B = 0.7; α = [1.0, -2.0, 0.5, 3.0]
    Y = zeros(p, n)
    for s in 1:n
        Y[:, s] = α .+ Λ .* (B * x[s] + randn(rng)) .+ 0.5 .* randn(rng, p)
    end
    X_lv = reshape(x, n, 1)
    xbar = mean(x)
    @test abs(xbar) > 2                      # the predictor is far from centred
    wald = Dict{String,Any}("ci_method" => "wald")

    raw = bridge_fit(; y = Y, family = "gaussian", d = K, X_lv = X_lv, options = wald)
    ctr = bridge_fit(; y = Y, family = "gaussian", d = K, X_lv = X_lv .- xbar, options = wald)
    far = bridge_fit(; y = Y, family = "gaussian", d = K, X_lv = X_lv .+ 10.0, options = wald)
    @test raw.converged && ctr.converged && far.converged

    # A shift of the predictor is absorbed by the trait intercepts, so every
    # shift-invariant quantity is the same for the three calls.
    for b in (raw, far)
        @test isapprox(b.loglik, ctr.loglik; atol = 1e-6)
        @test isapprox(b.lv_effects, ctr.lv_effects; rtol = 1e-5)
        @test isapprox(b.alpha_lv, ctr.alpha_lv; rtol = 1e-5)
        @test isapprox(b.loadings, ctr.loadings; rtol = 1e-5)
        @test isapprox(b.sigma_eps, ctr.sigma_eps; rtol = 1e-6)
        @test isapprox(b.Sigma, ctr.Sigma; rtol = 1e-5)
        @test isapprox(b.scores_innovation, ctr.scores_innovation; atol = 1e-5)
        @test isapprox(b.lv_effects_se, ctr.lv_effects_se; rtol = 1e-4)
        @test isapprox(b.lv_effects_lower, ctr.lv_effects_lower; atol = 1e-5)
        @test isapprox(b.lv_effects_upper, ctr.lv_effects_upper; atol = 1e-5)
        @test b.lv_effects_ci_pd
        @test b.df == ctr.df
    end
    # The payload is in the caller's frame: alpha is the intercept at X_lv = 0,
    # scores_mean = X_lv * alpha_lv, and together they give one fitted mean.
    fitted_mean(b, X) = b.alpha .+ b.lv_effects * X'
    @test isapprox(fitted_mean(raw, X_lv), fitted_mean(ctr, X_lv .- xbar); atol = 1e-5)
    @test isapprox(fitted_mean(far, X_lv .+ 10.0), fitted_mean(ctr, X_lv .- xbar); atol = 1e-5)
    @test isapprox(raw.alpha, ctr.alpha .- vec(ctr.lv_effects) .* xbar; atol = 1e-5)
    @test isapprox(ctr.alpha, vec(mean(Y; dims = 2)); atol = 1e-8)
    @test isapprox(raw.scores_mean, X_lv * raw.alpha_lv; atol = 1e-8)
    @test isapprox(raw.scores, raw.scores_mean .+ raw.scores_innovation; atol = 1e-8)
    @test isapprox(raw.alpha .+ raw.loadings * raw.scores_mean', fitted_mean(raw, X_lv); atol = 1e-8)

    # Independent oracle: the native fitter with per-trait intercept columns
    # estimates the intercepts jointly with B, Λ and σ.
    Xint = zeros(p, n, p)
    for t in 1:p
        Xint[t, :, t] .= 1.0
    end
    joint = fit_gaussian_gllvm(Y; K = K, X = Xint, X_lv = X_lv)
    @test joint.converged
    @test isapprox(raw.loglik, joint.logLik; atol = 1e-6)
    @test isapprox(raw.alpha, joint.pars.β; atol = 1e-4)
    @test isapprox(raw.lv_effects, extract_lv_effects(joint); rtol = 1e-4)

    # gllvmTMB 0.9.0, engine "tmb", on the same data:
    # value ~ 0 + trait + latent(0 + trait | unit, d = 1, lv = ~ x, unique = FALSE)
    # (R 4.6.1 on Totoro, pdHess TRUE; logLik to 8 decimals, b_fix to 7).
    @test isapprox(raw.loglik, -334.43926439; atol = 1e-5)
    @test isapprox(raw.alpha, [0.4572100, -2.3445513, 0.5796175, 3.0761640]; atol = 1e-4)
end
