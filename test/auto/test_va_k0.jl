using GLLVModels, Test, Distributions

# K = 0 is a fit with no latent variable: the ELBO has no variational parameter and is the
# independent-family log-likelihood at β. The Laplace fitters and the Poisson VA accept it.
# The other six VA families handed a zero-length start to Optim's L-BFGS, which indexes it:
# the marginals threw a raw `BoundsError`, `fit_binomial_gllvm_va` and `fit_beta_gllvm_va`
# threw it too, and the Gamma, Exponential and delta-Gamma fitters (whose objective catches
# errors) came back with `loglik = -Inf`, `converged = false` after 0 iterations.

@testset "VA families with K = 0" begin
    GM = GLLVModels
    p, n = 4, 30
    # RNG-free data
    Yc  = [round(Int, 4 + 2 * sin(1.3 * t + 0.7 * i) + 2 * cos(0.4 * t * i)) for t in 1:p, i in 1:n]
    Yb  = [Int(sin(1.3 * t + 0.7 * i) > 0) for t in 1:p, i in 1:n]
    N1  = ones(Int, p, n)
    Yg  = [exp(0.3 * t) * (1 + 0.3 * sin(3.0 * t + 1.7 * i) + 0.3 * cos(0.9 * t * i)) for t in 1:p, i in 1:n]
    Ybe = [0.5 + 0.3 * sin(1.3 * t + 0.7 * i) for t in 1:p, i in 1:n]
    Yd  = copy(Yg); Yd[1, 1:3:end] .= 0.0
    @test all(>=(0), Yc)
    β  = [0.2, -0.1, 0.4, 0.0]
    L0 = zeros(p, 0)
    lgs(x) = 1 / (1 + exp(-x))

    @testset "marginals: the independent-family log-likelihood" begin
        @test GM.poisson_marginal_loglik_va(Yc, L0, β) ≈
              sum(logpdf(Poisson(exp(β[t])), Yc[t, i]) for t in 1:p, i in 1:n) rtol = 1e-12
        @test GM.binomial_marginal_loglik_va(Yb, N1, L0, β) ≈
              sum(logpdf(Binomial(1, lgs(β[t])), Yb[t, i]) for t in 1:p, i in 1:n) rtol = 1e-12
        r = 2.0
        @test GM.nb_marginal_loglik_va(Yc, L0, β, r) ≈
              sum(logpdf(NegativeBinomial(r, r / (r + exp(β[t]))), Yc[t, i]) for t in 1:p, i in 1:n) rtol = 1e-10
        α = 2.5
        @test GM.gamma_marginal_loglik_va(Yg, L0, β, α) ≈
              sum(logpdf(Gamma(α, exp(β[t]) / α), Yg[t, i]) for t in 1:p, i in 1:n) rtol = 1e-10
        @test GM.exponential_marginal_loglik_va(Yg, L0, β) ≈
              sum(logpdf(Exponential(exp(β[t])), Yg[t, i]) for t in 1:p, i in 1:n) rtol = 1e-10
        φ = 6.0
        @test GM.beta_marginal_loglik_va(Ybe, L0, β, φ) ≈
              sum(logpdf(Beta(lgs(β[t]) * φ, (1 - lgs(β[t])) * φ), Ybe[t, i]) for t in 1:p, i in 1:n) rtol = 1e-10
        βz = [0.3, 0.1, -0.2, 0.5]
        refd = sum(Yd[t, i] > 0 ? log(lgs(βz[t])) + logpdf(Gamma(α, exp(β[t]) / α), Yd[t, i]) :
                                  log(1 - lgs(βz[t])) for t in 1:p, i in 1:n)
        @test GM.delta_gamma_marginal_loglik_va(Yd, L0, βz, β, α) ≈ refd rtol = 1e-10
        # a mask still drops its cells
        msk = trues(p, n); msk[2, 5] = false
        @test GM.gamma_marginal_loglik_va(Yg, L0, β, α; mask = msk) ≈
              GM.gamma_marginal_loglik_va(Yg, L0, β, α) - logpdf(Gamma(α, exp(β[2]) / α), Yg[2, 5]) rtol = 1e-10
    end

    @testset "fits: the same optimum as the Laplace fit with K = 0" begin
        for (fva, flap, Y) in ((fit_binomial_gllvm_va, fit_binomial_gllvm, Yb),
                               (fit_nb_gllvm_va, fit_nb_gllvm, Yc),
                               (fit_gamma_gllvm_va, fit_gamma_gllvm, Yg),
                               (fit_exponential_gllvm_va, fit_exponential_gllvm, Yg),
                               (fit_beta_gllvm_va, fit_beta_gllvm, Ybe),
                               (fit_poisson_gllvm_va, fit_poisson_gllvm, Yc))
            va  = fva(Y; K = 0)
            lap = flap(Y; K = 0)
            @test isfinite(va.loglik)
            @test va.converged
            @test va.loglik ≈ lap.loglik rtol = 1e-5
        end
        @test size(fit_binomial_gllvm_va(Yb; K = 0).Λ) == (p, 0)

        # delta-Gamma: `fit_delta_gamma_gllvm` is not the same model at its defaults (its
        # K = 0 log-likelihood is -112.31 on these data against -117.70 here), so this fit
        # is checked against its own objective: it reports the ELBO at its estimates, the
        # occurrence intercepts are the empirical logits, and no small move in an
        # intercept or in the shape raises the ELBO.
        d = fit_delta_gamma_gllvm_va(Yd; K = 0)
        @test d.converged
        obj(βz, βc, α) = GM.delta_gamma_marginal_loglik_va(Yd, zeros(p, 0), βz, βc, α)
        @test d.loglik ≈ obj(d.βz, d.βc, d.α) rtol = 1e-12
        prs = [count(>(0), view(Yd, t, :)) / n for t in 1:p]
        @test lgs.(d.βz[1:1]) ≈ prs[1:1] atol = 1e-3
        for t in 1:p, h in (-1e-2, 1e-2)
            bz = copy(d.βz); bz[t] += h
            bc = copy(d.βc); bc[t] += h
            t == 1 && @test obj(bz, d.βc, d.α) <= d.loglik + 1e-6
            @test obj(d.βz, bc, d.α) <= d.loglik + 1e-6
        end
        @test obj(d.βz, d.βc, d.α * 1.02) <= d.loglik + 1e-6
        @test obj(d.βz, d.βc, d.α / 1.02) <= d.loglik + 1e-6
    end
end
