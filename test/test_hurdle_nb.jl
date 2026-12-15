using GLLVModels, Test, Random, LinearAlgebra, Statistics, Distributions

function _rztnb(μ, r)
    nb = NegativeBinomial(r, r / (r + μ))
    k = rand(nb)
    while k == 0
        k = rand(nb)
    end
    return k
end

@testset "Hurdle-NB" begin
    @testset "Λ = 0 ⇒ exact independent hurdle-NB loglik" begin
        Random.seed!(170)
        p, K, n = 6, 2, 50
        βz = 0.4 .* randn(p) .+ 0.3; βc = log.(2 .+ abs.(randn(p))); r = 5.0
        π = inv.(1 .+ exp.(-βz)); μ = exp.(βc)
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztnb(μ[t], r))
        end
        ll = GLLVModels.hurdle_nb_marginal_loglik_laplace(Y, zeros(p, K), βz, βc, r)
        ref = 0.0
        for t in 1:p, s in 1:n
            if Y[t, s] > 0
                p0 = (r / (r + μ[t]))^r
                ref += log(π[t]) + logpdf(NegativeBinomial(r, r / (r + μ[t])), Y[t, s]) - log1p(-p0)
            else
                ref += log(1 - π[t])
            end
        end
        @test ll ≈ ref atol = 1e-8
    end

    @testset "r → ∞ tends to the Hurdle-Poisson marginal" begin
        Random.seed!(171)
        p, K, n = 5, 1, 20
        βz = 0.4 .* randn(p); βc = log.(2 .+ abs.(randn(p))); Λc = 0.3 .* randn(p, K)
        μ = exp.(βc); π = inv.(1 .+ exp.(-βz))
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            if rand() < π[t]
                k = rand(Poisson(μ[t])); while k == 0; k = rand(Poisson(μ[t])); end
                Y[t, s] = k
            end
        end
        ll_nb = GLLVModels.hurdle_nb_marginal_loglik_laplace(Y, Λc, βz, βc, 1e6)
        ll_pois = GLLVModels.hurdle_poisson_marginal_loglik_laplace(Y, Λc, βz, βc)
        @test ll_nb ≈ ll_pois rtol = 1e-3
    end

    @testset "fit recovers + post-fit" begin
        Random.seed!(172)
        p, K, n = 8, 2, 400
        βz = 0.5 .* randn(p) .+ 0.5; βc = log.(3 .+ abs.(randn(p))); Λc = 0.4 .* randn(p, K)
        r_true = 6.0
        Z = randn(K, n); ηc = βc .+ Λc * Z; π = inv.(1 .+ exp.(-βz))
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztnb(exp(ηc[t, s]), r_true))
        end
        fit = fit_hurdle_nb_gllvm(Y; K = K)
        @test fit isa HurdleNBFit
        @test fit.converged
        @test cor(fit.βz, βz) > 0.8
        @test cor(fit.βc, βc) > 0.7
        @test cor(vec(fit.Λc * fit.Λc'), vec(Λc * Λc')) > 0.6
        # r is only weakly identified alongside latent factors (both absorb
        # overdispersion); check a positive, finite, non-degenerate estimate.
        @test isfinite(fit.r) && fit.r > 0.5
        @test size(GLLVModels.getLV(fit, Y; rotate = false)) == (n, K)
        @test all(GLLVModels.predict(fit, Y; type = :response) .≥ 0)
        @test all(GLLVModels.predict(fit, Y; type = :positive) .≥ 1)
        r = GLLVModels.residuals(fit, Y; rng = MersenneTwister(3))
        @test all(isfinite, r)
        k = 2p + (p * K - div(K * (K - 1), 2)) + 1
        @test GLLVModels._nparams(fit) == k
        @test GLLVModels.aic(fit) ≈ 2k - 2 * fit.loglik
        s = sprint(show, MIME("text/plain"), fit)
        @test occursin("Hurdle-NB", s)
    end

    @testset "fit_gllvm reaches no-X Hurdle-NB via the HurdleNB() marker" begin
        Random.seed!(1608)
        p, K, n = 4, 1, 60
        βz_true = fill(-0.2, p)
        βc_true = log.(2 .+ abs.(randn(p)))
        Λc_true = 0.4 .* randn(p, K)
        r_true = 6.0
        π = inv.(1 .+ exp.(-βz_true))
        Z = randn(K, n)
        ηc = βc_true .+ Λc_true * Z
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztnb(exp(ηc[t, s]), r_true))
        end

        @test HurdleNB().r == 10.0

        fit = fit_gllvm(Y; family = HurdleNB(), K = K, iterations = 40)
        @test fit isa HurdleNBFit
        @test isfinite(fit.loglik)
        direct = fit_hurdle_nb_gllvm(Y; K = K, iterations = 40)
        @test fit.loglik ≈ direct.loglik atol = 1e-8
        @test fit.r ≈ direct.r atol = 1e-8

        # Marker r is a tag payload — never read, never a starting value.
        tagged = fit_gllvm(Y; family = HurdleNB(99.0), K = K, iterations = 40)
        @test tagged.loglik ≈ fit.loglik atol = 1e-8
        @test tagged.r ≈ fit.r atol = 1e-8

        # No-X `@formula` inherits the arm via the q == 0 fall-through.
        ff = gllvm(@formula(y ~ 1), Y, (; temp = randn(n));
                   family = HurdleNB(), K = K, iterations = 40)
        @test ff isa HurdleNBFit
        @test ff.loglik ≈ direct.loglik atol = 1e-8
    end
end

# Q-F28-4: the NB2 density inside the hurdle-NB2 and ZINB pieces is the stable `_nb2_logpdf_mean`.
# `logpdf(NegativeBinomial(r, r / (r + mu)), y)` returns -Inf for a positive count once r is above
# about 1e16 mu; at a huge r the NB2 count is Poisson.
@testset "hurdle-NB2 / ZINB log-density at a huge size r" begin
    μ, y, ηz = 2.0, 3, 0.4
    π = inv(1 + exp(-ηz))
    for r in (1e6, 1e12, 1e17, 1e20)
        pois = logpdf(Poisson(μ), y)
        # the hurdle also needs p0 = (r / (r + mu))^r, which is itself inexact above about 1e8
        r <= 1e8 && @test GLLVModels._tp_pieces(GLLVModels.HurdleNB(r), y, ηz, log(μ))[5] ≈
                          log(π) + pois - log1p(-exp(-μ)) atol = 1e-5
        lz = GLLVModels._tp_pieces(GLLVModels.ZINB(r), y, ηz, log(μ))[5]
        @test lz ≈ log1p(-π) + pois atol = 1e-5
    end
    @test GLLVModels._tp_pieces(GLLVModels.HurdleNB(5.0), 3, ηz, log(μ))[5] ≈
          log(π) + logpdf(NegativeBinomial(5.0, 5.0 / (5.0 + μ)), 3) - log1p(-(5.0 / (5.0 + μ))^5) atol = 1e-12
end
