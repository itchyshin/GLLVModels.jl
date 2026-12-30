using GLLVModels, Test, Random, LinearAlgebra, Statistics, Distributions

# zero-truncated Poisson draw
function _rztpois(μ)
    k = rand(Poisson(μ))
    while k == 0
        k = rand(Poisson(μ))
    end
    return k
end

@testset "Hurdle-Poisson" begin
    @testset "Λ = 0 ⇒ exact independent hurdle-Poisson loglik" begin
        Random.seed!(160)
        p, K, n = 6, 2, 50
        βz = 0.4 .* randn(p) .+ 0.3
        βc = log.(2 .+ abs.(randn(p)))
        π = inv.(1 .+ exp.(-βz)); μ = exp.(βc)
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztpois(μ[t]))
        end
        ll = GLLVModels.hurdle_poisson_marginal_loglik_laplace(Y, zeros(p, K), βz, βc)
        ref = 0.0
        for t in 1:p, s in 1:n
            if Y[t, s] > 0
                ref += log(π[t]) + logpdf(Poisson(μ[t]), Y[t, s]) - log1p(-exp(-μ[t]))
            else
                ref += log(1 - π[t])
            end
        end
        @test ll ≈ ref atol = 1e-8
    end

    @testset "fit recovers βz, βc, ΛΛ'" begin
        Random.seed!(161)
        p, K, n = 8, 2, 400
        βz = 0.5 .* randn(p) .+ 0.5
        βc = log.(3 .+ abs.(randn(p)))
        Λc = 0.4 .* randn(p, K)
        Z = randn(K, n); ηc = βc .+ Λc * Z; π = inv.(1 .+ exp.(-βz))
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztpois(exp(ηc[t, s])))
        end
        fit = fit_hurdle_poisson_gllvm(Y; K = K)
        @test fit isa HurdlePoissonFit
        @test fit.converged
        @test cor(fit.βz, βz) > 0.8
        @test cor(fit.βc, βc) > 0.7
        @test cor(vec(fit.Λc * fit.Λc'), vec(Λc * Λc')) > 0.6
    end

    @testset "post-fit" begin
        Random.seed!(162)
        p, K, n = 6, 2, 150
        βz = 0.4 .* randn(p) .+ 0.5; βc = log.(3 .+ abs.(randn(p))); Λc = 0.4 .* randn(p, K)
        Z = randn(K, n); ηc = βc .+ Λc * Z; π = inv.(1 .+ exp.(-βz))
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztpois(exp(ηc[t, s])))
        end
        fit = fit_hurdle_poisson_gllvm(Y; K = K)
        Zh = GLLVModels.getLV(fit, Y; rotate = false)
        @test size(Zh) == (n, K)
        for s in 1:n
            ẑ = GLLVModels._twopart_mode(GLLVModels.HurdlePoisson(), view(Y, :, s),
                                    zeros(p, K), fit.Λc, fit.βz, fit.βc)
            @test Zh[s, :] ≈ ẑ atol = 1e-7
        end
        @test GLLVModels.rotation(fit)' * GLLVModels.rotation(fit) ≈ I(K) atol = 1e-10
        @test all(GLLVModels.predict(fit, Y; type = :response) .≥ 0)
        @test all(0 .< GLLVModels.predict(fit, Y; type = :occurrence) .< 1)
        @test all(GLLVModels.predict(fit, Y; type = :positive) .≥ 1)   # truncated mean ≥ 1
        @test GLLVModels.fitted(fit, Y) == GLLVModels.predict(fit, Y; type = :response)
        r = GLLVModels.residuals(fit, Y; rng = MersenneTwister(2))
        @test all(isfinite, r)
        k = 2p + (p * K - div(K * (K - 1), 2))
        @test GLLVModels._nparams(fit) == k
        @test GLLVModels.aic(fit) ≈ 2k - 2 * fit.loglik
        s = sprint(show, MIME("text/plain"), fit)
        @test occursin("Hurdle-Poisson", s)
    end

    @testset "fit_gllvm reaches no-X Hurdle-Poisson via the HurdlePoisson() marker" begin
        Random.seed!(1608)
        p, K, n = 4, 1, 60
        βz_true = fill(-0.2, p)
        βc_true = log.(2 .+ abs.(randn(p)))
        Λc_true = 0.4 .* randn(p, K)
        π = inv.(1 .+ exp.(-βz_true))
        Z = randn(K, n)
        ηc = βc_true .+ Λc_true * Z
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            rand() < π[t] && (Y[t, s] = _rztpois(exp(ηc[t, s])))
        end

        fit = fit_gllvm(Y; family = HurdlePoisson(), K = K, iterations = 40)
        @test fit isa HurdlePoissonFit
        @test isfinite(fit.loglik)
        direct = fit_hurdle_poisson_gllvm(Y; K = K, iterations = 40)
        @test fit.loglik ≈ direct.loglik atol = 1e-8

        # No-X `@formula` inherits the arm via the q == 0 fall-through.
        ff = gllvm(@formula(y ~ 1), Y, (; temp = randn(n));
                   family = HurdlePoisson(), K = K, iterations = 40)
        @test ff isa HurdlePoissonFit
        @test ff.loglik ≈ direct.loglik atol = 1e-8
    end
end

# Small-mean accuracy of the zero-truncated count kernels (2026-12-14). Both kernels
# formed 1 − P(0) as `1 - p0`, which loses its leading digits once μ is small (relative
# error about eps/μ). At η^c = −30 the Hurdle-Poisson log-density was off by 1.7e-4 per
# positive cell, its score had the wrong sign (1.7e-4 against a true −4.7e-14) and at
# η^c = −20 its weight was negative; the Hurdle-NB score was off by 1.4e-3. The
# reference below is the same closed form in 256-bit arithmetic.
@testset "hurdle Poisson / NB kernels are accurate at a small count mean" begin
    setprecision(BigFloat, 256) do
        r = 2.0
        for ηc in (-10.0, -15.0, -20.0, -25.0, -28.0, -30.0), y in (1, 2)
            μ = exp(big(ηc)); lπ = log(big(0.5)); lfact = y == 1 ? big(0.0) : log(big(2.0))
            # Hurdle-Poisson
            nz = -expm1(-μ); μtr = μ / nz
            ref_logf = lπ + y * big(ηc) - μ - lfact - log(nz)
            ref_s = y - μtr
            ref_W = μtr * (1 + μ - μtr)
            _, s, _, W, logf = GLLVModels._tp_pieces(HurdlePoisson(), y, 0.0, ηc)
            @test abs(logf - ref_logf) < 1e-12
            @test abs(s - ref_s) < 1e-12
            @test W > 0
            @test abs(W - ref_W) < 1e-12
            ηc >= -25 && @test isapprox(W, Float64(ref_W); rtol = 1e-4)
            # Hurdle-NB (NB2, size r): log C(y + r − 1, y) is log r (y = 1) or log(r(r+1)/2).
            rb = big(r); lp0 = -rb * log1p(μ / rb); nzb = -expm1(lp0); μtrb = μ / nzb
            lchoose = y == 1 ? log(rb) : log(rb * (rb + 1) / 2)
            ref_logf = lπ + lchoose + lp0 + y * (log(μ) - log(rb + μ)) - log(nzb)
            a = rb / (rb + μ)
            ref_s = a * (y - μtrb)
            ref_W = a^2 * ((μ + μ^2 / rb + μ^2) / nzb - μtrb^2)
            _, s, _, W, logf = GLLVModels._tp_pieces(HurdleNB(r), y, 0.0, ηc)
            @test abs(logf - ref_logf) < 1e-12
            @test abs(s - ref_s) < 1e-12
            @test W > 0
            @test abs(W - ref_W) < 1e-12
            ηc >= -25 && @test isapprox(W, Float64(ref_W); rtol = 1e-4)
        end
        # Public marginal with Λ_c = 0 is the exact independent hurdle log-likelihood.
        p, n = 3, 40
        Y = [mod(t + s, 3) == 0 ? 0 : 1 + mod(s, 2) for t in 1:p, s in 1:n]
        Λ0 = zeros(p, 1); bz = fill(0.3, p); bc = fill(-30.0, p)
        πz = inv(1 + exp(-big(0.3))); μ = exp(big(-30.0)); nz = -expm1(-μ)
        cell(y) = y == 0 ? log1p(-πz) :
            log(πz) + y * big(-30.0) - μ - (y == 1 ? big(0.0) : log(big(2.0))) - log(nz)
        ref = sum(cell, Y)
        @test abs(hurdle_poisson_marginal_loglik_laplace(Y, Λ0, bz, bc) - ref) < 1e-9
        rb = big(r); lp0 = -rb * log1p(μ / rb); nzb = -expm1(lp0)
        cellnb(y) = y == 0 ? log1p(-πz) :
            log(πz) + (y == 1 ? log(rb) : log(rb * (rb + 1) / 2)) + lp0 +
            y * (log(μ) - log(rb + μ)) - log(nzb)
        @test abs(GLLVModels.hurdle_nb_marginal_loglik_laplace(Y, Λ0, bz, bc, r) - sum(cellnb, Y)) < 1e-9
    end
end
