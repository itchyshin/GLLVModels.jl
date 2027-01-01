# Covariate-aware simulate, n×1 category codes and covariate checks for MultinomialFit (refs #1552).
using GLLVModels, Test, Random, LinearAlgebra, Statistics
using Distributions: Categorical, Normal, quantile

@testset "MultinomialFit covariate post-fit methods (refs #1552)" begin
    @testset "issue repro: synthetic one-hot K=4, n=40" begin
        Random.seed!(99)
        Kcat, n = 4, 40
        Y = zeros(Int, Kcat, n)
        for j in 1:n
            c = rand(1:Kcat)
            Y[c, j] = 1
        end

        fit = fit_multinomial_gllvm(Y; iterations = 100)
        @test fit isa MultinomialFit
        @test fit.converged
        @test isfinite(loglikelihood(fit))
        @test isfinite(aic(fit))
        @test nobs(fit, vec(Y)) == Kcat * n

        # predict: :class (default), :response, :prob, :link
        cls = predict(fit, Y)
        @test cls isa Matrix{Int}
        @test size(cls) == (1, n)
        @test all(c -> 1 <= c <= Kcat, cls)
        @test predict(fit, Y; type = :class) == cls
        @test predict(fit, Y; type = :response) == cls

        η = predict(fit, Y; type = :link)
        @test η isa Matrix{Float64}
        @test size(η) == (Kcat, n)
        @test all(==(0.0), η[1, :])
        for j in 1:n
            @test η[2:end, j] ≈ fit.β atol = 1e-12
        end

        pr = predict(fit, Y; type = :prob)
        @test pr isa Array{Float64, 3}
        @test size(pr) == (1, n, Kcat)
        emp_probs = [sum(Y[k, :]) / n for k in 1:Kcat]
        for j in 1:n
            pvec = vec(pr[1, j, :])
            @test sum(pvec) ≈ 1.0 atol = 1e-12
            @test all(>(0.0), pvec)
            @test pvec ≈ exp.(η[:, j]) ./ sum(exp.(η[:, j])) atol = 1e-12
            @test pvec ≈ emp_probs atol = 1e-3
            @test cls[1, j] == argmax(pvec)
        end

        # fitted
        fv = fitted(fit, Y)
        @test fv isa Matrix{Int}
        @test size(fv) == (1, n)
        @test fv == cls

        # residuals (Dunn-Smyth randomized quantile)
        R_default = residuals(fit, Y)
        @test R_default isa Matrix{Float64}
        @test size(R_default) == (1, n)
        @test all(isfinite, R_default)

        seed = 155201
        R1 = residuals(fit, Y; rng = MersenneTwister(seed))
        R2 = residuals(fit, Y; rng = MersenneTwister(seed))
        @test R1 == R2

        y_codes = [findfirst(isone, view(Y, :, j)) for j in 1:n]
        ref_rng = MersenneTwister(seed)
        for j in 1:n
            v = rand(ref_rng)
            c = y_codes[j]
            pvec = vec(pr[1, j, :])
            Flo = c == 1 ? 0.0 : sum(pvec[1:(c - 1)])
            Fhi = sum(pvec[1:c])
            u = Flo + (Fhi - Flo) * v
            @test R1[1, j] ≈ quantile(Normal(), u) atol = 1e-10
        end

        # getLV and extract_latent_scores (K = 0 latent variables)
        Z = getLV(fit, Y)
        @test Z isa Matrix{Float64}
        @test size(Z) == (n, 0)
        @test getLV(fit, Y; rotate = false) == Z
        @test getLV(fit, Y; rotate = true) == Z

        Z_els = extract_latent_scores(fit, Y)
        @test Z_els isa Matrix{Float64}
        @test size(Z_els) == (n, 0)
        @test extract_latent_scores(fit, Y; level = :unit_obs) === nothing

        # simulate
        Ysim10 = simulate(fit, 10)
        @test Ysim10 isa Matrix{Int}
        @test size(Ysim10) == (1, 10)
        @test all(c -> 1 <= c <= Kcat, Ysim10)

        @test simulate(fit, 20; rng = MersenneTwister(155202)) ==
              simulate(fit, 20; rng = MersenneTwister(155202))

        Ysim_big = simulate(fit, 3000; rng = MersenneTwister(155203))
        @test size(Ysim_big) == (1, 3000)
        sim_freqs = [mean(==(k), Ysim_big) for k in 1:Kcat]
        @test maximum(abs, sim_freqs .- vec(pr[1, 1, :])) < 0.04
    end

    @testset "response input formats: one-hot, 1xn row, vector, nx1 column" begin
        y_vec = Int[1, 2, 3, 4, 2, 3, 1, 4, 2, 1, 3, 4]
        n = length(y_vec)
        Kcat = 4
        Y_row = reshape(y_vec, 1, n)
        Y_col = reshape(y_vec, n, 1)
        Y_oh = zeros(Int, Kcat, n)
        for (j, c) in enumerate(y_vec)
            Y_oh[c, j] = 1
        end

        fit = fit_multinomial_gllvm(Y_oh; iterations = 150)
        @test fit.converged

        for Yfmt in (Y_row, y_vec, Y_col)
            @test predict(fit, Yfmt; type = :link) == predict(fit, Y_oh; type = :link)
            @test predict(fit, Yfmt; type = :prob) == predict(fit, Y_oh; type = :prob)
            @test predict(fit, Yfmt; type = :class) == predict(fit, Y_oh; type = :class)
            @test fitted(fit, Yfmt) == fitted(fit, Y_oh)
            @test getLV(fit, Yfmt) == getLV(fit, Y_oh)
            @test residuals(fit, Yfmt; rng = MersenneTwister(42)) ==
                  residuals(fit, Y_oh; rng = MersenneTwister(42))
        end

        # n == K column of category codes vs Kx1 single-observation one-hot column
        Y_col4 = reshape(Int[1, 2, 3, 4], 4, 1)
        fit_col = fit_multinomial_gllvm(Y_col4; iterations = 100)
        @test size(predict(fit_col, Y_col4; type = :prob)) == (1, 4, 4)
        @test predict(fit_col, Y_col4; type = :prob) == predict(fit_col, [1, 2, 3, 4]; type = :prob)
        @test size(fitted(fit_col, Y_col4)) == (1, 4)
        @test size(getLV(fit_col, Y_col4)) == (4, 0)
        @test residuals(fit_col, Y_col4; rng = MersenneTwister(5)) ==
              residuals(fit_col, [1, 2, 3, 4]; rng = MersenneTwister(5))

        Y_oh1 = reshape(Int[0, 1, 0, 0], 4, 1)
        @test size(predict(fit_col, Y_oh1; type = :prob)) == (1, 1, 4)
        @test size(fitted(fit_col, Y_oh1)) == (1, 1)
        @test size(getLV(fit_col, Y_oh1)) == (1, 0)
        @test size(residuals(fit_col, Y_oh1; rng = MersenneTwister(5))) == (1, 1)
    end

    @testset "covariate MultinomialFit: predict, fitted, residuals, getLV, simulate" begin
        rng = MersenneTwister(155210)
        n, Kcat, p_cov = 120, 3, 2
        X = randn(rng, n, p_cov)
        β_true = [0.4, -0.3]
        γ_true = [0.8 -0.5; -0.6 0.7]
        y = Vector{Int}(undef, n)
        for i in 1:n
            ηi = GLLVModels.multinomial_eta(β_true, γ_true, view(X, i, :))
            probs_i = exp.(ηi) ./ sum(exp.(ηi))
            y[i] = rand(rng, Categorical(probs_i))
        end
        Y = reshape(y, 1, n)

        fit_x = fit_multinomial_gllvm(Y; X = X, iterations = 200)
        @test fit_x.converged

        η = predict(fit_x, Y; type = :link, X = X)
        @test size(η) == (Kcat, n)
        @test all(==(0.0), η[1, :])
        for i in 1:n, k in 2:Kcat
            @test η[k, i] ≈ fit_x.β[k - 1] + dot(view(fit_x.γ, k - 1, :), view(X, i, :)) atol = 1e-12
        end

        P = predict(fit_x, Y; type = :prob, X = X)
        @test size(P) == (1, n, Kcat)
        cls = predict(fit_x, Y; type = :class, X = X)
        @test fitted(fit_x, Y; X = X) == cls
        for i in 1:n
            pvec = vec(P[1, i, :])
            @test pvec ≈ exp.(η[:, i]) ./ sum(exp.(η[:, i])) atol = 1e-12
            @test cls[1, i] == argmax(pvec)
        end

        R = residuals(fit_x, Y; X = X, rng = MersenneTwister(155211))
        @test size(R) == (1, n)
        @test all(isfinite, R)
        @test residuals(fit_x, Y; X = X, rng = MersenneTwister(155211)) == R

        Z = getLV(fit_x, Y; X = X)
        @test Z isa Matrix{Float64}
        @test size(Z) == (n, 0)
        @test extract_latent_scores(fit_x, Y; X = X) == Z

        Ys1 = simulate(fit_x, n; X = X, rng = MersenneTwister(155212))
        Ys2 = simulate(fit_x, n; X = X, rng = MersenneTwister(155212))
        @test Ys1 == Ys2
        @test size(Ys1) == (1, n)
        @test all(c -> 1 <= c <= Kcat, Ys1)

        # Covariate direction check in simulate
        fit_strong = MultinomialFit([0.0, 0.0], reshape([2.0, -2.0], 2, 1), 3,
                                    LogitLink(), 0.0, true, 0, [0.0, 0.0, 2.0, -2.0])
        Y_hi = simulate(fit_strong, 500; X = fill(2.0, 500, 1), rng = MersenneTwister(155213))
        Y_lo = simulate(fit_strong, 500; X = fill(-2.0, 500, 1), rng = MersenneTwister(155214))
        @test mean(==(2), Y_hi) > 0.95
        @test mean(==(3), Y_lo) > 0.95

        # Error guards on covariate fit
        @test_throws ArgumentError predict(fit_x, Y)
        @test_throws ArgumentError fitted(fit_x, Y)
        @test_throws ArgumentError residuals(fit_x, Y)
        # The n×0 scores do not depend on the linear predictor.
        @test getLV(fit_x, Y) == Z
        @test_throws ArgumentError simulate(fit_x, n)

        X_bad_shape = zeros(n - 1, p_cov)
        @test_throws DimensionMismatch predict(fit_x, Y; X = X_bad_shape)
        @test_throws DimensionMismatch residuals(fit_x, Y; X = X_bad_shape)
        @test_throws DimensionMismatch getLV(fit_x, Y; X = X_bad_shape)
        @test_throws DimensionMismatch simulate(fit_x, n; X = X_bad_shape)

        X_nan = copy(X); X_nan[3, 1] = NaN
        X_inf = copy(X); X_inf[2, 2] = Inf
        for Xbad in (X_nan, X_inf)
            @test_throws ArgumentError predict(fit_x, Y; X = Xbad)
            @test_throws ArgumentError residuals(fit_x, Y; X = Xbad)
            @test_throws ArgumentError getLV(fit_x, Y; X = Xbad)
            @test_throws ArgumentError simulate(fit_x, n; X = Xbad)
        end
    end

    @testset "error guards on intercept-only fit" begin
        Y4 = zeros(Int, 4, 12)
        for j in 1:12
            Y4[mod1(j, 4), j] = 1
        end
        fit = fit_multinomial_gllvm(Y4; iterations = 100)
        X_extra = zeros(12, 1)

        @test_throws ArgumentError predict(fit, Y4; X = X_extra)
        @test_throws ArgumentError fitted(fit, Y4; X = X_extra)
        @test_throws ArgumentError residuals(fit, Y4; X = X_extra)
        @test_throws ArgumentError getLV(fit, Y4; X = X_extra)
        @test_throws ArgumentError simulate(fit, 12; X = X_extra)

        @test_throws ArgumentError predict(fit, Y4; type = :bogus)
        @test_throws ArgumentError residuals(fit, Y4; type = :pearson)
        @test_throws ArgumentError simulate(fit, 0)

        Y3 = zeros(Int, 3, 12)
        for j in 1:12
            Y3[mod1(j, 3), j] = 1
        end
        @test_throws DimensionMismatch predict(fit, Y3)
        @test_throws DimensionMismatch fitted(fit, Y3)
        @test_throws DimensionMismatch residuals(fit, Y3)
        @test_throws DimensionMismatch getLV(fit, Y3)
    end
end
