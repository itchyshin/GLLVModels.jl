using GLLVModels, Test, Random, LinearAlgebra, Distributions, Optim

# #1632: the Gaussian profile path (src/fit.jl) took `converged` from Optim.converged(res),
# which is also true for an x-only stop. A covariate column multiplied by 1e4 or 1e6 made
# the first steps tiny in x, so the run stopped on `x_tol` after two iterations with the
# gradient about 1e5 times `g_tol`, a log-likelihood short of the optimum, and
# converged = true. The fit must continue on the gradient test (as the masked route does,
# #735); the continued fits here meet `g_tol` and are reported converged. The fit is
# equivariant to the column scale, so the scaled fits are compared with the unscaled one.
@testset "Gaussian covariate fit: an x-only stop is not converged (#1632)" begin
    Random.seed!(12)
    p, n = 3, 24
    temp = randn(n)
    Y = randn(p, n) .+ 0.3 .* reshape(temp, 1, n)
    g_tol = 1e-6
    fit1 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp,); family = Normal(), K = 1)
    @test fit1.converged
    @test Optim.g_residual(fit1.optim_result) <= g_tol
    for sc in (1e4, 1e6)
        f = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp .* sc,); family = Normal(), K = 1)
        @test f.converged
        @test Optim.g_residual(f.optim_result) <= g_tol
        @test isapprox(f.logLik, fit1.logLik; atol = 1e-8)
        # β = (p intercepts, common slope); the slope scales as 1/sc
        @test isapprox(f.pars.β[1:p], fit1.pars.β[1:p]; atol = 1e-5)
        @test isapprox(f.pars.β[p + 1] * sc, fit1.pars.β[p + 1]; atol = 1e-5)
    end
    # converged never outruns the gradient test here: with the iteration budget exhausted
    # the verdict is false, not a copied x/f flag.
    f0 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp .* 1e6,); family = Normal(), K = 1,
               iterations = 1)
    @test f0.converged == (Optim.g_residual(f0.optim_result) <= g_tol)
end

# The budget-exhausted fit above is short of the optimum and says so.
@testset "Gaussian covariate fit: an exhausted budget is not converged (#1632)" begin
    Random.seed!(12)
    p, n = 3, 24
    temp = randn(n)
    Y = randn(p, n) .+ 0.3 .* reshape(temp, 1, n)
    fit1 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp,); family = Normal(), K = 1)
    f0 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp .* 1e6,); family = Normal(), K = 1,
               iterations = 1)
    @test !f0.converged
    @test f0.logLik < fit1.logLik - 1e-4
end

# The verdict is in log-likelihood units, so it does not depend on the units of a covariate.
# Layout: p trait intercepts and one common slope, K = 1, the covariate column multiplied by
# 1e-4 to 1e4. The fit is equivariant to that scale, so every scaled fit has the log-likelihood
# of the unscaled one. Measured on these three data sets (Julia 1.13.5, 23 Dec 2026):
#   seed 7, scale 1e4: the fit without the continuation stopped on `x_tol` 0.15 below the
#     optimum and reported converged;
#   seed 12, scale 1e2 and seed 27, scale 1e4: the fit is at its optimum (to 1e-8) with a
#     gradient of 4e-5, above the fixed `g_tol = 1e-6`; a verdict tied to `g_tol` reports it
#     as not converged, and the continued search does not lower that gradient.
# 2e-6 is twice `_GAUSSIAN_STOP_GAIN_TOL`, the gain the verdict allows each of the two fits.
@testset "Gaussian covariate fit: the verdict does not depend on the covariate's units (#1632)" begin
    p, n = 6, 30
    for seed in (7, 12, 27)
        rng = Xoshiro(760 + seed)
        x = randn(rng, n)
        Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) * randn(rng, n)' .+
            0.5 .* x' .+ 0.5 .* randn(rng, p, n)
        design(sc) = begin
            X = zeros(p, n, p + 1)
            for t in 1:p
                X[t, :, t] .= 1
            end
            X[:, :, p + 1] .= sc .* x'
            X
        end
        fit1 = fit_gaussian_gllvm(Y; K = 1, X = design(1.0))
        @test fit1.converged
        for sc in (1e-4, 1e-2, 1e2, 1e4)
            f = fit_gaussian_gllvm(Y; K = 1, X = design(sc))
            @test f.converged
            @test isapprox(f.logLik, fit1.logLik; atol = 2e-6)
            @test isapprox(f.pars.β[p + 1] * sc, fit1.pars.β[p + 1]; atol = 1e-3)
        end
    end
end

# The verdict does not depend on the units of the response either (#1632). With the response
# multiplied by 1e4 and the covariate by 1e-4 every gradient is below the fixed `g_tol` at the
# start values, so the optimizer stopped there after 0 iterations and the fit was reported
# converged, short of the optimum. The predicted gain at that stop is far above 1e-6, so the
# search goes on in curvature-scaled coordinates. Multiplying the response by c shifts the
# log-likelihood by -n p log(c) and the slope on a column multiplied by s by c / s.
# Not covered: the response in small units with the covariate in large units (1e-4, 1e4).
# There the optimizer gives up after one iteration without any stopping test met; that run
# is reported as not converged, as before, and is not continued.
@testset "Gaussian covariate fit: the verdict does not depend on the response's units (#1632)" begin
    p, n = 6, 40
    for seed in (3, 8, 21)
        rng = Xoshiro(2025 + seed)
        x = randn(rng, n)
        Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p, 2)) * randn(rng, 2, n) .+
            0.5 .* x' .+ 0.5 .* randn(rng, p, n)
        design(sc) = begin
            X = zeros(p, n, p + 1)
            for t in 1:p
                X[t, :, t] .= 1
            end
            X[:, :, p + 1] .= sc .* x'
            X
        end
        fit1 = fit_gaussian_gllvm(Y; K = 2, X = design(1.0))
        @test fit1.converged
        for (c, sc) in ((1e4, 1e-4), (1e4, 1.0), (1e2, 1e-2))
            f = fit_gaussian_gllvm(c .* Y; K = 2, X = design(sc))
            @test f.converged
            @test f.n_iter > 0
            @test isapprox(f.logLik + n * p * log(c), fit1.logLik; atol = 2e-6)
            @test isapprox(f.pars.β[p + 1] * sc / c, fit1.pars.β[p + 1]; atol = 1e-3)
            @test Optim.minimum(f.optim_result) ≈ -f.logLik
        end
    end
end

# Nor does the verdict depend on an offset of the covariate (#1632). A covariate recorded as
# a year, a Julian day or a UTM northing is a centred covariate plus a large constant; with
# trait intercepts in the model the fit is the same, the constant going into the intercepts.
# The slope is then collinear with the intercepts to about (spread / offset)^2. Measured on
# 40 data sets of this layout (Julia 1.10.12 and 1.13.5, 23 Dec 2026), with the gain computed
# in the fit's own coordinates: offset 1e6, 34 fits stopped after one iteration up to 1.0
# log-likelihood units short and were reported converged; all of them passed on the diagonal
# gain (up to 2e12 times too small, so no Hessian was taken), and the floored dense gain
# would have passed 18 of them as well. The fit without any verdict stops after one or two
# iterations in every case below. Judged with β on an orthonormal basis of the design, the
# stops are refused and continued to the optimum.
# An offset of 1e10 times the spread leaves the log-likelihood uncertain by about 1e-5
# through rounding in the fitted values: that fit cannot be judged and is not converged.
@testset "Gaussian covariate fit: the verdict does not depend on an offset of the covariate (#1632)" begin
    p, n = 5, 40
    design(xv) = begin
        X = zeros(p, n, p + 1)
        for t in 1:p
            X[t, :, t] .= 1
        end
        X[:, :, p + 1] .= xv'
        X
    end
    for seed in (1, 2, 3)
        rng = Xoshiro(3100 + seed)
        x = randn(rng, n)
        Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p)) * randn(rng, n)' .+
            0.5 .* x' .+ 0.5 .* randn(rng, p, n)
        fit1 = fit_gaussian_gllvm(Y; K = 1, X = design(x))
        @test fit1.converged
        # (offset, spread): plain offsets, a year, a Julian day, a UTM northing
        for (m, s) in ((1e4, 1.0), (1e6, 1.0), (2004.5, 11.7), (2.4595e6, 100.0), (5.4e6, 500.0))
            f = fit_gaussian_gllvm(Y; K = 1, X = design(m .+ s .* x))
            @test f.converged
            @test isapprox(f.logLik, fit1.logLik; atol = 2e-6)
            @test isapprox(f.pars.β[p + 1] * s, fit1.pars.β[p + 1]; atol = 1e-3)
            @test isapprox(f.pars.β[1:p] .+ m .* f.pars.β[p + 1], fit1.pars.β[1:p]; atol = 1e-3)
        end
        @test !fit_gaussian_gllvm(Y; K = 1, X = design(x .+ 1e10)).converged
    end
end

# The latent-covariate route (`X_lv`) of the same fitter took `converged` from the optimizer
# with no verdict (#1632). With the latent covariate multiplied by 1e4 and the response by
# 1e-4 the gradient test was met after one iteration, 560 to 580 log-likelihood units short
# of the optimum, and the fit was reported converged. The route has the verdict of the
# profile route now, with each column of `alpha_lv` on an orthonormal basis of `X_lv`; it
# has no continuation, so that fit is left where it stopped and is not converged.
# Layout: trait intercepts in `X`, one latent covariate, K = 1. Multiplying the response by
# c and the latent covariate by s shifts the log-likelihood by -n p log(c) and multiplies
# the trait effects `Λ * alpha_lv'` by c / s. Whatever the units, a fit reported converged
# is at the optimum; the fits in the other three units below are.
@testset "Gaussian latent-covariate fit: same verdict in other units (#1632)" begin
    p, n = 6, 60
    for seed in (1, 2, 3)
        rng = Xoshiro(5200 + seed)
        xl = randn(rng, n, 1)
        z = randn(rng, 1, n) .+ (0.6 .* randn(rng, 1, 1)) * xl'
        Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.7 .* randn(rng, p, 1)) * z .+
            0.5 .* randn(rng, p, n)
        X = zeros(p, n, p)
        for t in 1:p
            X[t, :, t] .= 1
        end
        fit1 = fit_gaussian_gllvm(Y; K = 1, X = X, X_lv = xl)
        @test fit1.converged
        @test length(optimizer_info(fit1).stages) == 1
        short = fit_gaussian_gllvm(1e-4 .* Y; K = 1, X = X, X_lv = 1e4 .* xl)
        @test short.logLik + n * p * log(1e-4) < fit1.logLik - 100
        @test !short.converged
        @test length(optimizer_info(short).stages) == 1
        for (c, s) in ((1.0, 1e4), (1e4, 1e-4), (1.0, 1e-4))
            f = fit_gaussian_gllvm(c .* Y; K = 1, X = X, X_lv = s .* xl)
            @test f.converged
            @test isapprox(f.logLik + n * p * log(c), fit1.logLik; atol = 2e-6)
            @test isapprox(f.pars.Λ * f.pars.alpha_lv' .* (s / c),
                           fit1.pars.Λ * fit1.pars.alpha_lv'; atol = 1e-3)
        end
    end
end

# Above `_GAUSSIAN_STOP_GAIN_DENSE_MAX` optimised parameters no Hessian is taken: the verdict
# rests on the diagonal gain alone, so its cost stays at a few gradients. Layout: 51 trait
# intercepts and one common slope, K = 1, 103 parameters; the covariate column is multiplied
# by 1e4, or shifted by 1e4. A common slope is used because with a slope per trait the
# starting values (least squares, then PPCA of the residuals) are already the optimum and
# the optimizer has nothing to do. Here the fit without the verdict stops on `x_tol` after
# one or two iterations, 0.34 (scaled) and 3.9 (shifted) log-likelihood units short, and is
# reported converged (Julia 1.13.5, 23 Dec 2026).
@testset "Gaussian covariate fit: more than 100 parameters, same verdict in other units (#1632)" begin
    p, n = 51, 60
    rng = Xoshiro(4043)
    x = randn(rng, n)
    Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.6 .* randn(rng, p, 1)) * randn(rng, 1, n) .+
        0.5 .* x' .+ 0.5 .* randn(rng, p, n)
    design(xv) = begin
        X = zeros(p, n, p + 1)
        for t in 1:p
            X[t, :, t] .= 1
        end
        X[:, :, p + 1] .= xv'
        X
    end
    fit1 = fit_gaussian_gllvm(Y; K = 1, X = design(x))
    @test length(Optim.minimizer(fit1.optim_result)) > GLLVModels._GAUSSIAN_STOP_GAIN_DENSE_MAX
    @test fit1.converged
    for (m, s) in ((0.0, 1e4), (1e4, 1.0))
        f = fit_gaussian_gllvm(Y; K = 1, X = design(m .+ s .* x))
        @test f.converged
        @test f.n_iter > 2
        @test isapprox(f.logLik, fit1.logLik; atol = 2e-6)
        @test isapprox(f.pars.β[p + 1] * s, fit1.pars.β[p + 1]; atol = 1e-3)
    end
end

# The `X_lv` route does not continue a stop, so above `_GAUSSIAN_STOP_GAIN_DENSE_MAX`
# parameters it accepts a diagonal gain of at most `_GAUSSIAN_STOP_GAIN_TOL`: this fit (139
# parameters) is at its optimum with a diagonal gain of 1.1e-12, just above the stricter
# limit of the profile route, and must stay converged. In other units it stops far short.
@testset "Gaussian latent-covariate fit: more than 100 parameters (#1632)" begin
    p, n, K = 45, 90, 2
    rng = Xoshiro(660002)
    xl = randn(rng, n, 2)
    randn(rng, n)
    z = randn(rng, K, n) .+ (0.6 .* randn(rng, K, 2)) * xl'
    Y = (0.4 .+ 0.4 .* randn(rng, p)) .+ (0.7 .* randn(rng, p, K)) * z .+
        0.5 .* randn(rng, p, n)
    X = zeros(p, n, p)
    for t in 1:p
        X[t, :, t] .= 1
    end
    fit1 = fit_gaussian_gllvm(Y; K = K, X = X, X_lv = xl)
    @test length(Optim.minimizer(fit1.optim_result)) > GLLVModels._GAUSSIAN_STOP_GAIN_DENSE_MAX
    @test fit1.converged
    short = fit_gaussian_gllvm(1e-4 .* Y; K = K, X = X, X_lv = 1e4 .* xl)
    @test short.logLik + n * p * log(1e-4) < fit1.logLik - 1
    @test !short.converged
end

# Where the verdict is computed (#1632): each block of regression coefficients on an
# orthonormal basis of its design. `_gaussian_design_triangle` gives the triangular factor R
# of the design (D / R has orthonormal columns), or `nothing` when there are more columns
# than rows or when a column is zero, not finite, or within sqrt(eps) of a combination of the columns before it. A least-squares
# objective with an intercept and a covariate shifted by 1e5 shows why: at a point whose slope
# is 0.01 off, with the best intercept for that slope, the diagonal gain in the fit's own
# coordinates is below `_GAUSSIAN_STOP_GAIN_FAST` and passes, although 1.6e-3 is still to gain;
# in the judging coordinates both forms of the gain give the true value.
@testset "judging coordinates: an offset covariate does not hide a slope stopped short (#1632)" begin
    tol, fast = GLLVModels._GAUSSIAN_STOP_GAIN_TOL, GLLVModels._GAUSSIAN_STOP_GAIN_FAST
    n = 40
    x = collect(range(-1.5, 1.5; length = n))
    y = 0.3 .+ 0.5 .* x .+ 0.1 .* sin.(7 .* (1:n))
    a, s = [ones(n) x] \ y
    m = 1e5
    D = [ones(n) x .+ m]
    q(b) = 0.5 * sum(abs2, y .- D * b)
    best = [a - m * s, s]
    d = 0.01
    short = [a - m * (s - d), s - d]        # mean(x) = 0: the best intercept for slope s - d
    gain = 0.5 * d^2 * sum(abs2, x)
    @test isapprox(q(short) - q(best), gain; rtol = 1e-4)
    @test gain > 1000 * tol
    @test first(GLLVModels._gaussian_stop_gain(q, short)) < fast
    @test GLLVModels._gaussian_stop_ok(q, short)[1]
    R = GLLVModels._gaussian_design_triangle(D)
    @test istriu(R)
    @test isapprox((D / R)' * (D / R), I(2); atol = 1e-6)
    blocks = ((1:2, R, inv(R)),)
    qz(z) = q(GLLVModels._gaussian_fit_coords(z, blocks))
    zs = GLLVModels._gaussian_judging_coords(short, blocks)
    @test isapprox(GLLVModels._gaussian_fit_coords(zs, blocks), short; rtol = 1e-10)
    @test isapprox(first(GLLVModels._gaussian_stop_gain(qz, zs)), gain; rtol = 1e-3)
    @test isapprox(first(GLLVModels._gaussian_stop_gain(qz, zs; dense = false)), gain; rtol = 1e-3)
    @test !GLLVModels._gaussian_stop_ok(qz, zs)[1]
    @test GLLVModels._gaussian_stop_ok(qz, GLLVModels._gaussian_judging_coords(best, blocks))[1]
    # no blocks: the judging coordinates are the fit's own
    @test GLLVModels._gaussian_judging_coords(short, ()) == short
    @test GLLVModels._gaussian_fit_coords(short, ()) == short
    # the scale of a column is no obstacle; a column that cannot be told from the others is
    @test GLLVModels._gaussian_design_triangle([ones(n) 1e6 .* x]) !== nothing
    @test GLLVModels._gaussian_design_triangle([ones(n) 1e-6 .* x]) !== nothing
    @test GLLVModels._gaussian_design_triangle([ones(n) x .+ 1e7]) !== nothing
    @test GLLVModels._gaussian_design_triangle([ones(n) x .+ 1e9]) === nothing
    @test GLLVModels._gaussian_design_triangle([x x]) === nothing
    @test GLLVModels._gaussian_design_triangle([ones(n) zeros(n)]) === nothing
    @test GLLVModels._gaussian_design_triangle([ones(n) fill(NaN, n)]) === nothing
    @test GLLVModels._gaussian_design_triangle(randn(Xoshiro(1), 3, 5)) === nothing
end

# The quantity behind the verdict: on a quadratic it is exactly the decrease still to be had,
# it does not change when a parameter changes units, and a coordinate with no slope to speak
# of (a variance at its boundary; curvature of either sign) adds nothing. The second value is
# the curvature scale of each parameter, 1 / sqrt|H_ii|.
@testset "predicted remaining gain: exact on a quadratic, free of units (#1632)" begin
    A = [2.0 0.3; 0.3 1.0]
    b = [1.0, -2.0]
    q(x) = 0.5 * dot(x, A * x) - dot(b, x)
    x0 = [0.3, -0.4]
    gain = q(x0) - q(A \ b)
    stop_gain(f, x; kw...) = first(GLLVModels._gaussian_stop_gain(f, x; kw...))
    @test gain > 1
    @test isapprox(stop_gain(q, x0), gain; rtol = 1e-10)
    @test stop_gain(q, A \ b) <= 1e-20
    @test GLLVModels._gaussian_stop_gain(q, x0)[2] ≈ [1 / sqrt(2.0), 1.0]
    w = [1e4, 1e-4]
    @test isapprox(stop_gain(z -> q(z ./ w), x0 .* w), gain; rtol = 1e-8)
    for sgn in (1.0, -1.0)
        dead(x) = q(x[1:2]) + sgn * 1e-14 * exp(x[3])
        @test isapprox(stop_gain(dead, [x0; -5.0]), gain; rtol = 1e-10)
    end
    @test stop_gain(x -> NaN * sum(x), x0) == Inf
    # Diagonal form (more than `_GAUSSIAN_STOP_GAIN_DENSE_MAX` parameters): exact when the
    # parameters are uncorrelated, free of units, never more than length(x) times the dense
    # value, and the same curvature scale.
    D = [2.0, 0.5]
    qd(x) = 0.5 * dot(x, D .* x) - dot(b, x)
    @test isapprox(stop_gain(qd, x0; dense = false), qd(x0) - qd(b ./ D); rtol = 1e-10)
    @test isapprox(stop_gain(z -> qd(z ./ w), x0 .* w; dense = false), qd(x0) - qd(b ./ D); rtol = 1e-8)
    @test 0 < stop_gain(q, x0; dense = false) <= 2 * gain
    @test isapprox(stop_gain(z -> q(z ./ w), x0 .* w; dense = false), stop_gain(q, x0; dense = false); rtol = 1e-8)
    @test GLLVModels._gaussian_stop_gain(q, x0; dense = false)[2] ≈ [1 / sqrt(2.0), 1.0]
    @test stop_gain(x -> NaN * sum(x), x0; dense = false) == Inf
    # Which form was used: the dense one here, the diagonal one when asked for or when the
    # diagonal gain is already at most `_GAUSSIAN_STOP_GAIN_FAST` (no Hessian is taken then).
    @test GLLVModels._gaussian_stop_gain(q, x0)[3]
    @test !GLLVModels._gaussian_stop_gain(q, x0; dense = false)[3]
    @test !GLLVModels._gaussian_stop_gain(q, A \ b)[3]
end

# The verdict. A stop passes on a dense gain of at most `_GAUSSIAN_STOP_GAIN_TOL`, or without a
# Hessian on a diagonal gain of at most `_GAUSSIAN_STOP_GAIN_FAST`. The second limit is far
# below the first because the diagonal form cannot see correlation: for two parameters with
# correlation 1 - 1e-6 and a slope along the narrow direction, the diagonal gain is 1e6 times
# too small. That stop has a diagonal gain 100 times the fast limit, still far below
# `_GAUSSIAN_STOP_GAIN_TOL`, and must be refused.
@testset "verdict on the predicted gain: a narrow valley is not passed on the diagonal (#1632)" begin
    tol, fast = GLLVModels._GAUSSIAN_STOP_GAIN_TOL, GLLVModels._GAUSSIAN_STOP_GAIN_FAST
    @test fast < tol
    A = [2.0 0.3; 0.3 1.0]
    b = [1.0, -2.0]
    q(x) = 0.5 * dot(x, A * x) - dot(b, x)
    @test !GLLVModels._gaussian_stop_ok(q, [0.3, -0.4])[1]
    @test GLLVModels._gaussian_stop_ok(q, A \ b)[1]
    @test GLLVModels._gaussian_stop_ok(q, [0.3, -0.4])[2] ≈ [1 / sqrt(2.0), 1.0]
    rho = 1 - 1e-6
    C = [1.0 rho; rho 1.0]
    valley(x) = 0.5 * dot(x, C * x)
    d = 100 * fast
    xv = C \ (sqrt(d) .* [1.0, -1.0])
    dgain, _, dense = GLLVModels._gaussian_stop_gain(valley, xv; dense = false)
    @test !dense
    @test isapprox(dgain, d; rtol = 1e-6)
    @test dgain < tol
    fgain, _, dense = GLLVModels._gaussian_stop_gain(valley, xv)
    @test dense
    @test isapprox(fgain, valley(xv); rtol = 1e-6)
    @test fgain > tol
    @test !GLLVModels._gaussian_stop_ok(valley, xv)[1]
    # the same point in other units of the two parameters
    w = [1e4, 1e-4]
    @test !GLLVModels._gaussian_stop_ok(z -> valley(z ./ w), xv .* w)[1]
    # at a tenth of the fast limit the stop passes without a Hessian
    xs = C \ (sqrt(fast / 10) .* [1.0, -1.0])
    @test !GLLVModels._gaussian_stop_gain(valley, xs)[3]
    @test GLLVModels._gaussian_stop_ok(valley, xs)[1]
    # above the size limit only the diagonal gain is taken, against the limit the caller gives
    m = GLLVModels._GAUSSIAN_STOP_GAIN_DENSE_MAX + 1
    bowl(v) = sum(abs2, v) / 2
    at(gain) = [sqrt(2 * gain); zeros(m - 1)]
    tol = GLLVModels._GAUSSIAN_STOP_GAIN_TOL
    @test !GLLVModels._gaussian_stop_ok(bowl, at(1e-9))[1]
    @test GLLVModels._gaussian_stop_ok(bowl, at(1e-9); diagonal_tol = tol)[1]
    @test !GLLVModels._gaussian_stop_ok(bowl, at(1e-5); diagonal_tol = tol)[1]
end

# A continuation solve can reach a trial point whose covariance cannot be factorised. The fit
# in hand is then returned as not converged, not an error. It was seen on Julia 1.10.14 after
# the mode search of a `has_phy_unique` fit with `has_diag`, where the source before that
# search returns a fit. Here the objective itself fails beyond a wall between the stop and the
# minimum, once for each of the two kinds of continuation.
@testset "Gaussian stop: a continuation that cannot be factorised keeps the fit" begin
    wall(f, at) = x -> x[1] > at ? throw(PosDefException(1)) : f(x)
    judge(nll, x0, g_tol, opts; first = nll) = begin
        stages = GLLVModels.OptimizerStage[]
        res = Optim.optimize(first, x0, LBFGS(), opts; autodiff = :forward)
        @test Optim.converged(res)
        out = GLLVModels._gaussian_judge_stop!(stages, nll, res, (), LBFGS(), (;);
                                               g_tol = g_tol, iterations = 500)
        (res, out...)
    end
    # the gradient test is met at the start, 5e-3 short of the minimum: scaled continuation
    flat(x) = 0.5e-8 * (x[1] - 1000)^2
    res, kept, x, ok, _ = judge(wall(flat, 1.0), [0.0], 1e-4, Optim.Options(g_tol = 1e-4))
    @test kept === res
    @test x == [0.0]
    @test !ok
    # a stop on `x_abstol` after one step: continuation on the gradient test. That first
    # solve is made without the wall and stops before it
    banana(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
    early = Optim.Options(g_tol = 1e-8, x_abstol = 1e3)
    res, kept, x, ok, _ = judge(wall(banana, 0.0), [-1.2, 1.0], 1e-8, early; first = banana)
    @test Optim.minimizer(res)[1] < 0
    @test kept === res
    @test x == Optim.minimizer(res)
    @test !ok
    # without the wall both are continued to the minimum
    @test judge(flat, [0.0], 1e-4, Optim.Options(g_tol = 1e-4))[4]
    @test judge(banana, [-1.2, 1.0], 1e-8, early)[4]
    # any other error is not hidden
    broken(x) = x[1] > 1 ? throw(ArgumentError("other")) : flat(x)
    @test_throws ArgumentError judge(broken, [0.0], 1e-4, Optim.Options(g_tol = 1e-4))
end
