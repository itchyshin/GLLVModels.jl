using GLLVModels, Test, Random, LinearAlgebra

# fit_gaussian_column_coef depended on the units of the predictors. The covariance starts are
# coefficient SDs equal to 0.25, 0.5 and 1 times the residual SD, whatever the scale of x, so
# with x in units of 1e-6 every start sat on a flat part of the likelihood: the fit came back
# `converged = true` with Σ ≈ 0 and a log-likelihood 37 units below the optimum on this design,
# and the fixed-effect standard errors were NaN. At 1e-9 the overlap check read the tiny column
# as zero and refused the model ("Fixed effects already span ..."). The model is exactly
# equivariant: x → c x gives Σ → Σ / c² on that basis column and the same log-likelihood, fixed
# effects and standard errors. gllvmTMB returns the optimum at x × 1e6.

@testset "fit_gaussian_column_coef does not depend on the units of the predictors" begin
    rng = MersenneTwister(21)
    p, n = 6, 60
    x = randn(rng, n)
    b = 0.5 .* randn(rng, p)
    Y = 0.3 .+ b * x' .+ 0.7 .* randn(rng, p, n)

    for (bar, intercept) in ((:(0 + x | trait), false), (:(1 + x | trait), true),
                             (:(1 + x || trait), true))
        @testset "$bar" begin
            term = column_coef(bar)
            ref = fit_gaussian_column_coef(Y, x, term)
            @test isfinite(ref.table.StdErr[1])
            for c in (1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9)
                f = fit_gaussian_column_coef(Y, c .* x, term)    # 1e-9 was refused, 1e-6 collapsed
                D = intercept ? Diagonal([1.0, c]) : Diagonal([c])
                @test f.loglik ≈ ref.loglik atol = 1e-6
                @test D * f.Sigma * D ≈ ref.Sigma atol = 1e-6
                @test f.beta ≈ ref.beta rtol = 1e-6
                @test f.sigma_eps ≈ ref.sigma_eps rtol = 1e-6
                @test f.table.StdErr ≈ ref.table.StdErr rtol = 1e-5   # was NaN at small units
            end
        end
    end

    @testset "two predictors in different units" begin
        x2 = randn(rng, n)
        Y2 = Y .+ (0.4 .* randn(rng, p)) * x2'
        term = column_coef(:(0 + x1 + x2 | trait))
        ref = fit_gaussian_column_coef(Y2, hcat(x, x2), term)
        c1, c2 = 1e-6, 1e4
        f = fit_gaussian_column_coef(Y2, hcat(c1 .* x, c2 .* x2), term)
        D = Diagonal([c1, c2])
        @test f.loglik ≈ ref.loglik atol = 1e-6
        @test D * f.Sigma * D ≈ ref.Sigma atol = 1e-6
        @test extract_Sigma(f; level = :column_coef).Sigma == f.Sigma
        @test f.table.StdErr ≈ ref.table.StdErr rtol = 1e-5
    end

    @testset "an intercept-only basis is untouched" begin
        Yi = Y .+ randn(rng, p)                       # trait-specific intercepts
        f = fit_gaussian_column_coef(Yi, column_coef(:(1 | trait)))
        @test isfinite(f.loglik) && f.Sigma[1, 1] > 0.1
    end
end
