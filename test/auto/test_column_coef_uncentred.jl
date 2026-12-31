# A constant added to a predictor does not change a column-coefficient model whose coefficients
# are correlated (`|`) and include an intercept: b₀ + b₁(x + s) = (b₀ + s b₁) + b₁ x. The fit
# used to stop up to 84 log-likelihood units short with `converged = true` when the mean of the
# predictor was far from zero.
using Test, GLLVModels, LinearAlgebra, Random

function _ccu_data(seed; r = 1)
    rng = Xoshiro(seed)
    p, n = 6, 30
    x = randn(rng, n, r)
    B = randn(rng, p, 1 + r) .* [1.0 fill(0.6, 1, r)]
    return B * [ones(n) x]' .+ 0.5 .* randn(rng, p, n), x
end

@testset "column coefficients: predictors far from zero" begin
    one_x = column_coef(:(1 + x | trait))
    @testset "seed $seed, fixed slope $slope" for seed in 1:6, slope in (false, true)
        Y, x = _ccu_data(seed)
        design(z) = slope ? [ones(size(z, 1)) z] : nothing
        fit(z) = fit_gaussian_column_coef(Y, z, one_x; fixed = design(z))
        a = fit(x)
        @test a.converged
        for s in (-300.0, 100.0, 2000.0)
            b = fit(x .+ s)
            @test b.converged
            @test b.loglik ≈ a.loglik atol = 1e-6
            @test b.sigma_eps ≈ a.sigma_eps rtol = 1e-5
            T = [1 -s; 0 1]                                 # b₀ at the new origin of x
            @test b.Sigma ≈ T * a.Sigma * T' rtol = 1e-4
            @test b.beta[end] ≈ a.beta[end] atol = 1e-5
            @test b.table.StdErr[end] ≈ a.table.StdErr[end] rtol = 1e-4
            slope && @test b.beta[1] ≈ a.beta[1] - s * a.beta[2] atol = 1e-5 * abs(s)
        end
    end

    @testset "two predictors" begin
        Y, x = _ccu_data(3; r = 2)
        term = column_coef(:(1 + x + z | trait))
        names = ["x", "z"]
        a = fit_gaussian_column_coef(Y, x, term; predictor_names = names)
        b = fit_gaussian_column_coef(Y, x .+ [500 -2000], term; predictor_names = names)
        @test b.converged
        @test b.loglik ≈ a.loglik atol = 1e-6
        @test b.Sigma[2:3, 2:3] ≈ a.Sigma[2:3, 2:3] rtol = 1e-4
    end

    @testset "models that do depend on the origin of x keep doing so" begin
        Y, x = _ccu_data(3)
        for f in (:(1 + x || trait), :(0 + x | trait))
            term = column_coef(f)
            a, b = (fit_gaussian_column_coef(Y, z, term) for z in (x, x .+ 5))
            @test abs(a.loglik - b.loglik) > 0.1
        end
    end
end
