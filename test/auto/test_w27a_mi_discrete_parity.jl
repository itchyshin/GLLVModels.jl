module TestW27AMiDiscreteParity

using Test, Random, GLLVModels
using Distributions: Poisson

@testset "Discrete missing predictor API parity" begin
    rng = Random.Xoshiro(2701)
    x = repeat([1, 2, 3, 1, 2, 3, missing], 6)
    n = length(x)
    Y = Matrix{Union{Missing,Float64}}(randn(rng, 2, n))
    Y[1, 2] = missing
    Y[2, 7] = NaN
    Z = randn(rng, n, 1)

    for pred in (:categorical, :cumulative_logit)
        @testset "$pred" begin
            f = fit_mi_discrete_gllvm(Y, x, Z; predictor = pred, levels = [3, 1, 2])
            @test StatsAPI.loglikelihood(f) == f.loglik
            @test StatsAPI.coef(f) == f.coefficients
            @test StatsAPI.coef(f) !== f.coefficients
            @test StatsAPI.nobs(f) == 2n - 2
            # Two intercepts, two slopes, two contrasts, sigma, two logits or cutpoints.
            @test StatsAPI.dof(f) == length(f.coefficients) == 9
            @test StatsAPI.aic(f) ≈ -2f.loglik + 18
            @test StatsAPI.bic(f) ≈ -2f.loglik + 9log(2n - 2)
            @test GLLVModels.isconverged(f) === f.converged
            @test size(f.beta_x) == (pred === :categorical ? (1, 2) : (0,))
            @test length(f.cutpoints) == (pred === :categorical ? 0 : 2)
            for part in ("MiDiscreteFit", "predictor=:$pred", "levels=3", "missing_units=6",
                         "loglik=$(f.loglik)", "converged=$(f.converged)")
                @test occursin(part, sprint(show, f))
            end

            m = imputed(f)
            a = imputed(f; rows = "all")
            @test isequal(m, imputed(f; rows = "missing"))
            @test isequal(a, imputed(f; rows = :all))
            @test m.level == findall(ismissing, x)
            @test a.level == collect(1:n)
            @test a.observed == .!ismissing.(x)
            @test !any(m.observed)
            @test all(==(:x), a.variable)
            @test all(isnan, a.std_error)
            @test all(==(:discrete_no_se), a.uncertainty_status)
            @test all(==(:observed), a.source[a.observed])
            @test a.estimate[1:3] == [2, 3, 1]
            @test a.estimate[m.level] == m.estimate
            if pred === :categorical
                @test m.estimate == argmax.(eachrow(f.state_probs))
                @test all(==(:conditional_modal_category), m.source)
            else
                @test m.estimate ≈ f.state_probs * [1, 2, 3]
                @test all(==(:conditional_expected_score), m.source)
            end
            @test_throws "rows must be" imputed(f; rows = :other)

            old = MiDiscreteFit((getfield(f, i) for i in 1:15)...)
            @test isequal(imputed(old), m)
            @test_throws "observed response count unavailable" nobs(old)
            @test_throws "observed response count unavailable" bic(old)
            @test_throws "observed category codes unavailable" imputed(old; rows = :all)
            if pred === :categorical
                old.state_probs[1, :] .= (0.45, 0.45, 0.1)
                @test imputed(old).estimate[1] == 1
            end
        end
    end

    @testset "complete predictor and defaults" begin
        f = fit_mi_discrete_gllvm(Y, coalesce.(x, 1))
        @test f.predictor === :categorical
        @test isempty(imputed(f).estimate)
        @test all(imputed(f; rows = :all).observed)
        @test dof(f) == 7
    end

    @testset "invalid inputs" begin
        fit = fit_mi_discrete_gllvm
        @test_throws "length(x)" fit(Y, x[2:end])
        @test_throws "at least one trait" fit(Y[1:0, :], x)
        @test_throws "no observed values" fit(Y, fill(missing, n))
        @test_throws "no observed values" fit(Y, fill(NaN, n))
        @test_throws "at least three levels" fit(Y, replace(x, 3 => 2))
        @test_throws "not among" fit(Y, x; levels = [1, 2, 4])
        @test_throws "absent" fit(Y, x; levels = 1:4)
        @test_throws "distinct" fit(Y, x; levels = [1, 2, 3, 3])
        for bad in (missing, NaN)
            @test_throws "levels cannot contain" fit(Y, x; levels = [1, 2, 3, bad])
            @test_throws "fully observed" fit(Y, x, fill(bad, n, 1))
            @test_throws "fully observed" fit(Y, x, nothing, fill(bad, n, 1))
        end
        for bad in (Inf, -Inf)
            @test_throws "categories must be finite" fit(Y, [bad; x[2:end]])
            @test_throws "observed Y values must be finite" fit(fill(bad, 2, n), x)
            @test_throws "fully observed and finite" fit(Y, x, fill(bad, n, 1))
            @test_throws "fully observed and finite" fit(Y, x, nothing, fill(bad, n, 1))
        end
        @test_throws "latent must be 0" fit(Y, x; latent = 1)
        @test_throws "only family = Normal()" fit(Y, x; family = Poisson())
        @test_throws "predictor must be" fit(Y, x; predictor = :binary)
        @test_throws "iterations must be nonnegative" fit(Y, x; iterations = -1)
        for bad in (NaN, Inf, -1.0)
            @test_throws "g_tol must be finite and nonnegative" fit(Y, x; g_tol = bad)
        end
        # These keywords are outside this Gaussian, unweighted ML route.
        @test_throws MethodError fit(Y, x; d = 1)
        @test_throws MethodError fit(Y, x; weights = ones(n))
        @test_throws MethodError fit(Y, x; priors = [1.0])
    end
end

end
