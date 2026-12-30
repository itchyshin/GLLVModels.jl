using GLLVModels, Test, Random, LinearAlgebra
using Distributions: Beta, Normal, ccdf

# `coef_table` reports a log-scale parameter (dispersion, standard deviation) on its
# natural scale, so its standard error must be the delta-method one, estimate * se(log),
# not the log-scale `se` that `confint` returns (#2336).

function _check_log_rows(ct, ci, idx)
    @test ct.estimate == ci.estimate
    @test all(isfinite, ci.se[idx])
    @test ct.std_error[idx] ≈ ci.estimate[idx] .* ci.se[idx] rtol = 1e-12
    # A positive parameter has no test against zero.
    @test all(isnan, ct.z[idx]) && all(isnan, ct.pvalue[idx])
    other = setdiff(eachindex(ci.se), idx)
    @test isequal(ct.std_error[other], ci.se[other])
    fin = filter(i -> isfinite(ci.se[i]) && ci.se[i] > 0, other)
    @test !isempty(fin)
    @test ct.z[fin] ≈ ci.estimate[fin] ./ ci.se[fin] rtol = 1e-12
    @test ct.pvalue[fin] ≈ 2 .* ccdf.(Normal(), abs.(ct.z[fin])) rtol = 1e-12
    # The bounds are formed on the log scale and are not touched.
    @test isequal(ct.lower, ci.lower) && isequal(ct.upper, ci.upper)
end

@testset "coef_table: natural-scale SE for log-scale parameters (#2336)" begin
    Random.seed!(2336)
    p, n = 4, 120
    Λ = [0.7, -0.5, 0.4, 0.6]
    η = [0.2, -0.3, 0.4, 0.0] .+ Λ * randn(n)'

    @testset "Beta phi (family route)" begin
        Y = [clamp(rand(Beta(8 / (1 + exp(-η[t, s])), 8 / (1 + exp(η[t, s])))), 1e-6, 1 - 1e-6)
             for t in 1:p, s in 1:n]
        fit = fit_gllvm(Y; family = Beta(), K = 1)
        ci = confint(fit, Y)
        idx = findall(startswith("phi"), ci.term)
        @test length(idx) >= 1
        _check_log_rows(coef_table(fit, Y), ci, idx)
        sub = coef_table(fit, Y; parm = "phi")
        @test sub.std_error ≈ ci.estimate[idx] .* ci.se[idx] rtol = 1e-12
    end

    @testset "Gaussian sigma_eps (packed route)" begin
        Y = η .+ 3.0 .* randn(p, n)
        fit = fit_gaussian_gllvm(Y; K = 1)
        ci = confint(fit, Y)
        idx = findall(==("sigma_eps"), ci.term)
        @test length(idx) == 1
        _check_log_rows(coef_table(fit, Y), ci, idx)
    end
end
