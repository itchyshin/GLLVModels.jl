using GLLVModels, Test, Random, Distributions, Statistics

# Deterministic small Poisson GLLVModels (p=4, K=1, n=120).
function _sim_poisson_ct(p, K, n; seed = 7)
    Random.seed!(seed)
    β = 0.5 .* randn(p) .+ 1.0
    Λ = 0.5 .* randn(p, K)
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n
        η = β .+ Λ * randn(K)
        for t in 1:p
            Y[t, s] = rand(Poisson(exp(η[t])))
        end
    end
    return Y
end

@testset "Summary / coefficient table" begin
    Y = _sim_poisson_ct(4, 1, 120; seed = 7)
    fit = fit_poisson_gllvm(Y; K = 1)
    ct = coef_table(fit, Y)

    @test ct isa GllvmCoefTable
    @test length(ct.term) == length(ct.estimate) == length(ct.pvalue)
    @test length(ct.term) == length(ct.std_error) == length(ct.z) ==
          length(ct.lower) == length(ct.upper)

    # Estimates exactly match the Wald confint estimates.
    ci = confint(fit, Y; method = :wald)
    @test ct.estimate == ci.estimate            # atol 0 (same source)

    # Finite-SE terms: bracketed bounds, valid p-values, z = estimate / se.
    fin = isfinite.(ct.std_error)
    @test any(fin)
    @test all(ct.lower[fin] .< ct.estimate[fin] .< ct.upper[fin])
    @test all(0 .<= ct.pvalue[fin] .<= 1)
    @test all(ct.z[fin] .≈ ct.estimate[fin] ./ ct.std_error[fin])

    # Non-finite SE ⇒ NaN z and p.
    @test all(isnan, ct.z[.!fin])
    @test all(isnan, ct.pvalue[.!fin])

    # parm passes through to confint.
    ct_b = coef_table(fit, Y; parm = "beta")
    @test length(ct_b.term) == 4
    @test all(startswith.(ct_b.term, "beta["))

    # show runs without error and prints the term names.
    str = sprint(show, MIME("text/plain"), ct)
    @test occursin("estimate", str)
    @test occursin(ct.term[1], str)
end

# The two-sided p-value is the upper tail, taken directly. `2 * (1 - cdf(|z|))` cancels
# to exactly 0 once |z| > 8.3, so a z of 9 (true p = 2.26e-19) was stored as p = 0.
# Reference values: R, `2 * pnorm(-abs(z))`.
@testset "coef_table: p-value keeps the upper tail for large |z|" begin
    ci = (term = ["a", "b", "c", "d"], estimate = [9.0, -20.0, 1.0, 0.0],
          se = [1.0, 1.0, 1.0, 1.0], lower = fill(-1.0, 4), upper = fill(1.0, 4))
    ct = GLLVModels._coef_table_from_ci(ci)
    @test ct.z == [9.0, -20.0, 1.0, 0.0]
    @test ct.pvalue[1] ≈ 2.2571768119076816e-19 rtol = 1e-10
    @test ct.pvalue[2] ≈ 5.5072482372124675e-89 rtol = 1e-10
    @test ct.pvalue[3] ≈ 0.31731050786291409 rtol = 1e-13
    @test ct.pvalue[4] == 1.0
    @test all(>(0), ct.pvalue)
end
