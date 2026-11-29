# Issue #131: communality() defaults to the R (gllvmTMB) tier-local denominator;
# the old full-site denominator is kept under denominator = :full_site.
using Test
using GLLVModels, Random, LinearAlgebra

@testset "#131 communality denominator: tier_local default, full_site opt-in" begin
    Random.seed!(131)
    p, n, K = 4, 200, 1
    Λ = 0.8 .* randn(p, K)
    Y = Λ * randn(K, n) .+ 0.5 .* randn(p, n)

    # has_diag = false: tier-local total = ΛΛ' (no σ_eps²), full-site adds σ_eps².
    fit = fit_gaussian_gllvm(Y; K = K)
    ΛΛt = diag(fit.pars.Λ * fit.pars.Λ')
    Σ = sigma_y_site(fit)
    c_full = [ΛΛt[t] / Σ[t, t] for t in 1:p]
    @test all(c_full .< 0.999)                       # denominators genuinely differ
    @test communality(fit) ≈ ones(p) atol = 1e-12    # tier-local default
    @test communality(fit; denominator = :tier_local) ≈ communality(fit)
    @test communality(fit; denominator = :full_site) ≈ c_full atol = 1e-12
    @test extract_communality(fit; level = :unit) ≈ communality(fit) atol = 1e-12
    @test extract_communality(fit; level = :total) ≈ c_full atol = 1e-12
    @test GLLVModels._communality_packed(fit.pars.θ_packed, GLLVModels._derived_spec(fit), 1) ≈
          communality(fit)[1] atol = 1e-12
    @test GLLVModels._communality_packed(fit.pars.θ_packed, GLLVModels._derived_spec(fit), 1;
                                         denominator = :full_site) ≈ c_full[1] atol = 1e-12
    @test_throws ArgumentError communality(fit; denominator = :bogus)

    # has_diag = true, K_W = 0: only the sum of the diagonal terms is identified,
    # so tier-local folds it in (#701) and both denominators coincide.
    fitd = fit_gaussian_gllvm(Y; K = K, has_diag = true, iterations = 80)
    @test communality(fitd) ≈ communality(fitd; denominator = :full_site) atol = 1e-12
end
