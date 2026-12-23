# link_residual / sigma_y_site / communality / correlation on a PoissonFit: a `Y` that
# carries `missing` (no mask) must give the same answer as the same data with the
# equivalent `mask`. On main the per-trait fitted mean was averaged over the missing
# cells too (getLV skipped them, the mean did not).
using GLLVModels, Test, Random, Distributions

@testset "PoissonFit link_residual: missing cells are not averaged into the trait mean" begin
    rng = MersenneTwister(21)
    p, n = 4, 40
    β = [1.2, 0.3, -0.4, 0.8]
    Λ = reshape([0.9, -0.6, 0.5, 0.7], p, 1)
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(β[t] + Λ[t, 1] * z[i]))) for t in 1:p, i in 1:n]
    M = trues(p, n)
    M[1, 1:12] .= false
    M[3, 20:30] .= false
    M[:, 35] .= false          # a site with no observed cell
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[.!M] .= missing

    fit = fit_gllvm(Y; family = Poisson(), K = 1, mask = M)
    @test fit.converged

    ref = link_residual(fit, Y; mask = M)
    @test all(isfinite, ref)
    @test link_residual(fit, Ym) ≈ ref rtol = 1e-12
    @test link_residual(fit, Ym; mask = M) ≈ ref rtol = 1e-12
    @test sigma_y_site(fit, Ym) ≈ sigma_y_site(fit, Y; mask = M) rtol = 1e-12
    @test communality(fit, Ym) ≈ communality(fit, Y; mask = M) rtol = 1e-12
    @test correlation(fit, Ym) ≈ correlation(fit, Y; mask = M) rtol = 1e-12

    # the value is the Poisson log-link residual log(1 + 1/μ̄) at the observed-cell mean
    Z = getLV(fit, Y; rotate = false, mask = M)
    μ = exp.(fit.β .+ fit.Λ * transpose(Z))
    μbar = [sum(μ[t, M[t, :]]) / count(M[t, :]) for t in 1:p]
    @test ref ≈ log1p.(1 ./ μbar) rtol = 1e-10

    # a fit made from the missing-carrying matrix itself
    fitm = fit_gllvm(Ym; family = Poisson(), K = 1)
    @test link_residual(fitm, Ym) ≈ link_residual(fitm, Y; mask = M) rtol = 1e-12
end

@testset "PoissonFit link_residual with X_lv: missing cells" begin
    rng = MersenneTwister(22)
    p, n = 4, 40
    x = randn(rng, n, 1)
    z = 0.5 .* x[:, 1] .+ randn(rng, n)
    β = [1.0, 0.4, 0.2, 0.9]
    Λ = reshape([0.8, -0.5, 0.6, 0.4], p, 1)
    Y = [rand(rng, Poisson(exp(β[t] + Λ[t, 1] * z[i]))) for t in 1:p, i in 1:n]
    M = trues(p, n)
    M[2, 1:10] .= false
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[.!M] .= missing
    fit = fit_gllvm(Y; family = Poisson(), K = 1, X_lv = x, mask = M)
    ref = link_residual(fit, Y; mask = M)
    @test all(isfinite, ref)
    @test link_residual(fit, Ym) ≈ ref rtol = 1e-12       # MethodError on main
    @test link_residual(fit, Ym; mask = M) ≈ ref rtol = 1e-12
    # A mask that marks a missing cell as observed is an error, never a count of 0.
    Mbad = copy(M)
    Mbad[2, 1] = true
    @test_throws ArgumentError link_residual(fit, Ym; mask = Mbad)
    @test_throws ArgumentError link_residual(fit, Ym; mask = trues(p, n))
end
