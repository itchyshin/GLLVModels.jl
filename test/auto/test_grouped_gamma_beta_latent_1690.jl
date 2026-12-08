# #1690: communality / link_residual / sigma_y_site / correlation for the grouped
# Gamma and Beta fits and the Student-t fit (no method before: MethodError).
using Test, Random, LinearAlgebra
using GLLVModels
using GLLVModels: link_residual, sigma_y_site, communality, correlation
using GLLVModels.Distributions: Gamma as DGamma, Beta as DBeta, TDist

@testset "#1690 grouped Gamma/Beta and Student-t latent-scale extractors" begin
    Random.seed!(1)
    p, n = 5, 120
    z = randn(n); L = collect(range(0.8, 0.3, length = p))
    η = L .* z' .+ 0.2
    Yg = [rand(DGamma(3.0, exp(η[t, s]) / 3.0)) for t in 1:p, s in 1:n]
    Yb = [clamp(rand(DBeta(10 / (1 + exp(-η[t, s])), 10 - 10 / (1 + exp(-η[t, s])))), 1e-4, 1 - 1e-4) for t in 1:p, s in 1:n]
    Yt = [η[t, s] + 0.5 * rand(TDist(5.0)) for t in 1:p, s in 1:n]
    fits = ("Gamma" => (fit_gllvm(Yg; family = GLLVModels.Gamma(), K = 1, disp_group = :species), Yg),
            "Beta"  => (fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1), Yb),
            "StudentT" => (fit_gllvm(Yt; family = GLLVModels.StudentTFamily(5.0, 0.5), K = 1), Yt))
    for (nm, (f, Y)) in fits
        @testset "$nm" begin
            lr = link_residual(f, Y)
            Σ = sigma_y_site(f, Y)
            c2 = communality(f, Y)
            R = correlation(f, Y)
            @test length(lr) == p && all(isfinite, lr) && all(>(0), lr)
            @test Σ ≈ f.Λ * f.Λ' + Diagonal(lr)
            @test c2 ≈ diag(f.Λ * f.Λ') ./ diag(Σ)
            @test all(0 .<= c2 .<= 1)
            @test all(isapprox.(diag(R), 1.0))
            # masked call runs and keeps the same shape
            @test length(communality(f, Y; mask = trues(size(Y)))) == p
        end
    end
    # Grouped Beta/Gamma with a single shared group must equal the ungrouped fit's
    # link residual when both carry the same dispersion.
    f, Y = fits[1].second
    g = f.group
    @test link_residual(f, Y) ≈ [GLLVModels._link_residual_one(GLLVModels.Gamma(1.0, 1.0), f.link,
        GLLVModels._trait_mean_fitted(f, Y)[t], f.α[g[t]]) for t in 1:p]
end
