# #2281: fit_gllvm_speciescov(family = Normal()) ended in an internal MethodError.
# It now fits  y_ts = β_t + Σ_k X[t,s,k] B[t,k] + (Λ z_s)_t + ε_ts,  ε ~ N(0, σ²),
# by the closed-form Gaussian marginal.
using Test, GLLVModels, LinearAlgebra, Random, Statistics
using Distributions: MvNormal, Normal, logpdf
import ForwardDiff

const _G2281 = GLLVModels

# Marginal log-likelihood written out independently of the package, over observed cells.
function _ll2281(θ, Y, X, obs, K; nσ = 1)
    p, n = size(Y); q = size(X, 3)
    β = θ[1:p]; B = reshape(θ[(p + 1):(p + p * q)], p, q)
    Λ = _G2281.unpack_lambda(θ[(p + p * q + 1):(end - nσ)], p, K)
    σ = exp.(θ[(end - nσ + 1):end])
    Σ = Λ * Λ' + Diagonal(nσ == 1 ? fill(σ[1], p) .^ 2 : σ .^ 2)
    acc = zero(eltype(θ))
    for s in 1:n
        o = findall(view(obs, :, s))
        r = [Y[t, s] - β[t] - sum(X[t, s, k] * B[t, k] for k in 1:q) for t in o]
        C = cholesky(Symmetric(Σ[o, o]))
        acc -= (length(o) * log(2π) + logdet(C) + dot(r, C \ r)) / 2
    end
    return acc
end
_θ2281(f) = vcat(f.β, vec(f.B), _G2281.pack_lambda(f.Λ), log.(f.dispersion))

function _data2281(; p = 5, n = 400, seed = 2281, σ = fill(0.5, p))
    rng = Xoshiro(seed)
    X = repeat(reshape(randn(rng, n, 2), 1, n, 2), p, 1, 1)
    # Intercepts far outside the ±30 linear-predictor clamp of the Laplace families.
    β = [120.0, -75.0, 0.0, 2.0, 45.0]
    B = [0.8 -0.3; -0.5 0.6; 0.2 0.2; 0.0 -0.7; 1.0 0.4]
    λ = [0.9, 0.6, -0.5, 0.4, -0.3]
    z = randn(rng, n)
    Y = [β[t] + dot(view(X, t, s, :), view(B, t, :)) + λ[t] * z[s] + σ[t] * randn(rng)
         for t in 1:p, s in 1:n]
    return (; Y, X, β, B, λ, σ)
end

@testset "#2281 fit_gllvm_speciescov with Normal()" begin
    d = _data2281()
    p, n = size(d.Y); q = 2
    obs = trues(p, n)
    fit = _G2281.fit_gllvm_speciescov(d.Y; family = Normal(), X = d.X, K = 1)

    @testset "fit, recovery and stationarity" begin
        @test fit isa _G2281.GllvmSpeciesCovFit
        @test fit.converged
        @test fit.link isa _G2281.IdentityLink
        @test size(fit.B) == (p, q)
        @test maximum(abs, fit.B .- d.B) < 0.12
        @test maximum(abs, fit.β .- d.β) < 0.15
        @test maximum(abs, fit.Λ * fit.Λ' .- d.λ * d.λ') < 0.2
        @test abs(fit.dispersion - 0.5) < 0.05
        θ = _θ2281(fit)
        @test fit.loglik ≈ _ll2281(θ, d.Y, d.X, obs, 1) atol = 1e-6
        @test maximum(abs, ForwardDiff.gradient(v -> _ll2281(v, d.Y, d.X, obs, 1), θ)) < 1e-2
        @test _G2281.aic(fit) ≈ -2 * fit.loglik + 2 * (p + p * q + p + 1)
    end

    @testset "link keyword" begin
        same = _G2281.fit_gllvm_speciescov(d.Y; family = Normal(), X = d.X, K = 1,
                                           link = _G2281.IdentityLink())
        @test same.loglik ≈ fit.loglik atol = 1e-8
        @test_throws ArgumentError _G2281.fit_gllvm_speciescov(d.Y; family = Normal(),
            X = d.X, K = 1, link = _G2281.LogLink())
    end

    @testset "units and origin of X" begin
        raw = _G2281.fit_gllvm_speciescov(d.Y; family = Normal(), X = 1e4 .* d.X .+ 3e4, K = 1)
        @test raw.converged
        @test raw.loglik ≈ fit.loglik atol = 1e-4
        @test maximum(abs, 1e4 .* raw.B .- fit.B) < 1e-3
    end

    @testset "post-fit values are not clamped" begin
        Σ = fit.Λ * fit.Λ' + fit.dispersion^2 * I
        F = d.Y .- [fit.β[t] + dot(view(d.X, t, s, :), view(fit.B, t, :)) for t in 1:p, s in 1:n]
        Z = permutedims(fit.Λ' * (Σ \ F))
        @test _G2281.getLV(fit, d.Y, d.X; rotate = false) ≈ Z
        μ = (d.Y .- F) .+ fit.Λ * Z'
        @test _G2281.predict(fit, d.Y, d.X) ≈ μ
        @test _G2281.predict(fit, d.Y, d.X; type = :link) ≈ μ
        @test _G2281.fitted(fit, d.Y, d.X) ≈ μ
        @test maximum(abs, μ .- d.Y) < 5
    end

    @testset "Wald intervals" begin
        ci = _G2281.confint_speciescov(fit, d.Y, d.X)
        @test all(isfinite, ci.se)
        H = -ForwardDiff.hessian(v -> _ll2281(v, d.Y, d.X, obs, 1), _θ2281(fit))
        @test ci.se ≈ sqrt.(diag(inv(Symmetric(H)))) rtol = 1e-2
    end

    @testset "missing responses" begin
        Ym = Matrix{Union{Missing, Float64}}(d.Y)
        mask = trues(p, n)
        for s in 1:7:n
            Ym[mod1(s, p), s] = missing
            mask[mod1(s, p), s] = false
        end
        fm = _G2281.fit_gllvm_speciescov(Ym; family = Normal(), X = d.X, K = 1)
        @test fm.converged
        @test fm.loglik ≈ _ll2281(_θ2281(fm), d.Y, d.X, mask, 1) atol = 1e-6
        Z = _G2281.getLV(fm, Ym, d.X; rotate = false)
        o = findall(view(mask, :, 1))
        r = [d.Y[t, 1] - fm.β[t] - dot(view(d.X, t, 1, :), view(fm.B, t, :)) for t in o]
        Λo = fm.Λ[o, :]
        @test Z[1, :] ≈ (Λo' * Λo + fm.dispersion^2 * I) \ (Λo' * r)
        # Intervals leave the missing cells out too.
        ci = _G2281.confint_speciescov(fm, Ym, d.X)
        H = -ForwardDiff.hessian(v -> _ll2281(v, d.Y, d.X, mask, 1), _θ2281(fm))
        @test ci.se ≈ sqrt.(diag(inv(Symmetric(H)))) rtol = 1e-2
    end

    @testset "pervar = true: one residual SD per species" begin
        h = _data2281(σ = [0.3, 0.8, 0.5, 1.2, 0.6])
        fv = _G2281.fit_gllvm_speciescov(h.Y; family = Normal(), X = h.X, K = 1, pervar = true)
        @test fv.converged
        @test maximum(abs, fv.dispersion .- h.σ) < 0.1
        @test maximum(abs, fv.B .- h.B) < 0.2
        θ = _θ2281(fv)
        @test fv.loglik ≈ _ll2281(θ, h.Y, h.X, obs, 1; nσ = p) atol = 1e-6
        @test maximum(abs, ForwardDiff.gradient(v -> _ll2281(v, h.Y, h.X, obs, 1; nσ = p), θ)) < 1e-2
        @test _G2281.aic(fv) ≈ -2 * fv.loglik + 2 * (p + p * q + p + p)
        @test occursin("per-species", repr(fv))
        Σ = fv.Λ * fv.Λ' + Diagonal(fv.dispersion .^ 2)
        F = h.Y .- [fv.β[t] + dot(view(h.X, t, s, :), view(fv.B, t, :)) for t in 1:p, s in 1:n]
        @test _G2281.getLV(fv, h.Y, h.X; rotate = false) ≈ permutedims(fv.Λ' * (Σ \ F))
        ci = _G2281.confint_speciescov(fv, h.Y, h.X)
        H = -ForwardDiff.hessian(v -> _ll2281(v, h.Y, h.X, obs, 1; nσ = p), θ)
        @test length(ci.se) == length(θ)
        @test ci.se ≈ sqrt.(diag(inv(Symmetric(H)))) rtol = 1e-2
        @test_throws ArgumentError _G2281.fit_gllvm_speciescov(round.(abs.(h.Y));
            family = _G2281.Poisson(), X = h.X, K = 1, pervar = true)
    end

    @testset "fit_gllvm_cov refuses Normal() with a named route" begin
        for kw in ((;), (; link = _G2281.IdentityLink()))
            @test_throws ArgumentError _G2281.fit_gllvm_cov(d.Y; family = Normal(), X = d.X,
                                                            K = 1, kw...)
        end
    end
end
