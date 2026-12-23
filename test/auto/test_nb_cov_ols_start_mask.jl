using GLLVModels, Test, Random, LinearAlgebra
import Distributions
const GMO = GLLVModels

# The second start of `fit_nb_gllvm_grouped_cov` (`starts = :both`, the default) is a pooled
# least-squares fit of the covariates over every cell, unobserved ones included. A covariate may
# be NaN or Inf at an unobserved cell (the fitter's own check allows it, and the sibling Gamma,
# Beta and NB1 covariate fitters accept such an `X`): γ then came out NaN and the fit stopped
# with a linear algebra error. Only that case is changed. The objective has
# several local optima and the start picks one, so with finite covariates the start must stay
# what it was, bit for bit.

# The start as it was before the change (GLLVModels 7fe716a60), kept here as the reference.
function _reference_cov_ols_start(Z, X)
    p, n = size(Z); q = size(X, 3)
    zbar = vec(sum(Z; dims = 2)) ./ n
    Zc = Z .- zbar
    Xbar = sum(X; dims = 2) ./ n
    Xc = X .- Xbar
    A = zeros(q, q); b = zeros(q)
    for k in 1:q
        b[k] = sum(view(Xc, :, :, k) .* Zc)
        for l in k:q
            A[k, l] = A[l, k] = sum(view(Xc, :, :, k) .* view(Xc, :, :, l))
        end
    end
    γ = (Symmetric(A) + 1e-8 * I) \ b
    β = zbar .- [sum(γ[k] * Xbar[t, 1, k] for k in 1:q) for t in 1:p]
    R = copy(Zc)
    for k in 1:q
        R .-= γ[k] .* view(Xc, :, :, k)
    end
    return β, γ, R
end

@testset "NB2 grouped-cov: least-squares start with a mask" begin
    @testset "finite covariates: the start is unchanged, bit for bit" begin
        for seed in 1:20
            rng = MersenneTwister(seed)
            p, n, q = rand(rng, 4:8), rand(rng, (25, 40, 60)), rand(rng, 1:2)
            Z = randn(rng, p, n); X = randn(rng, p, n, q)
            msk = rand(rng, p, n) .>= 0.2
            Xbig = copy(X); Xbig[.!msk, :] .= 1e3
            for Xm in (X, Xbig)
                ref = _reference_cov_ols_start(Z, Xm)
                @test isequal(GMO._cov_ols_start(Z, Xm; mask = msk), ref)
                @test isequal(GMO._cov_ols_start(Z, Xm), ref)
            end
        end
    end

    @testset "non-finite covariate at unobserved cells" begin
        rng = MersenneTwister(1)
        p, n = 5, 30
        X = randn(rng, p, n, 2)
        β = randn(rng, p); γ = [0.7, -0.4]
        Z = [β[t] + γ[1] * X[t, i, 1] + γ[2] * X[t, i, 2] for t in 1:p, i in 1:n]
        msk = trues(p, n)
        for (t, i) in ((1, 3), (2, 7), (2, 8), (4, 30), (5, 1))
            msk[t, i] = false
        end
        Zm = copy(Z); Zm[.!msk] .= 123.0          # placeholder responses
        for bad in (NaN, Inf, -Inf)
            Xm = copy(X); Xm[.!msk, 1] .= bad      # the second covariate stays finite
            Zin, Xin = copy(Zm), copy(Xm)
            β̂, γ̂, R = GMO._cov_ols_start(Zm, Xm; mask = msk)
            @test γ̂ ≈ γ atol = 1e-6
            @test β̂ ≈ β atol = 1e-6
            @test maximum(abs, R) < 1e-6
            @test isequal(Zm, Zin) && isequal(Xm, Xin)   # the inputs are not modified
        end
    end

    @testset "fit with a non-finite covariate at unobserved cells" begin
        rng = MersenneTwister(2)
        p, n, K = 5, 60, 1
        Λ = 0.4 .* randn(rng, p, K)
        X = randn(rng, p, n, 1)
        η = 1.0 .+ Λ * randn(rng, K, n) .+ 0.5 .* X[:, :, 1]
        Y = [rand(rng, Distributions.Poisson(exp(η[t, i]) * rand(rng, Distributions.Gamma(3.0, 1 / 3.0))))
             for t in 1:p, i in 1:n]
        msk = trues(p, n)
        for _ in 1:12
            msk[rand(rng, 1:p), rand(rng, 1:n)] = false
        end
        # Reference: finite covariates holding each trait's observed mean at the unobserved
        # cells, which gives the same start as the non-finite case.
        Xfill = copy(X)
        for t in 1:p
            Xfill[t, .!msk[t, :], 1] .= sum(X[t, msk[t, :], 1]) / count(msk[t, :])
        end
        f0 = fit_nb_gllvm_grouped_cov(Y; X = Xfill, K = K, mask = msk)
        @test isfinite(f0.loglik)
        for bad in (NaN, Inf)
            Xm = copy(X); Xm[.!msk, 1] .= bad
            f = fit_nb_gllvm_grouped_cov(Y; X = Xm, K = K, mask = msk)   # an ArgumentError before
            @test f.loglik ≈ f0.loglik rtol = 1e-10
            @test f.γ ≈ f0.γ rtol = 1e-8
            @test f.r_group ≈ f0.r_group rtol = 1e-8
            @test f.converged == f0.converged
        end
        # the single-start fit never read those cells
        Xm = copy(X); Xm[.!msk, 1] .= NaN
        fd = fit_nb_gllvm_grouped_cov(Y; X = Xm, K = K, mask = msk, starts = :default)
        @test isfinite(fd.loglik)
    end
end
