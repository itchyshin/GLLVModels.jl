# cv_gllvm residual_std is above 1 under the true model for every split (#1212).

using GLLVModels, LinearAlgebra, Random, Statistics, Test

@testset "cv residual_std has no target of 1 (#1212)" begin
    seed = 1
    rng = MersenneTwister(seed)
    p, n = 8, 80
    Λt = [0.9 * (i == 1 ? 1.0 : 0.5) for i in 1:p]
    b = 0.3 .+ 0.3 .* randn(rng, p)
    Y = zeros(p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            Y[t, s] = b[t] + Λt[t] * z + 0.6 * randn(rng)
        end
    end
    mask = rand(MersenneTwister(seed + 5), p, n) .> 0.08
    cv = cv_gllvm(Y; K = 1, mask = mask, split = :site, k_folds = 5, rng = MersenneTwister(seed))
    @test cv.residual_std > 1.2
    cv_r = cv_gllvm(Y; K = 1, mask = mask, split = :random, k_folds = 5, rng = MersenneTwister(seed))
    @test 1.05 < cv_r.residual_std < cv.residual_std
    cv_s = cv_gllvm(Y; K = 1, mask = mask, split = :species, k_folds = 4, rng = MersenneTwister(seed))
    @test cv_s.residual_std > 1.2

    for r in (cv, cv_r, cv_s)
        txt = sprint(show, MIME("text/plain"), r)
        @test !occursin("target ≈ 1", txt)
        @test occursin("usually above 1", txt)
    end
end

# The two Gaussian formulas in the CVResult docstring, on a larger design with K = 2.
@testset "cv residual_std: documented site and species values (#1212)" begin
    rng = MersenneTwister(12)
    p, n, σ = 10, 1000, 0.6
    Λ = 0.6 .* randn(rng, p, 2)
    β = 0.8 .* randn(rng, p)
    Y = β .+ Λ * randn(rng, 2, n) .+ σ .* randn(rng, p, n)
    site = cv_gllvm(Y; K = 2, split = :site, k_folds = 5, rng = MersenneTwister(3))
    @test site.residual_std ≈ sqrt(1 + sum(abs2, Λ) / (p * σ^2)) rtol = 0.06
    spec = cv_gllvm(Y; K = 2, split = :species, k_folds = 5, rng = MersenneTwister(3))
    d = β .- spec.predictions[:, 1]      # intercept minus the mean intercept of the training species
    @test spec.residual_std ≈ sqrt(1 + (sum(abs2, Λ) + sum(abs2, d)) / (p * σ^2)) rtol = 0.06
end

# `loglik` is the density at one estimated latent score, not the marginal density of a held-out site.
@testset "cv loglik is the plug-in log-density the docstring describes (#1212)" begin
    rng = MersenneTwister(5)
    p, n, σ = 6, 60, 0.6
    Λ = 0.8 .* randn(rng, p, 1)
    Y = 0.5 .* randn(rng, p) .+ Λ * randn(rng, 1, n) .+ σ .* randn(rng, p, n)
    cv = cv_gllvm(Y; K = 1, split = :site, k_folds = 5, rng = MersenneTwister(3))
    plug = marg = 0.0
    for s in 1:n
        μ = cv.predictions[:, s]          # latent score 0: the intercepts of the fold that held s out
        fit = only(filter(f -> GLLVModels._cv_gaussian_mean(f, nothing, 1, 1) ≈ μ[1], cv.fits))
        σ̂, Λ̂ = fit.pars.σ_eps, fit.pars.Λ
        plug += sum(-0.5 * log(2π * σ̂^2) - (Y[t, s] - μ[t])^2 / (2σ̂^2) for t in 1:p)
        V = Symmetric(Λ̂ * Λ̂' + σ̂^2 * I)
        marg += -0.5 * (p * log(2π) + logdet(V) + dot(Y[:, s] - μ, V \ (Y[:, s] - μ)))
    end
    @test cv.loglik ≈ plug rtol = 1e-10
    @test sum(cv.fold_logliks) ≈ plug rtol = 1e-10
    @test marg - plug > 10                # the marginal density is a different, larger number here
    for f in (CVResult, cv_gllvm)
        @test occursin("plug-in", string(Base.Docs.doc(f)))
    end
    # A `:random` Gaussian fold is fitted to the observed cells only; nothing is filled in.
    @test !occursin("fills in the held-out cells", string(Base.Docs.doc(CVResult)))
end

# A held-out species has no loadings: its cells are scored at the mean intercept of the training
# species (or at the mean from `X`), with no latent term, whatever the latent scores of the sites are.
@testset "cv loglik of a held-out species has no latent term (#1212)" begin
    rng = MersenneTwister(8)
    p, n = 6, 60
    Y = randn(rng, p) .+ 0.8 .* randn(rng, p, 1) * randn(rng, 1, n) .+ 0.6 .* randn(rng, p, n)
    logpdf_n(y, μ, σ) = -0.5 * log(2π * σ^2) - (y - μ)^2 / (2σ^2)
    X = reshape(randn(rng, p * n), p, n, 1)
    for Xa in (nothing, X)
        kw = Xa === nothing ? (;) : (; X = Xa)
        cv = cv_gllvm(Y; K = 1, split = :species, k_folds = 3, rng = MersenneTwister(3), kw...)
        plug = map(cv.fits) do fit
            # The fold's held-out species are those predicted at its own mean.
            μ(t, s) = Xa === nothing ? mean(fit.pars.β) : Xa[t, s, 1] * fit.pars.β[1]
            out = filter(t -> all(s -> isapprox(cv.predictions[t, s], μ(t, s); atol = 1e-10), 1:n), 1:p)
            @test length(out) == 2
            sum(logpdf_n(Y[t, s], μ(t, s), fit.pars.σ_eps) for t in out, s in 1:n)
        end
        @test cv.fold_logliks ≈ plug rtol = 1e-10
        @test cv.loglik ≈ sum(plug) rtol = 1e-10
    end
    for f in (CVResult, cv_gllvm)
        @test occursin("held-out species", string(Base.Docs.doc(f)))
        @test occursin("no latent term", replace(string(Base.Docs.doc(f)), r"\s+" => " "))
    end
end
