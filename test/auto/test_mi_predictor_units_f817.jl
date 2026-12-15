# Missing-predictor fitters: the fit must not depend on the units or origin of the predictor.
#
# The model is equivariant under x -> a + c x: the slope becomes b / c, the intercepts absorb
# the shift, the covariate model moves to (a + c μ, c σ) and the log-likelihood changes by
# -log(c) per observed predictor value. On main the L-BFGS path depended on the units: with a
# predictor such as (x + 50) * 1000 `fit_gllvm_mi` and `fit_gaussian_mi_fiml` stopped short of
# the maximum (converged = false, or converged = true with a lower log-likelihood), and
# `fit_gllvm_mi_multi` ended in a raw AssertionError from the line search. The fitters now
# work on the standardised predictor and map the estimates back.

using Test, GLLVModels, Random, LinearAlgebra, Statistics
using Distributions: Poisson, NegativeBinomial

const _G_miu = GLLVModels

@testset "missing-predictor fitters: units and origin of x (f8-17)" begin
    rng = MersenneTwister(11)
    p, n, K = 5, 120, 1
    x = randn(rng, n)
    xm = Vector{Union{Missing,Float64}}(x); xm[rand(rng, 1:n, 25)] .= missing
    nobs = count(!ismissing, xm)
    Λ = 0.5 .* randn(rng, p, K); a = randn(rng, p); Z = randn(rng, n, K)
    Yg = a .+ 0.7 .* x' .+ Λ * Z' .+ 0.4 .* randn(rng, p, n)
    ηp = 0.3 .+ 0.3 .* a .+ 0.5 .* x' .+ Λ * Z'
    Yp = [rand(rng, Poisson(exp(ηp[t, s]))) for t in 1:p, s in 1:n]
    tr(v, sh, c) = ismissing(v) ? missing : (v + sh) * c

    @testset "fit_gllvm_mi (Poisson), shift = $sh, scale = $c" for (sh, c) in ((50.0, 100.0), (0.0, 1e4), (50.0, 1e-2))
        f0 = _G_miu.fit_gllvm_mi(Poisson(), Yp, xm; K = K)
        f1 = _G_miu.fit_gllvm_mi(Poisson(), Yp, tr.(xm, sh, c); K = K)
        @test f0.converged && f1.converged
        @test f1.logLik + nobs * log(c) ≈ f0.logLik atol = 1e-4
        @test f1.b_x * c ≈ f0.b_x rtol = 1e-3
        @test f1.β .+ f1.b_x * sh * c ≈ f0.β rtol = 1e-3 atol = 1e-3
        @test f1.μ_x ≈ (f0.μ_x + sh) * c rtol = 1e-3
        @test f1.σ_x ≈ f0.σ_x * c rtol = 1e-3
        @test f1.n_missing == f0.n_missing == n - nobs
    end

    @testset "fit_gllvm_mi (NB2), shift 50, scale 100" begin
        Yn = [rand(rng, NegativeBinomial(4.0, 4.0 / (4.0 + exp(ηp[t, s])))) for t in 1:p, s in 1:n]
        f0 = _G_miu.fit_gllvm_mi(NegativeBinomial(), Yn, xm; K = K)
        f1 = _G_miu.fit_gllvm_mi(NegativeBinomial(), Yn, tr.(xm, 50.0, 100.0); K = K)
        @test f0.converged && f1.converged
        @test f1.logLik + nobs * log(100.0) ≈ f0.logLik atol = 1e-4
        @test f1.b_x * 100.0 ≈ f0.b_x rtol = 1e-3
        @test f1.dispersion ≈ f0.dispersion rtol = 1e-3
    end

    @testset "fit_gllvm_mi_multi (Poisson), shift = $sh, scale = $c" for (sh, c) in ((50.0, 100.0), (0.0, 1e3))
        X2 = Matrix{Union{Missing,Float64}}(hcat(x, randn(MersenneTwister(5), n)))
        X2[rand(MersenneTwister(6), 1:n, 20), 1] .= missing
        X2[rand(MersenneTwister(7), 1:n, 15), 2] .= missing
        nobs2 = count(!ismissing, X2)
        f0 = _G_miu.fit_gllvm_mi_multi(Poisson(), Yp, X2; K = K)
        f1 = _G_miu.fit_gllvm_mi_multi(Poisson(), Yp, tr.(X2, sh, c); K = K)   # AssertionError on main
        @test f0.converged && f1.converged
        @test f1.logLik + nobs2 * log(c) ≈ f0.logLik atol = 1e-4
        @test f1.b .* c ≈ f0.b rtol = 1e-3 atol = 1e-4
        @test f1.β .+ sum(f1.b) * sh * c ≈ f0.β rtol = 1e-3 atol = 1e-3
        @test f1.μ ≈ (f0.μ .+ sh) .* c rtol = 1e-3 atol = 1e-3 * c
        @test f1.Σx ≈ f0.Σx .* c^2 rtol = 1e-3
        @test f1.Lx * f1.Lx' ≈ f1.Σx
        @test istril(f1.Lx)
    end

    @testset "fit_gaussian_mi_fiml, shift = $sh, x scale = $c, y scale = $cy" for (sh, c, cy) in
            ((0.0, 1e5, 1e-3), (50.0, 1e3, 1.0), (0.0, 1e-3, 1.0))
        f0 = _G_miu.fit_gaussian_mi_fiml(Yg, xm; K = K)
        xs = tr.(xm, sh, c)
        f1 = _G_miu.fit_gaussian_mi_fiml(Yg .* cy, xs; K = K)
        @test f0.converged && f1.converged
        @test f1.logLik + nobs * log(c) + p * n * log(cy) ≈ f0.logLik atol = 1e-4
        @test f1.b_x * c / cy ≈ f0.b_x rtol = 1e-4
        @test (f1.a .+ f1.b_x * sh * c) ./ cy ≈ f0.a rtol = 1e-3 atol = 1e-3
        @test f1.μ_x ≈ (f0.μ_x + sh) * c rtol = 1e-3 atol = 1e-3 * c
        @test f1.σ_x ≈ f0.σ_x * c rtol = 1e-3
        @test f1.σ_eps ≈ f0.σ_eps * cy rtol = 1e-3
        obs = findall(!ismissing, xs)
        @test f1.eblup_x[obs] == Float64.(xs[obs])                     # observed values returned as given
        mis = findall(ismissing, xs)
        @test f1.eblup_x[mis] ≈ (f0.eblup_x[mis] .+ sh) .* c rtol = 1e-3 atol = 1e-3 * c
    end

    @testset "fit_gaussian_mi_fiml with auxiliary Z, shift 50, scale 1000" begin
        Zaux = reshape(0.6 .* x .+ 0.8 .* randn(MersenneTwister(9), n), n, 1)
        f0 = _G_miu.fit_gaussian_mi_fiml(Yg, xm; K = K, Z = Zaux)
        f1 = _G_miu.fit_gaussian_mi_fiml(Yg, tr.(xm, 50.0, 1e3); K = K, Z = Zaux)
        @test f0.converged && f1.converged
        @test f1.logLik + nobs * log(1e3) ≈ f0.logLik atol = 1e-4
        @test f1.γ ≈ f0.γ .* 1e3 rtol = 1e-3
        @test f1.b_x * 1e3 ≈ f0.b_x rtol = 1e-4
    end

    @testset "fit_gaussian_mi_phylo, shift = $sh, x scale = $c, y scale = $cy" for (sh, c, cy) in
            ((0.0, 1e-3, 1.0), (50.0, 1e3, 1e3), (0.0, 1e-3, 1e3))
        r2 = MersenneTwister(3)
        pp, nn = 30, 6
        A = let B = randn(r2, pp, pp); S = B * B' ./ pp + I; D = sqrt.(diag(S)); S ./ (D * D') end
        xs = cholesky(Symmetric(A)).L * randn(r2, pp)
        xsm = Vector{Union{Missing,Float64}}(xs); xsm[[3, 9, 17, 25]] .= missing
        Yph = 0.5 .+ 0.8 .* xs .+ (0.5 .* randn(r2, pp, 1)) * randn(r2, 1, nn) .+ 0.4 .* randn(r2, pp, nn)
        f0 = _G_miu.fit_gaussian_mi_phylo(Yph, xsm, A; K = 1)
        xx = tr.(xsm, sh, c)
        f1 = _G_miu.fit_gaussian_mi_phylo(Yph .* cy, xx, A; K = 1)
        @test f0.converged && f1.converged
        @test f1.logLik + (pp - 4) * log(c) + pp * nn * log(cy) ≈ f0.logLik atol = 1e-4
        @test f1.b_x * c / cy ≈ f0.b_x rtol = 1e-3
        @test (f1.a + f1.b_x * sh * c) / cy ≈ f0.a rtol = 1e-3 atol = 1e-3
        @test f1.α ≈ (f0.α + sh) * c rtol = 1e-3 atol = 1e-3 * c
        @test f1.σ_x ≈ f0.σ_x * c rtol = 1e-3
        obs = findall(!ismissing, xx)
        @test f1.eblup_x[obs] == Float64.(xx[obs])
        mis = findall(ismissing, xx)
        @test f1.eblup_x[mis] ≈ (f0.eblup_x[mis] .+ sh) .* c rtol = 1e-3 atol = 1e-3 * c
    end

    @testset "degenerate predictor columns keep working" begin
        @test _G_miu._mi_center_scale([2.0, 2.0, 2.0]) == (2.0, 1.0)     # constant: centred only
        @test _G_miu._mi_center_scale([3.5]) == (3.5, 1.0)               # one value: centred only
        @test _G_miu._mi_center_scale([1.0, Inf]) == (0.0, 1.0)          # non-finite: left as given
        m, s = _G_miu._mi_center_scale([1.0, 2.0, 3.0])
        @test m == 2.0 && s == 1.0
    end
end
