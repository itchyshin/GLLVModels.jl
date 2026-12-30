# D-388, item 24: the post-fit calls that take `y` accept a residual SD of exactly 0, which they used
# to refuse ("... and σ_eps > 0"). It is a valid answer with as many factors as traits (K = p), but
# `fit_gaussian_mi_fiml` itself does not return 0 yet.
using GLLVModels, Test, LinearAlgebra, Random
import Optim
using Distributions: Normal, quantile

# A fit is used through its fields only, so these are written by hand.
_zsd_fit(Λ, σ_eps; b = 0.8, σ_x = 0.7) = (
    b_x = b, a = [0.2, -0.4, 0.1], μ_x = 0.3, γ = Float64[], σ_x = σ_x, σ_eps = σ_eps, Λ = Λ,
    eblup_x = zeros(5), kept_sites = 1:5, logLik = 0.0, converged = true, n_missing = 4, n_missing_y = 4)

const _ZSD_Y = [0.4 1.1 0.9 missing missing; -0.2 0.3 missing missing 0.2; 0.7 -0.5 -0.4 missing missing]
const _ZSD_X = [1.2, missing, missing, missing, missing]
const _ZSD_LAMBDA = [0.6 0.1 0.2; -0.2 0.5 0.1; 0.3 -0.3 0.4]

# The calls refuse data that are not the fit's, so a hand-written fit must store what its data give:
# the conditional mean of x at each site and the log-likelihood. Worked out here with dense
# matrices, apart from the package code. `Ω = Λ Λᵀ + σ_eps² I`.
function _zsd_stored(fit, x, y)
    b, μ, σx2 = fit.b_x, fit.μ_x, fit.σ_x^2
    Ω = fit.Λ * fit.Λ' + fit.σ_eps^2 * I
    logn(r, S) = -(length(r) * log(2π) + logdet(S) + dot(r, S \ r)) / 2
    eblup = zeros(length(x)); ll = 0.0
    for s in eachindex(x)
        o = findall(!ismissing, y[:, s])
        if !ismissing(x[s])
            eblup[s] = x[s]
            isempty(o) || (ll += logn(y[o, s] .- fit.a[o] .- b * x[s], Matrix(Ω[o, o])))
            ll += logn([x[s] - μ], fill(σx2, 1, 1))
        elseif isempty(o)
            eblup[s] = μ
        else
            S = Ω[o, o] .+ b^2 * σx2
            r = y[o, s] .- fit.a[o] .- b * μ
            w = S \ r
            eblup[s] = μ + b * σx2 * sum(w)
            ll += logn(Float64.(r), Matrix(S))
        end
    end
    return merge(fit, (eblup_x = eblup, logLik = ll))
end

@testset "σ_eps = 0 with K = p is accepted after the fit" begin
    fit0 = _zsd_stored(_zsd_fit(_ZSD_LAMBDA, 0.0), _ZSD_X, _ZSD_Y)
    pm = predict_missing(fit0, _ZSD_X; y = _ZSD_Y)

    # Reference: read the conditional law of x off the inverse of the joint covariance of (y, x).
    b, σx2 = fit0.b_x, fit0.σ_x^2
    Σ = [_ZSD_LAMBDA * _ZSD_LAMBDA' .+ b^2 * σx2 fill(b * σx2, 3); fill(b * σx2, 1, 3) σx2]
    @testset "site $s" for s in 2:5
        o = findall(!ismissing, _ZSD_Y[:, s])
        P = inv(Σ[vcat(o, 4), vcat(o, 4)])
        r = Float64.(_ZSD_Y[o, s]) .- fit0.a[o] .- b * fit0.μ_x
        @test pm.variance[s] ≈ 1 / P[end, end] rtol = 1e-10
        @test pm.estimate[s] ≈ fit0.μ_x - dot(P[end, 1:(end - 1)], r) / P[end, end] rtol = 1e-10
    end
    @test pm.estimate[1] == 1.2 && pm.se[1] == 0 && pm.observed == [true, false, false, false, false]
    @test pm.upper .- pm.estimate ≈ quantile(Normal(), 0.975) .* pm.se

    # The data settle Λ Λᵀ + σ_eps² I only: the same sum with σ_eps = 0.1 gives the same law.
    split = _zsd_stored(_zsd_fit(Matrix(cholesky(Symmetric(_ZSD_LAMBDA * _ZSD_LAMBDA' - 0.1^2 * I)).L), 0.1),
                        _ZSD_X, _ZSD_Y)
    ps = predict_missing(split, _ZSD_X; y = _ZSD_Y)
    @test ps.estimate ≈ pm.estimate rtol = 1e-10
    @test ps.variance ≈ pm.variance rtol = 1e-10

    im = imputed(fit0, _ZSD_X; y = _ZSD_Y)
    @test im.estimate == pm.estimate
    # This hand-written point is not a maximum, so the parameter part may be unavailable; it is
    # checked at a maximum below.
    @test im.std_error[1] == 0 && im.status[1] === :observed
    for s in 2:5
        @test im.status[s] === :information_not_pd ? isnan(im.std_error[s]) : im.std_error[s] >= pm.se[s]
    end
end

@testset "σ_eps = 0: imputed adds the parameter part, with the SD held (#2070)" begin
    # One trait and one factor, so Λ² + σ_eps² is one number ω. At the maximum of the likelihood the
    # standard error is that of θ = (a, b, μ_x, log σ_x, log √ω), here by finite differences.
    rng = Xoshiro(388)
    n = 200
    xt = 0.4 .+ 0.9 .* randn(rng, n)
    y = permutedims(0.2 .+ 0.8 .* xt .+ 0.6 .* randn(rng, n))
    x = Vector{Union{Missing, Float64}}(xt); x[1:40] .= missing
    hand(θ) = (b_x = θ[2], a = [θ[1]], μ_x = θ[3], γ = Float64[], σ_x = exp(θ[4]), σ_eps = 0.0,
               Λ = fill(exp(θ[5]), 1, 1), eblup_x = zeros(n), kept_sites = 1:n, logLik = 0.0,
               converged = true, n_missing = 40, n_missing_y = 0)
    nll(θ) = -_zsd_stored(hand(θ), x, y).logLik
    res = Optim.optimize(nll, [0.0, 0.5, 0.0, 0.0, 0.0], Optim.LBFGS(), Optim.Options(g_tol = 1e-8))
    θ̂ = Optim.minimizer(res)
    fit = _zsd_stored(hand(θ̂), x, y)
    h = 1e-4
    e(i) = [j == i ? h : 0.0 for j in 1:5]
    H = [(nll(θ̂ + e(i) + e(j)) - nll(θ̂ + e(i) - e(j)) - nll(θ̂ - e(i) + e(j)) +
          nll(θ̂ - e(i) - e(j))) / (4h^2) for i in 1:5, j in 1:5]
    V = inv(Symmetric(H))
    pm = predict_missing(fit, x; y = y)
    im = imputed(fit, x; y = y)
    for s in (1, 17, 40)
        g = [(_zsd_stored(hand(θ̂ + e(i)), x, y).eblup_x[s] -
              _zsd_stored(hand(θ̂ - e(i)), x, y).eblup_x[s]) / (2h) for i in 1:5]
        @test im.status[s] === :conditional
        @test im.std_error[s] ≈ sqrt(pm.variance[s] + dot(g, V * g)) rtol = 1e-4
    end
end

@testset "σ_eps = 0 and a singular site covariance is still an error" begin
    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    # one factor for three traits, and b_x = 0: rank 1. The entries are not exact in binary, so a
    # factorisation can go through on rounding alone.
    one = _zsd_fit(reshape([0.6, -0.2, 0.3], 3, 1), 0.0; b = 0.0)
    @test occursin("not positive definite", msg(() -> predict_missing(one, _ZSD_X; y = _ZSD_Y)))
    # sites with at most one response are fine for the same fit
    y1 = copy(_ZSD_Y); y1[2:3, :] .= missing
    @test all(isfinite, predict_missing(_zsd_stored(one, _ZSD_X, y1), _ZSD_X; y = y1).estimate)
    # the units of one trait do not matter: a regular two-trait covariance passes at any scale, and
    # a singular one is refused at any scale
    for k in (1e-9, 1e-3, 1.0, 1e3, 1e9)
        two(Λ, b) = merge(_zsd_fit(Λ, 0.0; b = b), (a = [0.0, 0.0], eblup_x = zeros(2), kept_sites = 1:2))
        y2 = [0.1k 0.2k; 0.3 0.1]
        regular = _zsd_stored(two([0.6k 0.0; 0.1 0.5], 0.0), [missing, missing], y2)
        @test all(isfinite, predict_missing(regular, [missing, missing]; y = y2).se)
        @test occursin("not positive definite",
                       msg(() -> predict_missing(two([0.6k 0.3k; 0.2 0.1], 0.0), [missing, missing]; y = y2)))
    end
    for bad in (-0.1, NaN, Inf)
        @test occursin("σ_eps ≥ 0", msg(() -> predict_missing(_zsd_fit(_ZSD_LAMBDA, bad), _ZSD_X; y = _ZSD_Y)))
    end
end
