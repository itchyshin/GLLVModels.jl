# confint / stderror / vcov on a fit made from a `Y` with `missing` cells, for the six fit
# types whose interval adapter refuses an explicit `mask`: TweedieFit, BetaBinomialFit,
# OrderedBetaFit, RowEffectFit, GllvmCovFit and OrdinalPerTraitCovFit. Their fitters read
# `missing` as unobserved and return a fit, but the adapters passed `Y` on as it was: the
# marginal threw on the first `missing`, the adapter returned its 1e12 sentinel at every
# point, and every standard error and bound was NaN, with no message (the fault that
# test_ordinal_confint_missing_1214.jl records for the two ordinal fit types).
#
# What is checked here, for each fit type:
#   1. the adapter's objective at the estimates is the fit's own log-likelihood;
#   2. the standard errors are those of the observed-data likelihood. That likelihood is
#      rebuilt here without any mask: each site is scored on its observed traits only, with
#      the complete-data marginal and the rows of the parameters that belong to them. Its
#      Hessian is taken with a second stencil (Richardson, step 1e-3), not the package's;
#   3. where a whole site is missing, the result is that of the same fit on the data without
#      that site, which goes through the complete-data code only;
#   4. a `Y` with nothing missing, typed `Union{Missing, T}`, gives the complete-data result.
using Test, GLLVModels, Random, LinearAlgebra, Distributions, StableRNGs, Logging

const _G1223 = GLLVModels
const _SA1223 = GLLVModels.StatsAPI

_logistic1223(x) = 1 / (1 + exp(-x))

# Draws built from `rand` and `randn` of a StableRNG only, so the data are the same on every
# Julia version and every version of Distributions.
function _pois1223(rng, μ)
    u = rand(rng); k = 0; pk = exp(-μ); c = pk
    while u > c && k < 10_000
        k += 1; pk *= μ / k; c += pk
    end
    return k
end

function _ord1223(rng, η, cuts)
    latent = η + (u = rand(rng); log(u / (1 - u)))
    return 1 + count(<(latent), cuts)
end

function _data1223(kind::Symbol, p::Integer, n::Integer)
    rng = StableRNG(1223 + sum(codeunits(String(kind))))
    β = 0.3 .* randn(rng, p)
    Λ = reshape([0.8, -0.5, 0.6, 0.4][1:p], p, 1)
    E = β .+ Λ * randn(rng, 1, n)
    X = randn(rng, p, n, 1)
    if kind === :tweedie                       # compound Poisson with exponential jumps: power 1.5, φ = 1
        Y = zeros(p, n)
        for s in 1:n, t in 1:p
            μ = exp(0.5 + E[t, s])
            for _ in 1:_pois1223(rng, 2 * sqrt(μ))
                Y[t, s] -= 0.5 * sqrt(μ) * log(rand(rng))
            end
        end
        return Y, X
    elseif kind === :betabinomial              # overdispersed binomial, 8 trials
        return [count(_ -> rand(rng) < pr, 1:8) for pr in _logistic1223.(E .+ 0.7 .* randn(rng, p, n))], X
    elseif kind === :orderedbeta
        Y = zeros(p, n)
        for s in 1:n, t in 1:p
            u = rand(rng); p0 = _logistic1223(-1.5 - E[t, s]); p1 = _logistic1223(E[t, s] - 1.5)
            Y[t, s] = u < p0 ? 0.0 : u < p0 + p1 ? 1.0 :
                      clamp(_logistic1223(E[t, s] + 0.6 * randn(rng)), 0.01, 0.99)
        end
        return Y, X
    elseif kind === :roweffect
        ρ = 0.3 .* randn(rng, n)
        return [_pois1223(rng, exp(1.0 + E[t, s] + ρ[s])) for t in 1:p, s in 1:n], X
    elseif kind === :cov
        return [_pois1223(rng, exp(0.8 + E[t, s] + 0.4 * X[t, s, 1])) for t in 1:p, s in 1:n], X
    else                                       # :ordinal_cov, 3 or 4 categories per trait
        return [_ord1223(rng, E[t, s] + 0.5 * X[t, s, 1], isodd(t) ? [-0.8, 0.8] : [-1.0, 0.0, 1.0])
                for t in 1:p, s in 1:n], X
    end
end

# About 10% of the cells missing; every site keeps an observed cell.
function _with_missing1223(Y::AbstractMatrix)
    rng = StableRNG(77)
    Ym = Matrix{Union{Missing, eltype(Y)}}(Y)
    for s in axes(Y, 2), t in axes(Y, 1)
        rand(rng) < 0.10 && count(ismissing, view(Ym, :, s)) < size(Y, 1) - 1 && (Ym[t, s] = missing)
    end
    return Ym
end

# Negative observed-data log-likelihood of the adapter's parameter vector, with no mask.
function _obs_nll1223(kind::Symbol, fit, Ym, X, N)
    p, n = size(Ym); K = size(fit.Λ, 2); rr = _G1223.rr_theta_len(p, K)
    obs = [findall(!ismissing, view(Ym, :, s)) for s in 1:n]
    ycol(s) = reshape([Ym[t, s] for t in obs[s]], :, 1)
    col(A, s) = reshape(A[obs[s], s], :, 1)
    total(site) = -sum(site(s, obs[s]) for s in 1:n if !isempty(obs[s]))
    if kind === :tweedie
        return θ -> begin
            β = θ[1:p]; Λ = _G1223.unpack_lambda(θ[(p + 1):(p + rr)], p, K); φ = exp(θ[p + rr + 1])
            total((s, o) -> _G1223.tweedie_marginal_loglik_laplace(ycol(s), Λ[o, :], β[o], φ, fit.p;
                                                                   link = fit.link, hessian = fit.hessian))
        end
    elseif kind === :betabinomial
        return θ -> begin
            β = θ[1:p]; Λ = _G1223.unpack_lambda(θ[(p + 1):(p + rr)], p, K); φ = exp(θ[p + rr + 1])
            total((s, o) -> _G1223.betabinomial_marginal_loglik_laplace(ycol(s), col(N, s), Λ[o, :], β[o], φ;
                                                                        link = fit.link))
        end
    elseif kind === :orderedbeta
        return θ -> begin
            β = θ[1:p]; Λ = _G1223.unpack_lambda(θ[(p + 1):(p + rr)], p, K)
            total((s, o) -> _G1223.ordered_beta_marginal_loglik_laplace(ycol(s), Λ[o, :], β[o],
                                θ[p + rr + 1], θ[p + rr + 2], exp(θ[p + rr + 3])))
        end
    elseif kind === :roweffect
        return θ -> begin
            β = θ[1:p]; ρ = vcat(0.0, θ[(p + 1):(p + n - 1)])
            Λ = _G1223.unpack_lambda(θ[(p + n):(p + n - 1 + rr)], p, K)
            total((s, o) -> _G1223._marginal_loglik_offset(Poisson(), ycol(s), ones(Int, length(o), 1), Λ[o, :], β[o],
                                                           fill(ρ[s], length(o), 1), fit.link))
        end
    elseif kind === :cov
        return θ -> begin
            β = θ[1:p]; O = θ[p + 1] .* view(X, :, :, 1)
            Λ = _G1223.unpack_lambda(θ[(p + 2):(p + 1 + rr)], p, K)
            total((s, o) -> _G1223._marginal_loglik_offset(Poisson(), ycol(s), ones(Int, length(o), 1), Λ[o, :], β[o],
                                                           col(O, s), fit.link))
        end
    else
        C = fit.C; ncut = sum(C .- 2)
        return θ -> begin
            β = θ[1:p]; O = θ[p + 1] .* view(X, :, :, 1)
            Λ = _G1223.unpack_lambda(θ[(p + 2):(p + 1 + rr)], p, K)
            τ = _G1223._unpack_free_tau_pertrait(θ[(p + 2 + rr):(p + 1 + rr + ncut)], C)
            total((s, o) -> _G1223.ordinal_marginal_loglik_laplace_pertrait(ycol(s), Λ[o, :], β[o], τ[o, :], C[o];
                                link = fit.link, offset = col(O, s), _ordered_cutpoints = false))
        end
    end
end

# Central second differences with one Richardson step (error of order h^4).
function _hessian1223(f, x::Vector{Float64}; h::Float64 = 1e-3)
    m = length(x); f0 = f(x)
    at(i, a, j, b) = (y = copy(x); y[i] += a; y[j] += b; f(y))
    d2(i, s) = (at(i, s, i, 0.0) - 2 * f0 + at(i, -s, i, 0.0)) / s^2
    dx(i, j, s) = (at(i, s, j, s) - at(i, s, j, -s) - at(i, -s, j, s) + at(i, -s, j, -s)) / (4 * s^2)
    H = zeros(m, m)
    for i in 1:m
        H[i, i] = (4 * d2(i, h) - d2(i, 2h)) / 3
        for j in (i + 1):m
            H[i, j] = H[j, i] = (4 * dx(i, j, h) - dx(i, j, 2h)) / 3
        end
    end
    return H
end

@testset "intervals from a Y with missing cells: fit types that take no mask keyword" begin
    p, K = 4, 1
    opt = (K = K, g_tol = 1e-8, iterations = 2000)
    # (kind, sites, fitter(Y, X), confint keywords(X, N), fit type)
    cases = Any[
        (:tweedie, 60, (Y, X; kw...) -> fit_tweedie_gllvm(Y; opt..., kw...), (X, N) -> (;), TweedieFit),
        (:betabinomial, 60, (Y, X; kw...) -> fit_beta_binomial_gllvm(Y; N = fill(8, size(Y)...), opt..., kw...),
         (X, N) -> (; N = N), BetaBinomialFit),
        (:orderedbeta, 60, (Y, X; kw...) -> fit_ordered_beta_gllvm(Y; opt..., kw...), (X, N) -> (;), OrderedBetaFit),
        (:roweffect, 30, (Y, X; kw...) -> fit_roweffect_gllvm(Y; family = Poisson(), opt..., kw...), (X, N) -> (;),
         RowEffectFit),
        (:cov, 60, (Y, X; kw...) -> fit_gllvm_cov(Y; family = Poisson(), X = X, opt..., kw...), (X, N) -> (; X = X),
         GllvmCovFit),
        (:ordinal_cov, 60, (Y, X; kw...) -> fit_ordinal_gllvm_pertrait_cov(Y; X = X, opt..., kw...),
         (X, N) -> (; X = X), OrdinalPerTraitCovFit),
    ]

    with_logger(NullLogger()) do
        for (kind, n, fitter, cikw, T) in cases
            @testset "$kind" begin
                Y0, X = _data1223(kind, p, n)
                N = fill(8, p, n)
                Ym = _with_missing1223(Y0)
                nmiss = count(ismissing, Ym)
                @test 0.05 * p * n < nmiss < 0.2 * p * n
                kw = cikw(X, N)
                fit = fitter(Ym, X)
                @test fit isa T
                @test fit.converged

                # 1. the adapter rebuilds the fit's own objective (it was the 1e12 sentinel)
                ad = _G1223._family_ci(fit, Ym; kw...)
                @test -ad.nll(ad.θ) ≈ fit.loglik rtol = 1e-9

                ci = confint(fit, Ym; kw...)
                @test all(isfinite, ci.se) && all(>(0), ci.se)
                @test ci.pd_hessian
                @test all(isfinite, ci.lower) && all(isfinite, ci.upper)
                @test all(ci.lower .< ci.estimate .< ci.upper)

                # 2. the observed-data likelihood, rebuilt without a mask, and its own Hessian
                obs_nll = _obs_nll1223(kind, fit, Ym, X, N)
                @test obs_nll(ad.θ) ≈ ad.nll(ad.θ) rtol = 1e-10
                @test -obs_nll(ad.θ) ≈ fit.loglik rtol = 1e-9
                Hobs = Symmetric(_hessian1223(obs_nll, ad.θ))
                @test isposdef(Hobs)
                se_obs = sqrt.(diag(inv(Hobs)))
                # (`se` is on the working scale: the log scale for a dispersion)
                @test maximum(abs.(ci.se ./ se_obs .- 1)) < 2e-4

                # stderror and vcov read the same Y
                se = _SA1223.stderror(fit, Ym; kw...)
                if T === GllvmCovFit                 # stderror of a covariate fit is the slice for γ
                    @test se == confint(fit, Ym; parm = "gamma", kw...).se
                else
                    @test isequal(se, ci.se)
                end
                V = _SA1223.vcov(fit, Ym; kw...)
                @test size(V) == (length(ci.se), length(ci.se)) && all(isfinite, V)
                @test sqrt.(diag(V)) ≈ ci.se

                # an explicit mask is still refused for these fit types; an all-true mask is no mask
                @test_throws ArgumentError confint(fit, Ym; mask = Matrix{Bool}(observed_mask(Ym)), kw...)
                @test isequal(confint(fit, Ym; mask = trues(p, n), kw...).se, ci.se)

                # a profile interval comes from the same objective. (For the per-trait ordinal
                # covariate fit the slope is profiled: on this data set the profile of its first
                # intercept takes minutes and ends in NaN with nothing missing as well.)
                parm = T === OrdinalPerTraitCovFit ? "gamma[1]" : "beta[1]"
                i = findfirst(==(parm), ci.term)
                pr = confint(fit, Ym; method = :profile, parm = parm, kw...)
                @test isfinite(pr.lower[1]) && isfinite(pr.upper[1])
                @test pr.lower[1] < ci.estimate[i] < pr.upper[1]
                @test isapprox(pr.upper[1] - pr.lower[1], ci.upper[i] - ci.lower[i]; rtol = 0.25)

                # 4. nothing missing, element type Union{Missing, T}: the complete-data result
                fit0 = fitter(Y0, X)
                c0 = confint(fit0, Y0; kw...)
                cu = confint(fit0, Matrix{Union{Missing, eltype(Y0)}}(Y0); kw...)
                @test isequal(cu.se, c0.se) && isequal(cu.lower, c0.lower) && isequal(cu.upper, c0.upper)
                @test all(isfinite, c0.se)
            end
        end

        # 3. whole sites missing: the same fit, scored on the data without those sites, goes through
        # the complete-data code only. (Not for the row-effect fit, which has one parameter per site.)
        @testset "whole sites missing equal the data without them" begin
            for (kind, n, fitter, cikw, T) in cases
                kind === :roweffect && continue
                @testset "$kind" begin
                    Y0, X = _data1223(kind, p, n)
                    gone = [3, 17, 18, 40, 59]; keep = setdiff(1:n, gone)
                    Ym = Matrix{Union{Missing, eltype(Y0)}}(Y0); Ym[:, gone] .= missing
                    fit = fitter(Ym, X)
                    a = confint(fit, Ym; cikw(X, fill(8, p, n))...)
                    b = confint(fit, Y0[:, keep]; cikw(X[:, keep, :], fill(8, p, length(keep)))...)
                    @test all(isfinite, a.se)
                    @test isapprox(a.se, b.se; rtol = 1e-7)
                    @test isapprox(a.lower, b.lower; rtol = 1e-7, atol = 1e-9)
                    @test isapprox(a.upper, b.upper; rtol = 1e-7, atol = 1e-9)
                end
            end
        end

        # 5. a Y whose `missing` cells are not the cells the fit left out is refused, not scored
        @testset "missing cells that are not the fit's are refused" begin
            for (kind, n, fitter, cikw, T) in cases
                @testset "$kind" begin
                    Y0, X = _data1223(kind, p, n)
                    Ym = _with_missing1223(Y0)
                    kw = cikw(X, fill(8, p, n))
                    fit = fitter(Y0, X)                      # complete data
                    @test_throws ArgumentError confint(fit, Ym; kw...)
                    @test_throws ArgumentError _SA1223.vcov(fit, Ym; kw...)
                    @test all(isfinite, confint(fit, Y0; kw...).se)
                end
            end
        end

        # 6. a fit made with `mask`: `missing` in the masked cells gives its intervals, and the
        # complete Y is refused
        @testset "a masked fit needs its cells as missing" begin
            for (kind, n, fitter, cikw, T) in cases
                @testset "$kind" begin
                    Y0, X = _data1223(kind, p, n)
                    Ym = _with_missing1223(Y0)
                    kw = cikw(X, fill(8, p, n))
                    fit = fitter(Y0, X; mask = Matrix{Bool}(observed_mask(Ym)))
                    @test all(isfinite, confint(fit, Ym; kw...).se)
                    if kind in (:tweedie, :orderedbeta)      # continuous: a warning, see the next testset
                        @test_logs (:warn, r"`missing` in those cells") confint(fit, Y0; kw...)
                        @test_logs (:warn, r"`missing` in those cells") _SA1223.vcov(fit, Y0; kw...)
                    else
                        @test_throws ArgumentError confint(fit, Y0; kw...)
                        @test_throws ArgumentError _SA1223.vcov(fit, Y0; kw...)
                    end
                    msg = try
                        confint(fit, Y0; mask = Matrix{Bool}(observed_mask(Ym)), kw...); ""
                    catch e
                        sprint(showerror, e)
                    end
                    @test occursin("Pass a Y with `missing` in the cells", msg)
                end
            end
        end

        # 7. a continuous Y rounded after the fit keeps its intervals; the strict limit of the
        # comparison would refuse it
        @testset "a rounded continuous Y is not refused" begin
            Yr, Xr = _data1223(:tweedie, p, 60)
            Xc = randn(StableRNG(5), p, 60, 1)
            Yg = Yr .+ 0.137
            for (Y, fit, kw) in ((Yr, fit_tweedie_gllvm(Yr; opt...), (;)),
                                 (Yg, fit_gllvm_cov(Yg; family = Gamma(), X = Xc, opt...), (; X = Xc)))
                a = confint(fit, Y; kw...)
                # Digits cut off, not rounded to nearest: every cell moves the same way, so the
                # log-likelihood moves on every data set (to nearest, the changes can cancel).
                Yc = round.(Y, RoundDown; sigdigits = 3)
                b = @test_logs (:warn, r"rounded") confint(fit, Yc; kw...)
                @test b.se ≈ a.se rtol = 0.02
                @test_logs min_level = Logging.Warn confint(fit, Y; kw...)
            end
        end

        # 8. the two examples of issue #1260: whole sites masked, so the right answer is the fit
        # without them; the complete Y gave other standard errors with no message
        @testset "a masked covariate fit and the complete Y (#1260)" begin
            for kind in (:cov, :ordinal_cov)
                Y0, X = _data1223(kind, p, 60)
                mk = trues(p, 60); mk[:, 1:20] .= false
                f(Y, X; kw...) = kind === :cov ? fit_gllvm_cov(Y; family = Poisson(), X = X, opt..., kw...) :
                                 fit_ordinal_gllvm_pertrait_cov(Y; X = X, opt..., kw...)
                masked = f(Y0, X; mask = mk)
                @test_throws ArgumentError confint(masked, Y0; X = X)
                @test_throws ArgumentError _SA1223.vcov(masked, Y0; X = X)
                Ym = Matrix{Union{Missing, Int}}(Y0); Ym[.!mk] .= missing
                ref = f(Y0[:, 21:60], X[:, 21:60, :])
                @test confint(masked, Ym; X = X).se ≈ confint(ref, Y0[:, 21:60]; X = X[:, 21:60, :]).se rtol = 1e-3
            end
        end

        # `fit_roweffect_gllvm` refuses a site with no observed cell (#1910), so only a Y that is
        # not the fit's can leave the reference column empty.
        @testset "row effects: an unobserved reference column is refused" begin
            Y0, _ = _data1223(:roweffect, p, 30)
            Ym = Matrix{Union{Missing, Int}}(Y0); Ym[:, 1] .= missing
            @test_throws ArgumentError fit_roweffect_gllvm(Ym; family = Poisson(), K = K)
            fit = fit_roweffect_gllvm(Y0; family = Poisson(), K = K, g_tol = 1e-8, iterations = 2000)
            @test_throws "the reference of the row effects" confint(fit, Ym)
            @test_throws "the reference of the row effects" _SA1223.vcov(fit, Ym)
        end

        @testset "every cell missing is refused by name" begin
            Y0, X = _data1223(:cov, p, 60)
            fit = fit_gllvm_cov(Y0; family = Poisson(), X = X, K = K)
            @test_throws ArgumentError confint(fit, Matrix{Union{Missing, Int}}(fill(missing, p, 60)); X = X)
        end
    end
end
