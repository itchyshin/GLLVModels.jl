# profile_ci_total_variance (and every other profile_ci_derived interval) against
# the exact profile, and the two faults that made four of sixteen lower bounds
# 1.8% to 10% too high with `method = :profile` (refs #1649).
#
# Model: fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = trait intercepts), so
#   Σ = λ λ' + diag(d),  d[t] = σ²_B[t] + σ²_W[t] + σ²_eps,
# and the profiled quantity is Σ[t, t] = λ[t]² + d[t].
#
# Fault 1. Each penalty stage of the constrained refit starts with a full
# steepest-descent step. Its length is the gradient norm, about 100 once the
# penalty weight is large, so the first trial point has the three log SDs of the
# profiled trait near -35 and λ[t] near -120. There the Woodbury form of the
# likelihood subtracts two numbers of size 1/d[t] and has no correct digit. It
# returned a finite negative log-likelihood of about -1e13, the line search took
# it for a large decrease, and the refit ended as a failure (or at a point with a
# deviance of 178 where the exact one is 1.0).
#
# Fault 2. The search read a failed refit as "deviance above the cutoff", so the
# bound stopped at the first failed refit instead of at the cutoff.
#
# Fault 3. d[t] = σ²_eps + σ²_B[t] + σ²_W[t] with σ²_eps shared, so d[t] ≥ σ²_eps,
# and the log-scale gradient of σ_B[t] is zero at σ_B[t] = 0 whether or not that
# floor is optimal. Two traits on the floor are tied, d[s] = d[t], and a refit
# that reaches or starts from that state stays in it: it stopped 0.10 to 0.15
# above the constrained optimum in the traced searches, and a bound was 0.6% to
# 0.9% short.
#
# The exact bounds below are from an independent profile (no penalty: the
# constraint is built into the parameterisation, dense Cholesky of Σ, Newton with
# several starts). An R implementation by the reviewer of the scorecard rows gives
# the same lower bounds to 1e-9 (0.559280787, 0.638662000, 0.666849296,
# 0.752001388).

using Test
using GLLVModels
using LinearAlgebra
using ForwardDiff

const _TVB = GLLVModels

# Two data sets with exactly the means and covariances (divisor n) of the two
# simulated sets on which the fault was found (n = 200 units, 4 traits). The rows
# of Z are orthogonal cosines with mean zero, so Y = m + chol(S) Z has sample
# mean m and sample covariance S without any random numbers.
function _tvb_data(m::Vector{Float64}, S::Matrix{Float64}, n::Int)
    p = length(m)
    Z = [sqrt(2.0) * cospi(2 * k * s / n) for k in 1:p, s in 1:n]
    Y = m .+ cholesky(Symmetric(S)).L * Z
    X = zeros(p, n, p)
    for t in 1:p
        X[t, :, t] .= 1.0
    end
    return Y, X
end

const _TVB_SETS = (
    (m = [0.23128515769071178, -0.06156279306522162, 0.3354324473669374, -0.0013248760252647267],
     S = [1.1338223457757841 -0.49440696945790913 0.6896519441546318 0.5198439938712616;
          -0.49440696945790913 0.6761732717467542 -0.42951925836642296 -0.3115406113057776;
          0.6896519441546318 -0.42951925836642296 0.7154239008573322 0.41270826570013996;
          0.5198439938712616 -0.3115406113057776 0.41270826570013996 0.7721455550330784],
     logLik = -866.1894083019,
     lower = [0.9378144328, 0.5592807865, 0.5917460194, 0.6386619989],
     upper = [1.3884777905, 0.8280411599, 0.8761074439, 0.9455687288]),
    (m = [0.07339640405837536, -0.01390535895311414, 0.1937633311396254, 0.029923020335058968],
     S = [1.2798611396442228 -0.6814956845152583 0.763074760267953 0.5800755041133078;
          -0.6814956845152583 0.8062241373080019 -0.5266268353857295 -0.4042432207949924;
          0.763074760267953 -0.5266268353857295 0.7446456202303844 0.4561501551466111;
          0.5800755041133078 -0.4042432207949924 0.4561501551466111 0.9091734427357876],
     logLik = -891.2437125684,
     lower = [1.0586069795, 0.6668492951, 0.6159160759, 0.7520013869],
     upper = [1.5673167617, 0.9873013290, 0.9118923342, 1.1133729527]),
)

# The same likelihood written out directly: Σ from the unpacked parameters,
# one Cholesky factor, no Woodbury identity. Used as the reference value.
function _tvb_direct_nll(θ::AbstractVector, Y::AbstractMatrix, X::AbstractArray{<:Real, 3})
    p, n = size(Y)
    β = θ[1:p]
    σ²eps = exp(2 * θ[p + 1])
    d = σ²eps .+ exp.(2 .* θ[(p + 2):(2p + 1)]) .+ exp.(2 .* θ[(2p + 2):(3p + 1)])
    λ = θ[(3p + 2):(4p + 1)]
    Σ = λ * λ' + Diagonal(d)
    R = Y .- β                      # X is the trait-intercept design
    C = cholesky(Symmetric(Σ))
    return (n * p * log(2π) + n * logdet(C) + sum(abs2, C.L \ R)) / 2
end

@testset "derived profile: total-variance bounds meet the exact profile" begin
    Y, X = _tvb_data(_TVB_SETS[1].m, _TVB_SETS[1].S, 200)
    fit = fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = X)
    spec = _TVB._derived_spec(fit)
    θ̂ = collect(Float64, fit.pars.θ_packed)
    p = 4
    @test length(θ̂) == 4p + 1
    @test isapprox(fit.logLik, _TVB_SETS[1].logLik; atol = 1e-6)

    @testset "the likelihood where a unique variance is tiny next to its loading" begin
        nll(θ) = _TVB._derived_safe_nll(θ, Y, spec, X, nothing)
        # Ordinary point: the Woodbury path is still the one in use, bit for bit.
        @test !_TVB._derived_woodbury_unsafe(θ̂, spec)
        @test nll(θ̂) === _TVB.gaussian_nll_packed(θ̂, Y; spec = spec, X = X)
        @test isapprox(_TVB._derived_dense_nll(θ̂, Y, spec, X), nll(θ̂); rtol = 1e-12)
        @test isapprox(nll(θ̂), _tvb_direct_nll(θ̂, Y, X); rtol = 1e-12)

        # The first trial point of a penalty stage, as traced on trait 4: the
        # three log SDs that make d[4] near -35, the loading at -120.
        t = 4
        θ_bad = copy(θ̂)
        θ_bad[p + 1] = -32.0             # log σ_eps
        θ_bad[p + 1 + t] = -36.0         # log σ_B[t]
        θ_bad[2p + 1 + t] = -36.0        # log σ_W[t]
        θ_bad[3p + 1 + t] = -119.0       # λ[t]
        # σ_eps is shared, so the other traits keep their unique variance
        # through σ_B and σ_W only; raise those so Σ stays well conditioned.
        for j in 1:p
            j == t && continue
            θ_bad[p + 1 + j] = log(0.3)
            θ_bad[2p + 1 + j] = log(0.3)
        end
        @test _TVB._derived_woodbury_unsafe(θ_bad, spec)
        ref = _tvb_direct_nll(θ_bad, Y, X)
        @test isfinite(ref) && ref > 0
        v = nll(θ_bad)
        @test isfinite(v)
        @test isapprox(v, ref; rtol = 1e-8)
        g = ForwardDiff.gradient(nll, θ_bad)
        g_ref = ForwardDiff.gradient(θ -> _tvb_direct_nll(θ, Y, X), θ_bad)
        @test all(isfinite, g)
        @test isapprox(g, g_ref; rtol = 1e-6)
        # The log-scale gradient of a variance that has gone to zero is zero:
        # ∂/∂log σ = 2 σ² ∂/∂d, and ∂/∂d stays bounded.
        @test abs(g[p + 1 + t]) < 1e-20
        @test abs(g[2p + 1 + t]) < 1e-20

        # d[t] exactly zero (the exponentials underflow): Σ[t, t] = λ[t]² and
        # the likelihood is still a finite number, the limit of the above.
        θ_zero = copy(θ_bad)
        θ_zero[p + 1] = -400.0
        θ_zero[p + 1 + t] = -400.0
        θ_zero[2p + 1 + t] = -400.0
        @test exp(2 * θ_zero[p + 1]) == 0.0
        v0 = nll(θ_zero)
        @test isfinite(v0) && v0 < _TVB._DERIVED_NLL_BARRIER / 2
        @test isapprox(v0, ref; rtol = 1e-8)
        @test all(isfinite, ForwardDiff.gradient(nll, θ_zero))

        # No positive definite Σ: still the barrier, not an exception.
        θ_npd = copy(θ_zero)
        θ_npd[3p + 1 + t] = 0.0          # λ[t] = 0 and d[t] = 0: Σ[t, t] = 0
        @test nll(θ_npd) == _TVB._DERIVED_NLL_BARRIER
    end

    @testset "a failed refit is not a deviance above the cutoff" begin
        side = _TVB._derived_bisect_side
        cutoff = 3.841458820694124
        D(c) = 100 * (c - 1)^2          # crossing at 1 - sqrt(cutoff) / 10
        exact = 1 - sqrt(cutoff) / 10
        # Refits fail below 0.9, where the deviance is still 1.0: the crossing
        # was not located, so there is no bound.
        fails_inside(c) = c < 0.9 ? NaN : D(c)
        @test isnan(side(fails_inside, 1.0, -0.05, cutoff))
        # Refits fail only beyond the crossing: the bound is the crossing.
        fails_outside(c) = c < 0.5 ? NaN : D(c)
        @test isapprox(side(fails_outside, 1.0, -0.05, cutoff), exact; atol = 1e-4)
        # No failure at all: unchanged.
        @test isapprox(side(D, 1.0, -0.05, cutoff), exact; atol = 1e-4)
        @test isapprox(side(D, 1.0, 0.05, cutoff), 2 - exact; atol = 1e-4)
        # With the natural support known, a side without a located crossing is
        # tested at the edge: flat to the edge gives the edge, otherwise NaN.
        flat_to_edge(c) = c < 0.0 ? NaN : 0.5
        b = side(flat_to_edge, 0.3, -0.05, cutoff)
        @test isnan(b)
        @test _TVB._derived_bound_side(flat_to_edge, b, 0.0, cutoff, true) == (0.0, true)
        b = side(fails_inside, 1.0, -0.05, cutoff)
        lo, at_edge = _TVB._derived_bound_side(fails_inside, b, 0.0, cutoff, true)
        @test isnan(lo) && !at_edge
    end

    @testset "two unique variances tied on the σ²_eps floor are released" begin
        rebalance = _TVB._derived_rebalance_unique
        cutoff = 3.841458820694124
        set = _TVB_SETS[1]
        nll(θ) = _TVB._derived_safe_nll(θ, Y, spec, X, nothing)
        own(θ) = exp.(2 .* θ[(p + 2):(2p + 1)]) .+ exp.(2 .* θ[(2p + 2):(3p + 1)])
        d(θ) = exp(2 * θ[p + 1]) .+ own(θ)
        d̂ = d(θ̂)
        s = argmin(d̂)
        # θ̂ with the split of the unique variances set by hand: σ²_eps is the
        # smallest d, and the traits in `on_floor` have no variance of their own.
        function with_floor(on_floor)
            θ = copy(θ̂)
            θ[p + 1] = log(d̂[s]) / 2
            for j in 1:p
                o = (j in on_floor) ? 1e-9 * d̂[s] : max(d̂[j] - d̂[s], 1e-9 * d̂[s])
                θ[p + 1 + j] = log(o / 2) / 2
                θ[2p + 1 + j] = log(o / 2) / 2
            end
            return θ
        end
        # No trait on the floor, or one: nothing is tied, nothing is changed.
        @test rebalance(θ̂, spec) === nothing
        θ_one = with_floor((s,))
        @test isapprox(nll(θ_one), nll(θ̂); rtol = 1e-8)
        @test rebalance(θ_one, spec) === nothing
        for t in 1:p
            t == s && continue
            θ_tied = with_floor((s, t))
            @test isapprox(d(θ_tied)[t], d(θ_tied)[s]; rtol = 1e-12)
            # The release keeps every d[t], so Σ, the likelihood and the
            # profiled quantity are the same, and no trait is left on the floor.
            θ_free = rebalance(θ_tied, spec)
            @test θ_free !== nothing
            gfn = _TVB._make_total_variance_closure(spec, t)
            if θ_free !== nothing
                @test isapprox(d(θ_free), d(θ_tied); rtol = 1e-12)
                @test isapprox(nll(θ_free), nll(θ_tied); rtol = 1e-12)
                @test isapprox(gfn(θ_free), gfn(θ_tied); rtol = 1e-12)
                @test minimum(own(θ_free)) ≥ 0.999 * exp(2 * θ_free[p + 1])
            end
            # A refit that starts tied, at the exact bound, where the profile
            # deviance is the cutoff. Before the change it stayed tied and
            # returned a deviance of 9 to 42.
            for c in (set.lower[t], set.upper[t])
                ll_c, ok, θ_new, _ = _TVB._derived_refit_with_fixed(fit, gfn, c, Y, X, nothing;
                                                                    θ_warm = θ_tied)
                @test ok
                @test isapprox(2 * (fit.logLik - ll_c), cutoff; atol = 0.02)
                @test rebalance(θ_new, spec) === nothing
            end
        end
    end

    @testset "sixteen bounds, two data sets" begin
        # Stated accuracy: 2e-4 relative. The largest error measured here is
        # 4.8e-5; before the change four lower bounds missed by 1.8e-2 to 1.0e-1.
        for (k, set) in enumerate(_TVB_SETS)
            Yk, Xk = k == 1 ? (Y, X) : _tvb_data(set.m, set.S, 200)
            fk = k == 1 ? fit : fit_gaussian_gllvm(Yk; K = 1, has_diag = true, X = Xk)
            @test isapprox(fk.logLik, set.logLik; atol = 1e-6)
            for t in 1:p
                r = profile_ci_total_variance(fk, t; y = Yk, X = Xk)
                @test r.method === :profile
                @test !r.boundary
                @test isapprox(r.estimate, set.S[t, t]; rtol = 1e-5)
                @test isapprox(r.lower, set.lower[t]; rtol = 2e-4)
                @test isapprox(r.upper, set.upper[t]; rtol = 2e-4)
            end
        end
    end

    @testset "a fit that is itself tied keeps its interval" begin
        # K = 2, 5 traits, 300 units. The main fit reports converged = true with two
        # traits on the floor, 0.49 below the likelihood maximum. A refit that is
        # released from the floor and measured against that fit gives bounds 1.8%
        # to 2.2% too wide on every trait, with no warning.
        S = [1.804110 1.648820 -0.010242 -0.416228 -2.003720;
             1.648820 3.631640 0.755117 -0.309264 -3.289170;
             -0.010242 0.755117 3.187590 1.351200 -1.000040;
             -0.416228 -0.309264 1.351200 1.203560 0.395100;
             -2.003720 -3.289170 -1.000040 0.395100 4.355370]
        lower = [1.54372066, 3.10747678, 2.72751340, 1.02984961, 3.72674808]
        upper = [2.12651402, 4.28062738, 3.75721827, 1.41864373, 5.13368917]
        Yt, Xt = _tvb_data(zeros(5), S, 300)
        ft = fit_gaussian_gllvm(Yt; K = 2, has_diag = true, X = Xt)
        for t in 1:5
            r = profile_ci_total_variance(ft, t; y = Yt, X = Xt)
            @test r.method === :profile
            @test isapprox(r.lower, lower[t]; rtol = 1e-3)
            @test isapprox(r.upper, upper[t]; rtol = 1e-3)
        end
    end
end
