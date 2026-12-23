using GLLVModels, Test, Random
using Distributions: Poisson, NegativeBinomial

# Wald intervals of the shared-dispersion NB2 and NB1 fits when the dispersion sits at the
# Poisson limit (T14 F1). `fit_nb_gllvm` on counts with no overdispersion stops at an r
# above 1e6 (1.6e7 to 1e14 have been recorded), `fit_nb1_gllvm` at a phi below 1e-6. The
# likelihood is flat there, so the finite-difference curvature in the log-dispersion
# direction is zero up to rounding. The adapters did not set the `boundary` flag that the
# grouped adapters set, so the answer followed the sign of that rounding: `NaN` with
# `boundary_terms` when it came out negative, but `pd_hessian = true`, a standard error of
# several hundred to several thousand log units and the interval [0, Inf] when positive.

const _N828 = GLLVModels

# The same fit with the dispersion field set to `value` and `loglik` recomputed there.
function _n828_pin(fit, Y, field::Symbol, value)
    T = typeof(fit)
    f1 = T((f === field ? float(value) : getfield(fit, f) for f in fieldnames(T))...)
    ad = _N828._family_ci(f1, Y)
    ll = -ad.nll(ad.θ)
    return T((f === field ? float(value) : f === :loglik ? ll : getfield(fit, f) for f in fieldnames(T))...)
end

@testset "shared NB2 / NB1 Wald interval at the dispersion boundary (f8-28)" begin
    rng = MersenneTwister(3); p, n = 5, 80
    Λ = [0.8, -0.5, 0.6, 0.4, -0.7]; z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(0.3 * t / p + Λ[t] * z[s]))) for t in 1:p, s in 1:n]
    routes = (
        ("NBFit", fit_nb_gllvm(Y; K = 1), :r, "r", (1e7, 1e8, 1e10), 1e-8, 3.0),
        ("NB1Fit", fit_nb1_gllvm(Y; K = 1), :φ, "phi", (1e-7, 1e-8, 1e-10), 1e8, 0.5),
    )
    @testset "$name" for (name, fit, field, term, limit_values, far_value, interior) in routes
        @testset "adapter flag" begin
            for v in limit_values
                ad = _N828._family_ci(_n828_pin(fit, Y, field, v), Y)
                @test ad.names[end] == term
                @test ad.boundary[end]
                @test !any(ad.boundary[1:(end - 1)])
            end
            @test _N828._family_ci(_n828_pin(fit, Y, field, far_value), Y).boundary[end]
            # The limit is on the dispersion alone, whatever the size of the means (refs #1880).
            field === :r && @test _N828._family_ci(_n828_pin(fit, Y, field, 2.76e6), Y).boundary[end]
            @test !any(_N828._family_ci(_n828_pin(fit, Y, field, interior), Y).boundary)
        end
        @testset "confint at $field = $v" for v in limit_values
            pinned = _n828_pin(fit, Y, field, v)
            ci = confint(pinned, Y)
            i = lastindex(ci.term)
            @test ci.term[i] == term
            @test ci.estimate[i] ≈ v
            # Not identified: no SE and no bounds, whatever the sign of the rounding.
            @test isnan(ci.se[i]) && isnan(ci.lower[i]) && isnan(ci.upper[i])
            @test ci.boundary_terms == [term]
            @test !ci.pd_hessian
            # The other terms keep their intervals.
            @test all(isfinite, ci.se[1:(i - 1)])
            @test all(ci.lower[1:(i - 1)] .< ci.estimate[1:(i - 1)] .< ci.upper[1:(i - 1)])
            V = vcov(pinned, Y)
            @test all(isnan, V[i, :]) && all(isnan, V[:, i])
            @test all(isfinite, V[1:(i - 1), 1:(i - 1)])
        end
    end

    @testset "interior dispersion is unchanged" begin
        rng2 = MersenneTwister(829)
        Ynb = [rand(rng2, NegativeBinomial(2.0, 2.0 / (2.0 + exp(0.5 + 0.3 * t / p + Λ[t] * z[s])))) for t in 1:p, s in 1:n]
        for (fit, d) in ((fit_nb_gllvm(Ynb; K = 1), :r), (fit_nb1_gllvm(Ynb; K = 1), :φ))
            @test 1e-6 < getfield(fit, d) < 1e6
            ci = confint(fit, Ynb)
            @test ci.pd_hessian
            @test isempty(ci.boundary_terms)
            @test 0 < ci.lower[end] < ci.estimate[end] < ci.upper[end] < Inf
        end
    end
end
