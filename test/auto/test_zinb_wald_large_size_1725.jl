using GLLVModels, Test, StableRNGs
using Distributions: Poisson

# Standard errors of a zero-inflated NB2 fit whose size r is far above the Poisson limit.
#
# The kernel formed p = r / (r + μ) and then p^r and logpdf(NegativeBinomial(r, p)). The
# rounding of p (1e-16) is multiplied by r, so the log-density was a staircase in μ with
# steps of about r * 1e-16, while the score (computed without p) stayed smooth. Measured on
# the counts below, with the fitted point and r set by hand:
#   r = 1e9, 1e10 : 6 or 7 of the 16 standard errors NaN, among them intercepts and loadings;
#   r = 1e11      : the objective had no value at 49 of 200 points next to the estimate
#                   (the site mode search stops where the score is not zero), all 16 NaN;
#   r >= 1e12     : no value at the estimate itself, all 16 NaN.
# With the mass formed from the mean only r, which the data do not identify there, is NaN.

const _ZLS1725 = GLLVModels

# Zero-inflated Poisson counts (the limit r = Inf), the same on every Julia version.
function _zls1725_data(rng, p, n; zi = 0.3)
    Λ = [0.8, -0.5, 0.6, 0.4, -0.7][1:p]; β = 1.0 .+ 0.3 .* (1:p) ./ p
    z = randn(rng, n)
    Y = zeros(Int, p, n)
    for s in 1:n, t in 1:p
        rand(rng) < zi && continue
        Y[t, s] = rand(rng, Poisson(exp(β[t] + Λ[t] * z[s])))
    end
    return Y
end

# The fit with its size set to `r` and the log-likelihood recomputed there.
function _zls1725_pin(fit, Y, r)
    T = typeof(fit)
    f1 = T((f === :r ? float(r) : getfield(fit, f) for f in fieldnames(T))...)
    ad = _ZLS1725._family_ci(f1, Y)
    ll = -ad.nll(ad.θ)
    return T((f === :r ? float(r) : f === :loglik ? ll : getfield(fit, f) for f in fieldnames(T))...)
end

@testset "ZINB: standard errors at a very large size (refs #1725)" begin
    @testset "log-density and score agree at r = $r" for r in (1e9, 1e10, 1e11, 1e12, 1e14)
        fam = _ZLS1725.ZINB(r)
        for ηz in (-0.8, 0.4), ηc in (-0.5, 0.3, 1.1, 2.0), y in (0, 1, 3, 9)
            h = 1e-6
            fd = (_ZLS1725._tp_pieces(fam, y, ηz, ηc + h)[5] -
                  _ZLS1725._tp_pieces(fam, y, ηz, ηc - h)[5]) / (2h)
            sc = _ZLS1725._tp_pieces(fam, y, ηz, ηc)[2]
            # The rounded kernel misses by up to r * 1e-16 / h: 1e-1 at r = 1e9.
            @test isapprox(fd, sc; atol = 1e-7, rtol = 1e-7)
        end
    end

    Y = _zls1725_data(StableRNG(1), 5, 80)
    fit = fit_zinb_gllvm(Y; K = 1)
    # no overdispersion for `r` to measure: a boundary, reported as not converged (refs #2046)
    @test !fit.converged && fit.size_flagged
    @test fit.r > 1e6                       # counts with no overdispersion: the size runs off
    ref = confint(_zls1725_pin(fit, Y, 1e7), Y)
    nlin = length(ref.term) - 1
    @test ref.term[end] == "r"
    @test all(isfinite, ref.se[1:nlin])

    @testset "size set to $r" for r in (1e9, 1e10, 1e11, 1e12, 1e14)
        pinned = _zls1725_pin(fit, Y, r)
        @test isfinite(pinned.loglik)
        # The likelihood has a value at every point next to the estimate.
        ad = _ZLS1725._family_ci(pinned, Y)
        rng = StableRNG(7)
        nfail = count(1:200) do _
            ad.nll(ad.θ .* (1 .+ 1e-4 .* randn(rng, length(ad.θ)))) == 1e12
        end
        @test nfail == 0
        ci = confint(pinned, Y)
        # Only r is without a standard error.
        @test ci.boundary_terms == ["r"]
        @test isnan(ci.se[end])
        @test all(isfinite, ci.se[1:nlin])
        @test all(ci.lower[1:nlin] .< ci.estimate[1:nlin] .< ci.upper[1:nlin])
        # The other standard errors no longer depend on the size: at r = 1e7 the model is the
        # zero-inflated Poisson limit to about 1e-6 already.
        @test isapprox(ci.se[1:nlin], ref.se[1:nlin]; rtol = 1e-4)
    end
end
