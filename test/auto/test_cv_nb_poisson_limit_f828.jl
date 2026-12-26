using GLLVModels, Test, Random
using Distributions: NegativeBinomial, Normal, Poisson, logpdf, quantile

# cv_gllvm scored a held-out NB2 cell with the success probability r / (r + μ) clamped to
# [1e-12, 1 - 1e-12]. At the upper clamp the scored distribution has mean r·1e-12, not μ, so
# a fold fit at the Poisson limit (r above about 1e12·μ; fold fits on data with no
# overdispersion stop anywhere from 1e9 to 1e24), or a predicted mean near 0 at an ordinary
# r, gave a wrong held-out log-likelihood and wrong Dunn-Smyth residuals.

const _F828 = GLLVModels

# Only the dispersion field is read by the cell evaluator.
struct _F828Shared; r::Float64; end
struct _F828Grouped; r_group::Vector{Float64}; group::Vector{Int}; end

_f828_cell(fit, y, μ; t = 1) =
    _F828._cv_cell_eval(fit, NegativeBinomial(), y, μ, t, 1, nothing, MersenneTwister(1))
_f828_pois(y, μ) =
    (logpdf(Poisson(μ), y), _F828._ds_z_discrete(Poisson(μ), y, rand(MersenneTwister(1))))

@testset "cv_gllvm NB2 cell at the Poisson limit (f8-28)" begin
    @testset "cv NB2 cell at the Poisson limit is the Poisson cell" begin
        for r in (1e12, 6.5e12, 1e13, 1e15, 1e18, 1e24, Inf), μ in (0.3, 2.0, 40.0), y in (0, 2, 6, 60)
            ll, res = _f828_cell(_F828Shared(r), y, μ)
            llp, resp = _f828_pois(y, μ)
            @test isapprox(ll, llp; atol = 1e-6, rtol = 1e-8)
            @test isapprox(res, resp; atol = 1e-6, rtol = 1e-8)
        end
        # Grouped dispersion: species 2 reads r_group[group[2]].
        fitg = _F828Grouped([3.0, 1e15], [1, 2])
        ll, res = _f828_cell(fitg, 6, 2.0; t = 2)
        llp, resp = _f828_pois(6, 2.0)
        @test isapprox(ll, llp; atol = 1e-6)
        @test isapprox(res, resp; atol = 1e-6)
    end

    @testset "cv NB2 cell: scored mean is μ at every size" begin
        # The score is continuous in r near the Poisson limit, and close to Poisson at r = 1e8.
        for μ in (0.3, 2.0, 40.0), y in (0, 2, 6, 60)
            below = _f828_cell(_F828Shared(0.99e9 * max(μ, 1.0)), y, μ)
            above = _f828_cell(_F828Shared(1.01e9 * max(μ, 1.0)), y, μ)
            @test isapprox(below[1], above[1]; atol = 1e-4)
            @test isapprox(below[2], above[2]; atol = 1e-4)
            ll8, _ = _f828_cell(_F828Shared(1e8 * max(μ, 1.0)), y, μ)
            @test isapprox(ll8, logpdf(Poisson(μ), y); atol = 1e-4)
        end
        # Ordinary sizes are the plain NB2 density, as before.
        for r in (0.5, 2.0, 30.0, 1e4), μ in (0.3, 2.0, 40.0), y in (0, 2, 6, 60)
            ll, _ = _f828_cell(_F828Shared(r), y, μ)
            @test ll ≈ logpdf(NegativeBinomial(r, r / (r + μ)), y)
        end
        # A mean far above the size is capped at 1e12·r, so that a predicted mean that
        # overflows still has a finite score. Just below the cap the mean is used as it is.
        r = 1e-4
        for (μ, used) in ((0.9e8, 0.9e8), (1e9, 1e8), (Inf, 1e8))
            ll, res = _f828_cell(_F828Shared(r), 3, μ)
            @test ll ≈ logpdf(NegativeBinomial(r, r / (r + used)), 3)
            @test isfinite(res)
        end
    end

    @testset "cv NB2 cell: a tiny mean" begin
        # r / (r + μ) is within rounding of 1 here, so a density or a tail probability formed
        # from it is off, and the density is -Inf for a positive count once it rounds to 1.
        # Reference: the NB2 density in BigFloat, and for the residual its upper-tail sum.
        nb2_big(r, μ, y) = Float64(setprecision(BigFloat, 256) do
            R, M = BigFloat(r), BigFloat(μ)
            sum(log(R + k) - log(BigFloat(k + 1)) for k in 0:(y - 1); init = big(0.0)) +
                R * log(R / (R + M)) + y * log(M / (R + M))
        end)
        for r in (1e5, 1e6, 1e7, 1e8, 5e8), μ in (1e-12, 1e-11, 1e-10, 1e-9), y in (0, 1, 2, 6)
            ll, res = _f828_cell(_F828Shared(r), y, μ)
            @test isapprox(ll, nb2_big(r, μ, y); atol = 1e-14, rtol = 1e-10)
            y == 0 && continue
            v = rand(MersenneTwister(1))
            uc = exp(nb2_big(r, μ, y)) * (1 - v) + sum(exp(nb2_big(r, μ, k)) for k in (y + 1):(y + 4))
            @test isapprox(res, -quantile(Normal(), uc); rtol = 1e-10)
        end
        # Three counts at r = 7.5e8 and mean 1.6e-7: with the rounded r / (r + μ) the residual
        # was about 0.2 too large.
        _, res = _f828_cell(_F828Shared(7.5e8), 3, 1.6e-7)
        v = rand(MersenneTwister(1))
        uc = exp(nb2_big(7.5e8, 1.6e-7, 3)) * (1 - v) + exp(nb2_big(7.5e8, 1.6e-7, 4))
        @test isapprox(res, -quantile(Normal(), uc); rtol = 1e-10)
        @test_throws DomainError _f828_cell(_F828Shared(NaN), 1, 2.0)
        # An ordinary r with a mean near 0 was clamped too.
        @test isapprox(_f828_cell(_F828Shared(3.5), 1, 1e-12)[1], nb2_big(3.5, 1e-12, 1); rtol = 1e-10)
    end

    @testset "cv_gllvm NB2 on Poisson data agrees with its own predictions" begin
        rng = MersenneTwister(3); p, n = 5, 80
        Λ = reshape([0.8, -0.5, 0.6, 0.4, -0.7], p, 1); z = randn(rng, n)
        Y = [rand(rng, Poisson(exp(0.3 * t / p + Λ[t] * z[s]))) for t in 1:p, s in 1:n]
        cv = cv_gllvm(Y; k_folds = 4, split = :site, family = NegativeBinomial(), K = 1,
                      rng = MersenneTwister(7))
        @test isfinite(cv.loglik)
        # Every fold fit sits far inside the Poisson limit on this draw (r from 2e11 to 3e12),
        # so the held-out log-likelihood is the Poisson log-density of the held-out predictions.
        # Before the fix one fold (r = 3.0e12) was scored 33 log-likelihood units too low.
        if all(f -> f.r > 1e9, cv.fits)
            ref = sum(logpdf(Poisson(max(cv.predictions[t, s], 1e-12)), Y[t, s]) for t in 1:p, s in 1:n)
            @test isapprox(cv.loglik, ref; atol = 1e-3)
        end
    end
end
