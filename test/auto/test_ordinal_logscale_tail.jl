# G03 obs-lik-extra-F1. Per-trait ordinal log-probability must follow the
# log-scale CDF (gllvmTMB fid 14 / 20), not log(max(F(hi)-F(lo), 1e-12)).
# On main, probit category 1 with cutpoint 0 and η = 10 returns log(1e-12)
# ≈ -27.631. The log-Φ contribution is log(Φ(-10)) ≈ -53.231.

using Test
using GLLVModels
using Distributions: Normal, cdf, pdf, logcdf

const GM = GLLVModels

function _fd1(f, x; h = 1e-5)
    return (f(x + h) - f(x - h)) / (2h)
end

function _fd2(f, x; h = 1e-4)
    return (f(x + h) - 2 * f(x) + f(x - h)) / (h * h)
end

# Λ = 0 ⇒ η = β, the latent mode stays at 0, and the Laplace correction is 0,
# so the site loglik is the conditional log category probability.
function _pertrait_ll(y, η, τrow, link)
    C = length(τrow) + 1
    return GM.ordinal_loglik_site_pertrait(
        [y], zeros(1, 1), [η], reshape(collect(τrow), 1, :), [C], link)
end

function _shared_ll(y, η, τ, link)
    return GM.ordinal_loglik_site([y], zeros(1, 1), collect(τ), link; offset = [η])
end

@testset "ordinal log-scale tail (G03 obs-lik-extra-F1)" begin
    probit = GM.ProbitLink()
    logit = GM.LogitLink()
    log_floor = log(1e-12)

    @testset "probit category 1, cutpoint 0, η = 10" begin
        τ = [0.0]
        η = 10.0
        ll = _pertrait_ll(1, η, τ, probit)
        oracle = log(cdf(Normal(), -η))
        s, W = GM._ord_score_weight(1, η, τ, probit)
        u = -η
        r = pdf(Normal(), u) / cdf(Normal(), u)
        @test ll ≈ oracle atol = 1e-8
        @test ll < -50
        @test abs(ll - log_floor) > 20
        @test _shared_ll(1, η, τ, probit) ≈ oracle atol = 1e-8
        @test s ≈ -r atol = 1e-5
        @test W ≈ r * (r + u) atol = 1e-4
        f = x -> _pertrait_ll(1, x, τ, probit)
        @test s ≈ _fd1(f, η) atol = 1e-5
        @test W ≈ -_fd2(f, η) atol = 1e-3
    end

    @testset "probit category 1 just inside the 1e-12 floor, η = 7.5" begin
        τ = [0.0]
        η = 7.5
        ll = _pertrait_ll(1, η, τ, probit)
        oracle = log(cdf(Normal(), -η))
        s, _ = GM._ord_score_weight(1, η, τ, probit)
        f = x -> _pertrait_ll(1, x, τ, probit)
        @test oracle < log_floor
        @test ll ≈ oracle atol = 1e-8
        @test s ≈ _fd1(f, η) atol = 1e-4
        @test abs(s) > 1
    end

    @testset "probit top category, cutpoint 0, η = -10" begin
        τ = [0.0]
        η = -10.0
        ll = _pertrait_ll(2, η, τ, probit)
        oracle = log(cdf(Normal(), η))
        s, W = GM._ord_score_weight(2, η, τ, probit)
        r = pdf(Normal(), η) / cdf(Normal(), η)
        @test ll ≈ oracle atol = 1e-8
        @test ll < -50
        @test s ≈ r atol = 1e-5
        @test W ≈ r * (r + η) atol = 1e-4
        f = x -> _pertrait_ll(2, x, τ, probit)
        @test s ≈ _fd1(f, η) atol = 1e-5
        @test W ≈ -_fd2(f, η) atol = 1e-3
    end

    @testset "probit middle category in the left tail" begin
        τ = [0.0, 1.0]
        η = 9.0
        ll = _pertrait_ll(2, η, τ, probit)
        oracle = log(cdf(Normal(), 1.0 - η) - cdf(Normal(), 0.0 - η))
        s, W = GM._ord_score_weight(2, η, τ, probit)
        @test oracle < log_floor
        @test ll ≈ oracle atol = 1e-8
        @test ll < -30
        f = x -> _pertrait_ll(2, x, τ, probit)
        @test s ≈ _fd1(f, η) atol = 1e-4
        @test W ≈ -_fd2(f, η) atol = 1e-3
    end

    @testset "logit category 1, cutpoint 0, η = 29" begin
        τ = [0.0]
        η = 29.0
        ll = _pertrait_ll(1, η, τ, logit)
        oracle = -log1p(exp(η))
        s, W = GM._ord_score_weight(1, η, τ, logit)
        @test oracle < -28.5
        @test ll ≈ oracle atol = 1e-8
        @test abs(ll - log_floor) > 1
        f = x -> _pertrait_ll(1, x, τ, logit)
        @test s ≈ _fd1(f, η) atol = 1e-5
        @test s ≈ -1 atol = 1e-4
        @test W ≈ -_fd2(f, η) atol = 1e-3
        @test W > 0
    end

    @testset "logit top category, cutpoint 0, η = -29" begin
        τ = [0.0]
        η = -29.0
        ll = _pertrait_ll(2, η, τ, logit)
        oracle = -log1p(exp(-η))
        s, W = GM._ord_score_weight(2, η, τ, logit)
        @test ll ≈ oracle atol = 1e-8
        @test ll < -28.5
        f = x -> _pertrait_ll(2, x, τ, logit)
        @test s ≈ _fd1(f, η) atol = 1e-5
        @test s ≈ 1 atol = 1e-4
        @test W ≈ -_fd2(f, η) atol = 1e-3
    end

    @testset "interior log-prob, score, and curvature" begin
        τ = [-0.5, 1.2]
        η = 0.25
        for (link, F) in (
                (logit, x -> inv(1 + exp(-x))),
                (probit, x -> cdf(Normal(), x)),
            )
            for (c, oracle) in (
                    (1, log(F(τ[1] - η))),
                    (2, log(F(τ[2] - η) - F(τ[1] - η))),
                    (3, log(1 - F(τ[2] - η))),
                )
                ll = _pertrait_ll(c, η, τ, link)
                s, W = GM._ord_score_weight(c, η, τ, link)
                f = x -> _pertrait_ll(c, x, τ, link)
                @test ll ≈ oracle atol = 1e-8
                @test isfinite(s) && isfinite(W)
                @test s ≈ _fd1(f, η) atol = 1e-5
                @test W ≈ -_fd2(f, η) atol = 1e-3
            end
        end
    end

    @testset "log(1e-300) floor and a flat score beyond it" begin
        τ = [0.0]
        lp = GM._ord_logprob(1, 80.0, τ, probit)
        s, W = GM._ord_score_weight(1, 80.0, τ, probit)
        @test lp == GM._ORD_LOG_TINY
        @test lp < -690
        @test s == 0
        @test W == 0
        # Still the exact tail at η = 10 (above the floor, below the old 1e-12 floor).
        @test GM._ord_logprob(1, 10.0, τ, probit) ≈ logcdf(Normal(), -10.0) atol = 1e-8
    end
end
