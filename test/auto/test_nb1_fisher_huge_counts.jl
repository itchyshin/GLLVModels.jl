using Test
using GLLVModels
using Random
using Distributions: NegativeBinomial

# NB1 expected information at very large means. Once the summation window of
# `_nb1_fisher_mu_window` passed its 2e5-term cap (μ (1 + φ) above about 5e7) the weight
# fell through to an older path and came back too large by the factor (1 + φ)/φ: 1.5 at
# μ = 1e8, φ = 2 and 101 at μ = 1e9, φ = 0.01. The Newton steps of the per-site mode
# search were then that much too short, the search ran out of iterations, and the Laplace
# marginal was evaluated away from the mode: -390510.6 where the value is -2442.4 for
# counts near 1e9 with φ = 0.05, with no error or warning.

# The window sum itself, one term per count, with no cost cap (the reference).
function _nb1_fisher_full_window(μ, φ)
    r = μ / φ; q = φ / (1 + φ); σ = sqrt(μ * (1 + φ))
    lo = max(0, floor(Int, μ - 14σ)); hi = ceil(Int, μ + 14σ + 40 * (1 + φ))
    P = 1.0; S = GLLVModels._nb1_trigamma_rise(r, lo); tot = P; E = P * S
    for y in (lo + 1):hi
        S += inv(r + y - 1)^2
        P *= q * (y - 1 + r) / y
        tot += P; E += P * S
    end
    return E / tot / φ^2
end

@testset "NB1 Fisher information past the window cap" begin
    @testset "matches the uncapped window sum" begin
        cases = ((1e8, 2.0), (2e7, 2.0), (5e7, 0.5), (1e9, 0.01), (1e8, 1e-5), (3e9, 0.3),
                 (1e7, 21.0), (1e6, 121.0), (1e8, 121.0), (1e5, 1000.0), (1e7, 1000.0))
        for (μ, φ) in cases
            σ = sqrt(μ * (1 + φ))
            @test 28σ + 40 * (1 + φ) > 2.0e5                # past the cap
            @test GLLVModels._nb1_fisher_mu(μ, φ) ≈ _nb1_fisher_full_window(μ, φ) rtol = 1e-10
        end
    end

    @testset "large-mean limit 1 / (μ (1 + φ))" begin
        for (μ, φ) in ((1e8, 2.0), (2e7, 2.0), (5e7, 0.5), (1e9, 0.01), (1e10, 0.05))
            @test GLLVModels._nb1_fisher_mu(μ, φ) * μ * (1 + φ) ≈ 1 rtol = 1e-5
        end
    end

    @testset "no jump at the cap" begin
        φ = 2.0
        μcap = (2.0e5 - 40 * (1 + φ))^2 / (28^2 * (1 + φ))     # window length exactly 2e5
        lo = GLLVModels._nb1_fisher_mu(0.999 * μcap, φ) * 0.999 * μcap
        hi = GLLVModels._nb1_fisher_mu(1.001 * μcap, φ) * 1.001 * μcap
        @test lo ≈ hi rtol = 1e-7
    end

    @testset "Laplace marginal at counts near 1e9" begin
        rng = MersenneTwister(1)
        p, n, φ = 6, 30, 0.05
        Λ = reshape(0.3 .* [1.0, -0.8, 0.6, 0.4, -0.5, 0.7], p, 1)
        β = log.(1e9 .* (0.5 .+ (1:p) ./ p))
        z = randn(rng, n)
        μ = exp.(β .+ Λ * z')
        Y = [rand(rng, NegativeBinomial(μ[t, s] / φ, 1 / (1 + φ))) for t in 1:p, s in 1:n]

        # Reference: the site integral ∫ Π_t NB1(y_t | exp(β_t + λ_t z)) N(z; 0, 1) dz by the
        # trapezoid rule around the maximum of the integrand.
        fam = GLLVModels.NB1(φ)
        function site_ref(y)
            g(z) = sum(GLLVModels._glm_logpdf(fam, exp(β[t] + Λ[t, 1] * z), 1, y[t]) for t in 1:p) -
                   z^2 / 2 - log(2π) / 2
            a, b = -8.0, 8.0                                  # ternary search for the maximum
            for _ in 1:200
                m1 = a + (b - a) / 3; m2 = b - (b - a) / 3
                g(m1) < g(m2) ? (a = m1) : (b = m2)
            end
            ẑ = (a + b) / 2; g0 = g(ẑ)
            w = 1.0
            while g(ẑ + w) > g0 - 0.5 && w > 1e-12             # one-sd half width
                w /= 2
            end
            while g(ẑ + w) < g0 - 0.5
                w *= 0.9
            end
            zs = range(ẑ - 12w, ẑ + 12w; length = 4001)
            return g0 + log(sum(exp(g(x) - g0) for x in zs) * step(zs))
        end
        ref = sum(site_ref(view(Y, :, s)) for s in 1:n)

        ll_obs = nb1_marginal_loglik_laplace(Y, Λ, β, φ)
        ll_fis = nb1_marginal_loglik_laplace(Y, Λ, β, φ; hessian = :fisher)
        @test ll_obs ≈ ref atol = 1e-3
        @test ll_fis ≈ ref atol = 1e-3
    end
end
