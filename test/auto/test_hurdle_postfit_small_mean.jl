# Hurdle-Poisson / hurdle-NB post-fit at a very small count mean (lane f8-04-1214).
#
# `predict` and `residuals` formed the zero-truncation term as `1 - p0` with p0 = exp(-μ)
# (Poisson) or (r/(r+μ))^r (NB2). For small μ that subtraction cancels: at μ = exp(-36) the
# zero-truncated mean μ/(1 - p0) came out as 1.04 (Poisson) and 0.52 (NB2) where the value is
# 1 + μ/2, and from μ ≈ 1e-16 down it was Inf, with NaN Dunn–Smyth residuals. A trait whose
# positive counts are all 1 has its count mean driven to 0, so this is reachable.
using Test
using Random
using Distributions
using GLLVModels

@testset "hurdle post-fit at a small count mean" begin
    p, n = 3, 8
    Y = [1 0 1 1 0 1 0 1; 2 0 3 1 0 4 2 1; 0 1 5 2 3 0 1 2]
    βz = [0.3, 0.2, 0.1]
    πv = inv.(1 .+ exp.(-βz))
    Λ0 = zeros(p, 0)                       # K = 0: η^c = β^c, no latent mode involved
    mkfit(kind, βc1) = kind === :poisson ?
        GLLVModels.HurdlePoissonFit(βz, [βc1, 0.5, 0.7], Λ0, -10.0, true, 5) :
        GLLVModels.HurdleNBFit(βz, [βc1, 0.5, 0.7], Λ0, 2.0, -10.0, true, 5)

    @testset "$kind, βc = $βc1" for kind in (:poisson, :nb), βc1 in (-25.0, -36.0, -40.0, -800.0)
        fit = mkfit(kind, βc1)
        μ = exp(βc1)
        # zero-truncated mean: 1 + μ/2 + O(μ²) for both count parts (NB2: 1 + μ(1 + 1/r)/2)
        want = kind === :poisson ? 1 + μ / 2 : 1 + μ * (1 + 1 / 2.0) / 2
        pos = GLLVModels.predict(fit, Y; type = :positive)
        @test all(isfinite, pos)
        @test all(x -> isapprox(x, want; rtol = 1e-12), pos[1, :])
        resp = GLLVModels.predict(fit, Y; type = :response)
        @test all(x -> isapprox(x, πv[1] * want; rtol = 1e-12), resp[1, :])

        # Residuals: the truncated count is 1 with probability 1 − O(μ), so a count of 1 has
        # the CDF interval [1 − π, 1] and a zero has [0, 1 − π]; one uniform draw per cell,
        # sites outer and traits inner.
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(11))
        @test all(isfinite, R)
        rng = MersenneTwister(11)
        V = Matrix{Float64}(undef, p, n)
        for s in 1:n, t in 1:p
            V[t, s] = rand(rng)
        end
        for s in 1:n
            u = Y[1, s] == 0 ? (1 - πv[1]) * V[1, s] : (1 - πv[1]) + πv[1] * V[1, s]
            @test isapprox(R[1, s], quantile(Normal(), u); atol = 1e-9)
        end
    end

    @testset "$kind: ordinary means unchanged" for kind in (:poisson, :nb)
        # Reference in BigFloat from the definition, at means where `1 - p0` is harmless.
        fit = mkfit(kind, -1.0)
        βc = [-1.0, 0.5, 0.7]
        pos = GLLVModels.predict(fit, Y; type = :positive)
        for t in 1:p
            μ = exp(big(βc[t]))
            p0 = kind === :poisson ? exp(-μ) : (2 / (2 + μ))^2
            @test isapprox(pos[t, 1], Float64(μ / (1 - p0)); rtol = 1e-13)
        end
        R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(5))
        rng = MersenneTwister(5)
        for s in 1:n, t in 1:p
            v = rand(rng); y = Y[t, s]; μ = exp(βc[t])
            d = kind === :poisson ? Poisson(μ) : NegativeBinomial(2.0, 2.0 / (2.0 + μ))
            p0 = pdf(d, 0)
            F(k) = k <= 0 ? 0.0 : (cdf(d, k) - p0) / (1 - p0)
            u = y == 0 ? (1 - πv[t]) * v :
                (1 - πv[t]) + πv[t] * (F(y - 1) + (F(y) - F(y - 1)) * v)
            @test isapprox(R[t, s], quantile(Normal(), u); atol = 1e-8)
        end
    end

    @testset "a count above 1 at a vanishing mean is an extreme positive residual" begin
        for kind in (:poisson, :nb)
            fit = mkfit(kind, -40.0)
            Y2 = copy(Y); Y2[1, 1] = 3
            R = GLLVModels.residuals(fit, Y2; rng = MersenneTwister(3))
            @test isfinite(R[1, 1]) && R[1, 1] > 8
        end
    end
end
