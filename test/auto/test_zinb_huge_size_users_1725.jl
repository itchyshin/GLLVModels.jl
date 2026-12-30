using GLLVModels, Test, StableRNGs, ForwardDiff
using Distributions: NegativeBinomial, Poisson
using Statistics: mean, var

# Once the zero-inflated NB2 kernel is smooth a fitted size can run to 1e27 and beyond
# (1e153 seen). The samplers and the curvature must still work there.
const _ZHS1725 = GLLVModels

@testset "ZINB at a huge size: samplers and curvature (refs #1725)" begin
    β = [0.3, 1.0]; Λ = zeros(2, 1); βz = fill(-30.0, 2)
    @testset "simulate at r = $r" for r in (1e8, 1e14, 1e17, 1e30, 1e153)
        fit = ZINBFit(βz, β, Λ, r, -1.0, true, 1)
        Y = simulate(fit, 4000; rng = StableRNG(1))
        @test vec(mean(Y, dims = 2)) ≈ exp.(β) rtol = 0.05
        zi = fit_zi_gllvm(_ZHS1725.simulate(fit, 60; rng = StableRNG(2));
                          family = zi_nbinom2(), K = 1, iterations = 2)
        zi.phi .= r
        @test all(vec(mean(simulate(zi, 4000; rng = StableRNG(3)), dims = 2)) .> 0.5)
        ad = _ZHS1725._family_ci(fit, Y)
        @test mean(ad.simulate(StableRNG(4))) > 1.0
    end
    @testset "curvature at r = $r" for r in (1e17, 1e90, 1e120, 1e160, 1e250)
        for y in (0, 3), ηc in (-2.0, 0.4, 3.0)
            zip = _ZHS1725._tp_observed_Wc_z(_ZHS1725.ZIPoisson(), y, 0.2, ηc, NaN)
            @test _ZHS1725._tp_observed_Wc_z(_ZHS1725.ZINB(r), y, 0.2, ηc, NaN) ≈ zip rtol = 1e-10
            @test _ZHS1725._zi_observed_curvature(_ZHS1725._ZiNB2Cell(0.2, r), y, ηc) ≈ zip rtol = 1e-8
        end
    end
    @testset "residuals and curvature near floatmax (r = $r)" for r in (1e160, 3e307)
        fit = ZINBFit(βz, β, Λ, r, -1.0, true, 1)
        Y = simulate(fit, 50; rng = StableRNG(1))
        @test all(isfinite, residuals(fit, Y; rng = StableRNG(2)))
        for y in (0, 3)
            @test isfinite(_ZHS1725._tp_observed_Wc_z(_ZHS1725.ZINB(r), y, 0.2, 3.0, NaN))
            @test isfinite(_ZHS1725._tp_pieces(_ZHS1725.ZINB(r), y, 0.2, 3.0)[2])
        end
    end
    @testset "the fitters report a finite size on Poisson counts" begin
        Y = simulate(ZINBFit(fill(-1.0, 4), fill(1.0, 4), reshape([0.6, -0.4, 0.5, 0.3], 4, 1),
                             1e8, -1.0, true, 1), 40; rng = StableRNG(6))
        @test fit_zinb_gllvm(Y; K = 1).r <= 1e100
        @test all(<=(1e100), fit_zi_gllvm(Y; family = zi_nbinom2(), K = 1).phi)
    end
    @testset "the sampler keeps the mean below the switch to Poisson" begin
        # Errors are counted against max(μ, 1): a mean of 0.001 may be off by 1e-7, not by 1e-10.
        # The last two pairs are the worst cases found for a switch at 1e10 and at 1e12
        # max(μ, 1): the rounded p puts the mean off by 1.5e-6 and 1.5e-4 there.
        pairs = vcat([(μ, 10.0^e) for μ in (1e-3, 0.3, 1.0, 7.0, 356.5) for e in 0:0.25:20],
                     [(453.8218284546736, 4525257676222.464), (37907.73724330634, 3.694704718204861e16)])
        for (μ, r) in pairs
            d = _ZHS1725._nb2_sampler(μ, r)
            @test abs(mean(d) - μ) <= 1e-7 * max(μ, 1.0)
            @test abs(var(d) - μ * (1 + μ / r)) <= 1e-7 * max(μ, 1.0) * (1 + μ / r)
        end
    end
    @testset "all five samplers use the same switch to Poisson (r = $r)" for (r, law) in (
            (1e6, μ -> NegativeBinomial(1e6, 1e6 / (1e6 + μ))),
            (1e11, Poisson))        # between the switch here (1e8) and that of `_nb2_draw_dist` (1e12)
        βz2 = [-1.0, 0.2]; Λ2 = reshape([0.6, -0.4], 2, 1); n = 200
        π = @. inv(1 + exp(-βz2))
        # The draws written out: a latent score per site, then a zero or a count per trait.
        function expected(rng)
            Y = zeros(Int, 2, n)
            for s in 1:n
                ηc = β .+ Λ2 * randn(rng, 1)
                for t in 1:2
                    Y[t, s] = rand(rng) < π[t] ? 0 : rand(rng, law(exp(ηc[t])))
                end
            end
            return Y
        end
        want = expected(StableRNG(7))
        zinb = ZINBFit(βz2, β, Λ2, r, -1.0, true, 1)
        cov = _ZHS1725.ZINBCovFit(βz2, [0.0], β, [0.0], [false], Λ2, r, -1.0, true, 1)
        zi = _ZHS1725.ZiFit(:zi_nbinom2, β, Λ2, βz2, π, fill(r, 2), nothing, -1.0, true, 1, 1.0)
        X = zeros(2, n, 1)
        @test simulate(zinb, n; rng = StableRNG(7)) == want
        @test simulate(zi, n; rng = StableRNG(7)) == want
        @test _ZHS1725._family_ci(zinb, want).simulate(StableRNG(7)) == want
        @test _ZHS1725._family_ci(cov, want; X = X).simulate(StableRNG(7)) == want
        @test _ZHS1725._family_ci(zi, want).simulate(StableRNG(7)) == want
    end
    @testset "a size near or at zero (r = $r)" for r in (1e-90, 1e-160, 1e-200, 1e-320, 0.0)
        # The size tends to 0: every count is zero, so log P(0) = 0 and the curvature is 0.
        for ηc in (-2.0, 0.4, 20.0)
            pcs = _ZHS1725._tp_pieces(_ZHS1725.ZINB(r), 0, 0.2, ηc)
            @test all(isfinite, pcs)
            @test abs(pcs[5]) < 1e-12
            @test abs(_ZHS1725._tp_observed_Wc_z(_ZHS1725.ZINB(r), 0, 0.2, ηc, NaN)) < 1e-12
            @test abs(_ZHS1725._zi_observed_curvature(_ZHS1725._ZiNB2Cell(0.2, r), 0, ηc)) < 1e-12
            @test isfinite(_ZHS1725._tp_pieces(_ZHS1725.ZINB(r), 3, 0.2, ηc)[5])
            @test abs(_ZHS1725._zi_observed_curvature(_ZHS1725._ZiNB2Cell(0.2, r), 3, ηc)) < 1e-12
        end
    end
    @testset "a size that μ / r overflows" begin
        @test isfinite(_ZHS1725._tp_pieces(_ZHS1725.ZINB(1e-300), 0, 0.0, 20.0)[5])
        @test isfinite(_ZHS1725._tp_pieces(_ZHS1725.ZINB(1e-300), 3, 0.0, 20.0)[5])
    end
end
