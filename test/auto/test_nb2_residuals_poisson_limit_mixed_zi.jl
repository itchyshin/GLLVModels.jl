using GLLVModels, Test, Random
using Distributions: Normal, Poisson, NegativeBinomial, cdf, quantile

# Dunn-Smyth residuals of an NB2 trait at a very large size, for the mixed-family fit and
# for the gllvmTMB zi_nbinom2 fit. Both are documented as the formula of the single-family
# fit; `NBFit` and `ZINBFit` take the count CDF from `_NB2Mean`, which keeps 1 - p, while
# these two routes built `NegativeBinomial(r, r/(r+mu))`: from r = 1e18 a point mass at 0,
# so that every positive count scored about +37.

@testset "NB2 residuals at the Poisson limit: mixed-family and zi_nbinom2 fits" begin
    @testset "one NB2 cell of a mixed fit, r = $r" for r in (1e13, 1e16, 1e18, Inf)
        for (μ, y) in ((2.0, 0), (2.0, 3), (7.5, 9))
            nb = GLLVModels._mixed_residual_cell(NegativeBinomial(1.0, 0.5), y, μ, 1, r,
                                                 :dunnsmyth, MersenneTwister(4))
            po = GLLVModels._mixed_residual_cell(Poisson(), y, μ, 1, 1.0,
                                                 :dunnsmyth, MersenneTwister(4))
            @test nb ≈ po atol = 1e-8
        end
    end

    # Zero loadings: the latent mode is 0 at every size, so only the residual formula is tested.
    β = [0.6, 1.1]; Λ = zeros(2, 1); lz = [-1.0, -0.4]
    zi = @. inv(1 + exp(-lz))
    Y = [0 3 1 6 2 0; 4 0 2 1 7 3]
    zifit(fam, phi) = ZiFit(fam, β, Λ, lz, zi, phi, nothing, 0.0, true, 1, 1.0)
    rp = residuals(zifit(:zi_poisson, Float64[]), Y; rng = MersenneTwister(8))
    @testset "zi_nbinom2, phi = $r" for r in (1e13, 1e16, 1e18)
        rn = residuals(zifit(:zi_nbinom2, [r, r]), Y; rng = MersenneTwister(8))
        @test rn ≈ rp atol = 1e-8
    end

    @testset "ordinary sizes are unchanged" begin
        for (μ, y, r) in ((2.0, 3, 1.5), (40.0, 12, 0.7), (7.5, 9, 30.0))
            d = NegativeBinomial(r, r / (r + μ)); v = rand(MersenneTwister(4))
            u = (1 - v) * cdf(d, y - 1) + v * cdf(d, y)
            nb = GLLVModels._mixed_residual_cell(NegativeBinomial(1.0, 0.5), y, μ, 1, r,
                                                 :dunnsmyth, MersenneTwister(4))
            @test nb ≈ quantile(Normal(), u) atol = 1e-8
        end
    end
end
