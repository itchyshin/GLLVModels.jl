using GLLVModels, Test, Random
import Distributions

# At the Poisson limit (r large, or NB1 φ near 0) the residuals of the row-effect, grouped NB1
# and hurdle NB2 fits, and the cross-validation NB2 cell, must be those of the Poisson case, as
# for `NBFit` and `NB1Fit`. Built from the success probability r / (r + μ), which rounds to 1,
# the row-effect ones were 39 units away at r = 1e17.
@testset "NB residuals at the Poisson limit" begin
    G = GLLVModels
    p, n = 4, 50
    β = [1.0, 0.5, 0.8, 0.3]; Λ = zeros(p, 1); lk = G.LogLink()
    rng = Xoshiro(3)
    Y = [rand(rng, Distributions.Poisson(exp(β[t]))) for t in 1:p, s in 1:n]
    ref = residuals(G.PoissonFit(β, Λ, lk, 0.0, true, 1), Y; rng = Xoshiro(5))
    βz = fill(0.5, p)
    href = residuals(G.HurdlePoissonFit(βz, β, Λ, 0.0, true, 1), Y; rng = Xoshiro(5))
    nb = Distributions.NegativeBinomial()
    @testset "r = $r" for r in (1e12, 1e14, 1e17, 1e40)
        fits = (G.RowEffectFit(nb, β, zeros(n), Λ, r, lk, 0.0, true, 1),
                G.RowRandomFit(nb, β, Λ, 1e-8, r, lk, 0.0, true, 1),
                G.NB1GroupedFit(β, Λ, fill(1 / r, p), collect(1:p), lk, 0.0, true, 1))
        for fit in fits
            @test residuals(fit, Y; rng = Xoshiro(5)) ≈ ref atol = 1e-6
        end
        hurdle = G.HurdleNBFit(βz, β, Λ, r, 0.0, true, 1)
        @test residuals(hurdle, Y; rng = Xoshiro(5)) ≈ href atol = 1e-6
        cell(fit, fam) = [G._cv_cell_eval(fit, fam, y, 2.5, 1, 1, nothing, Xoshiro(y))
                          for y in 0:12]
        nbcv = cell((r = r,), nb)
        pcv = cell((;), Distributions.Poisson())
        @test first.(nbcv) ≈ first.(pcv) atol = 1e-6
        @test last.(nbcv) ≈ last.(pcv) atol = 1e-6
    end
    # A predicted mean far above the size, or overflowed to Inf, still gives a finite score and
    # residual: the mean is capped at 1e12 times the size.
    for y in (0, 3)
        ref_cap = G._cv_cell_eval((r = 2.0,), nb, y, 2e12, 1, 1, nothing, Xoshiro(1))
        @test all(isfinite, ref_cap)
        for μ in (1e20, 1e300, Inf)
            @test collect(G._cv_cell_eval((r = 2.0,), nb, y, μ, 1, 1, nothing, Xoshiro(1))) ≈
                  collect(ref_cap) rtol = 1e-10
        end
    end
end
