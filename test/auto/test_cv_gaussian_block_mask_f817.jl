using Test, GLLVModels, Random
using Distributions: Normal
using StableRNGs

# cv_gllvm, Gaussian family, split = :site or :species. A training site (or species) can
# still hold cells the caller marked unobserved (`mask = false`). The fold fit received the
# training block without a mask, so the values stored at those cells were fitted as data.
# The result must not depend on what is stored at a masked cell.
@testset "cv_gllvm Gaussian :site/:species fold fits skip masked cells" begin
    rng = StableRNG(20261214)
    p, n = 6, 80
    Λ = randn(rng, p, 1)
    Y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    mask = trues(p, n)
    idx = randperm(rng, p * n)[1:40]
    mask[idx] .= false
    Yg = copy(Y)
    Yg[idx] .= 1000.0                      # a placeholder at the masked cells
    Ym = Matrix{Union{Missing, Float64}}(Y)
    Ym[idx] .= missing                     # the same cells as `missing`, no mask
    X = randn(rng, p, n, 1)

    for (split, k) in ((:site, 4), (:species, 3)), design in (nothing, X)
        kw = design === nothing ? (;) : (; X = design)
        run(Yin; m = mask) = cv_gllvm(Yin; k_folds = k, split = split, family = Normal(), K = 1,
                                      mask = m, rng = StableRNG(4), kw...)
        a = run(Y)
        b = run(Yg)
        @test isfinite(a.mse) && isfinite(a.loglik)
        @test b.mse ≈ a.mse rtol = 1e-5
        @test b.loglik ≈ a.loglik rtol = 1e-5
        for (fa, fb) in zip(a.fits, b.fits)
            @test fb.pars.σ_eps ≈ fa.pars.σ_eps rtol = 1e-5
            @test fb.pars.Λ * fb.pars.Λ' ≈ fa.pars.Λ * fa.pars.Λ' rtol = 1e-4
            @test fa.pars.σ_eps < 5          # true value 0.5; the placeholder gave about 240
        end
        @test all(isnan, a.predictions[.!mask])   # masked cells are never scored
        # `missing` cells with no mask describe the same data
        c = run(Ym; m = nothing)
        @test c.mse ≈ a.mse rtol = 1e-5
        @test c.loglik ≈ a.loglik rtol = 1e-5
    end
end
