using GLLVModels, Test, Random
import Distributions

# `fit_tweedie_gllvm_grouped` replaced only `missing` cells by a placeholder, not the cells an
# explicit `mask` marks unobserved. A negative code there (for example -999) passed the support
# check, which skips masked cells, and then stopped the warm start with a DomainError from
# `log`. The NB2, NB1, Beta and Gamma grouped fitters sanitise masked cells and accept such a Y.
@testset "Tweedie grouped: values at masked cells are not read" begin
    rng = MersenneTwister(20261214)
    p, n = 4, 40
    η = 1.0 .+ 0.4 .* randn(rng, p) * randn(rng, n)'
    Y = [rand(rng) < 0.25 ? 0.0 : rand(rng, Distributions.Gamma(2.0, exp(η[t, i]) / 2.0))
         for t in 1:p, i in 1:n]
    msk = trues(p, n)
    for (t, i) in ((1, 2), (2, 9), (3, 9), (4, 40), (1, 17), (3, 25))
        msk[t, i] = false
    end
    kw = (; K = 1, mask = msk, iterations = 60)
    f0 = GLLVModels.fit_tweedie_gllvm_grouped(Y; kw...)
    @test isfinite(f0.loglik)
    for code in (-999.0, -1.0, NaN, 1e6)
        Ym = copy(Y); Ym[.!msk] .= code
        f = GLLVModels.fit_tweedie_gllvm_grouped(Ym; kw...)   # -999 and -1: DomainError on main
        @test f.loglik == f0.loglik
        @test f.β == f0.β
        @test f.φ == f0.φ
        @test f.power == f0.power
    end
    # an out-of-support value at an OBSERVED cell is still refused
    Ybad = copy(Y); Ybad[1, 1] = -1.0
    @test_throws ArgumentError GLLVModels.fit_tweedie_gllvm_grouped(Ybad; K = 1, mask = msk)
    # per-trait power route shares the same preamble
    Ym = copy(Y); Ym[.!msk] .= -999.0
    fs0 = GLLVModels.fit_tweedie_gllvm_grouped(Y; kw..., power_group = :species, iterations = 20)
    fs = GLLVModels.fit_tweedie_gllvm_grouped(Ym; kw..., power_group = :species, iterations = 20)
    @test fs.loglik == fs0.loglik
end
