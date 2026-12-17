using Test
using GLLVModels
using Random

# A BigFloat or BigInt `φ_init` / `p_init` made the whole parameter vector BigFloat. Every
# objective call then failed into the penalty value, the optimiser saw a flat surface, and
# fit_tweedie_gllvm returned converged = true at loglik -696 (Float64 start: -552.8).
@testset "fit_tweedie_gllvm: BigFloat / BigInt start values give the Float64 fit" begin
    Random.seed!(5)
    p, n = 6, 50
    L0 = reshape([0.6, 0.0, -0.5, 0.5, 0.3, 0.4], p, 1)
    z = randn(n)
    eta = (-0.3 .+ 0.3 .* (1:p)) .+ L0 * z'
    Y = round.(exp.(0.3 .* eta) .* 4 .* (0.5 .+ rand(p, n)) .* 4) ./ 4 .+ 0.25

    ref = fit_tweedie_gllvm(Y; K = 1, φ_init = 1.0, p_init = 1.5)
    @test isfinite(ref.loglik)
    for kw in ((φ_init = big(1.0),), (p_init = big(1.5),), (φ_init = big(1),),
               (φ_init = big(1.0), p_init = big(3) // 2), (φ_init = 1.0f0, p_init = 1.5f0))
        fit = fit_tweedie_gllvm(Y; K = 1, kw...)
        @test fit.loglik isa Float64
        @test fit.loglik ≈ ref.loglik rtol = 1e-10
        @test fit.converged == ref.converged
        @test fit.φ ≈ ref.φ rtol = 1e-8
    end
end
