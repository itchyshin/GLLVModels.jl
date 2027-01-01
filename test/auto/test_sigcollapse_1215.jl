using Test, GLLVModels, Random

# REML at one site has no maximum: the likelihood rises without bound as σ_eps goes to
# zero. The `:lbfgs` search could stop on that ray and report `converged = true`.
@testset "REML: a collapsed residual scale is not reported as converged (:lbfgs)" begin
    X = ones(4, 1, 2); X[:, 1, 2] .= [1.0, 2, 3, 4]
    for alg in (:lbfgs, :ai_reml), seed in 1:6
        f = fit_gaussian_reml(randn(MersenneTwister(seed), 4, 1), X; K = 1, algorithm = alg)
        @test !f.converged
    end
    Xo = ones(4, 30, 2); Xo[:, :, 2] .= randn(MersenneTwister(5), 4, 30)
    y = randn(MersenneTwister(6), 4, 30) .+ 0.5 .* Xo[:, :, 2]
    for alg in (:lbfgs, :ai_reml)
        g = @test_logs fit_gaussian_reml(y, Xo; K = 1, algorithm = alg)
        @test g.converged && g.σ_eps > 0.1
    end
end
