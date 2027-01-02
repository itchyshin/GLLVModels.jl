# refs #1509: `coef_table(fit)` names the missing response matrix `Y` instead of a `MethodError`.
# The one-argument `coeftable(fit)` route is covered in test_statsapi.jl and
# test/auto/test_issue_1585_laplace_inference_y.jl.
module TestCoefTableMissingY1509

using GLLVModels, Test, Random, Distributions

@testset "coef_table without Y (refs #1509)" begin
    rng = MersenneTwister(1509)
    p, K, n = 4, 1, 30
    Λ = reshape([0.6, -0.4, 0.5, 0.3], p, K)
    Y_gauss = Λ * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
    η = 1.0 .+ 0.4 .* (Λ * randn(rng, K, n))
    Y_pois = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]

    for (fit, Y) in ((fit_gaussian_gllvm(Y_gauss; K = K), Y_gauss),
                     (fit_poisson_gllvm(Y_pois; K = K, iterations = 80), Y_pois))
        for kwargs in ((;), (; level = 0.9))
            err = try
                coef_table(fit; kwargs...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("coef_table(fit, Y)", err.msg)
        end
        ct = coef_table(fit, Y)
        @test ct isa GllvmCoefTable
        @test length(ct.term) == length(ct.estimate) > 0
    end
end

end
