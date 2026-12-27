# AIC and BIC of a zero-truncated NB1 fit (refs #1664, #1649). Hand-built fits: the counts and the
# formulas are what is tested, not the optimiser.
using Test, GLLVModels

const _GTic = GLLVModels

@testset "TruncatedNegBin1Fit: dof, aic, bic" begin
    p, n = 5, 40
    Y = fill(2, p, n)
    for (K, nload) in ((0, 0), (1, 5), (2, 9))       # free loadings: pK - K(K-1)/2
        fit = TruncatedNegBin1Fit(zeros(p), zeros(p, K), 0.5, _GTic.LogLink(), -321.5, true, 7,
                                  :observed, nothing)
        k = p + nload + 1                            # intercepts, loadings, one shared φ
        @test dof(fit) == k
        @test loglikelihood(fit) == -321.5
        @test aic(fit) == 2k + 643.0
        @test nobs(fit, Y) == p * n
        @test bic(fit, Y) ≈ k * log(p * n) + 643.0
        @test bic(fit, n) ≈ k * log(n) + 643.0
        Ym = Matrix{Union{Missing, Int}}(Y); Ym[1, 1] = missing
        @test bic(fit, Ym) ≈ k * log(p * n - 1) + 643.0
    end
end
