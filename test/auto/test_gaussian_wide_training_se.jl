using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Wide Gaussian training SE preserves existing point predictions" begin
    file = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-model-comparison.csv")
    data = readdlm(file, ',', Float64; skipstart = 1)
    wide = (unit = Int.(data[:, 1]), a = data[:, 2], b = data[:, 3], c = data[:, 4])
    fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                wide; unit = :unit)
    points = predict(fit)
    estimate = predict(fit; se_fit = true)
    @test estimate.est == points
    @test fitted(fit) == points
    @test all(>(0), estimate.se_fit)
    @test fitted(fit; var"se.fit" = true) == (; est = points, var"se.fit" = estimate.se_fit)
    @test predict(fit; se_fit = false) == points
    covariance = vcov(fit.fit, fit.responses; X = fit.design)
    @test estimate.se_fit[:, 1] ≈ sqrt.(diag(covariance)[1:3])
    @test all(estimate.se_fit .== estimate.se_fit[:, 1])
end
