using Test, GLLVModels, ForwardDiff
@testset "truncated NB1 curvature remains finite at large mean" begin
    G = GLLVModels
    for μ in (1.0, 100.0, 1000.0), y in (1, 1000)
        φ = 0.5
        f = TruncatedNegBin1(φ)
        μb, φb = BigFloat(μ), BigFloat(φ)
        ab = μb / φb * log1p(φb)
        cb = log1p(φb) / φb
        Eb = expm1(ab)
        correction = cb^2 * exp(ab) / Eb^2
        _, d2 = G._nb1_rise_diffs(μb / φb, y)
        score = G._truncnb1_score_mu(TruncatedNegBin1(φb), μb, y)
        obs_reference = -μb * score - μb^2 * (d2 / φb^2 + correction)
        fisher_reference = μb^2 * max(G._nb1_fisher_mu(μb, φb) * (1 + inv(Eb)) - correction, big"1e-12")
        @test G._glm_weight(f, μ, 1, μ) ≈ Float64(fisher_reference) rtol=1e-8
        @test G._truncnb1_observed_weight(f, μ, y, G.LogLink()) ≈ Float64(obs_reference) rtol=1e-8 atol=1e-10
    end
end

@testset "truncated NB1 derivatives at large mean" begin
    G = GLLVModels
    f = TruncatedNegBin1(0.5)
    @test isfinite(ForwardDiff.derivative(μ -> G._truncnb1_score_mu(f, μ, 1000), 1000.0))
    @test isfinite(ForwardDiff.derivative(μ -> G._glm_weight(f, μ, 1, μ), 1000.0))
    @test isfinite(ForwardDiff.derivative(μ -> G._truncnb1_observed_weight(f, μ, 1000, G.LogLink()), 1000.0))
end
