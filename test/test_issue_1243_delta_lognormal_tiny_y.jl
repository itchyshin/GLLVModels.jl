using GLLVModels, Random, Test

@testset "issue #1243 delta-lognormal tiny positive y" begin
    G = GLLVModels
    rng = MersenneTwister(1)
    p, n = 6, 60
    z = randn(rng, n)
    λ = 0.5 .+ 0.4 .* rand(rng, p)
    b = 0.3 .* randn(rng, p)
    η = [b[j] + λ[j] * z[i] for j in 1:p, i in 1:n]
    Y = [rand(rng) < 0.25 ? 0.0 : exp(η[j, i] + 0.8 * randn(rng)) for j in 1:p, i in 1:n]
    pos = findall(>(0), Y)
    for v in (1e-50, 1e-200, 1e-300)
        Y2 = copy(Y)
        Y2[pos[[5, 17, 29]]] .= v
        r = fit_gllvm(Y2; family = G.DeltaLogNormal(), K = 1, iterations = 300)
        @test isfinite(r.loglik)
        @test r.iterations > 0
    end
end