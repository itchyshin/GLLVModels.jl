using GLLVModels, Test, Random, LinearAlgebra
@testset "LognormalFit predict (#1418)" begin
    Random.seed!(39)
    p, K, n = 3, 1, 40
    Y = abs.(randn(p, n)) .+ 0.05
    fit = fit_lognormal_gllvm(Y; K = K, iterations = 80)
    P = predict(fit, Y)
    @test size(P) == (p, n) && all(P .> 0)
    # Posterior mean on the log scale, written out: Λ' (ΛΛ' + σ²I)⁻¹ (log y - β - offset).
    hand(f, R) = (f.Λ' * ((f.Λ * f.Λ' + f.σ^2 * I) \ R))'
    Z = getLV(fit, Y; rotate = false)
    @test Z ≈ hand(fit, log.(Y) .- fit.β) atol = 1e-8
    @test P ≈ exp.(fit.β .+ fit.Λ * Z' .+ fit.σ^2 / 2) rtol = 1e-10

    @testset "the training offset is used" begin
        O = [1.5 * sin(s) + 0.2 * t for t in 1:p, s in 1:n]
        Yo = Y .* exp.(O)
        fo = fit_lognormal_gllvm(Yo; K = K, offset = O, iterations = 80)
        Zo = getLV(fo, Yo; rotate = false)
        @test Zo ≈ hand(fo, log.(Yo) .- fo.β .- O) atol = 1e-8
        η = predict(fo, Yo; type = :link)
        @test η ≈ fo.β .+ O .+ fo.Λ * Zo' atol = 1e-10
        @test predict(fo, Yo) ≈ exp.(η .+ fo.σ^2 / 2) rtol = 1e-10
        @test residuals(fo, Yo; type = :pearson) ≈ (log.(Yo) .- η) ./ fo.σ atol = 1e-10
        # The offset only shifts log(y), so the residuals are those of the offset-free data.
        @test residuals(fo, Yo) ≈ residuals(fit, Y) atol = 1e-4
        # New units need their own offset; the training modes can be kept under a new one.
        new = 1:5
        @test_throws ArgumentError predict(fo, Yo[:, new])
        @test predict(fo, Yo[:, new]; offset = O[:, new]) ≈ predict(fo, Yo)[:, new] rtol = 1e-10
        @test predict(fo, Yo; type = :link, offset = O .+ 1, modes = :training) ≈ η .+ 1 atol = 1e-10
    end
end
