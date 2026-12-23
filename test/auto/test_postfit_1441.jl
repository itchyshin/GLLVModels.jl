using GLLVModels, Test, Random
@testset "StudentTFit post-fit (#1441)" begin
    Random.seed!(99)
    Y = abs.(randn(5, 40)) .+ 0.5
    fit = fit_studentt_gllvm(Y; K = 1, nu = 5.0, g_tol = 1e-5, iterations = 500)
    @test size(predict(fit, Y)) == size(Y)
    @test size(fitted(fit, Y)) == size(Y)
    @test size(getLV(fit, Y)) == (40, 1)
    @test size(ordination(fit, Y).sites) == (40, 1)
    @test size(residuals(fit, Y)) == size(Y)

    @testset "per-trait scale: scores are at the converged mode" begin
        # A site whose damped Fisher search needs more than the default 100 steps.
        Λ = [-0.202 1.564; 0.369 -0.721; 1.222 -0.968; -0.297 0.570; -0.590 0.524]
        ν = [6.178, 5.144, 5.161, 5.097, 5.421]
        σ = [0.748, 0.072, 0.051, 0.176, 0.178]
        y = reshape([0.208, -1.182, -4.891, 1.093, 2.347], 5, 1)
        slow = StudentTFit(zeros(5), Λ, ν, σ, IdentityLink(), 0.0, true, 0)
        z = @test_logs min_level = Base.CoreLogging.Warn vec(getLV(slow, y; rotate = false))
        # Gradient of the log-posterior in z, written out for the t density.
        r = vec(y) .- Λ * z
        g = Λ' * ((ν .+ 1) .* r ./ (ν .* σ .^ 2 .+ r .^ 2)) .- z
        @test maximum(abs, g) < 1e-5
        @test z ≈ [-4.41, -0.53] atol = 0.01
        @test predict(slow, y) ≈ Λ * z atol = 1e-10
    end
end
