using Test, Random, Distributions, GLLVModels

# D4 (row Q-F12-D4): getLV / predict on a QuadraticFit used one trial per cell, so a
# Binomial N = 10 fit gave wild scores. The fit now stores N and the methods default to it.
@testset "QuadraticFit getLV/predict use the Binomial trial counts (1215)" begin
    rng = Random.MersenneTwister(1215)
    p, n, K, Nt = 6, 50, 1, 10
    Λ = reshape(range(0.6, 1.2; length = p), p, 1); D = fill(-0.4, p, 1)
    β = collect(range(-0.5, 0.5; length = p)); z = randn(rng, n)
    Pm = 1 ./ (1 .+ exp.(-(β .+ Λ * z' .+ D * (z' .^ 2))))
    N10 = fill(Nt, p, n)
    Y = [rand(rng, Binomial(Nt, Pm[t, s])) for t in 1:p, s in 1:n]
    fit = fit_quadratic_gllvm(Y; family = Binomial(), K = K, N = N10)

    @test fit.N == N10
    Zd = getLV(fit, Y)
    Ze = getLV(fit, Y; N = N10)
    @test Zd == Ze
    @test maximum(abs, Zd) < 20
    Pd = predict(fit, Y); Pe = predict(fit, Y; N = N10)
    @test Pd == Pe
    @test sum(abs, Pd .- Y ./ Nt) / length(Y) < 0.15
    println("max|getLV| = ", maximum(abs, Zd), "; mean|predict - y/N| = ", sum(abs, Pd .- Y ./ Nt) / length(Y))

    # explicit N wins over the stored one; a count above it is refused
    @test getLV(fit, Y; N = fill(2Nt, p, n)) != Zd
    @test_throws ArgumentError getLV(fit, Y; N = fill(1, p, n))
    # shape mismatch without N asks for N
    @test_throws ArgumentError getLV(fit, Y[:, 1:10])
    @test_throws ArgumentError predict(fit, Y[:, 1:10])
    @test size(getLV(fit, Y[:, 1:10]; N = N10[:, 1:10])) == (10, K)

    # old 9-argument constructor: no stored N, one trial
    fit0 = QuadraticFit(fit.family, fit.β, fit.Λ, fit.D, fit.dispersion, fit.link,
                        fit.loglik, fit.converged, fit.iterations)
    @test fit0.N === nothing
    Y01 = min.(Y, 1)                      # valid with one trial per cell
    @test getLV(fit0, Y01) == getLV(fit, Y01; N = fill(1, p, n))
    @test_throws ArgumentError getLV(fit0, Y)
end
