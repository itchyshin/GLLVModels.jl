using GLLVModels, Test, Random, Distributions

# An all-zero Λ_init (K >= 1) is a stationary point: the gradient with respect to the
# loadings is exactly zero there. The fit keeps its numbers but reports converged = false
# and warns once, naming Λ_init. Default starts and non-zero starts are untouched.

@testset "all-zero Λ_init is not reported as converged (dec-a-1215 lamzero)" begin
    Random.seed!(11)
    p, n, K = 5, 60, 1
    L0 = reshape([0.5, 0.0, -0.5, 0.5, 0.25], p, 1); b0 = [1.0, 0.5, 1.0, 1.5, 1.0]
    z = randn(n); eta = b0 .+ L0 * z'
    Yc = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
    Yb = [rand(Binomial(6, 1 / (1 + exp(-eta[t, s] + 1)))) for t in 1:p, s in 1:n]
    N6 = fill(6, p, n)
    fitters = (
        ("poisson",  L -> fit_poisson_gllvm(Yc; K = K, Λ_init = L)),
        ("binomial", L -> fit_binomial_gllvm(Yb; K = K, N = N6, Λ_init = L)),
        ("gp1",      L -> fit_gp1_gllvm(Yc; K = K, Λ_init = L)),
    )
    for (nm, f) in fitters
        @testset "$nm" begin
            fz = @test_logs (:warn, r"supplied Λ_init is all zeros") f(zeros(p, K))
            @test fz.converged == false
            @test maximum(abs, fz.Λ) == 0.0
            @test isfinite(fz.loglik)                       # numbers kept

            fd = @test_logs f(nothing)                       # default start: no warning
            @test fd.converged
            @test maximum(abs, fd.Λ) > 0

            fs = @test_logs f(fill(0.01, p, K))              # small non-zero start: no warning
            @test fs.converged
            @test fs.loglik ≈ fd.loglik atol = 1e-3
        end
    end
    # a zero start the optimiser moves off is not flagged (K = 0 has no loadings at all)
    f0 = @test_logs fit_poisson_gllvm(Yc; K = 0)
    @test f0.converged
end
