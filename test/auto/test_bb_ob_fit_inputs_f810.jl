# Fit-driver start-value checks for the beta-binomial and ordered-beta fitters (cut down from
# PR 1947; trial counts and non-positive `φ_init` are covered by test_bb_trials_whole_1215.jl
# and test_dispstart_1215.jl). Without these checks a wrong-shape `Λ_init` shifted the packed
# start vector and the fit could come back `converged = true` from a start the caller never
# gave, and a vector `φ_init` was a raw MethodError.
using Test, GLLVModels, Random

@testset "beta-binomial / ordered-beta start-value checks" begin
    rng = MersenneTwister(20261214)
    p, n = 4, 60
    N = fill(6, p, n)
    Y = rand(rng, 0:6, p, n)
    X = randn(rng, p, n, 1)
    bb_fitters = (
        (Yv; kw...) -> fit_beta_binomial_gllvm(Yv; K = 1, kw...),
        (Yv; kw...) -> fit_beta_binomial_gllvm_grouped(Yv; K = 1, kw...),
        (Yv; kw...) -> fit_beta_binomial_gllvm_grouped_cov(Yv; X = X, K = 1, kw...),
    )
    Yob = [(u = rand(rng); u < 0.15 ? 0.0 : u > 0.85 ? 1.0 : 0.05 + 0.9 * rand(rng)) for _ in 1:p, _ in 1:n]

    @testset "φ_init must be one number" begin
        for f in bb_fitters
            @test_throws ArgumentError f(Y; N = N, φ_init = fill(5.0, p))
        end
        @test_throws ArgumentError fit_ordered_beta_gllvm(Yob; K = 1, φ_init = fill(5.0, p))
        # The default start is φ = 10: naming it changes nothing.
        ref = fit_beta_binomial_gllvm(Y; K = 1, N = N)
        @test isfinite(ref.loglik)
        @test fit_beta_binomial_gllvm(Y; K = 1, N = N, φ_init = 10.0).loglik == ref.loglik
        refo = fit_ordered_beta_gllvm(Yob; K = 1)
        @test isfinite(refo.loglik)
        @test fit_ordered_beta_gllvm(Yob; K = 1, φ_init = 10).loglik == refo.loglik
    end

    @testset "cutpoint starts must be finite" begin
        @test_throws ArgumentError fit_ordered_beta_gllvm(Yob; K = 1, c0_init = NaN)
        @test_throws ArgumentError fit_ordered_beta_gllvm(Yob; K = 1, c1_init = Inf)
    end

    @testset "β_init / Λ_init shapes" begin
        @test_throws DimensionMismatch fit_beta_binomial_gllvm(Y; K = 1, N = N, Λ_init = fill(0.3, p + 2, 1))
        @test_throws DimensionMismatch fit_beta_binomial_gllvm(Y; K = 1, N = N, Λ_init = fill(0.3, p, 2))
        @test_throws DimensionMismatch fit_beta_binomial_gllvm(Y; K = 1, N = N, β_init = zeros(p + 1))
        @test_throws DimensionMismatch fit_ordered_beta_gllvm(Yob; K = 1, Λ_init = fill(0.3, p + 2, 1))
        @test_throws DimensionMismatch fit_ordered_beta_gllvm(Yob; K = 1, Λ_init = fill(0.3, p, 2))
        @test_throws DimensionMismatch fit_ordered_beta_gllvm(Yob; K = 1, β_init = zeros(p - 1))
        # Right-shape starts are used as before.
        f1 = fit_beta_binomial_gllvm(Y; K = 1, N = N, β_init = zeros(p), Λ_init = fill(0.3, p, 1))
        @test isfinite(f1.loglik) && size(f1.Λ) == (p, 1)
        f2 = fit_ordered_beta_gllvm(Yob; K = 1, β_init = zeros(p), Λ_init = fill(0.3, p, 1))
        @test isfinite(f2.loglik) && size(f2.Λ) == (p, 1)
    end
end
