# Fit-driver input checks for the beta-binomial and ordered-beta fitters (lane f8-10-1214,
# second pass). On main: a fractional trial count was fitted with no message; `φ_init`
# reached `log` unchecked (raw DomainError / MethodError, or a silent `loglik = -Inf` fit at
# 0, Inf, NaN); a wrong-shape `Λ_init` shifted the packed start vector and the fit came back
# `converged = true` from a start the caller never gave.
using Test, GLLVModels, Random

@testset "beta-binomial / ordered-beta fit-driver input checks" begin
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

    @testset "trial counts must be whole numbers" begin
        Ysmall = rand(rng, 0:2, p, n)
        Nfrac = fill(2.5, p, n)
        Nonefrac = float.(N); Nonefrac[2, 7] = 6.5
        for f in bb_fitters
            @test_throws ArgumentError f(Ysmall; N = Nfrac)
            err = try f(Y; N = Nonefrac); nothing catch e; e end
            @test err isa ArgumentError
            @test err isa ArgumentError && occursin("N[2, 7] = 6.5", err.msg)
        end
        # A fractional count in a masked cell is not read, and whole-valued floats are trial
        # counts: both give the fit made with integer N.
        msk = trues(p, n); msk[2, 7] = false
        ref_m = fit_beta_binomial_gllvm_grouped(Y; K = 1, N = N, mask = msk)
        got_m = fit_beta_binomial_gllvm_grouped(Y; K = 1, N = Nonefrac, mask = msk)
        @test got_m.loglik == ref_m.loglik
        ref = fit_beta_binomial_gllvm(Y; K = 1, N = N)
        @test isfinite(ref.loglik)
        @test fit_beta_binomial_gllvm(Y; K = 1, N = float.(N)).loglik == ref.loglik
    end

    Yob = [(u = rand(rng); u < 0.15 ? 0.0 : u > 0.85 ? 1.0 : 0.05 + 0.9 * rand(rng)) for _ in 1:p, _ in 1:n]

    @testset "φ_init must be one positive finite number" begin
        for bad in (-1.0, 0.0, Inf, NaN, fill(5.0, p))
            for f in bb_fitters
                @test_throws ArgumentError f(Y; N = N, φ_init = bad)
            end
            @test_throws ArgumentError fit_ordered_beta_gllvm(Yob; K = 1, φ_init = bad)
        end
        # The default start is φ = 10: naming it changes nothing.
        ref = fit_beta_binomial_gllvm(Y; K = 1, N = N)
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
