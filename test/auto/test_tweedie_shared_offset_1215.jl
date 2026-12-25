# The shared-dispersion Tweedie fit (`fit_tweedie_gllvm`, reached by `fit_gllvm(Y;
# family = TweedieED(...), K)`) takes an `offset`, as the per-species route does.
# (1) a fit on data generated with an offset recovers the intercepts and stores the offset;
# (2) a constant shift c of the offset moves the intercepts by -c and nothing else;
# (3) post-fit methods use the stored offset, and new data without one are refused.
using Test
using GLLVModels
using Random
using LinearAlgebra

@testset "shared-dispersion Tweedie fit takes an offset" begin
    G = GLLVModels
    rng = Xoshiro(20261215)
    p, n = 4, 50
    β = [0.5, 0.2, 0.8, 0.4]
    λ = [0.5, -0.4, 0.3, 0.6]
    O = 0.6 .* randn(rng, p, n)
    z = randn(rng, n)
    Y = [G._tweedie_sample(exp(β[t] + O[t, s] + λ[t] * z[s]), 1.0, 1.5, rng) for t in 1:p, s in 1:n]
    fam = G.TweedieED(1.0, 1.5)

    f0 = fit_gllvm(Y; family = fam, K = 1, offset = O)
    @test f0 isa G.TweedieFit
    @test f0.offset == O
    @test isfinite(f0.loglik)
    # (1) recovery (n = 50, so a loose tolerance); the no-offset fit is clearly worse
    @test maximum(abs.(f0.β .- β)) < 0.6
    fn = fit_gllvm(Y; family = fam, K = 1)
    @test fn.offset === nothing
    @test fn.loglik < f0.loglik

    # (2) equivariance: offset + c  =>  same logLik and loadings, intercepts - c
    c = 0.7
    f1 = fit_gllvm(Y; family = fam, K = 1, offset = O .+ c)
    @test isapprox(f1.loglik, f0.loglik; atol = 1e-5)
    @test isapprox(f1.β, f0.β .- c; atol = 1e-5)
    @test isapprox(abs.(f1.Λ), abs.(f0.Λ); atol = 1e-5)
    # a scalar offset is the same as the constant matrix
    f2 = fit_gllvm(Y; family = fam, K = 1, offset = c)
    @test isapprox(f2.loglik, fit_gllvm(Y; family = fam, K = 1, offset = fill(c, p, n)).loglik; atol = 1e-8)

    # (3) post-fit: stored offset at the training size, explicit offset for new data
    η = predict(f0, Y; type = :link)
    @test size(η) == (p, n)
    @test predict(f0, Y; type = :link, offset = O) == η
    @test !isapprox(predict(f0, Y; type = :link, offset = zeros(p, n)), η; atol = 1e-3)
    @test size(getLV(f0, Y)) == (n, 1)
    @test size(residuals(f0, Y; type = :pearson)) == (p, n)
    @test_throws ArgumentError predict(f0, Y[:, 1:10])
    @test size(predict(f0, Y[:, 1:10]; offset = O[:, 1:10])) == (p, 10)

    # simulate uses the stored offset at the training n; other n needs an explicit one
    Ysim = simulate(f0, n; rng = Xoshiro(1))
    Ysim0 = simulate(f0, n; rng = Xoshiro(1), offset = zeros(p, n))
    @test size(Ysim) == (p, n) && Ysim != Ysim0
    @test simulate(f0, n; rng = Xoshiro(1), offset = O) == Ysim
    @test_throws ArgumentError simulate(f0, 7; rng = Xoshiro(1))
    @test size(simulate(f0, 7; rng = Xoshiro(1), offset = 0.0)) == (p, 7)
    @test simulate(fn, 7; rng = Xoshiro(1)) isa Matrix

    # zero offset is the no-offset fit
    fz = fit_gllvm(Y; family = fam, K = 1, offset = zeros(p, n))
    @test isapprox(fz.loglik, fn.loglik; atol = 1e-8) && isapprox(fz.β, fn.β; atol = 1e-6)

    # confint rebuilds the objective with the stored offset (no offset keyword needed)
    ci = confint(f0, Y; method = :wald)
    @test all(isfinite, ci.se[1:p])
    @test isapprox(ci.estimate[1:p], f0.β; atol = 1e-8)

    # a non-finite offset at an observed cell is refused with a named error
    Obad = copy(O); Obad[2, 3] = Inf
    @test_throws ArgumentError fit_gllvm(Y; family = fam, K = 1, offset = Obad)
    # offset = nothing is the fit without an offset, and the 9-arg constructor still works
    @test fit_gllvm(Y; family = fam, K = 1, offset = nothing).loglik == fn.loglik
    old = G.TweedieFit(f0.β, f0.Λ, f0.φ, f0.p, f0.link, f0.loglik, f0.converged, f0.iterations, f0.hessian)
    @test old.offset === nothing
end
