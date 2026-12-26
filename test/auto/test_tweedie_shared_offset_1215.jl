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

    # confint rebuilds the objective with the stored offset (no offset keyword needed).
    # Reference: a central-difference Hessian of the marginal with the offset, at the fit.
    θ = vcat(f0.β, G.pack_lambda(f0.Λ), log(f0.φ))
    nll(v, off) = -G.tweedie_marginal_loglik_laplace(Y, G.unpack_lambda(v[(p + 1):(end - 1)], p, 1),
        v[1:p], exp(v[end]), f0.p; link = f0.link, hessian = f0.hessian, offset = off)
    function fd_se(off)
        m = length(θ); h = 1e-3; e(i) = [j == i ? h : 0.0 for j in 1:m]
        H = [(nll(θ + e(i) + e(j), off) - nll(θ + e(i) - e(j), off) -
              nll(θ - e(i) + e(j), off) + nll(θ - e(i) - e(j), off)) / (4h^2) for i in 1:m, j in 1:m]
        return sqrt.(max.(diag(inv(Symmetric(H))), 0.0))
    end
    se_ref = fd_se(O)
    ci = confint(f0, Y; method = :wald)
    @test ci.pd_hessian
    @test isapprox(ci.estimate[1:p], f0.β; atol = 1e-8)
    se_lin = sqrt.(diag(vcov(f0, Y)))                # working scale: log(phi)
    @test isapprox(se_lin, se_ref; rtol = 5e-3)
    @test !isapprox(se_ref, fd_se(nothing); rtol = 0.02)   # the offset matters on these data
    # the same offset may be passed, as for the other families
    @test confint(f0, Y; offset = O) == ci
    @test vcov(f0, Y; offset = O) == vcov(f0, Y)
    # another offset or other data is refused; a fit that lost its offset needs the keyword
    lost = G.TweedieFit(f0.β, f0.Λ, f0.φ, f0.p, f0.link, f0.loglik, f0.converged, f0.iterations, f0.hessian)
    @test_throws ArgumentError confint(f0, Y; offset = O .+ 0.3)
    @test_throws ArgumentError confint(f0, 3 .* Y)
    @test confint(lost, Y; offset = O) == ci
    @test_throws ArgumentError confint(fn, Y; offset = O)          # made without one
    # `missing` cells are unobserved for Wald (refs #2006) and the bootstrap, with the offset
    Ym = Matrix{Union{Missing, Float64}}(Y); Ym[2, 3] = missing
    fm = fit_gllvm(Ym; family = fam, K = 1, offset = O)
    cm = confint(fm, Ym)
    @test cm.pd_hessian
    @test all(isfinite, cm.se)
    @test confint(fm, Ym; offset = O) == cm
    @test confint(fm, Ym; method = :bootstrap, n_boot = 4, parm = "beta").n_converged >= 1
    # profile and bootstrap use the offset as well: shifting the offset by c and the intercepts by
    # -c is the same model, so the draws and the refits agree.
    g = G.TweedieFit(f0.β .- c, f0.Λ, f0.φ, f0.p, f0.link, f0.loglik, f0.converged, f0.iterations,
                     f0.hessian, f0.offset .+ c)
    a0, ag = G._family_ci(f0, Y), G._family_ci(g, Y)
    @test a0.nll(a0.θ) ≈ ag.nll(ag.θ) rtol = 1e-8
    Yb = a0.simulate(Xoshiro(3))
    @test isapprox(ag.simulate(Xoshiro(3)), Yb; rtol = 1e-8)
    r0, rg = a0.refit(Yb), ag.refit(Yb)
    @test isapprox(rg.θ[1:p], r0.θ[1:p] .- c; atol = 1e-4)

    # a non-finite offset at an observed cell is refused with a named error
    Obad = copy(O); Obad[2, 3] = Inf
    @test_throws ArgumentError fit_gllvm(Y; family = fam, K = 1, offset = Obad)
    # offset = nothing is the fit without an offset, and the 9-arg constructor still works
    @test fit_gllvm(Y; family = fam, K = 1, offset = nothing).loglik == fn.loglik
    @test lost.offset === nothing
end
