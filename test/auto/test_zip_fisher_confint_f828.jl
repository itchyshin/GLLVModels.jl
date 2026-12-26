# confint / vcov / stderror on a ZIP fit made with `hessian = :fisher` (lane f8-28-1214,
# second pass).
#
# `fit_zip_gllvm` takes `hessian = :observed` (the default) or `:fisher`. For ZIP these are
# two different Laplace objectives (#739), and the fitter's own warning recommends `:fisher`
# when the observed-curvature surface has no interior maximum. `ZIPFit` does not record the
# curvature, and the confint adapter always rebuilt the `:observed` objective. At a
# `:fisher` optimum that objective does not reproduce `fit.loglik`, so every interval call
# on such a fit was refused, with a message about an offset, `N`, `X` or a mask; and the
# bootstrap refits it would have run were `:observed` fits, another estimator.
#
# The adapter now reads the curvature off the fit (the one whose marginal comes closer to
# `fit.loglik` at the fitted values, among those that reproduce it). The standard errors are checked against a Hessian of
# the Fisher-curvature objective built here, independently of the adapter.

using Test, GLLVModels, LinearAlgebra
using Distributions: Poisson
using StableRNGs

const _ZF828 = GLLVModels

# Negative Laplace marginal of a ZIP GLLVM at the packed vector [βz; βc; pack(Λc)].
function _zf828_nll(Y, p, K, hessian; offset = nothing)
    rr = _ZF828.rr_theta_len(p, K)
    return θ -> -_ZF828.zip_marginal_loglik_laplace(
        Y, _ZF828.unpack_lambda(θ[(2p + 1):(2p + rr)], p, K), θ[1:p], θ[(p + 1):(2p)];
        offsetc = offset, hessian = hessian)
end
_zf828_theta(fit) = vcat(fit.βz, fit.βc, _ZF828.pack_lambda(fit.Λc))
_zf828_se(Y, fit, hessian; offset = nothing) =
    sqrt.(diag(inv(Symmetric(_ZF828._fd_hessian(
        _zf828_nll(Y, size(fit.Λc, 1), size(fit.Λc, 2), hessian; offset = offset), _zf828_theta(fit))))))

@testset "ZIP fit made with hessian = :fisher: intervals use the fit's own curvature" begin
    rng = StableRNG(20261215)
    p, n, K = 4, 60, 1
    Λ = [0.6, -0.4, 0.5, 0.3]; β = [1.0, 0.8, 1.2, 0.6]
    z = randn(rng, n)
    Y = [rand(rng) < 0.25 ? 0 : rand(rng, Poisson(exp(β[t] + Λ[t] * z[s]))) for t in 1:p, s in 1:n]

    fo = fit_zip_gllvm(Y; K = K)
    ff = fit_zip_gllvm(Y; K = K, hessian = :fisher)
    @test fo.converged && ff.converged
    θf = _zf828_theta(ff)

    # The two curvatures are different objectives on these data: at the Fisher optimum the
    # observed-curvature marginal is off by far more than the guard's tolerance, so the fit
    # is told apart, and the old adapter could not reproduce it.
    obs_at_ff = -_zf828_nll(Y, p, K, :observed)(θf)
    fis_at_ff = -_zf828_nll(Y, p, K, :fisher)(θf)
    @test fis_at_ff ≈ ff.loglik rtol = 1e-9
    @test abs(obs_at_ff - ff.loglik) > 100 * _ZF828._CI_OBJECTIVE_RTOL * abs(ff.loglik)
    @test _ZF828._zip_fit_curvature(ff, Y, nothing, 100, 1e-9) === :fisher
    @test _ZF828._zip_fit_curvature(fo, Y, nothing, 100, 1e-9) === :observed

    @testset "Wald: standard errors of the Fisher-curvature objective" begin
        ci = confint(ff, Y)                     # main: ArgumentError
        @test ci.method === :wald
        @test ci.pd_hessian
        @test length(ci.term) == 2p + _ZF828.rr_theta_len(p, K)
        @test ci.estimate ≈ θf
        se_ref = _zf828_se(Y, ff, :fisher)
        @test all(isfinite, se_ref)
        @test ci.se ≈ se_ref rtol = 1e-8
        # Not the standard errors of the observed-curvature Hessian at the same point.
        se_obs_here = _zf828_se(Y, ff, :observed)
        @test maximum(abs.(ci.se .- se_obs_here) ./ ci.se) > 1e-3
        @test all(ci.lower .< ci.estimate .< ci.upper)
        @test stderror(ff, Y) == ci.se
        V = vcov(ff, Y)
        @test size(V) == (length(θf), length(θf))
        @test sqrt.(diag(V)) ≈ ci.se rtol = 1e-12
        ct = coef_table(ff, Y)
        @test ct.std_error == ci.se
    end

    @testset "the default (:observed) fit is unchanged" begin
        co = confint(fo, Y)
        @test co.pd_hessian
        @test co.se ≈ _zf828_se(Y, fo, :observed) rtol = 1e-8
    end

    @testset "profile and bootstrap run on the Fisher-curvature objective" begin
        ad = _ZF828._family_ci(ff, Y)
        @test -ad.nll(ad.θ) ≈ ff.loglik rtol = 1e-9
        # A refit of the fit's own data is the fit: the same curvature, hence the same optimum
        # (the :observed refit that ran before ends at `fo`, another log-likelihood).
        rb = ad.refit(Y)
        @test rb.converged
        @test rb.loglik ≈ ff.loglik rtol = 1e-6
        @test !isapprox(rb.loglik, fo.loglik; rtol = 1e-6)

        pr = confint(ff, Y; method = :profile, parm = "betac[3]")
        @test pr.status == [:profile]
        @test pr.lower[1] < pr.estimate[1] < pr.upper[1]
        w = confint(ff, Y; parm = "betac[3]")
        # Each profile bound lies within one standard error of the Wald bound.
        @test abs(pr.lower[1] - w.lower[1]) < w.se[1]
        @test abs(pr.upper[1] - w.upper[1]) < w.se[1]

        bt = confint(ff, Y; method = :bootstrap, n_boot = 24, seed = 3, parm = "betac")
        @test bt.method === :bootstrap
        @test bt.n_converged >= 20
        @test all(isfinite, bt.lower) && all(isfinite, bt.upper)
        @test all(bt.lower .< bt.upper)
    end

    @testset "12 traits by 1500 sites: both curvatures pass the tolerance, the closer one is taken" begin
        # The tolerance is relative (about 0.31 here), so on large data it does not tell the two
        # curvatures apart. No refit (a fit of this size takes minutes): a `ZIPFit` that holds the
        # Fisher-curvature marginal at its own parameters is all the helper reads.
        rl = StableRNG(2); pl, nl = 12, 1500
        Λl = reshape(0.05 .* repeat([0.6, -0.4, 0.5, 0.3], 3), pl, 1); βl = repeat([1.0, 0.8, 1.2, 0.6], 3)
        βzl = fill(log(0.3 / 0.7), pl); zl = randn(rl, nl)
        Yl = [rand(rl) < 0.3 ? 0 : rand(rl, Poisson(exp(βl[t] + Λl[t] * zl[s]))) for t in 1:pl, s in 1:nl]
        ll(h) = _ZF828.zip_marginal_loglik_laplace(Yl, Λl, βzl, βl; hessian = h)
        @test _ZF828._ci_reproduces(ll(:observed), ll(:fisher))
        @test abs(ll(:observed) - ll(:fisher)) > 1e-3
        for h in (:fisher, :observed)
            fl = _ZF828.ZIPFit(βzl, βl, Λl, ll(h), true, 0)
            @test _ZF828._zip_fit_curvature(fl, Yl, nothing, 100, 1e-9) === h
        end
    end

    @testset "no loadings: a tie goes to :observed" begin
        f0 = _ZF828.ZIPFit(fo.βz, fo.βc, zeros(p, 1),
                           _ZF828.zip_marginal_loglik_laplace(Y, zeros(p, 1), fo.βz, fo.βc), true, 0)
        @test _ZF828._zip_fit_curvature(f0, Y, nothing, 100, 1e-9) === :observed
    end

    @testset "a call whose data are not the fit's is still refused" begin
        Y2 = copy(Y); Y2[1, 1] += 25
        @test_throws ArgumentError confint(ff, Y2)
        @test_throws ArgumentError confint(fo, Y2)
        O = 0.4 .* randn(StableRNG(7), p, n)
        Yo = [rand(rng) < 0.25 ? 0 : rand(rng, Poisson(exp(β[t] + O[t, s] + Λ[t] * z[s]))) for t in 1:p, s in 1:n]
        ffo = fit_zip_gllvm(Yo; K = K, offset = O, hessian = :fisher)
        @test_throws ArgumentError confint(ffo, Yo)                 # the offset was not passed
        cio = confint(ffo, Yo; offset = O)
        @test cio.se ≈ _zf828_se(Yo, ffo, :fisher; offset = O) rtol = 1e-8
    end
end
