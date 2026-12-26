# refs #2020. An NB2 size at the upper boundary (r > 1e6, the Poisson limit) is flagged in the five
# covariate-route fitters that flagged nothing: converged = false, one warning naming r, the
# estimates kept, and no standard error for r.
# fit_gllvm_cov already flags the lower end (`r:boundary`). Poisson data fitted as NB: on main
# `fit_constrained_gllvm` returned r = 3.5e10 with converged = true.
using Test, GLLVModels, Distributions, Random

function _nbedge_data(seed, p, n)
    Random.seed!(seed)
    η = 1.0 .+ 0.2 .* randn(p, 1) .+ 0.4 .* randn(1, n)
    return [rand(Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n], randn(n, 2)
end

@testset "NB2 size at the upper boundary is not converged" begin
    @testset "helper" begin
        v = GLLVModels._cov_disp_upper_verdict
        @test_logs (:warn, r"NB2 size r ended at 2.0e7") !v(true, NegativeBinomial(), 2e7; caller = "t")
        @test_logs v(true, NegativeBinomial(), 20.0; caller = "t")
        @test_logs !v(false, NegativeBinomial(), 2e7; caller = "t")        # already false: no second warning
        @test_logs v(true, Gamma(), 2e7; caller = "t")                     # Gamma upper end is identified
        @test_logs v(true, Poisson(), NaN; caller = "t")
    end

    @testset "fit_constrained_gllvm" begin
        Y, X = _nbedge_data(5, 8, 100)
        fit = @test_logs (:warn, r"fit_constrained_gllvm: the NB2 size r ended at") fit_constrained_gllvm(
            Y; family = NegativeBinomial(), X = X, K = 2)
        @test fit.dispersion > 1e6
        @test !fit.converged
        @test isfinite(fit.loglik)                                          # numbers are kept
        Y, X = _nbedge_data(4, 6, 60)                                       # finite r: unchanged
        fit = @test_logs fit_constrained_gllvm(Y; family = NegativeBinomial(), X = X, K = 1)
        @test fit.dispersion < 1e6
        @test fit.converged
    end
end

# At r = 1e9 the NB2 likelihood is the Poisson one, so with r held there every other standard error
# must be that of the Poisson fit. `nb(fit, r)` is that fit with the NB2 family and size r.
# The larger sizes are ones where rounding makes the Hessian positive definite, so that the interval
# code gave r a standard error of 5000 to 10000 when it was not told that r is at its limit.
@testset "NB2 size at the upper boundary: no standard error for r, the others kept" begin
    # Poisson counts with a factor (loadings of both signs) and a row effect, drawn by inverting
    # the distribution function at fixed points, so that every Julia version has the same data
    p, n = 4, 60
    λ = [0.6, -0.5, 0.4, -0.6]
    a = [quantile(Normal(), mod(0.5 + s * (sqrt(5) - 1) / 2, 1)) for s in 1:n]
    b = [quantile(Normal(), mod(0.5 + s * (sqrt(2) - 1), 1)) for s in 1:n]
    Y = [quantile(Poisson(exp(1.2 + λ[t] * a[s] + 0.5 * b[s])), mod(0.5 + (s + n * t) * (sqrt(3) - 1), 1))
         for t in 1:p, s in 1:n]
    X = hcat(a .+ sin.(1:n), cos.(1:n))
    Xs = [X[s, k] * (1 + 0.1t) for t in 1:p, s in 1:n, k in 1:1]
    TR = reshape([0.3, -0.5, 0.9, 0.1], p, 1)
    fam = Poisson()
    # (`size_flagged`, on the row-effect fits: the size is the only fault, as the fitter records it)
    nb(f, r; family = NegativeBinomial()) = typeof(f)((k === :family ? family :
        k === :dispersion ? r : k === :converged ? !(r > 1e6) : k === :size_flagged ? r > 1e6 :
        getfield(f, k) for k in fieldnames(typeof(f)))...)
    fc = fit_constrained_gllvm(Y; family = fam, X = X, K = 1)
    fs = fit_gllvm_speciescov(Y; family = fam, X = Xs, K = 1)
    f4 = fit_fourthcorner_gllvm(Y; family = fam, Xenv = X, TR = TR, K = 1)
    fe = fit_roweffect_gllvm(Y; family = fam, K = 1)
    fr = fit_row_random_gllvm(Y; family = fam, K = 1)
    routes = (("constrained", fc, f -> confint_constrained(f, Y, X), (1e9, 1.5e11, 3e12)),
              ("speciescov", fs, f -> confint_speciescov(f, Y, Xs), (1e9, 6e11, 3e12)),
              ("fourthcorner", f4, f -> confint_fourthcorner(f, Y, X, TR), (1e9, 3e13, 3e14)),
              ("roweffect", fe, f -> confint(f, Y), (1e9,)), ("row_random", fr, f -> confint(f, Y), (1e9,)))
    @testset "$name, r = $r" for (name, fpois, ci, sizes) in routes, r in sizes
        cp = ci(fpois)
        cn = ci(nb(fpois, r))
        @test isnan(cn.se[end]) && isnan(cn.lower[end]) && isnan(cn.upper[end])
        @test cn.estimate[end] ≈ r
        @test cn.boundary_terms == [cn.term[end]]
        @test cn.term[1:(end - 1)] == cp.term
        @test all(isfinite, cp.se)
        @test cn.se[1:(end - 1)] ≈ cp.se rtol = 1e-3
    end
    # only the NB2 size has its Poisson limit at the upper end
    flag(family, r) = GLLVModels._cov_disp_boundary((family = family, dispersion = r), 5)
    @test flag(NegativeBinomial(), 2e6) == [false, false, false, false, true]
    @test !any(flag(NegativeBinomial(), 0.9e6))
    @test !any(flag(NB1(), 2e6)) && !any(flag(Gamma(), 2e6)) && !any(flag(Beta(), 2e6))
end

# A bootstrap refit at the Poisson limit is still a draw for every other term: the fit says
# converged = false, the refit keeps the search's own verdict and marks r alone.
@testset "NB2 size at the upper boundary: bootstrap refits of the random row effect" begin
    Y, _ = _nbedge_data(2, 5, 60)
    fit = @test_logs (:warn, r"fit_row_random_gllvm: the NB2 size r ended at") match_mode = :any fit_row_random_gllvm(
        Y; family = NegativeBinomial(), K = 1)
    @test fit.dispersion > 1e6 && !fit.converged
    raw = @test_logs GLLVModels._family_ci(fit, Y).refit(Y)
    @test raw.converged
    @test raw.loglik == fit.loglik
    m = length(raw.θ)
    @test raw.upper_boundary == [i == m for i in 1:m]
    @test last(GLLVModels._bootstrap_refit_ok(raw, m))
    # Gamma refits are never marked
    Yg = Y .+ 0.5
    fg = fit_row_random_gllvm(Yg; family = Gamma(), K = 1)
    @test !any(GLLVModels._family_ci(fg, Yg).refit(Yg).upper_boundary)
end
