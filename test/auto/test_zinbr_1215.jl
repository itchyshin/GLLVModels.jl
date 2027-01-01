using GLLVModels, Test, TOML

# Row Q-F28-2 (decided 15 Dec): an NB2 size r that stops in the flat region of the likelihood
# (below the 1e6 value rule) was reported converged although the Wald standard error of log r
# was above 5. fit_zinb_gllvm, fit_zinb_gllvm_cov and fit_hurdle_nb_gllvm now flag it by its
# curvature: the estimates are kept, converged = false, and ONE warning names r. `confint` gives r
# no standard error and keeps the others; a bootstrap refit counts for every term but r (refs #2046).
# Data: zero-inflated Poisson draws (p = 5, n = 80, K = 1) stored literally in
# test/fixtures/zinb_flat_size_1215.toml (the sampler stream is version-dependent).

const _ZF = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "zinb_flat_size_1215.toml"))
_zf_Y(name) = reshape(Int.(_ZF[name]["Y"]), 5, 80)
_zf_X(name) = reshape(Float64.(_ZF[name]["X"]), 5, 80, 1)

# Run `f`, return (result, messages of every warning logged).
function _zf_run(f)
    logs = Test.TestLogger(min_level = Base.CoreLogging.Warn)
    res = Base.CoreLogging.with_logger(f, logs)
    return res, [string(l.message) for l in logs.logs]
end

@testset "NB2 size curvature verdict: the rule itself" begin
    se_of = GLLVModels._nb2_size_logse
    v = GLLVModels._nb2_size_flat_verdict
    # quadratic objective with variance 10^2 for the last coordinate: se(log r) = 10
    flat(x) = 0.5 * (x[1]^2 + x[2]^2 + x[3]^2 / 100)
    sharp(x) = 0.5 * (x[1]^2 + x[2]^2 + x[3]^2 / 4)
    saddle(x) = 0.5 * (x[1]^2 + x[2]^2 - x[3]^2)
    @test isapprox(se_of(flat, [0.0, 0.0, log(50.0)]), 10; rtol = 1e-3)
    @test isapprox(se_of(sharp, [0.0, 0.0, log(50.0)]), 2; rtol = 1e-3)
    # a Hessian that is not positive definite is no evidence either way
    @test isnan(se_of(saddle, [0.0, 0.0, 0.0]))
    res, msgs = _zf_run(() -> v(true, 10.0, 50.0; caller = "probe"))
    @test res === false
    @test length(msgs) == 1 && occursin("probe: the NB2 size r = 50", msgs[1]) && occursin("log r = 10", msgs[1])
    res, msgs = _zf_run(() -> v(true, 2.0, 50.0; caller = "probe"))
    @test res === true && isempty(msgs)
    res, msgs = _zf_run(() -> v(true, NaN, 50.0; caller = "probe"))
    @test res === true && isempty(msgs)
    # above 1e6 the value decides, whatever the Hessian: here it is not positive definite
    @test se_of(saddle, [0.0, 0.0, log(2e6)]) == Inf
    res, msgs = _zf_run(() -> v(true, Inf, 2e6; caller = "probe"))
    @test res === false && length(msgs) == 1 && occursin("above 1e6, the Poisson limit", msgs[1])
    # an already-failed fit stays failed, silently
    res, msgs = _zf_run(() -> v(false, 10.0, 50.0; caller = "probe"))
    @test res === false && isempty(msgs)
end

# Wald intervals of a flagged fit: r has none, and the other terms keep theirs, close to those of
# the Poisson version of the model (`se_pois`), which is what the data support.
function _zf_check_ci(fit, Y, se_pois; kw...)
    ci = confint(fit, Y; kw...)
    @test ci.boundary_terms == ["r"]
    @test isnan(ci.se[end]) && isnan(ci.lower[end]) && isnan(ci.upper[end]) && ci.estimate[end] ≈ fit.r
    @test all(isfinite, ci.se[1:(end - 1)])
    @test ci.se[1:(end - 1)] ≈ se_pois rtol = 0.05
end

# A refit on the same data converges as the search did and marks r, the last entry, alone.
function _zf_check_refit(fit, Y, flat::Bool; kw...)
    raw, msgs = _zf_run(() -> GLLVModels._family_ci(fit, Y; kw...).refit(Y))
    m = length(raw.θ)
    @test raw.converged
    @test isapprox(raw.loglik, fit.loglik; atol = 1e-6)
    @test raw.upper_boundary == [flat && i == m for i in 1:m]
    @test last(GLLVModels._bootstrap_refit_ok(raw, m))
    @test !any(occursin("NB2 size r", msg) for msg in msgs)
end

@testset "NB2 size in the flat region below 1e6 is flagged, three fitters" begin
    # fit_zinb_gllvm: r about 300, se(log r) about 9.5
    fit, msgs = _zf_run(() -> fit_zinb_gllvm(_zf_Y("zinb_flat"); K = 1))
    @test 1e2 < fit.r < 1e6
    @test !fit.converged
    @test isfinite(fit.loglik)
    @test count(m -> occursin("NB2 size r", m), msgs) == 1
    @test any(m -> occursin("fit_zinb_gllvm: the NB2 size r", m), msgs)
    # the numbers are the fit's own: the returned parameters reproduce the returned loglik
    @test isapprox(zinb_marginal_loglik_laplace(_zf_Y("zinb_flat"), fit.Λc, fit.βz, fit.βc, fit.r), fit.loglik; atol = 1e-6)
    _zf_check_ci(fit, _zf_Y("zinb_flat"), confint(fit_zip_gllvm(_zf_Y("zinb_flat"); K = 1), _zf_Y("zinb_flat")).se)
    _zf_check_refit(fit, _zf_Y("zinb_flat"), true)

    # fit_hurdle_nb_gllvm: r about 250
    fit, msgs = _zf_run(() -> fit_hurdle_nb_gllvm(_zf_Y("hnb_flat"); K = 1))
    @test 1e2 < fit.r < 1e6
    @test !fit.converged
    @test isfinite(fit.loglik)
    @test count(m -> occursin("NB2 size r", m), msgs) == 1
    @test any(m -> occursin("fit_hurdle_nb_gllvm: the NB2 size r", m), msgs)
    @test isapprox(hurdle_nb_marginal_loglik_laplace(_zf_Y("hnb_flat"), fit.Λc, fit.βz, fit.βc, fit.r), fit.loglik; atol = 1e-6)
    _zf_check_ci(fit, _zf_Y("hnb_flat"), confint(fit_hurdle_poisson_gllvm(_zf_Y("hnb_flat"); K = 1), _zf_Y("hnb_flat")).se)
    _zf_check_refit(fit, _zf_Y("hnb_flat"), true)

    # fit_zinb_gllvm_cov: r about 1400
    fit, msgs = _zf_run(() -> fit_zinb_gllvm_cov(_zf_Y("cov_flat"); X = _zf_X("cov_flat"), K = 1))
    @test 1e2 < fit.r < 1e6
    @test !fit.converged
    @test isfinite(fit.loglik)
    @test count(m -> occursin("NB2 size r", m), msgs) == 1
    @test any(m -> occursin("fit_zinb_gllvm_cov: the NB2 size r", m), msgs)
    Oz = GLLVModels._build_offset(_zf_X("cov_flat"), fit.γz); Oc = GLLVModels._build_offset(_zf_X("cov_flat"), fit.γc)
    @test isapprox(zinb_marginal_loglik_laplace(_zf_Y("cov_flat"), fit.Λc, fit.βz, fit.βc, fit.r; offsetz = Oz, offsetc = Oc), fit.loglik; atol = 1e-6)
    Xc = _zf_X("cov_flat"); Yc = _zf_Y("cov_flat")
    _zf_check_ci(fit, Yc, confint(fit_zip_gllvm_cov(Yc; X = Xc, K = 1), Yc; X = Xc).se; X = Xc)
    _zf_check_refit(fit, Yc, true; X = Xc)
end

@testset "NB2 size with a sharp likelihood is not flagged" begin
    fit, msgs = _zf_run(() -> fit_zinb_gllvm(_zf_Y("zinb_ok"); K = 1))
    @test fit.converged && fit.r < 100
    @test !any(m -> occursin("NB2 size r", m), msgs)
    ci = confint(fit, _zf_Y("zinb_ok"))
    @test ci.pd_hessian && isempty(ci.boundary_terms) && 0 < ci.se[end] < 5
    _zf_check_refit(fit, _zf_Y("zinb_ok"), false)
    fit, msgs = _zf_run(() -> fit_hurdle_nb_gllvm(_zf_Y("hnb_ok"); K = 1))
    @test fit.converged && fit.r < 100
    @test !any(m -> occursin("NB2 size r", m), msgs)
    ci = confint(fit, _zf_Y("hnb_ok"))
    @test ci.pd_hessian && isempty(ci.boundary_terms) && 0 < ci.se[end] < 5
    _zf_check_refit(fit, _zf_Y("hnb_ok"), false)
    fit, msgs = _zf_run(() -> fit_zinb_gllvm_cov(_zf_Y("cov_ok"); X = _zf_X("cov_ok"), K = 1))
    # The size is not flagged. Under the observed count curvature (refs #932) this draw ends at the
    # Laplace breakdown guard, which the covariate fitters report as not converged (refs #739).
    @test !fit.size_flagged && fit.r < 100
    @test !any(m -> occursin("NB2 size r", m), msgs)
    @test !fit.converged && any(m -> occursin("Laplace breakdown guard", m), msgs)
end
