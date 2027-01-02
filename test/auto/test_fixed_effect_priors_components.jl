using GLLVModels, Test, DelimitedFiles, Distributions, LinearAlgebra
using StatsModels: @formula

# miss_fixed_effect_priors, penalised-objective slice. The coef / logLik / SE
# fixtures pin the MAP point; this file pins the quantities the scorecard row
# also names but those files do not carry: the penalised objective
# (gllvmTMB objective_components$optimization_nll), the fixed-effect prior nll
# (fixed_effect_prior_nll), and the prior SDs carried into each fit. Probit
# binomial and Gaussian (K = 0 and K = 1) MAP fits are covered, plus the logit
# K = 0 and shared-slope fits for completeness. See
# test/fixtures/fixed_effect_priors/PROVENANCE.md.

const _FEPC_FIX = joinpath(@__DIR__, "..", "fixtures", "fixed_effect_priors")
const _FEPC_NAMES = ["traita", "traitb", "traitc"]

# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
_fepc_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_fepc_mat(f) = readdlm(joinpath(_FEPC_FIX, f), ',', Float64, '\n')
_fepc_num(f) = parse.(Float64, split(strip(read(joinpath(_FEPC_FIX, f), String))))
function _fepc_csv(f)
    raw = readdlm(joinpath(_FEPC_FIX, f), ',', String, '\n')
    return (header=raw[1, :], body=raw[2:end, :])
end

# components.csv: one row per case with the penalised-objective decomposition.
function _fepc_components()
    t = _fepc_csv("components.csv")
    col(name) = t.body[:, findfirst(==(name), t.header)]
    cases = col("case")
    out = Dict{String,NamedTuple}()
    for (i, c) in enumerate(cases)
        out[c] = (
            likelihood_nll=parse(Float64, col("likelihood_nll")[i]),
            ridge_penalty=parse(Float64, col("ridge_penalty")[i]),
            fixed_effect_prior_nll=parse(Float64, col("fixed_effect_prior_nll")[i]),
            kernel_psi_sd_prior_nll=parse(Float64, col("kernel_psi_sd_prior_nll")[i]),
            optimization_nll=parse(Float64, col("optimization_nll")[i]),
        )
    end
    return out
end

# components_prior_sds.csv: the prior rows (coefficient, mean, sd) each fit used.
function _fepc_prior_sds(case)
    t = _fepc_csv("components_prior_sds.csv")
    col(name) = t.body[:, findfirst(==(name), t.header)]
    rows = findall(==(case), col("case"))
    return (coefficient=col("coefficient")[rows],
            mean=parse.(Float64, col("mean")[rows]),
            sd=parse.(Float64, col("sd")[rows]))
end

# Pin the penalised objective and prior nll a fit reports against R, and confirm
# the prior SDs the fit carried are the SDs R used.
function _fepc_pin(case, components, julia_opt_nll, julia_prior_nll, spec_sd)
    r = components[case]
    @test _fepc_close(julia_opt_nll, r.optimization_nll)
    @test _fepc_close(julia_prior_nll, r.fixed_effect_prior_nll)
    # R records no loading ridge and no kernel-Psi term on these Laplace fits.
    @test r.ridge_penalty == 0
    @test r.kernel_psi_sd_prior_nll == 0
    # The penalised objective decomposes as likelihood nll + prior nll on both
    # sides, so the Julia penalised objective equals likelihood_nll + prior_nll.
    @test _fepc_close(julia_opt_nll, r.likelihood_nll + r.fixed_effect_prior_nll)
    r_sd = _fepc_prior_sds(case)
    @test all(_fepc_close.(spec_sd, r_sd.sd))
    return nothing
end

@testset "R fixture penalised objective: binomial K=0" begin
    components = _fepc_components()
    for (case, mean, sd, link) in (
            ("bin_logit", 1.0, 0.45, LogitLink()),
            ("bin_probit", 0.4, 0.6, ProbitLink()))
        Y = _fepc_mat(case * "_Y.csv")
        fit = fit_gllvm(Y; family=Binomial(), K=0, link=link,
            response_names=_FEPC_NAMES,
            fixed_effect_priors=(coefficient=["traitb"], mean=[mean], sd=[sd]),
            g_tol=1e-8)
        @test fit.convergence.status === :converged
        pm = fit.prior_metadata
        @test _fepc_close(pm.fixed_effect_penalty, -logpdf(Normal(mean, sd), fit.β[2]))
        _fepc_pin(case, components, pm.total_objective, pm.fixed_effect_penalty, [sd])
    end
end

@testset "R fixture penalised objective: binomial shared slope" begin
    components = _fepc_components()
    Y = _fepc_mat("slope_Y.csv")
    x = _fepc_num("slope_x.txt")
    fit = gllvm(@formula(y ~ 1 + x), Y, (x=x,); family=Binomial(), K=0,
        response_names=_FEPC_NAMES,
        fixed_effect_priors=(coefficient=["traitb", "x"], mean=[1.0, 0.0], sd=[0.5, 0.35]),
        g_tol=1e-8)
    @test fit.convergence.status === :converged
    pm = fit.prior_metadata
    manual = -logpdf(Normal(1.0, 0.5), fit.β[2]) - logpdf(Normal(0.0, 0.35), fit.γ[1])
    @test _fepc_close(pm.fixed_effect_penalty, manual)
    _fepc_pin("slope", components, pm.total_objective, pm.fixed_effect_penalty, [0.5, 0.35])
end

@testset "R fixture penalised objective: Gaussian K=0 intercept" begin
    components = _fepc_components()
    Y = _fepc_mat("Y.csv")
    fit = fit_gllvm(Y; family=Normal(), K=0, response_names=_FEPC_NAMES,
        control=gllvmTMBcontrol(fixed_effect_priors=(
            coefficient=["traitb"], mean=[1.0], sd=[0.35])))
    @test fit.converged
    pm = fit.pars.prior_metadata
    @test _fepc_close(pm.fixed_effect_penalty, -logpdf(Normal(1.0, 0.35), coef(fit)[2]))
    # The Gaussian intercept route reports the penalised log-likelihood as
    # `objective`; its negation is the penalised nll R calls optimization_nll.
    @test _fepc_close(-pm.objective, -fit.logLik + pm.fixed_effect_penalty)
    _fepc_pin("gauss", components, -fit.logLik + pm.fixed_effect_penalty,
        pm.fixed_effect_penalty, [0.35])
end

@testset "R fixture confint refusal parity on prior fits" begin
    # gllvmTMB refuses confint() on a prior-penalised fit (vcov reports only the
    # local approximate posterior curvature). Julia refuses the same confint.
    # This is matching behaviour, not a gap; neither engine returns calibrated
    # intervals here. See the PR DECISIONS proposal.
    refusal = _fepc_csv("confint_refusal.csv")
    case = refusal.body[:, findfirst(==("case"), refusal.header)]
    outcome = refusal.body[:, findfirst(==("outcome"), refusal.header)]
    @test case == ["bin_probit", "gauss"]
    @test all(==("gllvmTMB_fixed_prior_inference_unsupported"), outcome)
    Yp = _fepc_mat("bin_probit_Y.csv")
    fp = fit_gllvm(Yp; family=Binomial(), K=0, link=ProbitLink(),
        response_names=_FEPC_NAMES,
        fixed_effect_priors=(coefficient=["traitb"], mean=[0.4], sd=[0.6]), g_tol=1e-8)
    @test_throws ArgumentError confint(fp, Yp; X=zeros(3, size(Yp, 2), 0))
    Yg = _fepc_mat("Y.csv")
    fg = fit_gllvm(Yg; family=Normal(), K=0, response_names=_FEPC_NAMES,
        control=gllvmTMBcontrol(fixed_effect_priors=(
            coefficient=["traitb"], mean=[1.0], sd=[0.35])))
    @test_throws ArgumentError confint(fg)
end

@testset "R fixture penalised objective: Gaussian K=1" begin
    components = _fepc_components()
    Y = _fepc_mat("gk1_Y.csv")
    n = size(Y, 2)
    src = [SourceCovariance(Matrix(1.0I, n, n), Matrix(1.0I, n, n);
        name=:site, mode=:latent, rank=1)]
    fit = fit_gaussian_sources(Y; sources=src, coefficient_names=_FEPC_NAMES,
        g_tol=1e-9,
        priors=(prior=["normal(1.0, 0.35)"], class=["fixef"], coef=["traitb"]))
    @test fit.converged
    # fit_gaussian_sources reports the penalised log-likelihood as `objective`
    # (= logLik + log_prior); the penalised nll is its negation.
    prior_nll = -fit.log_prior
    @test _fepc_close(prior_nll, -logpdf(Normal(1.0, 0.35), fit.beta[2]))
    _fepc_pin("gk1", components, -fit.objective, prior_nll, [0.35])
end
