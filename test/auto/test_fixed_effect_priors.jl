using GLLVModels, Test, DelimitedFiles, Random, Statistics, Distributions
using ForwardDiff, LinearAlgebra
using StatsModels: @formula

const _FEP_FIX = joinpath(@__DIR__, "..", "fixtures", "fixed_effect_priors")

# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
_fep_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _fep_csv(path)
    raw = readdlm(path, ',', String, '\n')
    header = raw[1, :]
    body = raw[2:end, :]
    cols = Dict(header[j] => body[:, j] for j in eachindex(header))
    return cols
end

# Local posterior SDs of a K=0 binomial (logit or probit) penalised fit.
# With no latent variable the marginal is the Bernoulli likelihood. gllvmTMB
# `vcov` reports this same penalised curvature and withholds calibrated intervals.
function _fep_binomial_se(Y, beta, gamma, x, link, penalty)
    theta0 = vcat(collect(Float64, beta), collect(Float64, gamma))
    p, n = size(Y)
    q = length(gamma)
    cdf = link == :probit ? (eta -> Distributions.cdf(Normal(), eta)) :
                            (eta -> inv(1 + exp(-eta)))
    function nll(theta)
        b = view(theta, 1:p)
        g = view(theta, (p + 1):(p + q))
        s = zero(eltype(theta))
        for j in 1:p, i in 1:n
            eta = b[j]
            for k in 1:q
                eta += g[k] * x[k, i]
            end
            pj = cdf(eta)
            y = Y[j, i]
            s -= y * log(pj) + (1 - y) * log(1 - pj)
        end
        return s + penalty(theta)
    end
    hess = ForwardDiff.hessian(nll, theta0)
    return sqrt.(diag(inv(Symmetric(hess))))
end

@testset "fixed_effect_priors constructor" begin
    a = fixed_effect_priors("logit", ["traita", "traitb"], ["traita:x"];
        standardized=true, intercept_scale=2, slope_scale=0.5)
    @test a.coefficient == ["traita", "traitb", "traita:x"]
    @test a.mean == zeros(3)
    @test a.sd ≈ [2, 2, 0.5] .* π / sqrt(3)
    @test a.calibration.link == "logit"
    @test a.calibration.residual_variance ≈ π^2 / 3
    @test a.calibration.intercept_scale == 2
    @test a.calibration.slope_scale == 0.5
    @test a.calibration.additional_variance == 0
    @test a.calibration.continuous_predictor_sd == 0.5
    @test a.calibration.predictors_rescaled == false
    @test a.calibration.convention == "latent_variance_reference_normal"

    b = fixed_effect_priors("probit", "traita", "traita:x";
        standardized=true, additional_variance=3)
    @test b.sd ≈ [2.0, 2.0]
    @test b.calibration.residual_variance == 1
    @test b.calibration.additional_variance == 3

    kw = fixed_effect_priors(:logit; intercepts=["traita", "traitb"],
        slopes=["traita:x", "traitb:x"], standardized=true,
        intercept_scale=2, slope_scale=1)
    @test kw.sd ≈ [2, 2, 1, 1] .* π / sqrt(3)

    @test_throws ArgumentError fixed_effect_priors("logit", "traita", "traita:x")
    @test_throws ArgumentError fixed_effect_priors("cloglog", "a", "b"; standardized=true)
    @test_throws ArgumentError fixed_effect_priors("logit", "a", "a"; standardized=true)
    @test_throws ArgumentError fixed_effect_priors("logit", "a", "b";
        standardized=true, additional_variance=-1)
    @test_throws ArgumentError fixed_effect_priors("logit", "a", "b";
        standardized=true, intercept_scale=1e308, additional_variance=1e308)
    @test_throws ArgumentError fixed_effect_priors("logit", "a", "b";
        standardized=true, slope_scale=0)
    @test_throws ArgumentError fixed_effect_priors("logit"; standardized=true)

    control = gllvmTMBcontrol(fixed_effect_priors=a)
    @test control.fixed_effect_priors === a
    @test gllvmTMBcontrol().fixed_effect_priors === nothing
    @test gllvmTMBcontrol().priors === nothing
    @test_throws ArgumentError gllvmTMBcontrol(fixed_effect_priors=a, priors=(; prior=["ridge(1)"], class=["loading"], coef=["all"]))
    @test_throws ArgumentError gllvmTMBcontrol(loading_ridge=1)
end

@testset "Gaussian fixed_effect_priors wraps the intercept prior table" begin
    Random.seed!(1206)
    p, n = 3, 24
    names = ["traita", "traitb", "traitc"]
    Y = [(-0.2 + 0.6 * randn()) for _ in 1:p, _ in 1:n]
    Y[2, :] .+= 0.7
    spec = (coefficient=["traitb"], mean=[1.0], sd=[0.35])
    via_control = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        control=gllvmTMBcontrol(fixed_effect_priors=spec))
    via_keyword = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=spec)
    via_table = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        priors=(prior=["normal(1.0, 0.35)"], class=["fixef"],
                coef=["traitb::(Intercept)"], dpar=["mu"], scale=["link"]))
    @test coef(via_control) ≈ coef(via_table)
    @test coef(via_keyword) ≈ coef(via_table)
    @test via_control.logLik ≈ via_table.logLik
    @test via_control.pars.σ_eps ≈ via_table.pars.σ_eps
    @test via_control.pars.prior_metadata.fixed_effect_penalty ≈
        -logpdf(Normal(1.0, 0.35), coef(via_control)[2])

    bare = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=(coefficient=["traitb"], mean=[1.0], sd=[Inf]))
    @test coef(bare) ≈ vec(mean(Y; dims=2))
    @test bare.pars.prior_metadata.fixed_effect_penalty == 0

    shifted = coef(via_control)[2]
    @test abs(shifted - 1.0) < abs(mean(Y[2, :]) - 1.0)

    student = (coefficient=["traitb"], mean=[0.0], sd=[1.5],
               distribution=["student_t"], df=[4.0])
    student_fit = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=student)
    student_table = fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        priors=(prior=["student_t(0.0, 1.5, 4.0)"], class=["fixef"],
                coef=["traitb::(Intercept)"]))
    @test coef(student_fit) ≈ coef(student_table)
    @test student_fit.pars.prior_metadata.fixed_effect_penalty ≈
        -logpdf(LocationScale(0.0, 1.5, TDist(4.0)), coef(student_fit)[2])

    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=1,
        fixed_effect_priors=spec, response_names=names)
    Ybin = Int.(rand(MersenneTwister(1206), 0:1, p, n))
    bin_spec = (coefficient=["traitb"], mean=[1.0], sd=[0.8])
    bin_control = fit_gllvm(Ybin; family=Binomial(), K=0, response_names=names,
        control=gllvmTMBcontrol(fixed_effect_priors=bin_spec), g_tol=1e-8)
    bin_table = fit_gllvm(Ybin; family=Binomial(), K=0, response_names=names,
        priors=(prior=["normal(1.0, 0.8)"], class=["fixef"],
                coef=["traitb::(Intercept)"], dpar=["mu"], scale=["link"]),
        g_tol=1e-8)
    @test bin_control.β ≈ bin_table.β
    @test bin_control.loglik ≈ bin_table.loglik
    @test bin_control.prior_metadata.fixed_effect_penalty ≈
        -logpdf(Normal(1.0, 0.8), bin_control.β[2])
    @test_throws ArgumentError confint(bin_control, Ybin; X=zeros(p, n, 0))
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=(coefficient=["missing"], mean=[0.0], sd=[1.0]))
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=(coefficient=["traitb"], mean=[1.0], sd=[0.0]))
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        priors=(prior=["normal(0, 1)"], class=["fixef"], coef=["traita::(Intercept)"]),
        fixed_effect_priors=spec)
    ridge = (coefficient=["traitb"], mean=[0.0], sd=[2.0],
             distribution=["ridge"], df=[NaN])
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0, response_names=names,
        fixed_effect_priors=ridge)
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0, control="priors")
end

@testset "R fixture miss_fixed_effect_priors" begin
    constructed = _fep_csv(joinpath(_FEP_FIX, "constructor_sds.csv"))
    for (case, link, intercept_scale, slope_scale, additional) in (
            ("logit", "logit", 2, 0.5, 0),
            ("probit", "probit", 1, 1, 3))
        rows = findall(constructed["case"] .== case)
        coefficients = constructed["coefficient"][rows]
        means = parse.(Float64, constructed["mean"][rows])
        sds = parse.(Float64, constructed["sd"][rows])
        local_table = if case == "logit"
            fixed_effect_priors(link, coefficients[1:2], coefficients[3];
                standardized=true, intercept_scale=intercept_scale,
                slope_scale=slope_scale, additional_variance=additional)
        else
            fixed_effect_priors(link, coefficients[1], coefficients[2];
                standardized=true, intercept_scale=intercept_scale,
                slope_scale=slope_scale, additional_variance=additional)
        end
        @test local_table.coefficient == coefficients
        @test all(_fep_close.(local_table.mean, means))
        @test all(_fep_close.(local_table.sd, sds))
    end

    Y = readdlm(joinpath(_FEP_FIX, "Y.csv"), ',', Float64, '\n')
    coef_fix = _fep_csv(joinpath(_FEP_FIX, "coef.csv"))
    r_names = coef_fix["name"]
    r_beta = parse.(Float64, coef_fix["value"])
    r_loglik = parse(Float64, strip(read(joinpath(_FEP_FIX, "loglik.txt"), String)))
    r_sigma = parse(Float64, strip(read(joinpath(_FEP_FIX, "sigma.txt"), String)))
    fit = fit_gllvm(Y; family=Normal(), K=0,
        response_names=["traita", "traitb", "traitc"],
        control=gllvmTMBcontrol(fixed_effect_priors=(
            coefficient=["traitb"], mean=[1.0], sd=[0.35])))
    @test r_names == ["traita", "traitb", "traitc"]
    @test all(_fep_close.(coef(fit), r_beta))
    @test _fep_close(fit.logLik, r_loglik)
    @test _fep_close(fit.pars.σ_eps, r_sigma)
    se_fix = _fep_csv(joinpath(_FEP_FIX, "gauss_se.csv"))
    r_se = parse.(Float64, se_fix["se"])
    hess = ForwardDiff.hessian(theta -> GLLVModels._gllvm_gaussian_intercept_prior_objective(
        theta, Y, fit.pars.prior_resolution), fit.pars.θ_packed)
    j_se = sqrt.(diag(inv(Symmetric(hess))))[1:3]
    @test se_fix["name"] == ["traita", "traitb", "traitc"]
    @test all(_fep_close.(j_se, r_se))
end

_FEP_NAMES = ["traita", "traitb", "traitc"]

function _fep_binomial_pin(prefix, link)
    Y = readdlm(joinpath(_FEP_FIX, prefix * "_Y.csv"), ',', Float64, '\n')
    coef_fix = _fep_csv(joinpath(_FEP_FIX, prefix * "_coef.csv"))
    r_beta = parse.(Float64, coef_fix["value"])
    r_se = parse.(Float64, coef_fix["se"])
    r_loglik = parse(Float64, strip(read(joinpath(_FEP_FIX, prefix * "_loglik.txt"), String)))
    spec = prefix == "bin_logit" ?
        (coefficient=["traitb"], mean=[1.0], sd=[0.45]) :
        (coefficient=["traitb"], mean=[0.4], sd=[0.6])
    link_kw = prefix == "bin_logit" ? LogitLink() : ProbitLink()
    fit = fit_gllvm(Y; family=Binomial(), K=0, link=link_kw,
        response_names=_FEP_NAMES,
        fixed_effect_priors=spec, g_tol=1e-8)
    @test coef_fix["name"] == _FEP_NAMES
    @test fit.convergence.status === :converged
    @test all(_fep_close.(fit.β, r_beta))
    @test _fep_close(fit.loglik, r_loglik)
    mean_sd = prefix == "bin_logit" ? (1.0, 0.45) : (0.4, 0.6)
    j_se = _fep_binomial_se(Y, fit.β, Float64[], zeros(0, size(Y, 2)), link,
        theta -> -logpdf(Normal(mean_sd...), theta[2]))
    @test all(_fep_close.(j_se, r_se))
    @test_throws ArgumentError confint(fit, Y; X=zeros(size(Y, 1), size(Y, 2), 0))
    return nothing
end

@testset "R fixture binomial K=0 fixed_effect_priors" begin
    _fep_binomial_pin("bin_logit", :logit)
    _fep_binomial_pin("bin_probit", :probit)
end

@testset "R fixture binomial shared slope fixed_effect_priors" begin
    Y = readdlm(joinpath(_FEP_FIX, "slope_Y.csv"), ',', Float64, '\n')
    x = parse.(Float64, split(strip(read(joinpath(_FEP_FIX, "slope_x.txt"), String))))
    coef_fix = _fep_csv(joinpath(_FEP_FIX, "slope_coef.csv"))
    r_value = parse.(Float64, coef_fix["value"])
    r_se = parse.(Float64, coef_fix["se"])
    r_loglik = parse(Float64, strip(read(joinpath(_FEP_FIX, "slope_loglik.txt"), String)))
    spec = (coefficient=["traitb", "x"], mean=[1.0, 0.0], sd=[0.5, 0.35])
    fit = gllvm(@formula(y ~ 1 + x), Y, (x=x,); family=Binomial(), K=0,
        response_names=_FEP_NAMES, fixed_effect_priors=spec, g_tol=1e-8)
    via_table = gllvm(@formula(y ~ 1 + x), Y, (x=x,); family=Binomial(), K=0,
        response_names=_FEP_NAMES, g_tol=1e-8,
        priors=(prior=["normal(1.0, 0.5)", "normal(0.0, 0.35)"],
                class=["fixef", "fixef"],
                coef=["traitb::(Intercept)", "x"],
                dpar=["mu", "mu"], scale=["link", "link"]))
    @test fit.β ≈ via_table.β
    @test fit.γ ≈ via_table.γ
    @test coef_fix["name"] == ["traita", "traitb", "traitc", "x"]
    @test fit.convergence.status === :converged
    @test all(_fep_close.(fit.β, r_value[1:3]))
    @test all(_fep_close.(fit.γ, r_value[4:4]))
    @test _fep_close(fit.loglik, r_loglik)
    j_se = _fep_binomial_se(Y, fit.β, fit.γ, reshape(x, 1, :), :logit, theta ->
        -logpdf(Normal(1.0, 0.5), theta[2]) - logpdf(Normal(0.0, 0.35), theta[4]))
    @test all(_fep_close.(j_se, r_se))
    @test_throws ArgumentError confint(fit, Y; X=reshape(repeat(x', 3), 3, length(x), 1))
end
