using GLLVModels, Test, DelimitedFiles, Distributions, LinearAlgebra

# miss_fixed_effect_priors, third slice: latent rank K = 1, species slopes,
# the loading ridge, and the REML / variational refusals, each against
# gllvmTMB 0.9.1 (see test/fixtures/fixed_effect_priors/PROVENANCE.md).

const _FEPK1_FIX = joinpath(@__DIR__, "..", "fixtures", "fixed_effect_priors")
const _FEPK1_NAMES = ["traita", "traitb", "traitc"]

# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
_fepk1_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_fepk1_mat(f) = readdlm(joinpath(_FEPK1_FIX, f), ',', Float64, '\n')
_fepk1_num(f) = parse.(Float64, split(strip(read(joinpath(_FEPK1_FIX, f), String))))
function _fepk1_csv(f)
    raw = readdlm(joinpath(_FEPK1_FIX, f), ',', String, '\n')
    return Dict(raw[1, j] => raw[2:end, j] for j in axes(raw, 2))
end
_fepk1_normal(mean, sd, x) = -logpdf(Normal(mean, sd), x)

# Local posterior SDs of a Binomial-logit Laplace MAP: central differences of
# the exact penalised Laplace gradient over [β; γ; pack(Λ)]. gllvmTMB `vcov`
# reports the same local curvature (`local_approximate_posterior_curvature`).
function _fepk1_binomial_se(Y, fit, X, prior_nll)
    p, n = size(Y)
    q = size(X, 3)
    K = size(fit.Λ, 2)
    rr = GLLVModels.rr_theta_len(p, K)
    theta = vcat(fit.β, fit.γ, GLLVModels.pack_lambda(fit.Λ))
    grad(t) = GLLVModels._cov_negll_grad(Binomial(), Y, fill(1, p, n), X, t, p, q, K, rr,
        false, LogitLink(), trues(p, n), 100, 1e-12, prior_nll)
    m = length(theta)
    H = zeros(m, m)
    h = 1e-5
    for j in 1:m
        e = zeros(m)
        e[j] = h
        H[:, j] = (grad(theta .+ e) .- grad(theta .- e)) ./ (2h)
    end
    return sqrt.(diag(inv(Symmetric((H + H') / 2))))[1:(p + q)]
end

function _fepk1_r(prefix)
    c = _fepk1_csv(prefix * "_coef.csv")
    return (; name=c["name"], value=parse.(Float64, c["value"]),
        se=parse.(Float64, c["se"]),
        loglik=only(_fepk1_num(prefix * "_loglik.txt")))
end

@testset "R fixture binomial K=1 fixed_effect_priors" begin
    Y = _fepk1_mat("bink1_Y.csv")
    r = _fepk1_r("bink1")
    fit = fit_gllvm(Y; family=Binomial(), K=1, link=LogitLink(),
        response_names=_FEPK1_NAMES,
        control=gllvmTMBcontrol(fixed_effect_priors=(
            coefficient=["traitb"], mean=[1.0], sd=[0.45])),
        g_tol=1e-8)
    @test r.name == _FEPK1_NAMES
    @test fit.convergence.status === :converged
    @test all(_fepk1_close.(fit.β, r.value))
    @test _fepk1_close(fit.loglik, r.loglik)
    @test all(_fepk1_close.(abs.(vec(fit.Λ)), _fepk1_num("bink1_abs_loading.txt")))
    se = _fepk1_binomial_se(Y, fit, zeros(3, size(Y, 2), 0),
        t -> _fepk1_normal(1.0, 0.45, t[2]))
    @test all(_fepk1_close.(se, r.se))
end

@testset "R fixture binomial K=1 fixed_effect_priors plus loading ridge" begin
    # R `loading_ridge = 0.8` is a Normal(0, 0.8^2) prior on the free loadings,
    # the table row ridge(lambda) with lambda = 1 / 0.8^2.
    Y = _fepk1_mat("bink1_Y.csv")
    r = _fepk1_r("binridge")
    lambda = 1 / 0.8^2
    fit = fit_gllvm(Y; family=Binomial(), K=1, link=LogitLink(),
        response_names=_FEPK1_NAMES, g_tol=1e-8,
        priors=(prior=["normal(1.0, 0.45)", "ridge($lambda)"], class=["fixef", "loading"],
            coef=["traitb::(Intercept)", "all"], dpar=["mu", "mu"],
            scale=["link", "loading_coef"]))
    @test fit.convergence.status === :converged
    @test all(_fepk1_close.(fit.β, r.value))
    @test _fepk1_close(fit.loglik, r.loglik)
    @test all(_fepk1_close.(abs.(vec(fit.Λ)), _fepk1_num("binridge_abs_loading.txt")))
    se = _fepk1_binomial_se(Y, fit, zeros(3, size(Y, 2), 0),
        t -> _fepk1_normal(1.0, 0.45, t[2]) + 0.5 * lambda * sum(abs2, t[4:6]))
    @test all(_fepk1_close.(se, r.se))
end

@testset "R fixture binomial species slopes fixed_effect_priors" begin
    Y = _fepk1_mat("binsp_Y.csv")
    x = _fepk1_num("binsp_x.txt")
    r = _fepk1_r("binsp")
    n = length(x)
    X = zeros(3, n, 3)
    for t in 1:3, s in 1:n
        X[t, s, t] = x[s]
    end
    slopes = ["traita:x", "traitb:x", "traitc:x"]
    table = GLLVModels._fixed_effect_priors_as_gaussian_table(
        (coefficient=["traitb", "traita:x"], mean=[1.0, 0.0], sd=[0.5, 0.35]),
        _FEPK1_NAMES, 3)
    @test table.coef == ["traitb::(Intercept)", "traita:x"]
    fit = fit_gllvm_cov(Y; family=Binomial(), X=X, K=0, link=LogitLink(),
        coefficient_names=slopes, response_names=_FEPK1_NAMES, priors=table, g_tol=1e-8)
    @test r.name == vcat(_FEPK1_NAMES, slopes)
    @test fit.convergence.status === :converged
    @test all(_fepk1_close.(vcat(fit.β, fit.γ), r.value))
    @test _fepk1_close(fit.loglik, r.loglik)
    se = _fepk1_binomial_se(Y, fit, X,
        t -> _fepk1_normal(1.0, 0.5, t[2]) + _fepk1_normal(0.0, 0.35, t[4]))
    @test all(_fepk1_close.(se, r.se))
end

function _fepk1_gaussian_pin(prefix, fit, nbeta)
    r = _fepk1_r(prefix)
    @test fit.converged
    @test all(_fepk1_close.(coef(fit), r.value))
    @test _fepk1_close(fit.loglik, r.loglik)
    @test _fepk1_close(fit.sigma_eps, only(_fepk1_num(prefix * "_sigma.txt")))
    @test all(_fepk1_close.(sqrt.(diag(only(fit.trait_covariances))),
        _fepk1_num(prefix * "_abs_loading.txt")))
    se = sqrt.(diag(inv(Symmetric(fit.hessian))))[1:nbeta]
    @test all(_fepk1_close.(se, r.se))
    return r
end

_fepk1_site_source(n) = [SourceCovariance(Matrix(1.0I, n, n), Matrix(1.0I, n, n);
    name=:site, mode=:latent, rank=1)]

@testset "R fixture Gaussian K=1 fixed_effect_priors" begin
    # gllvmTMB latent(0 + trait | site, d = 1, unique = FALSE) is
    # Var(vec Y) = I ⊗ λλᵀ + σ²I, the rank-one site source below.
    Y = _fepk1_mat("gk1_Y.csv")
    fit = fit_gaussian_sources(Y; sources=_fepk1_site_source(size(Y, 2)),
        coefficient_names=_FEPK1_NAMES, g_tol=1e-9,
        priors=(prior=["normal(1.0, 0.35)"], class=["fixef"], coef=["traitb"]))
    r = _fepk1_gaussian_pin("gk1", fit, 3)
    @test r.name == _FEPK1_NAMES
end

@testset "R fixture Gaussian K=1 species slopes fixed_effect_priors" begin
    Y = _fepk1_mat("gsp_Y.csv")
    x = _fepk1_num("gsp_x.txt")
    n = length(x)
    names = vcat(_FEPK1_NAMES, ["traita:x", "traitb:x", "traitc:x"])
    X = zeros(3n, 6)
    for s in 1:n, t in 1:3
        X[t + 3(s - 1), t] = 1.0
        X[t + 3(s - 1), 3 + t] = x[s]
    end
    fit = fit_gaussian_sources(Y; sources=_fepk1_site_source(n), X=X,
        coefficient_names=names, g_tol=1e-9,
        priors=(prior=["normal(0.0, 0.3)", "normal(1.0, 0.25)"],
            class=["fixef", "fixef"], coef=["traitb", "traitb:x"]))
    r = _fepk1_gaussian_pin("gsp", fit, 6)
    @test r.name == names
end

@testset "R fixture fixed_effect_priors REML and variational refusals" begin
    refusal = _fepk1_csv("refusal.csv")
    @test refusal["case"] == ["gaussian_reml", "binomial_va"]
    @test all(==("gllvmTMB_fixed_prior_unsupported"), refusal["outcome"])
    Y = _fepk1_mat("gk1_Y.csv")
    spec = (coefficient=["traitb"], mean=[0.0], sd=[1.0])
    @test_throws ArgumentError gllvmTMBcontrol(fixed_effect_priors=spec, REML=true)
    @test_throws ArgumentError gllvmTMBcontrol(fixed_effect_priors=spec, integration="va")
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0,
        response_names=_FEPK1_NAMES, fixed_effect_priors=spec, REML=true)
end
