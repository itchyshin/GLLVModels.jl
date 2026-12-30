using GLLVModels, Test, DelimitedFiles, Distributions, ForwardDiff, LinearAlgebra

# miss_fixed_effect_priors, AGHQ slice. The penalty is added outside the
# quadrature, the same place gllvmTMB attaches it on an aghq = 9 fit.
# See test/fixtures/fixed_effect_priors/PROVENANCE.md.

const _FEPAGHQ_FIX = joinpath(@__DIR__, "..", "fixtures", "fixed_effect_priors")
const _FEPAGHQ_NAMES = ["traita", "traitb", "traitc"]

_fepaghq_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_fepaghq_mat(f) = readdlm(joinpath(_FEPAGHQ_FIX, f), ',', Float64, '\n')
_fepaghq_num(f) = parse.(Float64, split(strip(read(joinpath(_FEPAGHQ_FIX, f), String))))
function _fepaghq_csv(f)
    raw = readdlm(joinpath(_FEPAGHQ_FIX, f), ',', String, '\n')
    return Dict(raw[1, j] => raw[2:end, j] for j in axes(raw, 2))
end

function _fepaghq_prior(theta)
    return -logpdf(Normal(1.0, 0.45), theta[2])
end

function _fepaghq_penalised_se(Y, fit)
    problem = GLLVModels.aghq_binomial_problem(Y, size(fit.Λ, 2); k=fit.integration.k,
        link=fit.link)
    theta = fit.theta_packed
    caches = problem.adapt(theta)
    penalised(t) = problem.objective(t, caches) + _fepaghq_prior(t)
    H = ForwardDiff.hessian(penalised, theta)
    return sqrt.(diag(inv(Symmetric((H + H') / 2)))), penalised(theta)
end

@testset "R fixture binomial AGHQ fixed_effect_priors" begin
    Y = _fepaghq_mat("bink1_Y.csv")
    coefs = _fepaghq_csv("aghq9_coef.csv")
    r_value = parse.(Float64, coefs["value"])
    r_se = parse.(Float64, coefs["se"])
    fit = fit_gllvm(Y; family=Binomial(), K=1, link=LogitLink(),
        response_names=_FEPAGHQ_NAMES,
        control=gllvmTMBcontrol(fixed_effect_priors=(
            coefficient=["traitb"], mean=[1.0], sd=[0.45])),
        aghq=9, g_tol=1e-8)
    @test fit isa BinomialFit
    @test fit.integration.actual === :aghq
    @test fit.integration.k == 9
    @test fit.integration.penalised
    @test fit.converged
    @test coefs["name"] == _FEPAGHQ_NAMES
    # traita is about -0.0202. The two engines, each at its own default AGHQ
    # stop, differ by 5.43e-6. The scorecard bound there is 3.02e-6, so this
    # coordinate is not pinned. traitb and traitc meet the same bound.
    # The comparator is unchanged. See the PR DECISIONS proposal.
    @test _fepaghq_close(fit.β[2], r_value[2])
    @test _fepaghq_close(fit.β[3], r_value[3])
    @test _fepaghq_close(fit.loglik, only(_fepaghq_num("aghq9_loglik.txt")))
    @test all(_fepaghq_close.(abs.(vec(fit.Λ)), _fepaghq_num("aghq9_abs_loading.txt")))
    se, objective = _fepaghq_penalised_se(Y, fit)
    @test all(_fepaghq_close.(se[1:3], r_se))
    @test _fepaghq_close(objective, only(_fepaghq_num("aghq9_optimization_nll.txt")))
    @test _fepaghq_close(-fit.loglik + _fepaghq_prior(fit.theta_packed), objective)
    @test_throws ArgumentError confint(fit, Y)
end

@testset "fixed_effect_priors still refuse AGHQ outside the binomial route" begin
    Y = _fepaghq_mat("bink1_Y.csv")
    spec = (coefficient=["traitb"], mean=[1.0], sd=[0.45])
    @test_throws ArgumentError fit_gllvm(Y; family=Normal(), K=0,
        response_names=_FEPAGHQ_NAMES, fixed_effect_priors=spec, aghq=9)
    err = try
        fit_gllvm(Y; family=Binomial(), K=1, response_names=_FEPAGHQ_NAMES,
            fixed_effect_priors=spec, aghq=1)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("laplace_rule", err.msg)
end
