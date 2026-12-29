using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
panel, header = readdlm(joinpath(out, "panel.csv"), ',', Any; header = true)
@assert vec(header) == ["response", "unit", "value", "other"]
data = (response = String.(panel[:, 1]), unit = Int.(panel[:, 2]),
        value = Float64.(panel[:, 3]), other = Float64.(panel[:, 4]))
prior = (
    prior = ["normal(0,0.6)", "gamma(0.8,2)"],
    class = ["fixef", "residual_sd"], dpar = ["mu", "sigma"],
    coef = ["a::(Intercept)", "(Intercept)"], scale = ["link", "natural_sd"],
)
options = (; K = 0, response = :response, unit = :unit,
           control = gllvmTMBcontrol(priors = prior))
form = @formula(value ~ 1)
changed = map(reverse, data)
changed = merge(changed, (; value = changed.value .+ 0.13 .* sin.(changed.unit .* 0.76)))
reference, names = readdlm(joinpath(out, "r-replay.csv"), ',', Float64; header = true)
@assert vec(names) == ["a", "b", "sigma", "loglik", "fixed_penalty", "sd_penalty", "nll"]
reference_se = readdlm(joinpath(out, "r-prior-se.csv"), ',', Float64; skipstart = 1)

function replay_summary(fit)
    m = fit.prior_metadata
    return [coef(fit)..., fit.pars.σ_eps, loglikelihood(fit),
            m.fixed_effect_penalty, m.residual_sd_penalty, -m.objective]
end

@testset "Ordinary Gaussian prior-table replay" begin
    fit = gllvm(form, data; options..., keep_data = true)
    legacy = gllvm(form, data; options...)
    @test replay_summary(legacy) == replay_summary(fit)
    @test legacy.convergence.status === fit.convergence.status
    @test_throws ArgumentError update(legacy)
    plain = gllvm(form, data; K = 1, response = :response, unit = :unit, keep_data = true)
    @test_throws ArgumentError update(plain)

    revised = update(fit; data = changed)
    call = update(fit; data = changed, evaluate = false)
    @test call isa Expr && call.head === :call
    @test replay_summary(eval(call)) == replay_summary(revised)
    @test replay_summary(update(fit)) == replay_summary(fit)
    @test modelframe(revised).value == changed.value[sortperm(collect(zip(changed.unit, changed.response)))]
    @test abs(replay_summary(fit)[4] - replay_summary(revised)[4]) > 1e-3

    switched = update(fit; data = changed, formula = @formula(other ~ 1))
    @test terms(switched).lhs.sym === :other
    @test modelframe(switched).other == data.other
    @test_throws ArgumentError update(fit; formula = @formula(value ~ 0))
    for (i, model) in enumerate((fit, revised, switched))
        @test model.converged
        @test [(r.target, r.args) for r in model.prior_metadata.resolved_targets] ==
            [(r.target, r.args) for r in fit.prior_metadata.resolved_targets]
        actual = replay_summary(model)
        @info "Gaussian prior replay against R" i max_gap = maximum(abs.(actual - reference[i, :]))
        @test all(isapprox.(actual, reference[i, :]; atol = 5e-6, rtol = 1e-7))
        se = standard_errors(model)
        @test se.pd_hessian
        @test se.term == ["beta[1]", "beta[2]", "sigma_eps"]
        @test se.estimate == actual[1:3]
        # The fitted R point and Julia point differ slightly. Check the
        # reported curvature at the Julia point against a dense derivative.
        observed = reshape(modelframe(model)[terms(model).lhs.sym], 2, :)
        β = actual[1:2]
        σ = actual[3]
        residual = observed .- β
        n = size(observed, 2)
        cross = 2 .* vec(sum(residual; dims = 2)) ./ σ^2
        H = [n / σ^2 + 1 / 0.6^2    0.0                      cross[1];
             0.0                     n / σ^2                  cross[2];
             cross[1]                cross[2]                 2sum(abs2, residual) / σ^2 + 2.5σ]
        @test se.se ≈ sqrt.(diag(inv(Symmetric(H)))) atol = 1e-12 rtol = 0
        gap = maximum(abs, se.se - reference_se[i, :])
        @info "Gaussian prior SE difference at independently fitted points" i gap
        @test gap < 1e-6
    end

    # The caller can edit its original table and priors after fitting.
    data.value[1] += 50
    prior.prior[1] = "normal(20,0.1)"
    saved = update(fit; evaluate = false)
    saved.args[4].value.value[1] += 50
    @test replay_summary(update(fit)) == replay_summary(fit)
end
