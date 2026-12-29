using GLLVModels, DelimitedFiles, Distributions, Test
import GLLVModels.StatsModels: DummyCoding, EffectsCoding, FormulaTerm, term
const GL = GLLVModels

out = only(ARGS)
fixture(name) = readdlm(joinpath(out, "pin", name * ".tsv"), '\t', Any; header=true)
data, _ = fixture("data")
units = Int.(data[:, 1])
x = Float64.(data[:, 2])
habitat = String.(data[:, 3])
Y = permutedims(Int.(data[:, 4:6]))
observations = (; unit=repeat(units; inner=3), response=repeat(["a", "b", "c"], length(units)),
    value=vec(Y), habitat=repeat(habitat; inner=3), x=repeat(x; inner=3))
contrasts = Dict(:habitat => DummyCoding(base="open"))
form = @formula(value ~ 1 + habitat*x)
r_targets = ["habitatdense canopy", "habitatdense canopy:x", "habitatscrub:x"]
native_targets = ["habitat: dense canopy", "habitat: dense canopy & x", "habitat: scrub & x"]
preview(names) = fixed_effect_priors("logit"; slopes=names, standardized=true,
                                    slope_scale=.85, rule=:gllvmtmb)
control(names; rule=:gllvmtmb) = gllvmTMBcontrol(fixed_effect_priors=preview(names); rule)
function fit_with(prior_control; data=observations, formula=form, contrasts=contrasts)
    return gllvm(formula, data; response=:response, unit=:unit, family=Binomial(), K=0,
                 contrasts, control=prior_control, g_tol=1e-8)
end

@testset "R labels in the ordinary Binomial formula" begin
    fit = fit_with(control(r_targets))
    native = fit_with(control(native_targets; rule=:native))
    @test fit.convergence.status === :converged
    @test native.convergence.status === :converged
    @test vcat(fit.β, fit.γ) == vcat(native.β, native.γ)
    @test fit.prior_metadata.total_objective == native.prior_metadata.total_objective
    @test [target.coef for target in fit.prior_metadata.resolved_targets] == native_targets
    @test fit.prior_metadata.coefficient_names ==
        ["habitat: dense canopy", "habitat: scrub", "x", "habitat: dense canopy & x", "habitat: scrub & x"]
    priors, _ = fixture("prior")
    @test preview(r_targets).coefficient == priors[:, 1]
    @test preview(r_targets).sd ≈ Float64.(priors[:, 3]) atol=1e-12 rtol=0
    fixed, _ = fixture("fixed")
    @test fixed[:, 1] == ["responsea", "responseb", "responsec", "habitatdense canopy",
                          "habitatscrub", "x", "habitatdense canopy:x", "habitatscrub:x"]
    @test maximum(abs, vcat(fit.β, fit.γ) - Float64.(fixed[:, 2])) < 2e-5
    @test maximum(abs, vcat(fit.β, fit.γ) - Float64.(fixed[:, 3])) < .65
    expected, _ = fixture("objective")
    r_nll = -sum(logpdf.(Normal.(preview(r_targets).mean, preview(r_targets).sd), Float64.(fixed[[4, 7, 8], 2])))
    @test r_nll ≈ Float64(expected[1, 2]) atol=1e-12 rtol=0
    @test fit.loglik ≈ Float64(expected[1, 1]) atol=2e-5 rtol=0
    @test fit.prior_metadata.total_objective ≈ Float64(expected[1, 3]) atol=2e-7 rtol=0
    X, _ = GL._build_site_modelmatrix(form.rhs, (; habitat, x); contrasts)
    fitted_prob = predict(fit, Y, reshape(repeat(X; inner=(3, 1)), 3, length(x), size(X, 2)))
    rows, _ = fixture("predict")
    responses = Dict("a"=>1, "b"=>2, "c"=>3)
    @test length(rows[:, 1]) == length(Y) == length(Set((row[1], row[2]) for row in eachrow(rows)))
    @test maximum(abs(fitted_prob[responses[String(row[2])], Int(row[1])] - Float64(row[3]))
                  for row in eachrow(rows)) < 2e-5
end

@testset "Unique targets, native precedence, and exact refusals" begin
    @test_throws ArgumentError fit_with(control(r_targets; rule=:native))
    @test_throws ArgumentError fit_with(control(["habitatunknown"]))
    @test_throws r"absent from the fitted design" fit_with(control(["all"]))
    @test_throws r"absent from the fitted design" fit_with(control([" x "]))
    @test_throws ArgumentError fit_with(control([first(r_targets), first(native_targets)]))
    @test_throws ArgumentError fit_with(control(r_targets);
        contrasts=Dict(:habitat => EffectsCoding(base="open")))
    @test_throws ArgumentError fit_gllvm(Y; family=Binomial(), K=0, control=control(r_targets))
    @test_throws ArgumentError gllvmTMBcontrol(; rule=:gllvmtmb)
    @test_throws ArgumentError gllvmTMBcontrol(; fixed_effect_priors=preview(r_targets), rule=:unknown)
    @test GL.GllvmTMBControl(nothing, nothing).rule === :native

    collision_data = merge(observations, (; habitatdense=repeat(ifelse.(x .> 0, " canopy", "open"); inner=3)))
    collision_formula = @formula(value ~ 1 + habitat + habitatdense)
    both_contrasts = merge(contrasts, Dict(:habitatdense => DummyCoding(base="open")))
    @test_throws r"names more than one fitted column" fit_with(control([first(r_targets)]);
        data=collision_data, formula=collision_formula, contrasts=both_contrasts)

    # This numeric column has exactly the name of the R alias for the factor.
    # The native coefficient must win and leave the factor unpenalized.
    exact = Symbol(first(r_targets))
    exact_data = merge(observations, NamedTuple{(exact,)}((repeat(x.^2; inner=3),)))
    exact_formula = FormulaTerm(form.lhs, (@formula(value ~ 1 + habitat)).rhs + term(exact))
    exact_fit = fit_with(control([first(r_targets)]); data=exact_data, formula=exact_formula)
    @test only(exact_fit.prior_metadata.resolved_targets).coef == first(r_targets)

    duplicated = Symbol(first(native_targets))
    duplicate_data = merge(observations, NamedTuple{(duplicated,)}((repeat(x.^2; inner=3),)))
    duplicate_formula = FormulaTerm(form.lhs, (@formula(value ~ 1 + habitat)).rhs + term(duplicated))
    @test_throws r"duplicated in the fitted Julia design" fit_with(control([String(duplicated)]);
        data=duplicate_data, formula=duplicate_formula)
end
