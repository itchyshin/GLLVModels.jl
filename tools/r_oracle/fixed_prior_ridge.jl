using GLLVModels, DelimitedFiles, Distributions, Test
const GL = GLLVModels

out = only(ARGS)
fixture(name) = readdlm(joinpath(out, "pin", name * ".tsv"), '\t', Any; header=true)
data, _ = fixture("data")
units = Int.(data[:, 1])
x = Float64.(data[:, 2])
responses = ["a", "b", "c"]
intercepts = ["responsea", "responseb", "responsec"]
response_index = Dict(label=>index for (index,label) in enumerate(responses))
X = reshape(repeat(x; inner=3), 3, length(x), 1)
table_control(rows) = gllvmTMBcontrol(fixed_effect_priors=rows, rule=:gllvmtmb)
ridge_constant = log(.65) + .5*log(2π)

@testset "R ridge, normalized priors, and disabled rows" begin
    for family_name in ("gaussian", "binomial")
        gaussian_model = family_name == "gaussian"
        Y = gaussian_model ? permutedims(Float64.(data[:, 3:5])) : permutedims(Int.(data[:, 6:8]))
        observations = (; unit=repeat(units; inner=3), response=repeat(responses, length(units)),
            value=vec(Y), x=repeat(x; inner=3))
        form = gaussian_model ? @formula(value ~ 1) : @formula(value ~ 1 + x)
        family = gaussian_model ? Normal() : Binomial()
        function fit_model(rows=nothing; keep_data=false)
            settings = rows === nothing ? (;) : (; control=table_control(rows), response_names=intercepts)
            return gllvm(form, observations; response=:response, unit=:unit, family, K=0,
                         g_tol=1e-8, keep_data, settings...)
        end
        targets = gaussian_model ? intercepts[[2, 1, 3]] : ["x"; intercepts]
        table = (; coefficient=targets,
            mean=gaussian_model ? [0., -.3, .15] : [0., -.3, .15, 0.],
            sd=gaussian_model ? [.65, 1.2, .8] : [.65, 1.2, .8, Inf],
            distribution=gaussian_model ? ["ridge", "normal", "student_t"] : ["ridge", "normal", "student_t", "normal"],
            df=gaussian_model ? [missing, missing, 5.] : [missing, missing, 5., missing])
        normal_table = merge(table, (; distribution=["normal"; table.distribution[2:end]]))
        fit = fit_model(table)
        normal = fit_model(normal_table)
        estimate(fit) = gaussian_model ? coef(fit) : vcat(fit.β, fit.γ)
        metadata(fit) = gaussian_model ? fit.pars.prior_metadata : fit.prior_metadata
        objective(fit) = gaussian_model ? -metadata(fit).objective : metadata(fit).total_objective
        expected, _ = fixture("$family_name-coef")
        terms = gaussian_model ? intercepts : [intercepts; "x"]
        @test expected[:, 1] == terms
        @test fit.convergence.status === :converged
        @test normal.convergence.status === :converged
        @test maximum(abs, estimate(fit) - Float64.(expected[:, 2])) < 2e-5
        @test maximum(abs, estimate(fit) - estimate(normal)) < 2e-6
        truth = gaussian_model ? [-.45, .25, -.15] : [-.45, .25, -.15, .75]
        @test maximum(abs, estimate(fit) - truth) < .4

        stats, _ = fixture("$family_name-objective")
        @test loglikelihood(fit) ≈ Float64(stats[1, 1]) atol=2e-5 rtol=0
        @test metadata(fit).fixed_effect_penalty ≈ Float64(stats[1, 2]) atol=2e-5 rtol=0
        @test objective(fit) ≈ Float64(stats[1, 3]) atol=2e-7 rtol=0
        @test objective(normal) - objective(fit) ≈ Float64(stats[1, 4]) atol=1e-9 rtol=0
        @test objective(normal) - objective(fit) ≈ ridge_constant atol=1e-9 rtol=0
        active = gaussian_model ? [2, 1, 3] : [4, 1, 2]
        r_values = Float64.(expected[active, 2])
        same_point_penalty = (r_values[1]/.65)^2/2 - logpdf(Normal(-.3, 1.2), r_values[2]) -
            logpdf(Distributions.LocationScale(.15, .8, TDist(5)), r_values[3])
        @test same_point_penalty ≈ Float64(stats[1, 2]) atol=1e-12 rtol=0
        selected = gaussian_model ? [row.target for row in metadata(fit).resolved_targets] :
                                    [row.coef for row in metadata(fit).resolved_targets]
        native = gaussian_model ? string.(targets, "::(Intercept)") :
                                   ["x"; string.(intercepts[1:2], "::(Intercept)")]
        @test selected == native
        if gaussian_model
            @test [row.kind for row in metadata(fit).resolved_targets] == [:ridge, :normal, :student_t]
            retained = fit_model(table; keep_data=true)
            replay = GL.update(retained)
            @test estimate(replay) == estimate(fit)
            @test objective(replay) == objective(fit)
            @test first(metadata(replay).resolved_targets).kind === :ridge
            wald = GL.standard_errors(retained)
            @test wald.pd_hessian
            @test wald.se ≈ GL._gaussian_prior_standard_errors(normal, Y).se atol=2e-6 rtol=0
        else
            @test first(metadata(fit).input_table.prior) == "ridge($(inv(.65^2)))"
        end

        yhat = gaussian_model ? predict(fit, Y; X=GL._trait_intercept_design(size(Y)...)) : predict(fit, Y, X)
        pred, _ = fixture("$family_name-predict")
        @test length(Set((row[1], row[2]) for row in eachrow(pred))) == length(Y)
        @test maximum(abs(yhat[response_index[String(row[2])], Int(row[1])] - Float64(row[3]))
                      for row in eachrow(pred)) < 2e-5

        baseline = fit_model()
        disabled = (; coefficient=[targets[1]], mean=[0.], sd=[Inf])
        empty = (; coefficient=String[], mean=Float64[], sd=Float64[])
        no_prior, _ = fixture("$family_name-disabled")
        for rows in (disabled, empty)
            inactive = @test_logs fit_model(rows)
            @test estimate(inactive) == estimate(baseline)
            @test GL.aic(inactive) == GL.aic(baseline)
            @test loglikelihood(inactive) ≈ Float64(no_prior[1, 1]) atol=2e-5 rtol=0
            @test GL.aic(inactive) ≈ Float64(no_prior[1, 2]) atol=4e-5 rtol=0
        end

        @test_throws r"absent from the fitted design" fit_model(merge(disabled,(; coefficient=["unknown coefficient"])))
        @test_throws ArgumentError fit_model(merge(disabled,(; mean=[false])))
        @test_throws ArgumentError fit_model(merge(disabled,(; sd=[true])))
        @test_throws ArgumentError fit_model(merge(disabled,(; distribution=["student_t"], df=[true])))
        @test_throws ArgumentError fit_model(merge(disabled,(; distribution=["Normal"], df=[missing])))
        @test_throws ArgumentError fit_model(merge(disabled,(; distribution=["ridge"], mean=[1.], df=[missing])))
        @test_throws r"ridge rows are not fitted" gllvm(form, observations;
            response=:response, unit=:unit, family, K=0, response_names=intercepts,
            control=gllvmTMBcontrol(fixed_effect_priors=table))
    end
end

@testset "Literal prior names" begin
    Y = permutedims(Int.(data[:, 6:8]))
    prior = (; coefficient=["all"], mean=[0.], sd=[.65], distribution=["ridge"], df=[missing])
    fit = gllvm(@formula(value ~ 1 + all), Y, (; all=x); family=Binomial(), K=0,
                response_names=intercepts, control=table_control(prior), g_tol=1e-8)
    @test only(fit.prior_metadata.resolved_targets).coef == "all"
    @test only(fit.prior_metadata.resolved_targets).parameter_role === :covariate
    @test fit.prior_metadata.fixed_effect_penalty ≈ (only(fit.γ)/.65)^2/2 atol=1e-12 rtol=0
    expected, _ = fixture("literal-coef")
    @test expected[:, 1] == [intercepts; "all"]
    @test maximum(abs, vcat(fit.β, fit.γ) - Float64.(expected[:, 2])) < 2e-5
    @test fit.prior_metadata.fixed_effect_penalty ≈ Float64(expected[1, 3]) atol=2e-5 rtol=0

    disabled = (; coefficient=["responsea"], mean=[0.], sd=[Inf])
    @test_throws r"distinct and nonempty" gllvm(@formula(value ~ 1), Y, (;);
        family=Binomial(), K=0, response_names=["responsea","responsea","responsec"], control=table_control(disabled))
    @test_throws r"both a response intercept and a covariate" gllvm(
        @formula(value ~ 1 + responsea), Y, (; responsea=x);
        family=Binomial(), K=0, response_names=intercepts, control=table_control(disabled))
end

@testset "Quadratic fixed-effect kernel" begin
    value, sd = .7, .65
    ridge = (; kind=:ridge, precision=inv(sd^2))
    normal = (; kind=:normal, location=0., scale=sd, df=nothing)
    @test GL._gllv_cov_prior_nll(ridge, value) ≈ .5*(value/sd)^2 atol=1e-14
    @test GL._gllv_cov_prior_nll(normal, value) - GL._gllv_cov_prior_nll(ridge, value) ≈ ridge_constant atol=1e-14
end
