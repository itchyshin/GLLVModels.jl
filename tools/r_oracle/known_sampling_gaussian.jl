using DelimitedFiles, GLLVModels, Test, LinearAlgebra, Distributions

2 <= length(ARGS) <= 3 || error("Usage: known_sampling_gaussian.jl PIN NAMING_CANDIDATE [poisson]")
pin, candidate = ARGS[1:2]
family = if length(ARGS) == 2 || ARGS[3] == "gaussian"
    Normal()
elseif ARGS[3] == "poisson"
    Poisson()
else
    error("Choose gaussian or poisson.")
end
fit_model(formula, data; kwargs...) = gllvm(formula, data; family, kwargs...)
function read_table(path, key)
    data, header = readdlm(joinpath(path, "$key.tsv"), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(data)))
end

input = read_table(pin, "input")
rows = (unit=String.(input.unit), response=String.(input.response),
        value=Float64.(input.value), x=Float64.(input.x), sampling_var=Float64.(input.sampling_var))
V = readdlm(joinpath(pin, "covariance.tsv"), '\t', Float64)
long_indices = reverse(eachindex(rows.unit))
long = map(col -> col[long_indices], rows)
y = Float64.(rows.value)
units = reverse(unique(rows.unit))
labels = ["a","b","c"]
positions = Dict(pair => i for (i, pair) in enumerate(zip(rows.unit, rows.response)))
wide_indices = [positions[(unit,label)] for unit in units for label in labels]
wide = (unit=units, a=y[wide_indices[1:3:end]], b=y[wide_indices[2:3:end]], c=y[wide_indices[3:3:end]])
wide_na = merge(wide, (; b=Union{Missing,Float64}[i == 2 ? missing : value for (i,value) in enumerate(wide.b)]))
long_na = merge(long, (; value=Union{Missing,Float64}[i == 4 ? missing : value for (i,value) in enumerate(long.value)]))
long_keep = long_indices[eachindex(long_indices) .!= 4]
wide_keep = wide_indices[eachindex(wide_indices) .!= 5]
lf = :(value ~ 0 + response + meta_V(V))
wf = :(responses(a,b,c) ~ 1 + meta_V(V=V))
controls = (; integration=:laplace, estimator="ml", REML=false)

function compare(fit, key)
    fields = (; loglik=loglikelihood(fit), nobs=nobs(fit), dof=dof(fit),
              aic=aic(fit), bic=bic(fit))
    maxgap = 0.0
    for path in (pin,candidate)
        r = read_table(path,"$key-fit")
        for (name, value) in pairs(fields)
            @test value ≈ only(r[name]) atol=2e-6 rtol=0
        end
        reference = read_table(path,"$key-coef")
        names = replace.(String.(reference.name), r"^trait" => "response")
        @test GLLVModels.coefnames(fit) == names
        @test collect(coef(fit)) ≈ Float64.(reference.estimate) atol=2e-6 rtol=0
        @test collect(stderror(fit)) ≈ Float64.(reference.se) atol=2e-6 rtol=0
        @test Matrix(vcov(fit)) ≈ readdlm(joinpath(path,"$key-vcov.tsv"),Float64) atol=2e-6 rtol=0
        @test GLLVModels.modelmatrix(fit) == readdlm(joinpath(path,"$key-design.tsv"),Float64)
        pred = read_table(path,"$key-predicted")
        table = predict(fit; type=:response, format=:table)
        @test table.unit == pred.unit
        @test table.response == pred.response
        @test table.est ≈ Float64.(pred.conditional) atol=3e-6 rtol=0
        @test predict(fit; type=:response, re_form=:zero) ≈ Float64.(pred.fixed) atol=3e-6 rtol=0
        @test fitted(fit) == table.est
        @test predict(fit; type=:link) ≈ Float64.(pred.link) atol=3e-6 rtol=0
        @test fitted(fit; type="link") == predict(fit; type=:link) == predict(fit)
        @test predict(fit; type=:link, re_form=:zero) ≈ Float64.(pred.fixed_link) atol=3e-6 rtol=0
        fresh = read_table(path,"$key-fresh")
        newdata = (unit=String.(fresh.unit), response=String.(fresh.response), x=Float64.(fresh.x))
        fitted_table = predict(fit; newdata, type=:response, re_form=:zero, format=:table)
        @test fitted_table.unit == newdata.unit
        @test fitted_table.response == newdata.response
        @test fitted_table.est ≈ Float64.(fresh.est) atol=3e-6 rtol=0
        @test predict(fit; newdata, type=:link, re_form=:zero) ≈ Float64.(fresh.link) atol=3e-6 rtol=0
        fallback = @test_logs (:warn, r"equalto") predict(fit, newdata; type=:response)
        @test fallback == fitted_table.est
        maxgap = max(maxgap, maximum(abs, table.est - Float64.(pred.conditional)))
    end
    println(key, " maximum conditional prediction gap ", maxgap)
end

@testset "Known sampling covariance $(nameof(typeof(family))) formulas" begin
    a = fit_model(lf, long; known_V=V[long_indices,long_indices], controls...)
    b = fit_model(wf, wide; known_V=V[wide_indices,wide_indices])
    compare(a, "long")
    compare(b, "wide")
    @test loglikelihood(a) ≈ loglikelihood(b) atol=1e-10 rtol=0
    @test collect(coef(a)) ≈ collect(coef(b)) atol=1e-8 rtol=0
    compare(fit_model(:(value ~ 0 + response + x + meta_V(V; type="exact")), long;
          known_V=V[long_indices,long_indices]), "long-x")
    compare(fit_model(lf, long_na; known_V=V[long_keep,long_keep]), "long-missing")
    compare(fit_model(wf, wide_na; known_V=V[wide_keep,wide_keep]), "wide-missing")
    legacy = @test_logs (:warn,r"legacy spelling") fit_model(
        :(value ~ 0 + response + meta_known_V(V)), long; known_V=V[long_indices,long_indices])
    compare(legacy, "legacy")
    meta_fit = @test_logs (:warn,r"Use meta_V") fit_model(
        :(value ~ 0 + response + meta(value, sampling_var=sampling_var)), long;
        known_V=V[long_indices,long_indices])
    compare(meta_fit, "meta")
    @test meta(1, .05) === nothing
    @test_throws ArgumentError predict(a; newdata=(unit=["s1"], response=["unseen"]))
    @test_throws ArgumentError predict(a; newdata=(unit=["s1"],))
    @test_throws ArgumentError fit_model(lf, long)
    @test_throws ArgumentError fit_model(lf, long_na; known_V=V[long_indices,long_indices])
    @test_throws ArgumentError fit_model(wf, wide_na; known_V=V[wide_indices,wide_indices])
    @test_throws ArgumentError fit_model(lf, long; known_V=V, REML=true)
    @test_throws ArgumentError fit_model(lf, long; known_V=V, weights=ones(length(long.unit)))
    @test_throws ArgumentError fit_model(lf, long; known_V=V,
        missing=miss_control(response="include"))
    @test_throws ArgumentError fit_model(:(value ~ 0 + response + meta_V(V; type="proportional")),
                                    long; known_V=V)
    wrong_order = fit_model(wf, wide; known_V=V[long_indices,long_indices])
    @test abs(loglikelihood(wrong_order) - loglikelihood(b)) > .01
end
