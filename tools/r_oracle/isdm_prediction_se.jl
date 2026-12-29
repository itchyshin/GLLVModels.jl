using GLLVModels, Distributions, Test, Logging

@assert hasfield(IsdmFit, :fixed_vcov)
if haskey(ENV, "EXPECTED_ISDM_SOURCE")
    @assert startswith(realpath(pathof(GLLVModels)), realpath(ENV["EXPECTED_ISDM_SOURCE"]))
end

root, fixture = ARGS[1:2]
draft_overlay = "--draft-overlay" in ARGS
function read_tsv(path)
    lines = readlines(path)
    names = Symbol.(split(first(lines), '\t'))
    values = permutedims(reduce(hcat, split.(lines[2:end], '\t')))
    return NamedTuple{Tuple(names)}(Tuple(String.(col) for col in eachcol(values)))
end

raw = read_tsv(fixture)
data = (; raw.unit, raw.response, raw.isdm_source,
        value=parse.(Float64, raw.value), obs=parse.(Float64, raw.obs),
        env=parse.(Float64, raw.env), log_support=parse.(Float64, raw.log_support))
family = isdm_sources(
    literature=isdm_source(Poisson(); observation=:(~ 1 + obs)),
    survey=(Binomial(), CLogLogLink()),
    gbif=isdm_source(Poisson(); observation=:(~ 1 + obs)),
)
f0 = :(value ~ 0 + response + response & env + offset(log_support))
f1 = :(value ~ 0 + response + response & env + offset(log_support) +
              latent(0 + response | unit, d=1, unique=false))
difference(actual, expected) = maximum(abs, actual .- parse.(Float64, expected))

@testset "Integrated-source training prediction uncertainty" begin
    grouped_fit = Ref{Union{Nothing,IsdmFit}}(nothing)
    for (case, formula) in (("rank-one", f1), ("rank-zero", f0), ("drop", f1))
        @testset "$case" begin
            rows = read_tsv(joinpath(root, case * "-predictions.tsv"))
            retained = parse.(Int, rows.row)
            if case == "drop"
                value = Vector{Union{Missing,Float64}}(data.value)
                value[setdiff(eachindex(value), retained)] .= missing
                fit = @test_logs (:warn, r"dropped 3 row") min_level=Logging.Warn gllvm(
                    formula, merge(data, (; value)); family, se=true,
                    response=:response, unit=:unit)
            else
                fit = gllvm(formula, data; family, se=true, response=:response, unit=:unit)
            end
            @test fit.converged && all(fit.cell_converged)
            @test nobs(fit) == length(retained)
            @test size(fit.Λ, 2) == (case == "rank-zero" ? 0 : 1)

            ref = read_tsv(joinpath(root, case * "-fixed-covariance.tsv"))
            ref_names = String.(collect(keys(ref)))
            @test Set(ref_names) == Set(fit.b_names)
            order = [findfirst(==(name), ref_names)::Int for name in fit.b_names]
            r_covariance = hcat((parse.(Float64, column) for column in values(ref))...)
            covariance = vcov(fit)
            @test size(covariance) == size(r_covariance)
            @test covariance == covariance'
            covariance_gap = maximum(abs, covariance .- r_covariance[order, order])
            @test covariance_gap <= 1e-4
            corr_ref = read_tsv(joinpath(root, case * "-fixed-correlation.tsv"))
            @test keys(corr_ref) == keys(ref)
            r_correlation = hcat((parse.(Float64, column) for column in values(corr_ref))...)
            correlation_gap = maximum(abs, vcov(fit; corr=true) .- r_correlation[order, order])
            @test correlation_gap <= 1e-4
            covariance[1, 1] = NaN
            @test isfinite(vcov(fit)[1, 1])

            link = predict(fit; se_fit=true)
            fixed = predict(fit; re_form=:zero, se_fit=true)
            response = predict(fit; type=:response, se_fit=true)
            fixed_response = predict(fit; type=:response, re_form=:zero, se_fit=true)
            @test keys(link) == (:unit, :response, :isdm_source, :est, :se_fit)
            @test keys(predict(fit)) == (:unit, :response, :isdm_source, :est)
            @test link.unit == rows.unit && link.unit == data.unit[retained]
            @test link.response == rows.label && link.response == data.response[retained]
            @test link.isdm_source == rows.source && link.isdm_source == data.isdm_source[retained]
            @test link.est == predict(fit).est
            @test link.se_fit == fixed.se_fit
            @test fitted(fit; se_fit=true) == response
            @test difference(link.est, rows.link) <= 1e-4
            @test difference(fixed.est, rows.fixed_link) <= 1e-4
            gaps = (link=difference(link.se_fit, rows.se_link),
                    response=difference(response.se_fit, rows.se_response),
                    fixed_response=difference(fixed_response.se_fit, rows.se_fixed_response))
            @test all(gap -> gap <= 1e-4, gaps)
            if case == "rank-one"
                @test maximum(abs, fixed.est .- link.est) > 0.05
                @test maximum(abs, fixed_response.se_fit .- response.se_fit) > 0.01
                grouped_fit[] = fit
            end
            if draft_overlay
                @test predict(fit; type="link", re_form="~0", se_fit=true) == fixed
                @test fitted(fit; type="response", se_fit=true) == response
            end
            println(case, " fixed covariance gap ", covariance_gap, ", correlation gap ", correlation_gap, ", prediction SE gaps ", gaps)
        end
    end

    grouped = grouped_fit[]::IsdmFit
    use_fields = fieldnames(IsdmFit)[1:end-1]
    stored = map(name -> getfield(grouped, name), use_fields)
    positional = IsdmFit(stored...)
    point = gllvm(f1, data; family)
    @test point.fixed_vcov === nothing && positional.fixed_vcov === nothing
    @test point.b_fix == grouped.b_fix
    @test point.loglik == grouped.loglik
    @test predict(point) == predict(grouped) == predict(positional)
    @test_throws ArgumentError predict(point; se_fit=true)
    @test_throws ArgumentError predict(positional; se_fit=true)
    @test_throws ArgumentError vcov(point)
    @test_throws ArgumentError predict(grouped; newdata=map(x -> x[1:1], data), se_fit=true)
    @test all(isnan, GLLVModels._isdm_fixed_vcov(_ -> zeros(2), [0.0, 0.0], 1, true))
    @test all(isnan, GLLVModels._isdm_fixed_vcov(_ -> nothing, [0.0, 0.0], 1, true))
    @test all(isnan, GLLVModels._isdm_fixed_vcov(error, [0.0, 0.0], 1, false))
    singular = IsdmFit(stored..., fill(NaN, length(grouped.b_fix), length(grouped.b_fix)))
    unavailable = @test_logs (:warn, r"no positive-definite marginal information") predict(
        singular; se_fit=true, type=:response)
    @test all(ismissing, unavailable.se_fit)
    @test unavailable.est == fitted(grouped).est
end
