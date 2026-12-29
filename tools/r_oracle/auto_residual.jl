using GLLVModels, Distributions, Test

root = only(ARGS)
function read_fixture(name)
    lines = readlines(joinpath(root, name * ".tsv"))
    columns = Symbol.(split(first(lines), '\t'))
    rows = permutedims(reduce(hcat, split.(lines[2:end], '\t')))
    return NamedTuple{Tuple(columns)}(Tuple(String.(col) for col in eachcol(rows)))
end

expected = read_fixture("verdicts")
verdict = Dict(zip(expected.case, expected.status))

function check_quiet(fit, case)
    observed = @test_logs check_auto_residual(fit; rule=:gllvmtmb)
    @test keys(observed) == (:status, :messages)
    @test observed.status == verdict[case]
    @test observed.messages isa Vector{String} && isempty(observed.messages)
end

@testset "Pinned automatic link-residual diagnostic" begin
    raw = read_fixture("ordinal")
    ordinal_data = (; unit=parse.(Int, raw.unit), response=raw.response,
                    value=parse.(Int, raw.value))
    for (case, family) in (("probit", ordinal_probit()), ("logit", ordinal_logit()))
        fit = gllvm(@formula(value ~ 1), ordinal_data; K=1, family,
                    response=:response, unit=:unit)
        @test fit.converged
        check_quiet(fit, case)
        native = check_auto_residual(fit)
        @test keys(native) == (:coherent, :mixed_family, :ordinal_probit, :messages)
        @test native.coherent == (case == "logit")
        @test !native.mixed_family
        @test native.ordinal_probit == (case == "probit")
        @test isempty(native.messages) == (case == "logit")
        @test check_auto_residual(fit; rule=:native) == native
    end

    between = read_fixture("between-responses")
    values = reshape(parse.(Float64, between.value), 3, :)
    fit = fit_mixed_gllvm(values; families=[Normal(), Poisson(), Binomial()], K=1)
    @test fit.converged
    check_quiet(fit, "between")
    @test check_auto_residual(fit).coherent

    for (fixture, detection) in (("within-responses", true), ("all-count-sources", false))
        raw_source = read_fixture(fixture)
        data = (; raw_source.unit, raw_source.response, raw_source.isdm_source,
                source=raw_source.isdm_source, value=parse.(Float64, raw_source.value),
                env=parse.(Float64, raw_source.env), log_support=parse.(Float64, raw_source.log_support))
        survey = detection ? (Binomial(), CLogLogLink()) : Poisson()
        family = isdm_sources(gbif=Poisson(), literature=Poisson(), survey=survey)
        formula = :(value ~ 0 + response + response & env + response & source +
                    offset(log_support) + latent(0 + response | unit, d=1, unique=false))
        integrated = fit_isdm_gllvm(formula, data; family, trait=:response, unit=:unit)
        @test integrated.converged
        @test nobs(integrated) == length(raw_source.value)
        @test check_auto_residual(integrated).coherent
        if detection
            @test verdict["within"] == "refused"
            err = try
                check_auto_residual(integrated; rule=:gllvmtmb)
            catch error
                error
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            for fragment in ("Within-response family mixing", "`sp1`", "`sp2`",
                             "poisson, binomial", "link_residual = \"none\"")
                @test occursin(fragment, msg)
            end
        else
            check_quiet(integrated, "count")
        end
    end
    @test verdict["nonfit"] == "refused"
    @test_throws ArgumentError check_auto_residual(nothing; rule=:gllvmtmb)
    @test_throws ArgumentError check_auto_residual(fit; rule=:bad_rule)
end
