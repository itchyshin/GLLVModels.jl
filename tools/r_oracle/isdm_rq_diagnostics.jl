using GLLVModels, Distributions, Test, Random, Logging

root, fixture, out = ARGS
function read_tsv(file)
    lines = readlines(joinpath(root, file * ".tsv"))
    names = Symbol.(split(first(lines), '\t'))
    values = permutedims(reduce(hcat, split.(lines[2:end], '\t')))
    return NamedTuple{Tuple(names)}(Tuple(String.(col) for col in eachcol(values)))
end

function read_input(file)
    lines = readlines(file)
    names = Symbol.(split(first(lines), ','))
    values = permutedims(reduce(hcat, split.(lines[2:end], ',')))
    return NamedTuple{Tuple(names)}(Tuple(String.(col) for col in eachcol(values)))
end

maxgap(a, b) = maximum(abs, a .- parse.(Float64, b))

function check_report(report, reference)
    got = diagnostic_table(report)
    @test got.var".row" == parse.(Int, reference.var".row")
    @test got.trait == reference.trait
    @test got.trait_id == parse.(Int, reference.trait_id)
    @test got.family_id == parse.(Int, reference.family_id)
    @test got.family == reference.family
    @test got.link_id == parse.(Int, reference.link_id)
    @test got.observed == parse.(Float64, reference.observed)
    @test got.status == reference.status
    @test got.scale == reference.scale
    @test got.method == reference.method
    @test got.seed == parse.(Int, reference.seed)
    gaps = (; lower=maxgap(got.cdf_lower, reference.cdf_lower),
              upper=maxgap(got.cdf_upper, reference.cdf_upper),
              u=maxgap(got.u, reference.u), residual=maxgap(got.residual, reference.residual))
    @test all(gap -> gap <= 1e-4, gaps)
    return got, gaps
end

@testset "Integrated-source exact CDF residuals and drawn Q–Q panels" begin
    raw = read_input(fixture)
    value = parse.(Float64, raw.value)
    data = (; raw.unit, raw.response, raw.isdm_source, value, env=parse.(Float64, raw.env),
             obs=parse.(Float64, raw.obs), log_support=parse.(Float64, raw.log_support))
    family = isdm_sources(
        literature=isdm_source(Poisson(); observation=:(~ 1 + obs)),
        survey=(Binomial(), CLogLogLink()),
        gbif=isdm_source(Poisson(); observation=:(~ 1 + obs)),
    )
    formula = :(value ~ 0 + response + response & env + offset(log_support) +
                latent(0 + response | unit, d=1, unique=false))
    seed = 1924
    for case in ("complete", "drop")
        @testset "$case" begin
            fit = if case == "complete"
                gllvm(formula, data; family)
            else
                measured = Vector{Union{Missing,Float64}}(value)
                measured[[3,78,142]] .= missing
                @test_logs (:warn, r"dropped 3 row") min_level=Logging.Warn gllvm(
                    formula, merge(data, (; value=measured)); family)
            end
            @test fit.converged
            reference = read_tsv(case * "-uniform")
            Random.seed!(731)
            expected_random = rand()
            Random.seed!(731)
            uniform, uniform_gaps = check_report(residuals(fit; scale="uniform", seed), reference)
            @test rand() == expected_random
            @test nobs(fit) == length(uniform.residual)

            normal, normal_gaps = check_report(residuals(fit; seed), read_tsv(case * "-normal"))
            selected_ref = read_tsv(case * "-selected")
            selected, selected_gaps = check_report(
                residuals(fit; response=:sp2, scale=:uniform, seed), selected_ref)
            @test diagnostic_table(residuals(fit; trait=["absent", "sp2"],
                scale=:uniform, seed)) == selected
            @test selected.var".row" == findall(==("sp2"), uniform.trait)
            @test maximum(abs, selected.u .- uniform.u[selected.var".row"]) > 0.01
            @test diagnostic_table(residuals(fit; seed, condition_on_RE=false, nsim=5)) == normal
            @test_throws ArgumentError residuals(fit; seed, response="absent")
            @test_throws ArgumentError residuals(fit; seed, response=String[])
            @test_throws ArgumentError residuals(fit; seed, type=:pearson)
            @test_throws ArgumentError residuals(fit; seed, type=:simulation_rank, nsim=1)
            @test_throws ArgumentError residuals(fit; seed=Inf)
            @test_throws ArgumentError residuals(fit; seed, response=:sp1, trait=:sp2)
            @test_throws ArgumentError residuals(fit; seed, scale=:response)
            status = diagnostic_table(residuals(fit; seed); table=:row_status)
            @test status.status == ["ok"] && status.n == [nobs(fit)]
            retained = parse.(Int, reference.input_row)
            @test predict(fit).unit == data.unit[retained]
            @test predict(fit).isdm_source == data.isdm_source[retained]

            println(case, " maximum normalized gap ", maximum(values(normal_gaps)),
                    ", CDF gaps ", uniform_gaps, ", selected gaps ", selected_gaps)
            if case == "drop"
                plot = predictive_check(fit; seed)
                @test diagnostic_table(plot) == normal
                @test length(plot.panels) == 4
                expected = read_tsv("plot-points")
                for panel in plot.panels
                    label, family_name = split(panel.label, " · ")
                    keep = (expected.trait .== label) .& (expected.family .== family_name)
                    @test count(keep) == length(panel.sample)
                    @test maxgap(panel.theoretical, expected.theoretical[keep]) <= 1e-12
                    @test maxgap(panel.sample, expected.sample[keep]) <= 1e-4
                end
                selected_plot = predictive_check(fit; response="sp2", seed, ndraws=5)
                @test length(selected_plot.panels) == 2
                @test all(startswith("sp2"), getproperty.(selected_plot.panels, :label))
                @test_throws ArgumentError predictive_check(fit; type=:rootogram)
                svg = repr(MIME"image/svg+xml"(), plot)
                @test occursin("Integrated-source residual Q–Q", svg)
                @test occursin("viewBox=\"0 0 520 530\"", svg)
                @test length(collect(eachmatch(r"<circle ", svg))) == nobs(fit)
                @test all(label -> occursin(label, svg), getproperty.(plot.panels, :label))
                write(joinpath(out, "rq-julia.svg"), svg)
            end
        end
    end

    @test GLLVModels._isdm_rq_bounds(0.0, Inf, 2, 0, 1) == (0.0, 0.0, "ok")
    @test GLLVModels._isdm_rq_bounds(-1.0, 0.0, 2, 0, 1)[3] == "invalid_observed"
    @test GLLVModels._isdm_rq_bounds(0.0, NaN, 1, 2, 1)[3] == "nonfinite_residual"
    stream = GLLVModels._RUniformStream(seed)
    @test GLLVModels._diagnostic_interval_draw(0.0, 0.0, stream) == eps(Float64)
    @test GLLVModels._r_uniform!(stream) == only(GLLVModels._coefficient_r_uniforms(seed, 1))
end
