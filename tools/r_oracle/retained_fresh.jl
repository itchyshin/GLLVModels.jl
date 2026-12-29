using Logging

# Load the fit recipes without running the retained score command.
recipes = read(joinpath(@__DIR__, "retained_getlv.jl"), String)
recipe_end = "root, scalar, poisson, binomial, rank_two = ARGS"
@assert occursin(recipe_end, recipes)
include_string(Main, first(split(recipes, recipe_end; limit = 2)), "retained_fit_recipes.jl")

fresh_root, scalar_root, poisson_root, binomial_root, rank_two_path = ARGS

function fresh_input(path)
    rows, header = read_csv(path)
    columns = map(enumerate(header)) do (j, key)
        if key in (:trait, :response, :row_key, :aux)
            return string.(rows[:, j])
        end
        kind = key === :est ? Float64 : Int
        return [v == "NA" ? missing : kind(v) for v in rows[:, j]]
    end
    return NamedTuple{header}(Tuple(columns))
end

fresh_drop(data, key) = (; (name => v for (name, v) in pairs(data) if name !== key)...)
fresh_replace(data, key, values) = merge(data, NamedTuple{(key,)}((values,)))
fresh_rename(data, key, alias) =
    (; ((name === key ? alias : name) => values for (name, values) in pairs(data))...)

function fresh_inputs(base, key, internal_key)
    response = base[key]
    unknown = Union{Missing,String}[value for value in response]
    unmeasured = copy(unknown)
    unknown[3] = "never-seen-response"
    unmeasured[3] = missing
    both = fresh_replace(base, internal_key, response)
    return (;
        base,
        unknown = fresh_replace(base, key, unknown),
        missing_response = fresh_replace(base, key, unmeasured),
        no_unit = fresh_drop(base, :unit),
        no_response = fresh_drop(base, key),
        both,
        internal_only = key === internal_key ? both : fresh_drop(both, key),
    )
end

function fresh_forms()
    fitted_formula = Expr(:call, :~, Symbol("."))
    return (;
        default = (;),
        conditional = (; re_form = fitted_formula),
        conditional_alias = (; var"re.form" = fitted_formula),
        null = (; re_form = nothing),
        pop = (; re_form = :(~0)),
        pop_alias = (; var"re.form" = :(~0)),
        na = (; re_form = missing),
        numeric_zero = (; re_form = 0),
        unsupported_formula = (; re_form = :(~1)),
        unsupported_string = (; re_form = "population"),
        duplicate = (; re_form = fitted_formula, var"re.form" = fitted_formula),
    )
end

fresh_quiet(f) = with_logger(f, NullLogger())

fresh_oracle_string(value) = value == "NA" ? missing : string(value)

function fresh_compare(report, data, key, columns, count, reference, tolerance)
    @test keys(report) == columns
    @test last(keys(report)) === :est
    @test length(report.est) == count == length(data.row_key)
    @test report.row_key == data.row_key
    @test all(key -> isequal(report[key], data[key]), keys(fresh_drop(data, :est)))
    gap = 0.0
    measured = 0
    for (i, row_key) in enumerate(report.row_key)
        target = reference[row_key]
        unit = haskey(report, :unit) ? report.unit[i] : missing
        @test isequal(ismissing(unit) ? missing : string(unit), target.unit)
        @test isequal(report[key][i], target.response)
        @test report.aux[i] == target.aux
        expected = target.est
        if ismissing(expected)
            @test ismissing(report.est[i])
        else
            actual = report.est[i]
            @test actual isa Real && isfinite(actual)
            error = actual isa Real && isfinite(actual) ? abs(actual - expected) : Inf
            @test error < tolerance
            gap = max(gap, error)
            measured += 1
        end
    end
    return gap, measured
end

function check_training_prediction(fit)
    native = predict(fit)
    Y, saved = GLLVModels._retained_response_data(fit.fit, fit.responses, fit.trials)
    training_truth(scale) = fit.fit isa PoissonFit ?
        predict(fit.fit, fit.responses; type = scale) :
        predict(fit.fit, Y; type = scale, saved...)
    @test native isa AbstractMatrix
    @test size(native) == size(fit.responses)
    @test isequal(native, training_truth(:response))
    @test isequal(native, predict(fit; type = :response))
    @test isequal(native, fitted(fit))

    link = predict(fit; type = :link)
    @test isequal(link, training_truth(:link))
    named = predict(fit; type = :link, format = :r_matrix)
    @test isequal(Matrix(named), link)
    @test named.rownames == string.(fit.response_labels)
    @test named.colnames == Tuple(string.(fit.units))
    stacked = predict(fit; type = :link, format = :r_table)
    @test keys(stacked) == (:trait, :unit, :est)
    @test isequal(stacked.est, vec(link))
    @test stacked.trait == repeat(string.(fit.response_labels); outer = length(fit.units))
    @test stacked.unit == repeat(string.(fit.units); inner = length(fit.response_labels))
    return link
end

function check_fresh_case(fit, root, stem, rank)
    fixture(kind) = read_csv(joinpath(root, "$stem-$kind.csv"))
    metadata, fit_header = fixture("fit")
    field(key) = metadata[1, findfirst(==(key), fit_header)]
    @test field(:status) == "converged" && fit.fit.converged
    @test field(:rank) == rank
    @test field(:nobs) == nobs(fit)
    @test loglikelihood(fit) ≈ Float64(field(:loglik)) atol=3e-6 rtol=0

    input = fresh_input(joinpath(root, "$stem-input.csv"))
    key = Symbol(field(:fixed_key))
    scenarios = fresh_inputs(input, key, Symbol(field(:response_key)))
    forms = fresh_forms()
    oracle, _ = fixture("predictions")
    estimates = Dict(
        (String(src), String(form), String(scale), String(row_key)) =>
            (; unit = fresh_oracle_string(unit), response = fresh_oracle_string(response),
                aux = String(aux), est = value == "NA" ? missing : Float64(value))
        for (src, form, scale, row_key, unit, response, aux, value) in eachrow(oracle)
    )
    @test length(estimates) == size(oracle, 1)

    status, _ = fixture("status")
    link_tolerance = rank == 1 ? 3e-5 : 5e-5
    max_error = Dict(:link => 0.0, :response => 0.0)
    measured = 0
    for (src, form, scale, refusal, _, warnings, _, _, columns, count) in eachrow(status)
        data = scenarios[Symbol(src)]
        snapshot = deepcopy(data)
        type = Symbol(scale)
        options = forms[Symbol(form)]
        # Exercise keyword newdata on the default and population routes.
        run = () -> form in ("default", "pop") ?
            predict(fit; newdata = data, type, format = :r_table, options...) :
            predict(fit, data; type, format = :r_table, options...)
        if !isempty(refusal)
            # The oracle names distinct R conditions. Julia uses
            # ArgumentError for these admission failures.
            @test_throws ArgumentError fresh_quiet(run)
            continue
        end
        answer = if isempty(warnings)
            @test_logs min_level=Logging.Warn run()
        else
            @test warnings == "gllvmTMB_predict_re_form_unsupported"
            @test_logs (:warn, r"Unsupported re_form") min_level=Logging.Warn run()
        end
        @test isequal(data, snapshot)
        expected = Dict(row => estimates[(src, form, scale, row)] for row in data.row_key)
        tolerance = type === :link ? link_tolerance : 2e-4
        response_key = haskey(data, key) ? key : Symbol(field(:response_key))
        gap, count_finite = fresh_compare(
            answer, data, response_key, Tuple(Symbol.(split(columns, '|'))), Int(count), expected, tolerance)
        max_error[type] = max(max_error[type], gap)
        measured += count_finite
    end

    training_link = check_training_prediction(fit)
    @test input.est == [-(i + 0.25) for i in 1:6]
    @test input.aux == ["mask", "new", "known", "missing-unit", "empty", "repeat"]
    conditional = fresh_quiet(() -> predict(fit, input; type = :link, format = :r_table))
    population = fresh_quiet(() -> predict(
        fit, input; type = :link, re_form = :zero, format = :r_table))
    @test conditional.est[1] == conditional.est[6]
    @test population.est[1] == population.est[6]
    @test conditional.est[[2, 4]] == population.est[[2, 4]]
    @test conditional.est[3] != population.est[3]

    if rank == 1
        labels = string.(fit.response_labels)
        units = string.(fit.units)
        masked_response = findfirst(==(input[key][1]), labels)
        masked_unit = findfirst(==(string(input.unit[1])), units)
        empty_unit = findfirst(==(string(input.unit[5])), units)
        @test ismissing(fit.responses[masked_response, masked_unit])
        @test any(!ismissing, fit.responses[:, masked_unit])
        @test all(ismissing, fit.responses[:, empty_unit])
        @test conditional.est[1] != population.est[1]
        @test conditional.est[5] == population.est[5]
    end

    other_key = key === :trait ? :response : :trait
    alias_input = fresh_rename(input, key, other_key)
    alias = fresh_quiet(() -> predict(fit, alias_input; type = "link", format = :r_table))
    @test keys(alias) == keys(fresh_rename(conditional, key, other_key))
    @test isequal(alias, fresh_rename(conditional, key, other_key))
    both_labels = fresh_replace(input, other_key, copy(input[key]))
    both = fresh_quiet(() -> predict(fit, both_labels; type = :link, format = :r_table))
    @test both[key] == both[other_key] == input[key]
    @test both.est == conditional.est
    native = fresh_quiet(() -> predict(fit, alias_input; type = :link, format = :table))
    @test keys(native) == (:unit, :response, :est)
    @test isequal(native.unit, input.unit)
    @test native.response == input[key] && native.est == conditional.est
    @test fresh_quiet(() -> predict(fit, input; type = :link, format = :r_vector)) == conditional.est

    @test size(predict(fit; re_form = :zero)) == size(training_link)
    @test_throws ArgumentError predict(fit, input; newdata = input)
    @test_throws ArgumentError predict(fit, input; se_fit = true)
    @test_throws ArgumentError predict(fit; newdata = input, var"se.fit" = true)
    @test_throws ArgumentError predict(fit, input; se_fit = false, var"se.fit" = false)
    @test_throws ArgumentError fitted(fit; newdata = input)
    @info "Paired fresh prediction absolute errors" stem rank link=max_error[:link] response=max_error[:response] measured
    return max_error, measured
end

@testset "Retained count and Gamma predictions on fresh rows" begin
    results = Dict(:link => 0.0, :response => 0.0)
    total = 0
    for (family, directory) in (
        ("poisson", poisson_root), ("grouped-binomial", binomial_root),
        ("nb1", scalar_root), ("gamma", scalar_root),
    ), layout in ("wide", "long")
        stem = "$family-$layout-include"
        @testset "$stem" begin
            filename = family in ("nb1", "gamma") ? "$family-$layout-input.csv" : "$layout.csv"
            fit = retained_fit(family, layout, "include", joinpath(directory, filename))
            gaps, measured = check_fresh_case(fit, fresh_root, stem, 1)
            for scale in keys(gaps)
                results[scale] = max(results[scale], gaps[scale])
            end
            total += measured
        end
    end
    @testset "rank-two NB2" begin
        fit = retained_fit("nb2", "long", "include", rank_two_path; rank = 2)
        gaps, measured = check_fresh_case(fit, fresh_root, "nb2-rank-two-long-include", 2)
        for scale in keys(gaps)
            results[scale] = max(results[scale], gaps[scale])
        end
        total += measured
    end
    @test total == 1800
    @info "All pinned fresh predictions" link=results[:link] response=results[:response] total
end
