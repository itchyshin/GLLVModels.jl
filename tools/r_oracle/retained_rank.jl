using Test

# Run from the GLLVModels parity worktree. Reuse the production training
# simulation fixtures without rerunning their full testset.
sim_recipe = joinpath(pwd(), "tools", "r_oracle", "retained_native_simulation.jl")
recipe_text = read(sim_recipe, String)
testset_start = "@testset \"Retained native-TMB training simulations\""
recipe_args = "sim_root, scalar_root, poisson_root, binomial_root, rank_two_path = ARGS"
@assert occursin(testset_start, recipe_text) && occursin(recipe_args, recipe_text)
definitions = replace(first(split(recipe_text, testset_start; limit = 2)), recipe_args => "")
include_string(Main, definitions, sim_recipe)

rank_root, sim_root, scalar_root, poisson_root, binomial_root, rank_two_path = ARGS
const RANK_COUNT = 3
const RANK_RESPONSE = "b"

function rank_data(root, file)
    values, header = read_csv(joinpath(root, file * ".csv"))
    return NamedTuple{header}(Tuple(collect(column) for column in eachcol(values)))
end

function rank_alignment(object, stem, rank)
    p = rank_data(sim_root, "$stem-parameters")
    @test string.(p.response) == string.(object.response_labels)
    L = Matrix(getLoadings(object))
    signs = [sign(Float64(p[Symbol("LV", j)][j]) * L[j, j]) for j in 1:rank]
    @test all(sign -> abs(sign) == 1, signs)
    z = rank_data(sim_root, "$stem-innovations")
    levels = unique(string.(z.unit[z.replicate .== 1]))
    return (; loading_signs = signs, level_order = levels)
end

function rank_numeric_gap(actual, raw)
    expected = sim_number.(raw)
    @test ismissing.(actual) == ismissing.(expected)
    present = .!ismissing.(expected) .& .!ismissing.(actual)
    @test all(isfinite, actual[present])
    return maximum(abs, actual[present] - expected[present]; init = 0.0)
end

function compare_rank_report(report, expected, object, order; uniform = false)
    actual = diagnostic_table(report)
    @test keys(actual) == Tuple(keys(expected)[1:17])
    @test actual.var".row" == Int.(expected.var".row")
    @test actual.trait == string.(expected.trait)
    @test actual.trait_id == Int.(expected.trait_id)
    @test actual.family_id == Int.(expected.family_id)
    @test actual.family == string.(expected.family)
    @test actual.link_id == Int.(expected.link_id)
    @test maximum(abs, actual.observed - Float64.(expected.observed); init = 0.0) < 1e-14
    @test all(ismissing, actual.cdf_lower) && all(ismissing, actual.cdf_upper)
    @test all(==("NA"), expected.cdf_lower) && all(==("NA"), expected.cdf_upper)
    @test actual.status == string.(expected.status)
    @test actual.scale == (uniform ? fill("uniform", length(actual.u)) : string.(expected.scale))
    @test actual.method == string.(expected.method)
    @test actual.nsim == Int.(expected.nsim)
    @test actual.seed == Int.(expected.seed)
    @test actual.condition_on_RE == sim_observed.(expected.condition_on_RE)
    @test string.(object.units[cld.(order[actual.var".row"], size(object.responses, 1))]) ==
          string.(expected.unit)
    rank_gap = rank_numeric_gap(actual.u, expected.u)
    residual_gap = rank_numeric_gap(actual.residual, uniform ? expected.u : expected.residual)
    @test rank_gap < 1e-14
    @test residual_gap < 1e-13
    return actual, rank_gap, residual_gap
end

function score_row(sample, value)
    return count(x -> x < value, sample), count(==(value), sample)
end

function check_rank_counts(actual, expected, measured, draws, seed; stem, mode, selection)
    rows = actual.var".row"
    active = findall(==("ok"), actual.status)
    @test length(active) == count(i -> !ismissing(measured[rows[i]]), eachindex(rows))
    stream = GLLVModels._RUniformStream(seed + 1)
    max_gap = 0.0
    differences = 0
    for i in eachindex(rows)
        if ismissing(measured[rows[i]])
            @test expected.tie_uniform[i] == expected.n_less[i] == expected.n_tied[i] == "NA"
            @test ismissing(actual.u[i]) && ismissing(actual.residual[i])
            continue
        end
        j = rows[i]
        @test all(isfinite, view(draws, j, :))
        r = GLLVModels._r_uniform!(stream)
        @test r == Float64(expected.tie_uniform[i])
        less, ties = score_row(view(draws, j, :), measured[j])
        differences += (less != expected.n_less[i] || ties != expected.n_tied[i])
        rank = clamp((less + r * (ties + 1)) / (size(draws, 2) + 1), eps(), 1 - eps())
        max_gap = max(max_gap, abs(actual.u[i] - rank))
    end
    @test max_gap < 1e-14
    # Independent Gamma fits can put a draw on opposite sides of the
    # observed value. Retain the discrepancy count if this happens.
    differences == 0 || @info "Different rank comparisons at fitted coordinates" stem mode selection differences
    @test differences == 0
    return differences
end

function frozen_rank_control(object, order, expected, frozen_draws)
    labels = string.(object.response_labels)
    rows = Int.(expected.var".row")
    measured = [s == "ok" ? Float64(y) : missing for (s, y) in zip(expected.status, expected.observed)]
    # Freeze both observations and draws at the R coordinates. A mismatch
    # here cannot come from a simulated value crossing the observation.
    report = GLLVModels._gaussian_rank_report(
        object, rows, labels, Int.(expected.trait_id), measured, frozen_draws;
        scale = :normal, seed = RETAINED_SIM_SEED, rank_seed = RETAINED_SIM_SEED + 1,
        condition_on_RE = sim_observed(first(expected.condition_on_RE)),
        response_family = (Int(first(expected.family_id)), string(first(expected.family))))
    return compare_rank_report(report, expected, object, order)
end

function native_residual_reference(object, kind)
    fit = object.fit
    Y, saved = GLLVModels._retained_response_data(fit, object.responses, object.trials)
    args = kind === nothing ? (;) : (; type = kind)
    if fit isa PoissonFit
        expected = residuals(fit, object.responses; args..., rng = Xoshiro(51))
    elseif fit isa GLLVModels.GammaGroupedFit
        expected = residuals(fit, Y; saved..., args...)
    else
        expected = residuals(fit, Y; saved..., args..., rng = Xoshiro(51))
    end
    if fit isa BinomialFit && saved.mask !== nothing
        expected[.!saved.mask] .= NaN
    end
    return expected
end

function check_native_residuals(object)
    for kind in (nothing, :pearson)
        args = kind === nothing ? (;) : (; type = kind)
        random = object.fit isa GLLVModels.GammaGroupedFit ? (;) : (; rng = Xoshiro(51))
        actual = residuals(object; args..., random...)
        @test actual isa AbstractMatrix
        @test size(actual) == size(object.responses)
        @test isequal(actual, native_residual_reference(object, kind))
    end
end

function check_rank_case(object, stem, rank)
    seed = RETAINED_SIM_SEED
    order = GLLVModels._retained_simulation_rows(object)
    measured = object.responses[order]
    gamma = object.fit isa GLLVModels.GammaGroupedFit
    alignment = rank_alignment(object, stem, rank)
    check_native_residuals(object)
    max_u = 0.0
    max_residual = 0.0
    compared = 0
    for conditional in (true, false)
        mode = conditional ? "conditional" : "marginal"
        opts = conditional ? (;) : alignment
        draws = simulate(object; nsim = RANK_COUNT, seed, condition_on_RE = conditional, opts...)
        frozen = if gamma
            source = rank_data(sim_root, "$stem-$mode-draws")
            hcat((sim_number.(source[Symbol("sim", i)]) for i in 1:RANK_COUNT)...)
        else
            nothing
        end
        full = nothing
        for selected in (false, true)
            selection = selected ? "selected" : "full"
            expected = rank_data(rank_root, "$stem-$mode-$selection-ranks")
            selector = selected ? RANK_RESPONSE : nothing
            report = residuals(object; type = :simulation_rank, seed, nsim = RANK_COUNT,
                               condition_on_RE = conditional, response = selector, opts...)
            actual, u_gap, residual_gap = compare_rank_report(report, expected, object, order)
            uniform = residuals(object; type = :simulation_rank, seed, ndraws = RANK_COUNT,
                                condition_on_RE = conditional, response = selector, scale = :uniform,
                                opts...)
            got_uniform, uniform_gap, _ = compare_rank_report(uniform, expected, object, order; uniform = true)
            @test isequal(actual.u, got_uniform.u)
            @test isequal(got_uniform.u, got_uniform.residual)
            check_rank_counts(actual, expected, measured, draws, seed; stem, mode, selection)
            max_u = max(max_u, u_gap, uniform_gap)
            max_residual = max(max_residual, residual_gap)
            compared += length(actual.u)
            if gamma
                frozen_rank_control(object, order, expected, frozen)
            end
            if selected
                @test all(==(RANK_RESPONSE), actual.trait)
                measured_rows = findall(!ismissing, actual.u)
                @test any(i -> actual.u[i] != full.u[actual.var".row"[i]], measured_rows)
            else
                full = actual
                @test actual.var".row" == 1:length(order)
                statuses = diagnostic_table(report; table = :row_status)
                @test sum(statuses.n) == length(order)
                @test Dict(zip(statuses.status, statuses.n)) ==
                    Dict(status => count(==(status), actual.status) for status in unique(actual.status))
            end
        end
    end
    @info "Paired simulation-rank errors" stem rank compared max_u max_residual
    return compared
end

function check_rank_defaults(object)
    seed = RETAINED_SIM_SEED
    order = GLLVModels._retained_simulation_rows(object)
    expected = rank_data(rank_root, "nb2-rank-two-default-ranks")
    rng = Random.default_rng()
    before = rand(copy(rng))
    report = residuals(object; type = :simulation_rank, seed)
    @test rand(copy(rng)) == before
    actual = diagnostic_table(report)
    @test all(==(50), actual.nsim) && all(actual.condition_on_RE)
    @test isequal(actual, diagnostic_table(residuals(object;
        type = :simulation_rank, seed, nsim = 50, condition_on_RE = true)))

    # Replay the default 50-draw RNG stream at the pinned parameters before
    # comparing simulations from independent fitted coordinates.
    reference = rank_data(sim_root, "nb2-rank-two-long-include-rows")
    values, _ = read_csv(joinpath(rank_root, "nb2-rank-two-default-draws.csv"))
    pinned = sim_number.(values)
    @test size(pinned) == (length(order), 50)
    stream = GLLVModels._RUniformStream(seed)
    eta = Float64.(reference.eta_conditional)
    dispersion = Float64.(reference.dispersion)
    replay = [GLLVModels._bridge_grouped_draw(object.fit, rng, stream, exp(eta[i]),
               dispersion[i]) for i in eachindex(order), replicate in axes(pinned, 2)]
    @test isequal(replay, pinned)
    frozen_rank_control(object, order, expected, pinned)

    fitted = simulate(object; nsim = 50, seed, condition_on_RE = true)
    off = findfirst(i -> !isequal(fitted[i], pinned[i]), CartesianIndices(pinned))
    @test off !== nothing
    fitted_eta = predict(object; type = :link)[order]
    @info "Independent NB2 coordinates change the 50-draw seeded stream" first_difference=off max_eta_gap=maximum(abs, fitted_eta-eta)
    measured = object.responses[order]
    native_reference = GLLVModels._gaussian_rank_report(object, collect(eachindex(order)),
        string.(object.response_labels), mod1.(order, size(object.responses, 1)), measured,
        fitted; scale = :normal, seed, rank_seed = seed + 1, condition_on_RE = true,
        response_family = (5, "nbinom2"))
    @test isequal(actual, diagnostic_table(native_reference))

    alias = diagnostic_table(residuals(object; type = "sim", scale = "uni", seed, nsim = 3,
        ndraws = 3, trait = [RANK_RESPONSE, "unknown", RANK_RESPONSE]))
    explicit = diagnostic_table(residuals(object; type = :simulation_rank, scale = :uniform,
        seed, nsim = 3, response = RANK_RESPONSE))
    @test isequal(alias, explicit)
    @test diagnostic_table(report; table = :check_gllvmTMB).status == ["PASS"]
    @test_throws ArgumentError residuals(object; type = :simulation_rank, nsim = 1)
    @test_throws ArgumentError residuals(object; type = :simulation_rank, nsim = 2, ndraws = 3)
    @test_throws ArgumentError residuals(object; type = :simulation_rank, response = "unseen")
    @test_throws ArgumentError residuals(object; type = :simulation_rank, response = "b", trait = "b")
    @test_throws ArgumentError residuals(object; type = :simulation_rank, seed = typemax(Int32))
end

@testset "Retained native-TMB simulation-rank diagnostics" begin
    compared = 0
    for (family, directory) in (
        ("poisson", poisson_root), ("grouped-binomial", binomial_root),
        ("nb1", scalar_root), ("gamma", scalar_root),
    ), layout in ("wide", "long"), policy in ("include", "drop")
        stem = "$family-$layout-$policy"
        @testset "$stem" begin
            filename = family in ("nb1", "gamma") ? "$family-$layout-input.csv" : "$layout.csv"
            fit = retained_fit(family, layout, policy, joinpath(directory, filename))
            compared += check_rank_case(fit, stem, 1)
        end
    end
    @testset "rank-two NB2" begin
        fit = retained_fit("nb2", "long", "include", rank_two_path; rank = 2)
        compared += check_rank_case(fit, "nb2-rank-two-long-include", 2)
        check_rank_defaults(fit)
    end
    summary = rank_data(rank_root, "summary")
    @test length(summary.case) == 68
    @test compared == sum(Int.(summary.model_rows))
    @info "Pinned simulation-rank coverage" tables=length(summary.case) compared
end
