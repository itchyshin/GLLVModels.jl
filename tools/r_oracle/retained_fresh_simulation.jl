using Random

# Run from the Julia parity worktree. Reuse the established training recipes.
recipes = read(joinpath(pwd(), "tools", "r_oracle", "retained_getlv.jl"), String)
recipe_end = "root, scalar, poisson, binomial, rank_two = ARGS"
@assert occursin(recipe_end, recipes)
include_string(Main, first(split(recipes, recipe_end; limit = 2)), "retained_fit_recipes.jl")

const FRESH_SIM_SEED = 4371

function check_pinned_stream(fit, eta, trials, replicates)
    stream = GLLVModels._RUniformStream(FRESH_SIM_SEED)
    draws = Matrix{Float64}(undef, length(eta), replicates)
    for replicate in axes(draws, 2), row in eachindex(eta)
        mean = GLLVModels.linkinv(fit.link, eta[row])
        draws[row, replicate] = if fit isa BinomialFit
            GLLVModels._r_binomial!(stream, trials[row], mean)
        else
            GLLVModels._r_poisson!(stream, mean)
        end
    end
    return draws
end

function verify_fresh_simulation(tag, layout, inputs, oracle, existing)
    retained = retained_fit(tag, layout, "include", joinpath(inputs, "$layout.csv"))
    @test retained.fit.converged
    reference, schema = read_csv(joinpath(oracle, "$tag-$layout.csv"))
    @test schema == (:row, :unit, :response, :weights, :eta, :sim1, :sim2)
    units = [value == "NA" ? missing : Int(value) for value in reference[:, 2]]
    data = (; unit = units, response = string.(reference[:, 3]),
            weights = Int.(reference[:, 4]))
    @test reference[:, 1] == 1:4
    @test data.unit[1] == data.unit[end] && data.response[1] == data.response[end]
    @test data.weights[1] != data.weights[end]
    @test data.unit[2] ∉ retained.units
    @test ismissing(data.unit[3])
    @test all(ismissing, retained.responses[:, only(findall(==(23), retained.units))])
    eta = predict(retained; newdata = data, type = :link, format = :r_vector)
    r_eta = Float64.(reference[:, 5])
    @test maximum(abs, eta - r_eta) < 3e-5
    expected = Float64.(reference[:, 6:7])
    @test check_pinned_stream(retained.fit, r_eta, data.weights, 2) == expected

    caller = Random.default_rng()
    baseline = rand(copy(caller))
    for conditional in (true, false)
        draws = simulate(retained; newdata = data, nsim = 2, seed = FRESH_SIM_SEED,
                         condition_on_RE = conditional)
        @test size(draws) == (4, 2)
        @test draws == expected
        @test simulate(retained; newdata = data, seed = FRESH_SIM_SEED,
                       condition_on_RE = conditional) == expected[:, 1:1]
        @test simulate(retained, 2; newdata = data, seed = FRESH_SIM_SEED,
                       condition_on_RE = conditional) == expected
    end
    @test rand(copy(caller)) == baseline
    @test simulate(retained; newdata = data, nsim = 2, seed = FRESH_SIM_SEED) == expected
    if layout == "wide"
        legacy_labels = (; data.unit, trait = data.response, data.weights)
        @test simulate(retained; newdata = legacy_labels, nsim = 2, seed = FRESH_SIM_SEED) == expected
    end
    if layout == "long"
        earlier, earlier_schema = read_csv(joinpath(existing, "$tag-fresh.csv"))
        @test earlier_schema == schema
        masked_unit = (; data..., unit = Int.(earlier[:, 2]))
        @test masked_unit.unit[3] == 23
        @test simulate(retained; newdata = masked_unit, nsim = 2, seed = FRESH_SIM_SEED) ==
              Float64.(earlier[:, 6:7])
    end

    missing_unit = (; data..., unit = Union{Int,Missing}[data.unit[1], missing, data.unit[3:4]...])
    @test simulate(retained; newdata = missing_unit, nsim = 2, seed = FRESH_SIM_SEED) == expected
    all_missing_outcomes = (; data..., value = fill(missing, 4), failure = fill(missing, 4))
    @test simulate(retained; newdata = all_missing_outcomes, nsim = 2, seed = FRESH_SIM_SEED) == expected
    @test simulate(retained; newdata = data, nsim = 2, rng = Xoshiro(14)) ==
          simulate(retained; newdata = data, nsim = 2, rng = Xoshiro(14))

    singleton = map(c -> c[1:1], data)
    single_draws = simulate(retained; newdata = singleton, nsim = 2, seed = FRESH_SIM_SEED)
    single_ref, single_schema = read_csv(joinpath(oracle, "$tag-$layout-singleton.csv"))
    @test single_schema == (:singleton,)
    @test size(single_draws) == size(single_ref) == (2, 1)
    @test single_draws == Float64.(single_ref)
    @test single_draws == reshape(check_pinned_stream(retained.fit, r_eta[1:1], data.weights[1:1], 2), :, 1)
    @test simulate(retained; newdata = singleton, seed = FRESH_SIM_SEED) == expected[1:1, 1:1]

    no_weights = (; data.unit, data.response)
    if retained.fit isa BinomialFit
        @test all(expected .<= data.weights)
        @test_throws ArgumentError simulate(retained; newdata = no_weights, seed = FRESH_SIM_SEED)
        for bad in (0, 1.5, Inf, missing, true)
            bad_weights = (; data..., weights = Any[bad, data.weights[2:4]...])
            @test_throws ArgumentError simulate(retained; newdata = bad_weights, seed = FRESH_SIM_SEED)
        end
    else
        @test simulate(retained; newdata = no_weights, nsim = 2, seed = FRESH_SIM_SEED) == expected
        @test simulate(retained; newdata = (; data..., weights = fill(0, 4)),
                       nsim = 2, seed = FRESH_SIM_SEED) == expected
    end
    missing_label = (; data..., response = [missing, data.response[2:4]...])
    unknown_label = (; data..., response = ["unknown", data.response[2:4]...])
    @test_throws ArgumentError simulate(retained; newdata = missing_label, seed = FRESH_SIM_SEED)
    @test_throws ArgumentError simulate(retained; newdata = unknown_label, seed = FRESH_SIM_SEED)
    @test_throws ArgumentError simulate(retained; newdata = (; data.response, data.weights), seed = FRESH_SIM_SEED)
    @test_throws ArgumentError simulate(retained; newdata = data, seed = FRESH_SIM_SEED, rng = Xoshiro(1))
    @test_throws ArgumentError simulate(retained; newdata = data, seed = FRESH_SIM_SEED, loading_signs = (1,))
    @test_throws ArgumentError simulate(retained; newdata = data, seed = FRESH_SIM_SEED, level_order = [2, 23])
end

oracle, existing, poisson_inputs, binomial_inputs = ARGS
@testset "Retained native fresh simulations" begin
    for (tag, inputs) in (("poisson", poisson_inputs), ("grouped-binomial", binomial_inputs)),
        layout in ("wide", "long")
        @testset "$tag $layout" begin
            verify_fresh_simulation(tag, layout, inputs, oracle, existing)
        end
    end
end
