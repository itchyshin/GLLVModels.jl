using Random

recipes = read(joinpath(@__DIR__, "retained_getlv.jl"), String)
recipe_end = "root, scalar, poisson, binomial, rank_two = ARGS"
@assert occursin(recipe_end, recipes)
include_string(Main, first(split(recipes, recipe_end; limit = 2)), "retained_fit_recipes.jl")

sim_root, scalar_root, poisson_root, binomial_root, rank_two_path = ARGS
const RETAINED_SIM_SEED = 4371

function sim_column(values, header, key)
    index = findfirst(==(key), header)
    return values[:, index]
end

sim_observed(value) = value isa Bool ? value : string(value) == "TRUE"
sim_number(value) = value == "NA" ? missing : Float64(value)

function sim_compare(actual, expected, gamma; gamma_tolerance)
    @test size(actual) == size(expected)
    @test ismissing.(actual) == ismissing.(expected)
    comparable = .!ismissing.(expected) .& .!ismissing.(actual)
    differences = abs.(actual[comparable] - expected[comparable])
    max_absolute = maximum(differences; init = 0.0)
    scaled = differences ./ max.(1.0, abs.(expected[comparable]))
    max_scaled = maximum(scaled; init = 0.0)
    if gamma
        @test max_scaled < gamma_tolerance
    else
        @test isequal(actual, expected)
    end
    return max_absolute, max_scaled
end

function sim_replay_oracle(fit, trial, dispersion, values, header, innovations, iv_header, conditional)
    stream = GLLVModels._RUniformStream(RETAINED_SIM_SEED)
    # Draw every retained response, including those the public result masks.
    shape = size(values, 1)
    raw = Matrix{Float64}(undef, shape, 3)
    normals = Float64[]
    for replicate in 1:3
        if !conditional
            positions = findall(==(replicate), sim_column(innovations, iv_header, :replicate))
            append!(normals, (GLLVModels._r_normal!(stream) for _ in positions))
        end
        eta = Float64.(sim_column(values, header, Symbol("eta", replicate)))
        for row in 1:shape
            mean = GLLVModels.linkinv(fit.link, eta[row])
            raw[row, replicate] = GLLVModels._retained_simulation_draw(
                fit, nothing, stream, mean, trial[row], dispersion[row])
        end
    end
    if !conditional
        reference = Float64.(sim_column(innovations, iv_header, :z))
        @test maximum(abs, normals - reference) < 3e-14
    end
    return raw
end

function check_sim_case(object, root, stem, rank)
    read(kind) = read_csv(joinpath(root, "$stem-$kind.csv"))
    rows_reference, rows_header = read("rows")
    col(key) = sim_column(rows_reference, rows_header, key)
    fit = object.fit
    gamma = fit isa GLLVModels.GammaGroupedFit

    # Compare training row identity before comparing the simulated values.
    rows = GLLVModels._retained_report_rows(object)
    response_index = mod1.(rows, size(object.responses, 1))
    unit_index = cld.(rows, size(object.responses, 1))
    response_key = string.(object.response_labels[response_index])
    unit_key = string.(object.units[unit_index])
    observed = .!ismissing.(object.responses[rows])
    @test col(:row) == 1:length(rows)
    @test response_key == string.(col(:response))
    @test unit_key == string.(col(:unit))
    @test observed == sim_observed.(col(:observed))
    @test sum(observed) == nobs(object) && fit.converged
    measured = Float64.(object.responses[rows][observed])
    reference = Float64.(col(:y)[observed])
    if gamma
        @test maximum(abs, measured - reference) < 1e-14
    else
        @test measured == reference
    end

    trial = Int.(col(:n_trials))
    if fit isa BinomialFit
        @test trial == ifelse.(observed, object.trials[rows], 1)
        @test any(>(1), trial)
    else
        @test all(==(1), trial)
    end
    dispersions = sim_number.(col(:dispersion))

    parameters, param_header = read("parameters")
    labels = string.(sim_column(parameters, param_header, :response))
    reference_loadings = Float64.(parameters[:, 4:(3 + rank)])
    loadings = Matrix(getLoadings(object))
    @test labels == string.(object.response_labels)
    # These fixtures have fixed triangular loading coordinates. Align each
    # axis to its pinned diagonal, then check the sign-invariant covariance.
    signs = [sign(reference_loadings[j, j] * loadings[j, j]) for j in 1:rank]
    @test all(s -> abs(s) == 1, signs)
    @test maximum(abs, loadings * loadings' - reference_loadings * reference_loadings') < 5e-5
    aligned = loadings .* transpose(signs)

    innovations, innovation_header = read("innovations")
    iv(key) = sim_column(innovations, innovation_header, key)
    initial = iv(:replicate) .== 1
    levels = unique(string.(iv(:unit)[initial]))
    nlevels = length(levels)
    @test length(iv(:z)) == 3 * nlevels * rank
    @test iv(:axis) == repeat(1:rank, 3 * nlevels)
    @test iv(:site_id) == repeat(repeat(0:(nlevels - 1); inner = rank), 3)
    @test ("23" in levels) ==
          !(object.source_order === nothing && !object.report_missing)
    slots, counts = GLLVModels._retained_simulation_units(object, levels)
    @test counts == nlevels
    @test slots[unit_index] .- 1 == col(:site_id)
    @test reshape(string.(iv(:unit)), rank, nlevels, 3)[1, :, 1] == levels

    fixed = fit.β[response_index]
    conditional_eta = predict(object; type = :link)[rows]
    eta_tolerance = rank == 1 ? 3e-5 : 5e-5
    @test maximum(abs, fixed - Float64.(col(:eta_fixed))) < eta_tolerance
    @test maximum(abs, conditional_eta - Float64.(col(:eta_conditional))) < eta_tolerance

    maxima = Dict{Bool,Tuple{Float64,Float64}}()
    for conditional in (true, false)
        mode = conditional ? "conditional" : "marginal"
        values, header = read("$mode-draws")
        @test values[:, 1:4] == rows_reference[:, [1, 2, 3, 6]]
        expected = hcat((sim_number.(sim_column(values, header, Symbol("sim", j))) for j in 1:3)...)
        raw = hcat((Float64.(sim_column(values, header, Symbol("raw", j))) for j in 1:3)...)

        replay = sim_replay_oracle(
            fit, trial, dispersions, values, header, innovations, innovation_header, conditional)
        # This comparison holds the fitted predictors and dispersion fixed.
        # It tests the R RNG branch independently of estimation error.
        sim_compare(replay, raw, gamma; gamma_tolerance = 2e-11)

        if !conditional
            max_eta = 0.0
            for j in 1:3
                selected = iv(:replicate) .== j
                z = reshape(Float64.(iv(:z)[selected]), rank, nlevels)
                effects = aligned * z
                eta = fixed + [effects[r, s] for (r, s) in zip(response_index, slots[unit_index])]
                expected_eta = Float64.(sim_column(values, header, Symbol("eta", j)))
                max_eta = max(max_eta, maximum(abs, eta - expected_eta))
                if rank == 2 && j == 1
                    swapped = transpose(reshape(vec(z), nlevels, rank))
                    wrong = aligned * swapped
                    wrong_eta = fixed + [wrong[r, s] for (r, s) in zip(response_index, slots[unit_index])]
                    @test maximum(abs, wrong_eta - expected_eta) > 1e-3
                end
            end
            @test max_eta < eta_tolerance
            @info "Marginal simulated link agreement" stem rank max_eta
        end

        options = conditional ? (;) : (; loading_signs = signs, level_order = levels)
        actual = simulate(object; nsim = 3, seed = RETAINED_SIM_SEED,
                          condition_on_RE = conditional, options...)
        maxima[conditional] = sim_compare(actual, expected, gamma; gamma_tolerance = 2e-5)
        @test isequal(
            simulate(object; seed = RETAINED_SIM_SEED, condition_on_RE = conditional, options...),
            actual[:, 1:1])
        @test isequal(
            simulate(object, 2; seed = RETAINED_SIM_SEED, condition_on_RE = conditional, options...),
            actual[:, 1:2])
        if !conditional
            @test isequal(simulate(object; nsim = 3, seed = RETAINED_SIM_SEED, options...), actual)
            @test isequal(simulate(object; nsim = 3, seed = RETAINED_SIM_SEED, loading_signs = signs), actual)
        end
    end
    native = simulate(object; nsim = 2, rng = Xoshiro(13))
    @test size(native) == (length(rows), 2)
    @test isequal(native, simulate(object; nsim = 2, rng = Xoshiro(13)))
    @test findall(ismissing, native[:, 1]) == findall(!, observed)
    if !(fit isa Union{PoissonFit,BinomialFit})
        @test size(simulate(object; newdata = (unit = [1], response = ["a"]),
                             seed = RETAINED_SIM_SEED)) == (1, 1)
    end
    @info "Paired seeded training simulation" stem conditional=maxima[true] marginal=maxima[false]
    return object
end

@testset "Retained native-TMB training simulations" begin
    update_fits = Dict{Tuple{String,String},Any}()
    for (family, directory) in (
        ("poisson", poisson_root), ("grouped-binomial", binomial_root),
        ("nb1", scalar_root), ("gamma", scalar_root),
    ), layout in ("wide", "long"), policy in ("include", "drop")
        stem = "$family-$layout-$policy"
        @testset "$stem" begin
            filename = family in ("nb1", "gamma") ? "$family-$layout-input.csv" : "$layout.csv"
            fit = retained_fit(family, layout, policy, joinpath(directory, filename))
            check_sim_case(fit, sim_root, stem, 1)
            policy == "include" && (update_fits[(family, layout)] = fit)
        end
    end
    @testset "rank-two NB2" begin
        fit = retained_fit("nb2", "long", "include", rank_two_path; rank = 2)
        check_sim_case(fit, sim_root, "nb2-rank-two-long-include", 2)
        # A local R stream must leave the caller's Julia RNG untouched.
        rng = Random.default_rng()
        baseline = rand(copy(rng))
        simulate(fit; seed = RETAINED_SIM_SEED)
        @test rand(copy(rng)) == baseline
        @test_throws ArgumentError simulate(fit; seed = RETAINED_SIM_SEED, rng = Xoshiro(2))
        @test_throws ArgumentError simulate(fit; nsim = 0)
        @test_throws ArgumentError simulate(fit; nsim = true)
        @test_throws ArgumentError simulate(fit, 1; nsim = 2)
        @test_throws ArgumentError simulate(fit; loading_signs = [1])
        @test_throws ArgumentError simulate(fit; level_order = Int[])
    end
    @testset "Updates without a replayable call" begin
        cases, _ = read_csv(joinpath(sim_root, "update-refusals.csv"))
        @test size(cases, 1) == 4
        for (family, layout, deferred, condition_class, message) in eachrow(cases)
            fit = update_fits[(family, layout)]
            @test condition_class == "rlang_error"
            @test occursin("Refit from the original formula and data", message)
            @test_throws ArgumentError if sim_observed(deferred)
                update(fit; data = (unit = [1],), evaluate = false)
            else
                update(fit)
            end
        end
    end
end
