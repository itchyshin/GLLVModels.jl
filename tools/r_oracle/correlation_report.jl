using DelimitedFiles, GLLVModels, LinearAlgebra, Test

function correlation_fixture(root, tag, file)
    values, names = readdlm(joinpath(root, tag, file * ".tsv"), '\t', Any; header = true)
    return values, Tuple(Symbol.(vec(names)))
end

function check_correlation_report(actual, root, tag, file)
    expected, keys = correlation_fixture(root, tag, file)
    @test propertynames(first(actual)) == keys
    @test length(actual) == size(expected, 1)
    for (j, column) in enumerate(keys)
        values = getproperty.(actual, column)
        if column in (:correlation, :lower, :upper)
            measured = expected[:, j] .!= "NA"
            @test ismissing.(values) == .!measured
            @test maximum(abs, values[measured] .- Float64.(expected[measured, j]); init=0.0) < 2e-5
        else
            @test values == String.(expected[:, j])
        end
    end
end

@testset "Ordinary Gaussian correlation reports" begin
    root, input, long_input = ARGS
    raw, _ = readdlm(input, ',', Any; header = true)
    wide = (; id = raw[:, 1], a = Float64.(raw[:, 2]), b = Float64.(raw[:, 3]),
             c = Float64.(raw[:, 4]), d = Float64.(raw[:, 5]))
    fit_wide = gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)),
                    wide; unit = :id)
    @test extract_correlations(fit_wide) == extract_Sigma(fit_wide).R

    raw = readdlm(joinpath(root, "grouped", "data.tsv"), '\t', Any)
    y = reshape(Float64.(raw[:, 5]), 3, :)
    unit = Int.(raw[1:3:end, 1])
    unit_obs = [(Int(raw[i, 1]), Int(raw[i, 2])) for i in 1:3:size(raw, 1)]
    grouping = [GroupingTerm(:unit; mode = :dep), GroupingTerm(:unit_obs; mode = :dep)]
    fit_grouped = gllvm(@formula(value ~ 1), y, NamedTuple(); grouping, unit, unit_obs)
    @test extract_correlations(fit_grouped; level = :unit_obs) ≈ GLLVModels._cov2cor(fit_grouped.term_covariances[2])

    raw, _ = readdlm(long_input, ',', Any; header = true)
    labels = ["a", "b", "c"]
    data = (; id = repeat(raw[:, 1], 3),
             response = repeat(labels; inner = size(raw, 1)),
             value = vec(Float64.(raw[:, 2:4])))
    latent_unit = [GroupingTerm(:unit; mode = :latent, rank = 1, unique = false)]
    fit_long = gllvm(@formula(value ~ 1), data; grouping = latent_unit, response = :response, unit = :id)
    @test extract_correlations(fit_long) == GLLVModels._cov2cor(only(fit_long.term_covariances))

    for (tag, fit, tiers, labels) in (
        ("wide", fit_wide, (:unit,), nothing),
        ("long", fit_long, (:unit,), labels),
        ("grouped", fit_grouped, (:unit, :unit_obs), ["a", "b", "c"]),
    )
        @testset "$tag" begin
            metrics, _ = correlation_fixture(root, tag, "fit")
            @test loglikelihood(fit) ≈ metrics[1, 1] atol=2e-6 rtol=0
            options = (; format = :r_table, response_names = labels)
            for tier in tiers
                for entries in (:unique, :all, :offdiag)
                    table = extract_correlations(fit; tier, entries, options...)
                    check_correlation_report(table, root, tag, "$tier-$entries")
                end
                for method in ("fisher-z", "wald"), n_eff in (nothing, 17)
                    key = n_eff === nothing ? "default" : "override"
                    table = extract_correlations(fit; tier, entries = :all, method, level = .9,
                                                 n_eff, options...)
                    check_correlation_report(table, root, tag, "$tier-$method-$key")
                end
            end
            check_correlation_report(extract_correlations(fit; tier = reverse(tiers), pair = ("c", "a"), options...),
                                     root, tag, "pair")
            check_correlation_report(extract_correlations(fit; entries = :all, options...),
                                     root, tag, "all-tiers")
            @test_throws ArgumentError extract_correlations(fit; pair = (1, 1), options...)
            @test_throws ArgumentError extract_correlations(fit; pair = (1, 2), entries = :all, options...)
            @test_throws ArgumentError extract_correlations(fit; method = :profile, options...)
            @test_throws ArgumentError extract_correlations(fit; n_eff = 3, options...)
        end
    end
    @test_throws ArgumentError extract_correlations(fit_wide; format = :r_table, tier = :unit_obs)
end
