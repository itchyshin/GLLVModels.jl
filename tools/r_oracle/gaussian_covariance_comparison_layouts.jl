# Run after the paired guide. ARGS[2] is the pinned R output directory.
using Test

rows_by_name(rows) = Dict((row.trait_i, row.trait_j) => row for row in rows)

@testset "Named covariance comparison in both formula layouts" begin
    @test nobs(wide_fit) == nobs(long_fit) == 4 * length(wide.id)
    @test loglikelihood(wide_fit) ≈ loglikelihood(long_fit) atol=1e-8 rtol=0
    fields = (:estimate, :truth, :error, :abs_error)
    truth_index = Dict(name => i for (i, name) in enumerate(truth_names))
    estimate_gaps = Float64[]
    for (layout, fit, covariance_rows, covariance) in (
        ("wide", wide_fit, wide_rows, wide_comparison),
        ("long", long_fit, long_rows, long_comparison),
    )
        likelihood = parse(Float64, strip(read(joinpath(ARGS[2], "$layout-likelihood.txt"), String)))
        @test loglikelihood(fit) ≈ likelihood atol=5e-6 rtol=0
        @test isequal(covariance, compare_Sigma_table(fit, truth; truth_names, entries=:offdiag))
        @test isequal(collect(extract_Sigma_table(fit; entries=:offdiag, format=:report)), covariance_rows)
        for (measure, rows) in (
            ("covariance", covariance),
            ("correlation", compare_Sigma_table(fit, truth; truth_names, measure=:correlation, entries=:offdiag)),
        )
            path = joinpath(ARGS[2], "$layout-$measure.tsv")
            expected, _ = readdlm(path, '\t', Any; header=true)
            got = rows_by_name(rows)
            @test length(got) == size(expected, 1) == 12
            for reference in eachrow(expected)
                i, j = String.(reference[1:2])
                row = got[(i, j)]
                @test row.comparison_status == reference[7] == "compared"
                @test row.trait_i != row.trait_j
                for (field, value) in zip(fields, reference[3:6])
                    @test getproperty(row, field) ≈ value atol=5e-6 rtol=0
                end
                push!(estimate_gaps, abs(row.estimate - reference[3]))
                if measure == "covariance"
                    @test row.truth == truth[truth_index[i], truth_index[j]]
                end
                @test row.error == row.estimate - row.truth
                @test row.abs_error == abs(row.error)
            end
        end
        path = joinpath(ARGS[2], "$layout-unique.tsv")
        expected, _ = readdlm(path, '\t', Any; header=true)
        got = rows_by_name(extract_Sigma_table(fit; part=:unique))
        @test length(got) == size(expected, 1) == 4
        for (trait, value) in eachrow(expected)
            @test got[(trait, trait)].estimate ≈ value atol=5e-6 rtol=0
        end
    end
    println("Largest fitted covariance or correlation difference: ", maximum(estimate_gaps))
    shifted_names = circshift(truth_names, 1)
    wrong = compare_Sigma_table(long_rows, truth; truth_names=shifted_names)
    @test all(row.truth != expected.truth for (row, expected) in zip(wrong, long_comparison))
end
