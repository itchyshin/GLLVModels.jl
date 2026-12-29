using DelimitedFiles, GLLVModels, LinearAlgebra, Test

fixtures = only(ARGS)
@testset "Point nominal correlations from pinned R covariance" begin
    for convention in ("none", "auto")
        read_rows(kind) = readdlm(joinpath(fixtures, "$convention-$kind.tsv"), '\t', Float64)
        covariance = read_rows("covariance")
        labels = readlines(joinpath(fixtures, "$convention-labels.txt"))
        reference = vec(read_rows("point"))
        block = findall(startswith("cat:"), labels)
        result = extract_cross_correlations(covariance, block; names=labels, is_covariance=true)
        @test only(result.table).partner == "g"
        @test only(result.table).multiple_r ≈ reference[1] atol=1e-13 rtol=0
        @test only(result.table).r_squared ≈ reference[1]^2 atol=1e-13 rtol=0
        @test labels[result.block_indices] == ["cat:2", "cat:3"]
        partner = only(result.partner_indices)
        correlations = covariance[partner, block] ./ sqrt.(covariance[partner,partner] .* diag(covariance)[block])
        @test correlations ≈ reference[2:end] atol=1e-13 rtol=0
    end
end
