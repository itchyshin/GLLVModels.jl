using DelimitedFiles: readdlm
using GLLVModels: extract_cutpoints, gllvm, modelframe, terms, zi_binomial
using Test: @test, @testset

@testset "Long zero-inflated binomial training frame" begin
    file = joinpath(@__DIR__, "..", "fixtures", "zi_binomial_p1_data.csv")
    fixture = readdlm(file, ',', Int; skipstart=1)
    rows = fixture[fixture[:, 1] .<= 12, :]
    rows = rows[sortperm(collect(eachrow(rows)); by=row -> (row[1], row[2])), :]
    data = (;
        location = reverse(rows[:, 1]),
        outcome = reverse(string.(rows[:, 2])),
        successes = reverse(rows[:, 3]),
        total = reverse(rows[:, 4]),
    )
    fit = gllvm(:(cbind(successes, total - successes) ~ 1), data;
                response=:outcome, unit=:location, family=zi_binomial(), K=1, iterations=1)
    frame = modelframe(fit)
    @test keys(frame) == (:successes, :total, :outcome)
    @test frame.successes == rows[:, 3]
    @test extract_cutpoints(fit; format=:r) ==
        (; trait=String[], cutpoint_index=Int[], cutpoint_label=String[],
           tau_estimate=Float64[], tau_se=Float64[])
    @test frame.total == rows[:, 4]
    @test frame.outcome == string.(rows[:, 2])
    @test terms(fit).lhs.exorig == :(cbind(successes, total - successes))
    @test first(modelframe(fit; format=:r_table)) == hcat(rows[:, 3], rows[:, 4] - rows[:, 3])
end
