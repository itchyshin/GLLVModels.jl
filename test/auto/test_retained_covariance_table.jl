using DelimitedFiles: readdlm
using GLLVModels
using Statistics: std
using Test

@testset "Retained Gaussian unit covariance table" begin
    csv = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-unit-effect-sd.csv")
    data, _ = readdlm(csv, ',', Float64; header=true)
    labels = ["a", "b", "c", "d"]
    units = Int.(data[:, 1])
    responses = data[:, 2:5]
    long = (; unit=repeat(units, 4), response=repeat(labels; inner=length(units)),
              value=vec(responses))
    fit = gllvm(@formula(value ~ 1), long;
                unit=:unit, response=:response, K=1, pervar=true, keep_data=true,
                fixed_residual_sd=max(1e-3 * std(long.value), 1e-6))
    total = extract_Sigma_table(fit; entries=:diag)
    shared = extract_Sigma_table(fit; part=:shared, entries=:diag)
    unique = extract_Sigma_table(fit; part=:unique)
    @test getproperty.(total, :trait_i) == labels
    @test getproperty.(total, :estimate) ≈
        getproperty.(shared, :estimate) .+ getproperty.(unique, :estimate)
    @test all(>(0), getproperty.(unique, :estimate))
    @test_throws ArgumentError extract_Sigma_table(fit; level=:unit_obs)
end
