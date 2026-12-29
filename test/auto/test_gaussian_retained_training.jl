using DelimitedFiles, GLLVModels, Test

@testset "Retained Gaussian fitted values preserve source rows" begin
    file = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-model-comparison.csv")
    data = readdlm(file, ',', Float64; skipstart = 1)
    units = Int.(data[:, 1])
    ids = repeat(units, 3)
    responses = repeat(["a", "b", "c"]; inner = length(units))
    values = Vector{Union{Missing,Float64}}(vec(data[:, 2:4]))
    values[5] = missing
    values[ids .== 4] .= missing
    long = (unit = reverse(ids), response = reverse(responses), y = reverse(values))
    include_fit = gllvm(@formula(y ~ 1), long; K = 1, keep_data = true,
                        unit = :unit, response = :response, missing = miss_control(response = "include"))
    drop_fit = gllvm(@formula(y ~ 1), long; K = 1, keep_data = true,
                     unit = :unit, response = :response, missing = miss_control(response = "drop"))
    all_rows = predict(include_fit)
    measured = predict(drop_fit)
    mask = .!ismissing.(long.y)
    @test nobs(include_fit) == nobs(drop_fit) == count(mask)
    @test all_rows.unit == long.unit
    @test all_rows.response == long.response
    @test all(isfinite, all_rows.est)
    @test measured.unit == long.unit[mask]
    @test measured.response == long.response[mask]
    @test fitted(include_fit) == all_rows.est
    @test fitted(drop_fit; format = :table) == measured
    fresh = (unit = long.unit[.!mask], response = long.response[.!mask])
    @test all_rows.est[.!mask] ≈ predict(include_fit; newdata = fresh).est
    @test all_rows.est[long.unit .== 4] ≈ predict(include_fit; re_form = :zero).est[long.unit .== 4]
    training_se = predict(include_fit; se_fit = true)
    @test training_se.est == all_rows.est
    @test training_se.se_fit == predict(include_fit; re_form = :zero, se_fit = true).se_fit
    @test fitted(include_fit; se_fit = true) == (; est = all_rows.est, se_fit = training_se.se_fit)
    @test_throws ArgumentError predict(include_fit; newdata = fresh, se_fit = true)

    rank_zero = gllvm(@formula(y ~ 1), long; K = 0, keep_data = true,
                      unit = :unit, response = :response, β_fixed = [false, true, false],
                      missing = miss_control(response = "include"))
    pinned = predict(rank_zero; se_fit = true)
    @test pinned == predict(rank_zero; se_fit = true, re_form = :zero)
    pin_rows = pinned.response .== "b"
    @test all(iszero, pinned.est[pin_rows])
    @test all(iszero, pinned.se_fit[pin_rows])
    @test all(>(0), pinned.se_fit[.!pin_rows])

end
