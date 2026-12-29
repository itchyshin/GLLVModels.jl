using DelimitedFiles, GLLVModels, Test

fixture, oracle = ARGS
csv(path) = readdlm(path, ',', Any; header = true)
cells, _ = csv(fixture)
values = Union{Missing,Float64}[v == "NA" ? missing : Float64(v) for v in cells[:, 3]]
data = (; unit = Int.(cells[:, 1]), response = String.(cells[:, 2]),
         value = values, x = Float64.(cells[:, 4]))

function check_rows(actual, file)
    expected, names = csv(joinpath(oracle, file))
    @test string.(collect(keys(actual))) == vec(names)
    @test length(actual.status) == size(expected, 1)
    continuous = Set((:cdf_lower, :cdf_upper, :u, :residual))
    for (j, key) in pairs(keys(actual))
        column = getproperty(actual, key)
        if key in continuous
            mask = expected[:, j] .== "NA"
            @test ismissing.(column) == mask
            @test maximum(abs, column[.!mask] .- Float64.(expected[.!mask, j])) < 2e-5
        else
            @test column == expected[:, j]
        end
    end
end

@testset "Pinned Gaussian residual tables and Q–Q points" begin
    fit = gllvm(@formula(value ~ 1 + x), data; response = :response, unit = :unit,
                K = 0, keep_data = true)
    @test fit.converged
    report = residuals(fit; type = "randomized_quantile", seed = 412)
    rows = diagnostic_table(report)
    check_rows(rows, "residual-rows.csv")
    @test getproperty(rows, Symbol(".row")) == 1:180
    @test diagnostic_table(report; table = "row_status") ==
        (; status = ["missing_response", "ok"], n = [20, 160])
    rows.trait[1] = "discard"
    @test first(diagnostic_table(report).trait) == "a"
    selected = diagnostic_table(residuals(fit; response = "b", scale = "uniform", seed = 412))
    check_rows(selected, "selected-uniform.csv")
    @test isequal(selected, diagnostic_table(residuals(fit; trait = :b, scale = :uniform, seed = 412)))
    @test_throws ArgumentError residuals(fit; response = "unknown")
    @test_throws ArgumentError residuals(fit; response = "a", trait = "b")
    @test_throws ArgumentError residuals(fit; scale = "link")
    @test_throws ArgumentError diagnostic_table(report; table = :unknown)

    health = check_gllvmTMB(fit; format = :table)
    pinned, columns = csv(joinpath(oracle, "qq-check_gllvmTMB.csv"))
    @test string.(collect(keys(health))) == vec(columns)
    @test length(health.component) == 5
    for (i, name) in pairs(health.component)
        r = only(findall(==(name), pinned[:, 1]))
        @test health.status[i] == pinned[r, 2] == "PASS"
        threshold = pinned[r, 4]
        if threshold isa Number
            @test parse(Float64, health.threshold[i]) == threshold
        else
            @test health.threshold[i] == string(threshold)
        end
    end
    @test parse(Float64, health.value[4]) ≈ Float64(pinned[7, 3]) atol = 5e-4
    @test parse(Float64, last(health.value)) ≈ Float64(pinned[end, 3]) atol = 5e-4
    @test diagnostic_table(report; table = :check_gllvmTMB) == health
    @test diagnostic_table(report; table = :fit_health_status) == (; status = ["PASS"], n = [5])

    plot = predictive_check(fit; type = "rq_qq", seed = 412)
    check_rows(diagnostic_table(plot), "qq-data.csv")
    expected, _ = csv(joinpath(oracle, "qq-points.csv"))
    for panel in plot.panels
        idx = expected[:, 1] .== panel.label
        @test panel.theoretical ≈ Float64.(expected[idx, 2]) atol = 1e-12
        @test maximum(abs, panel.sample .- Float64.(expected[idx, 3])) < 2e-5
    end
    svg = repr(MIME"image/svg+xml"(), plot)
    @test length(findall("<circle ", svg)) == 160
    @test length(findall("<line ", svg)) == 3
    @test occursin("Missing responses omitted: 20", svg)
    @test !occursin(r"NaN|Inf", svg)
    write(joinpath(oracle, "gaussian-masked-qq.svg"), svg)
end

@testset "Wide Gaussian native residual matrix" begin
    good = findall(!ismissing, data.value)
    a = Float64.(data.value[good[1:40]])
    b = Float64.(data.value[good[41:80]])
    wide = gllvm(:(responses(a, b) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                 (; unit = collect(1:40), a, b); unit = :unit)
    matrix = residuals(wide)
    @test size(matrix) == (2, 40)
    @test matrix == residuals(wide.fit, wide.responses; X = wide.design)
    rows = diagnostic_table(residuals(wide; type = :randomized_quantile))
    @test rows.trait == repeat(["a", "b"], 40)
    @test rows.residual ≈ vec(matrix) atol = 1e-12
    @test all(ismissing, rows.seed)
    @test diagnostic_table(predictive_check(wide); table = :row_status) ==
        (; status = ["ok"], n = [80])
end
