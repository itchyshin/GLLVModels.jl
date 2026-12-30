# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
unit = data[:, 4]
labels = ["t1", "t2", "t3"]
formula = :(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=false))
@testset "Wide and long Poisson quadrature formulas" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(permutedims(data[:, 1:3]))
        if scenario == "masked"
            Y[2, 3] = Y[1, 6] = missing
            Y[:, end] .= missing
        end
        wide = (; t1=Y[1,:], t2=Y[2,:], t3=Y[3,:], unit)
        long = (; unit=repeat(unit, length(labels)),
                response=repeat(labels, inner=length(unit)), value=vec(permutedims(Y)))
        wide_fit = gllvm(formula, wide; unit=:unit, family=GLLVModels.Poisson(), aghq=15)
        long_fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
                         family=GLLVModels.Poisson(), K=1, aghq=15)
        for fit in (wide_fit, long_fit)
            @test fit.converged && fit.integration.actual === :aghq
            @test fit.integration.k == 15
            @test nobs(fit) == count(!ismissing, Y)
            @test fit.integration.data.mask == .!ismissing.(Y)
        end
        @test loglikelihood(wide_fit) ≈ loglikelihood(long_fit) atol=1e-10 rtol=0
        @test bic(wide_fit) ≈ bic(long_fit) atol=2e-10 rtol=0
        @test predict(wide_fit, Y; type=:link) ≈ predict(long_fit, Y; type=:link) atol=1e-8 rtol=0
        reference, _ = readdlm(joinpath(ARGS[2], "$scenario-link.tsv"), '\t', Any; header=true)
        r_link = Dict((Int(row[1]), String(row[2])) => Float64(row[3]) for row in eachrow(reference))
        expected = [r_link[(u, label)] for label in labels, u in unit]
        @test length(r_link) == length(Y) == length(expected)
        gap = maximum(abs, predict(wide_fit, Y; type=:link) - expected)
        @test gap < 1e-5
        r_mean = Dict((Int(row[1]), String(row[2])) => Float64(row[4]) for row in eachrow(reference))
        expected_mean = [r_mean[(u, label)] for label in labels, u in unit]
        responses, units = labels, string.(unit)
        for fit in (wide_fit, long_fit)
            linked = predict(fit; type="link")
            @test linked == predict(fit, Y; type=:link) == fitted(fit; type=:link)
            @test predict(fit) == fitted(fit) == predict(fit; y=Y)
            @test fitted(fit) ≈ expected_mean atol=6e-5 rtol=0
            @test predict(fit) ≈ exp.(linked) atol=1e-14 rtol=0
            named = fitted(fit; format=:r_matrix, response_names=responses, unit_names=units)
            @test Matrix(named) == fitted(fit)
            @test named.rownames == responses && named.colnames == Tuple(units)
            rows = predict(fit; type=:link, format=:r_table, response_names=responses, unit_names=units)
            @test rows.unit == repeat(units, inner=length(labels))
            @test rows.trait == repeat(labels, outer=length(units))
            @test rows.est == vec(linked)
            if scenario == "masked"
                @test linked[:, end] == fit.β
            end
            @test_throws ArgumentError predict(fit; newdata=wide)
            @test_throws ArgumentError predict(fit; mask=trues(size(Y)))
        end
        println(scenario, " retained positions: ", length(Y), ", link gap: ", gap,
                ", mean gap: ", maximum(abs, fitted(wide_fit) - expected_mean))
    end
    wide = (; t1=data[:,1], t2=data[:,2], t3=data[:,3], unit)
    omitted = gllvm(formula, wide; unit=:unit, family=GLLVModels.Poisson())
    explicit = gllvm(formula, wide; unit=:unit, family=GLLVModels.Poisson(), aghq=false)
    @test omitted.integration === explicit.integration === nothing
    @test loglikelihood(omitted) == loglikelihood(explicit)
    Y = permutedims(data[:, 1:3])
    @test predict(omitted; y=Y) == predict(omitted, Y) == fitted(omitted; y=Y)
    @test_throws ArgumentError predict(omitted)
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, family=GLLVModels.Normal(), aghq=15)
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, family=GLLVModels.Poisson(), aghq=0)
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, family=GLLVModels.Poisson(), aghq=15, weights=fill(2, length(unit)))
    unique_formula = :(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=true))
    @test_throws ArgumentError gllvm(unique_formula, wide; unit=:unit, family=GLLVModels.Poisson(), aghq=15)
end
