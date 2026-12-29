using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using Distributions: Binomial, Poisson
using StatsModels: @formula, confint, nobs, stderror, vcov

reference, poisson, binomial = ARGS

function fixture_long(directory, outcome)
    values, _ = readdlm(joinpath(directory, "long.csv"), ',', Any; header = true)
    columns = (; unit = Int.(values[:, 1]), response = string.(values[:, 2]))
    measurements = [value == "NA" ? missing : Int(value) for value in values[:, 3]]
    if outcome === :poisson
        return merge(columns, (; count = measurements))
    end
    failures = [value == "NA" ? missing : Int(value) for value in values[:, 4]]
    return merge(columns, (; value = measurements, failure = failures))
end

@testset "Wald inference from retained long fits" begin
    for (tag, directory, family, formula) in (
        ("poisson", poisson, Poisson(), @formula(count ~ 1)),
        ("grouped-binomial", binomial, Binomial(), :(cbind(value, failure) ~ 1)),
    )
        @testset "$tag" begin
            grouped = tag == "grouped-binomial"
            data = fixture_long(directory, grouped ? :binomial : :poisson)
            fit = gllvm(formula, data; family, response = :response, unit = :unit, K = 1,
                        keep_data = true, missing = miss_control(response = "include"))
            @test fit.fit.converged
            @test nobs(fit) == (grouped ? 353 : 355)
            @test any(ismissing, fit.responses)
            if grouped
                @test length(unique(skipmissing(fit.trials))) > 2
            end

            counts, stored = GLLVModels._retained_response_data(fit.fit, fit.responses, fit.trials)
            native = vcov(fit.fit, counts; parm = ["beta[$i]" for i in 1:3], stored...)
            covariance = vcov(fit)
            named = vcov(fit; format = :matrix)
            rows, _ = readdlm(joinpath(reference, "$tag-vcov.csv"), ',', Any; header = true)
            labels = unique(string.(rows[:, 1]))
            @test named.rownames == labels
            @test named.colnames == Tuple(labels)
            @test covariance == Matrix(named) == native
            expected = Dict((string(row[1]), string(row[2])) => Float64(row[3]) for row in eachrow(rows))
            for (i, a) in enumerate(labels), (j, b) in enumerate(labels)
                @test named[i, j] ≈ expected[(a, b)] atol=3e-6 rtol=0
            end
            @test size(vcov(fit; parm = nothing)) == (6, 6)
            scale = sqrt.(diag(covariance))
            correlation = vcov(fit; corr = true, format = :matrix)
            @test correlation.rownames == collect(correlation.colnames)
            @test Matrix(correlation) ≈ covariance ./ (scale * scale') atol=1e-14 rtol=0
            rcor, _ = readdlm(joinpath(reference, "$tag-correlation.csv"), ',', Any; header = true)
            for (a, b, r) in eachrow(rcor)
                i = only(findall(==(a), labels))
                j = only(findall(==(b), labels))
                @test correlation[i, j] ≈ r atol=5e-5 rtol=0
            end

            rse, _ = readdlm(joinpath(reference, "$tag-fixed-working-se.csv"), ',', Any; header = true)
            @test stderror(fit) == scale
            @test maximum(abs, scale - Float64.(rse[1:3, 3])) < 1e-5
            @test stderror(fit; parm = "beta[1]") == scale[1:1]
            native_interval = confint(fit; parm = "beta[1]")
            @test native_interval == confint(fit; method = :wald, parm = "b_fix[1]")
            got = confint(fit; method = "wald", parm = "b_fix[1]", format = :matrix)
            wanted, header = readdlm(joinpath(reference, "$tag-wald-b_fix1.csv"), ',', Any; header = true)
            @test got.rownames == string.(wanted[:, 1])
            @test got.colnames == Tuple(string.(vec(header)[2:end]))
            @test maximum(abs, Matrix(got) - Float64.(wanted[:, 2:end])) < 3e-5
            repeated = confint(fit, ["b_fix[2]", "b_fix[1]", "b_fix[2]"]; format = :matrix)
            @test repeated.rownames == ["b_fix[1]", "b_fix[2]"]
            @test_throws ArgumentError confint(fit; parm = "b_fix[4]", format = :matrix)
            @test_throws ArgumentError vcov(fit; mask = nothing)
            @test_throws ArgumentError stderror(fit; N = fit.trials)
            @test_throws ArgumentError confint(fit; y = fit.responses)
        end
    end
end
