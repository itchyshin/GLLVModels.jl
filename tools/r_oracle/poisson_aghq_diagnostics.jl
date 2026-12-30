# Arguments: counts.csv, pinned R output directory, SVG output directory.
using DelimitedFiles, GLLVModels, Test
using Distributions: Normal, Poisson, quantile, pdf, ccdf
using LinearAlgebra: SymTridiagonal, eigen
data = readdlm(ARGS[1], ',', Int; skipstart=1)
labels = ["t1", "t2", "t3"]
base = permutedims(data[:, 1:3])
readtable(file) = begin
    values, header = readdlm(joinpath(ARGS[2], file * ".tsv"), '\t', Any; header=true)
    Dict(Symbol(name) => values[:, i] for (i, name) in enumerate(header))
end
@testset "Poisson AGHQ conditional diagnostic tables" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Int,Missing}}(base)
        if scenario == "masked"
            Y[2, 3] = Y[1, 6] = missing
            Y[:, end] .= missing
        end
        fit = gllvm(@formula(value ~ 1), Y, (; unit=data[:, 4]); family=GLLVModels.Poisson(), K=1, aghq=15)
        @test fit.converged && fit.integration.actual === :aghq
        likelihood = parse(Float64, strip(read(joinpath(ARGS[2], scenario * "-likelihood.txt"), String)))
        @test loglikelihood(fit) ≈ likelihood atol=2e-6 rtol=0
        options = (; y=Y, response_names=labels, seed=420)
        full = diagnostic_table(residuals(fit; options...))
        target = readtable(scenario * "-full")
        @test getproperty(full, Symbol(".row")) == target[Symbol(".row")]
        @test full.trait == target[:trait]
        @test full.status == target[:status]
        measured = full.status .== "ok"
        @test sum(measured) == (scenario == "complete" ? 165 : 160)
        @test all(ismissing, full.residual[.!measured])
        @test full.observed[measured] == target[:observed][measured]
        for field in (:cdf_lower, :cdf_upper)
            actual = Float64.(getproperty(full, field)[measured])
            expected = Float64.(target[field][measured])
            println(scenario, " ", field, " max difference ", maximum(abs, actual - expected))
            @test maximum(abs, actual - expected) < 3e-5
        end
        selected = diagnostic_table(residuals(fit; options..., response="t2", scale=:uniform))
        normal_plot = predictive_check(fit; options..., response="t2")
        rendered = sprint(show, MIME"image/svg+xml"(), normal_plot)
        write(joinpath(ARGS[3], scenario * "-qq.svg"), rendered)
        @test all(==("t2"), selected.trait)
        @test selected.status == readtable(scenario * "-selected")[:status]
        panel = only(normal_plot.panels)
        points = readtable(scenario * "-points")
        @test panel.label == "t2"
        @test panel.sample ≈ sort(quantile.(Ref(Normal()), collect(skipmissing(selected.residual)))) atol=2e-13
        @test panel.theoretical ≈ Float64.(points[:x]) atol=2e-13 rtol=0
        @test panel.sample == sort(collect(skipmissing(diagnostic_table(normal_plot).residual)))
        @test occursin("t2", rendered)

        # Normal quadrature integrates the new unit score independently of simulation.
        nodes, vectors = eigen(SymTridiagonal(zeros(48), sqrt.(1:47)))
        weights = abs2.(vectors[1, :])
        marginal_rates = exp.(fit.β[2] .+ fit.Λ[2, 1] .* nodes)
        selected_counts = collect(skipmissing(Y[2, :]))
        keep = .!ismissing.(Y[2, :])
        conditional_rates = predict(fit, Y)[2, keep]
        observed = [count(==(k), selected_counts) for k in 0:4]
        push!(observed, count(>(4), selected_counts))
        for conditional in (true, false)
            mode = conditional ? "conditional" : "marginal"
            plots = predictive_check(fit; options..., response="t2", type=:rootogram,
                                     max_count=4, nsim=1000, condition_on_RE=conditional)
            bins = diagnostic_table(plots)
            ref = readtable("$scenario-rootogram-$mode")
            @test bins.observed == observed == ref[:observed]
            @test bins.count_label == string.(ref[:count_label])
            @test all(==(1000), bins.nsim)
            @test sum(bins.expected) ≈ length(selected_counts) atol=1e-13
            @test bins.root_diff == sqrt.(bins.observed) .- sqrt.(bins.expected)
            for (i, k) in enumerate(0:5)
                rates = conditional ? conditional_rates : marginal_rates
                laws = Poisson.(rates)
                pr = k == 5 ? ccdf.(laws, 4) : pdf.(laws, k)
                if !conditional
                    pr = fill(sum(weights .* pr), length(selected_counts))
                end
                mc_se = sqrt(sum(pr .* (1 .- pr)) / 1000)
                @test abs(bins.expected[i] - sum(pr)) < 6 * mc_se + 0.01
            end
            svg = sprint(show, MIME"image/svg+xml"(), plots)
            @test length(findall("class=\"count-bin\"", svg)) == 6
            write(joinpath(ARGS[3], "$scenario-rootogram-$mode.svg"), svg)
        end
    end
end
