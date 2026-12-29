using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using GLLVModels: modelmatrix, modelframe

out = only(ARGS)
read_table(file, type) = readdlm(joinpath(out, file), ',', type; header = true)
K, headings = read_table("kernel.csv", Float64)
labels = String.(vec(headings))
measurement(x) = x isa Real ? Float64(x) : missing
training(file) = begin
    raw, _ = read_table(file, Any)
    (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), x_var = Float64.(raw[:, 7]),
       value = measurement.(raw[:, 5]))
end
complete = training("varied-basis-complete-training.csv")
incomplete = training("varied-basis-missing-training.csv")
@testset "Missing and varying Gaussian response coefficients" begin
    for kind in ("iid", "kernel")
        if kind == "iid"
            formula = :(value ~ 1 + x_var + column_coef(1 + x_var | response))
            options = (;)
        else
            formula = :(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58))
            options = (; kernel_env = (; K), kernel_labels = labels)
        end
        summaries, _ = read_table("varied-$kind-stats.csv", Any)
        for (i, key) in enumerate(("complete", "drop", "include"))
            input = i == 1 ? complete : incomplete
            input = map(reverse, input)
            policy = key == "include" ? "include" : "drop"
            fit = gllvm(formula, input; options..., missing = miss_control(response = policy))
            oracle = Float64.(summaries[i, 2:end])
            Sigma = [oracle[5] oracle[6]; oracle[6] oracle[7]]
            @test fit.converged
            @test loglikelihood(fit) ≈ oracle[1] atol = 2e-7
            @test nobs(fit) == oracle[3]
            @test fit.sigma_eps ≈ oracle[4] atol = 2e-6
            @test extract_Sigma(fit).Sigma ≈ Sigma atol = 2e-5
            @test length(fitted(fit)) == oracle[8]
            @test count(ismissing, fit.training.columns.value) == (key == "include" ? 21 : 0)
            @test length(modelframe(fit).value) == nobs(fit)
            @test propertynames(modelframe(fit)) == (:value, :x_var)
            expected_design, _ = read_table("varied-$kind-$key-design.csv", Any)
            design_by_key = Dict((Int(row[1]), String(row[2])) => Float64.(row[3:end])
                                 for row in eachrow(expected_design))
            present = .!ismissing.(fit.training.columns.value)
            observed_keys = zip(fit.training.columns.unit[present], fit.training.columns.response[present])
            @test modelmatrix(fit) ≈ reduce(hcat, [design_by_key[id] for id in observed_keys])' atol = 1e-12
            raw, _ = read_table("varied-$kind-$key-fitted.csv", Any)
            lookup = Dict((Int(raw[j, 1]), String(raw[j, 2])) => Float64(raw[j, 4]) for j in axes(raw, 1))
            ids = collect(zip(fit.training.columns.unit, fit.training.columns.response))
            expected_ids = key == "include" ? collect(zip(input.unit, input.response)) :
                [(u, r) for (u, r, v) in zip(input.unit, input.response, input.value) if !ismissing(v)]
            @test ids == expected_ids
            @test fitted(fit) ≈ [lookup[id] for id in ids] atol = 2e-5
            @test fitted(fit; type = "link") == fitted(fit)
            if key == "drop"
                shortened = map(column -> column[.!ismissing.(input.value)], input)
                @test loglikelihood(gllvm(formula, shortened; options...)) ≈ loglikelihood(fit) atol = 1e-9
            end
            println(kind, " ", key, " likelihood difference=", abs(loglikelihood(fit) - oracle[1]),
                    " maximum fitted difference=", maximum(abs, fitted(fit) - [lookup[id] for id in ids]))
        end
    end
end

@testset "Wide missing Gaussian response coefficients" begin
    rows, headers = read_table("varied-wide-missing.csv", Any)
    keys_used = Tuple(Symbol.(vec(headers)))
    cols = Tuple(j == 1 ? Int.(rows[:, j]) : measurement.(rows[:, j]) for j in axes(rows, 2))
    wide = NamedTuple{keys_used}(cols)
    metadata = first(readdlm(joinpath(out, "wide-reference-interleaved", "metadata.csv"), ',', String; header = true))
    column_data = (; response = metadata[:, 1], pathway = metadata[:, 2])
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    formula = :($lhs ~ 0 + pathway + pathway & x + kernel_coef(1 + x | response, K = K, rho = 0.58))
    for policy in ("drop", "include")
        fit = gllvm(formula, wide; column_data, missing = miss_control(response = policy),
                    kernel_env = (; K), kernel_labels = labels)
        oracle, _ = read_table("varied-wide-$policy-fit.csv", Float64)
        raw, _ = read_table("varied-wide-$policy-fitted.csv", Any)
        fitted_ids = collect(zip(fit.training.columns.unit, fit.training.columns.response))
        @test loglikelihood(fit) ≈ oracle[1] atol = 2e-7
        @test nobs(fit) == oracle[2]
        @test length(modelframe(fit).value) == nobs(fit)
        @test fitted_ids == collect(zip(Int.(raw[:, 1]), String.(raw[:, 2])))
        @test fitted(fit) ≈ Float64.(raw[:, 3]) atol = 2e-5
        println("wide ", policy, " maximum fitted difference=", maximum(abs, fitted(fit) - Float64.(raw[:, 3])))
    end
end
