using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
read_table(file, type) = readdlm(joinpath(out, file), ',', type; header = true)
K, headings = read_table("kernel.csv", Float64)
raw, _ = read_table("varied-basis-missing-training.csv", Any)
data = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]), x_var = Float64.(raw[:, 7]),
        value = map(x -> x isa Real ? Float64(x) : missing, raw[:, 5]))
options = (; kernel_env = (; K), kernel_labels = String.(vec(headings)))
@testset "Pinned R missing response-column slope" begin
    formula = :(value ~ 1 + x_var + kernel_slope(x_var | response, K = K))
    for policy in ("drop", "include")
        fit = gllvm(formula, data; options..., missing = miss_control(response = policy))
        expected, _ = read_table("varied-slope-$policy-fit.csv", Float64)
        rows, _ = read_table("varied-slope-$policy-fitted.csv", Any)
        @test loglikelihood(fit) ≈ expected[1] atol = 2e-7
        @test nobs(fit) == expected[2]
        @test only(extract_Sigma(fit; level = "column_slope").Sigma) ≈ expected[3] atol = 2e-6
        @test collect(zip(fit.training.columns.unit, fit.training.columns.response)) ==
              collect(zip(Int.(rows[:, 1]), String.(rows[:, 2])))
        @test fitted(fit) ≈ Float64.(rows[:, 3]) atol = 2e-5
    end
end
