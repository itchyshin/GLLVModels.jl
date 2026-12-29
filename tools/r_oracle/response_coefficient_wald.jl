using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using Distributions: Normal, quantile

source, oracle = ARGS
raw, _ = readdlm(joinpath(source, "varied-basis-missing-training.csv"), ',', Any; header = true)
data = (; unit = Int.(raw[:, 1]), response = string.(raw[:, 2]),
        x_var = Float64.(raw[:, 7]), value = [v isa Real ? Float64(v) : missing for v in raw[:, 5]])
K, header = readdlm(joinpath(source, "kernel.csv"), ',', Float64; header = true)
kernel_labels = String.(vec(header))
cases = (
    ("iid", :(value ~ 1 + x_var + column_coef(1 + x_var | response)), (;)),
    ("kernel", :(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58)),
        (; kernel_env = (; K), kernel_labels)),
    ("slope", :(value ~ 1 + x_var + kernel_slope(x_var | response, K = K)),
        (; kernel_env = (; K), kernel_labels)),
)
selectors = (("all", nothing, [1, 2]), ("numeric", [2, 1, 2], [2, 1, 2]),
             ("terms", ["x_var", "(Intercept)", "x_var"], [2, 1, 2]),
             ("target", ["b_fix[2]", "b_fix[1]", "b_fix[2]"], [1, 2]))
@testset "Paired Gaussian response-coefficient Wald intervals" begin
    for (kind, formula, options) in cases, policy in ("drop", "include")
        fit = gllvm(formula, data; options..., se = true, unit = :unit, response = :response,
                    missing = miss_control(response = policy))
        @test fit.converged
        @test nobs(fit) == 267
        estimates = coef(fit)
        width = quantile(Normal(), 0.95) .* sqrt.(diag(vcov(fit)))
        direct = hcat(estimates - width, estimates + width)
        for (name, selector, indices) in selectors
            file = joinpath(oracle, "$kind-$policy-$name.tsv")
            target, _ = readdlm(file, '\t', Any; header = true)
            interval = confint(fit, selector; level = 0.9, method = "wald")
            @test interval.rownames == string.(target[:, 1])
            @test interval.colnames == ("5.0 %", "95.0 %")
            @test Matrix(interval) ≈ direct[indices, :] atol = 1e-12
            ref = Float64.(target[:, 2:3])
            @test Matrix(interval) ≈ ref atol = 4e-6
            @info "Paired fixed Wald" kind policy name gap=maximum(abs, Matrix(interval) - ref)
        end
    end
    _, formula, options = first(cases)
    point = gllvm(formula, data; options..., unit = :unit, response = :response,
                  missing = miss_control(response = "include"))
    @test nobs(point) == 267
    @test_throws ArgumentError confint(point)
end
