using DelimitedFiles, GLLVModels, LinearAlgebra, Test

out = only(ARGS)
data = first(readdlm(joinpath(out, "training.csv"), ',', Any; header = true))
K, heading = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
labels = String.(vec(heading))
long = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]),
        x = Float64.(data[:, 3]), z = Float64.(data[:, 4]),
        value = Float64.(data[:, 5]), y_slope = Float64.(data[:, 6]))
models = [
    "slope" => :(y_slope ~ 0 + response + kernel_slope(x + z | response, K = K, name = "env")),
    "slope_as_coef" => :(y_slope ~ 0 + response + kernel_coef(0 + x + z | response, K, "env", 1)),
    "fixed_coef" => :(value ~ 1 + x + kernel_coef(1 + x | response, K; name = "env", rho = 0.58)),
    "diagonal_coef" => :(value ~ 1 + x + kernel_coef(1 + x || response; K = K, name = "env", rho = 0.58)),
    "estimated_coef" => :(value ~ 1 + x + kernel_coef(1 + x | response, K, name = "env")),
]
options = (; kernel_env = (; K), kernel_labels = labels)
@testset "Public response kernels" begin
    for (name, formula) in models
        fit = gllvm(formula, long; options...)
        result = extract_Sigma(fit)
        S = first(readdlm(joinpath(out, name * "-basis-covariance.csv"), ',', Float64; header = true))
        oracle = vec(first(readdlm(joinpath(out, name * "-fit.csv"), ',', Float64; header = true)))
        @test loglikelihood(fit) ≈ oracle[1] atol = 1e-8
        @test fit.sigma_eps ≈ oracle[2] atol = 2e-6
        @test result.Sigma ≈ S atol = 1e-5
        @test length(coef(fit)) == oracle[4]
        @test nobs(fit) == length(long.value)
        @test fit.converged
        @test result.source == (type = "kernel", grouping = "response", labels, name = "env", scale = "as_supplied")
        if name == "slope"
            @test result.level == :column_slope
            @test result.predictors == ["x", "z"]
        else
            @test result.level == :column_coef
            @test result.basis == (name == "slope_as_coef" ? ["x", "z"] : ["(Intercept)", "x"])
            @test result.rho ≈ oracle[3] atol = 1e-5
            @test result.rho_status == (name == "estimated_coef" ? "estimated" : "fixed")
            @test result.K_rho ≈ result.rho * K + (1 - result.rho) * Diagonal(diag(K))
        end
        println(name, " likelihood error=", abs(loglikelihood(fit) - oracle[1]),
                " covariance error=", maximum(abs, result.Sigma - S), " gradient=", fit.gradient_norm)
    end
    formula = last(models[3])
    reversed = reverse(eachindex(labels))
    @test loglikelihood(gllvm(formula, long; kernel_env = (; K = K[reversed, reversed]),
                             kernel_labels = labels[reversed])) ≈
          loglikelihood(gllvm(formula, long; options...)) atol = 1e-10
    @test_throws ArgumentError gllvm(formula, long; kernel_env = (; K), kernel_labels = fill("r01", length(labels)))
    @test_throws ArgumentError gllvm(formula, (; long..., response = fill("r01", length(long.value))); options...)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + kernel_coef(1 + x | response, K, rho = 0.5)),
                                     long; options...)
    @test_throws ArgumentError gllvm(:(value ~ 1 + kernel_slope(1 + x | response, K = K)), long; options...)
    @test_throws ArgumentError gllvm(formula, long; options..., family = GLLVModels.Poisson())
end
