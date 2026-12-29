using DelimitedFiles, GLLVModels, Test

source, reference = ARGS
function information_fixture(path)
    values, headings = readdlm(joinpath(source, path), ',', Any; header = true)
    fields = Tuple(Symbol.(vec(headings)))
    return NamedTuple{fields}(Tuple(collect.(eachcol(values))))
end

observed_value(value) = value isa Real ? Float64(value) : missing
masked = information_fixture("varied-basis-missing-training.csv")
complete = information_fixture("training.csv")
long = (; unit = Int.(masked.unit), response = String.(masked.trait),
        x_var = Float64.(masked.x_var), value = observed_value.(masked.value))
long_complete = (; unit = Int.(complete.unit), response = String.(complete.trait),
                 x = Float64.(complete.x), value = Float64.(complete.value))
values = information_fixture("varied-wide-missing.csv")
wide = merge(map(col -> observed_value.(col), values), (; unit = Int.(values.unit)))
K, header = readdlm(joinpath(source, "kernel.csv"), ',', Float64; header = true)
kernel_labels = String.(vec(header))
metadata = first(readdlm(joinpath(source, "wide-reference-interleaved", "metadata.csv"), ',', String; header = true))
column_data = (; response = metadata[:, 1], pathway = metadata[:, 2])
kernel = (; kernel_env = (; K), kernel_labels)
lhs = Expr(:call, :responses, Symbol.(kernel_labels)...)
models = Dict(
    "iid" => (:(value ~ 1 + x_var + column_coef(1 + x_var | response)), long, (;)),
    "dense" => (:(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58)), long, kernel),
    "independent" => (:(value ~ 1 + x_var + kernel_coef(1 + x_var || response, K = K, rho = 0.58)), long, kernel),
    "slope" => (:(value ~ 1 + x_var + kernel_slope(x_var | response, K = K)), long, kernel),
    "estimated" => (:(value ~ 1 + x + phylo_coef(1 + x | response, vcv = K)), long_complete, kernel),
    "wide" => (:($lhs ~ 0 + pathway + pathway & x + kernel_coef(1 + x | response, K = K, rho = 0.58)),
               wide, (; kernel..., column_data)),
)
expected, _ = readdlm(reference, '\t', Any; header = true)
@testset "Paired Gaussian response-coefficient information criteria" begin
    for row in eachrow(expected)
        kind, policy = row[1:2]
        measured, retained, parameters, residual = Int.(row[3:6])
        formula, data, options = models[kind]
        args = kind == "wide" ? options : (; options..., response = :response)
        fit = gllvm(formula, data; args..., unit = :unit,
                    missing = miss_control(response = policy))
        @test fit.converged
        @test nobs(fit) == measured == size(modelmatrix(fit), 1)
        @test length(fitted(fit)) == retained
        @test dof(fit) == parameters
        @test dof_residual(fit) == residual == measured - parameters
        values = [loglikelihood(fit), aic(fit), aic(fit; k = 3.5), bic(fit)]
        target = Float64.(row[7:10])
        @test values ≈ target atol = 2e-7 rtol = 0
        @test bic(fit) - aic(fit) ≈ (log(measured) - 2) * parameters
        @info "Response-coefficient criteria" kind policy measured retained gap=maximum(abs, values - target)
    end
end
