# Compare the existing matrix-formula standard errors with R's deferred result.
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

input, oracle = ARGS
data, header = readdlm(input, ',', Float64; header = true)
@assert vec(header) == ["id", "a", "b", "c"]
table = (; id = Int.(data[:, 1]), a = data[:, 2], b = data[:, 3], c = data[:, 4])
Y = permutedims(data[:, 2:4])
formula = @formula(value ~ 1)
fit = gllvm(formula, Y, NamedTuple(); K = 1)
X = zeros(3, size(Y, 2), 3)
for i in 1:3
    X[i, :, i] .= 1.0
end
reference = readdlm(oracle, ',', Any; skipstart = 1)
expected = Float64.(reference[:, 2])

@testset "Fixed-effect standard errors versus deferred R covariance" begin
    native = standard_errors(fit, Y; X)
    @test fit.converged && native.pd_hessian
    @test reference[:, 1] == ["traita", "traitb", "traitc"]
    @test native.term[1:3] == ["beta[1]", "beta[2]", "beta[3]"]
    @test native.estimate[1:3] == coef(fit)
    @test native.se[1:3] ≈ expected atol = 1e-6 rtol = 0
    wide = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), table; unit = :id)
    @test sqrt.(diag(vcov(wide; parm = :fixed))) ≈ expected atol = 1e-6 rtol = 0
    from_wide = standard_errors(wide)
    @test from_wide == standard_errors(wide.fit, wide.responses; X = wide.design)
    @test from_wide.se[1:3] ≈ expected atol = 1e-6 rtol = 0
    long = (unit = repeat(table.id; inner = 3), response = repeat(["a", "b", "c"], length(table.id)),
            value = vec(Y))
    retained = gllvm(formula, long; unit = :unit, response = :response, K = 1, keep_data = true)
    @test standard_errors(retained) == native
    @test_throws ArgumentError standard_errors(fit)
    @test standard_errors(wide).se == from_wide.se
    @info "Maximum fixed-effect SE difference" gap = maximum(abs, native.se[1:3] - expected)
end
