using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using GLLVModels: coefnames

out = only(ARGS)
read_table(file, type) = readdlm(file, ',', type; header = true)
reference = joinpath(out, "wide-reference-interleaved")
wide_rows, heading = read_table(joinpath(reference, "wide.csv"), Float64)
wide = NamedTuple{Tuple(Symbol.(vec(heading)))}(Tuple(eachcol(wide_rows)))
meta, _ = read_table(joinpath(reference, "metadata.csv"), String)
labels = meta[:, 1]
column_data = (; response = reverse(labels), pathway = reverse(meta[:, 2]))
long = (; unit = repeat(wide.unit, length(labels)), response = repeat(labels; inner = length(wide.unit)),
        x = repeat(wide.x, length(labels)), value = vec(wide_rows[:, 3:end]))
wide_lhs = Expr(:call, :responses, Symbol.(labels)...)

@testset "Pinned R ordinary IID response coefficients" begin
    for diagonal in (false, true)
        kind = diagonal ? "diag" : "full"
        basis = diagonal ? :(1 + x || response) : :(1 + x | response)
        wide_formula = :($wide_lhs ~ 0 + pathway + pathway & x + column_coef($basis))
        long_formula = :(value ~ 0 + pathway + pathway & x + column_coef($basis))
        fw = gllvm(wide_formula, wide; unit = :unit, column_data)
        fl = gllvm(long_formula, long; unit = :unit, response = :response, column_data)
        values, _ = read_table(joinpath(out, "iid-$kind-stats.csv"), Float64)
        expected_fixed, _ = read_table(joinpath(out, "iid-$kind-fixed.csv"), Any)
        expected_covariance, _ = read_table(joinpath(out, "iid-$kind-covariance.csv"), Float64)
        result = extract_Sigma(fw; level = "column_coef")
        @test fw.converged && fl.converged
        @test loglikelihood(fw) ≈ values[1] atol = 2e-6
        @test fw.sigma_eps ≈ values[2] atol = 2e-6
        @test nobs(fw) == values[3]
        @test dof(fw) == values[4]
        @test coefnames(fw) == String.(expected_fixed[:, 1])
        @test coef(fw) ≈ Float64.(expected_fixed[:, 2]) atol = 2e-5
        @test result.Sigma ≈ expected_covariance atol = 2e-5
        @test result.basis == ["(Intercept)", "x"]
        @test result.source == (type = "iid", grouping = "response", labels)
        @test result.rho === nothing && result.K_rho === nothing
        @test result.rho_status == "not_applicable"
        @test result.part === (diagonal ? :indep : :dep)
        @test loglikelihood(fw) ≈ loglikelihood(fl) atol = 1e-10
        @test coef(fw) ≈ coef(fl) atol = 1e-10
        @test result == extract_Sigma(fl)
        if diagonal
            @test iszero(result.Sigma[1, 2])
        end
        println(kind, " likelihood error=", abs(loglikelihood(fw) - values[1]),
                " covariance error=", maximum(abs, result.Sigma - expected_covariance))
    end
end
