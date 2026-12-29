using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using GLLVModels: coefnames

out = only(ARGS)
K, kernel_heading = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
labels = String.(vec(kernel_heading))
table(file, eltype) = readdlm(file, ',', eltype; header = true)
@testset "Wide and long response metadata through gllvm" begin
    for layout in ("interleaved", "contiguous")
        path = joinpath(out, "wide-reference-" * layout)
        wide_rows, heading = table(joinpath(path, "wide.csv"), Float64)
        wide = NamedTuple{Tuple(Symbol.(vec(heading)))}(Tuple(eachcol(wide_rows)))
        meta, _ = table(joinpath(path, "metadata.csv"), String)
        column_data = (; response = reverse(meta[:, 1]), pathway = reverse(meta[:, 2]))
        n = length(wide.unit)
        long = (; unit = repeat(wide.unit, length(labels)), response = repeat(labels; inner = n),
                x = repeat(wide.x, length(labels)), value = vec(wide_rows[:, 3:end]))
        wide_lhs = Expr(:call, :responses, Symbol.(labels)...)
        options = (; column_data, kernel_labels = labels, kernel_env = (; K))
        for diagonal in (false, true), estimate in (false, true)
            key = (diagonal ? "diagonal" : "full") * (estimate ? "-estimated" : "-fixed")
            basis = diagonal ? :(1 + x || response) : :(1 + x | response)
            rho = estimate ? :nothing : 0.58
            marker = :(kernel_coef($basis, K = K, name = "env", rho = $rho))
            wide_formula = :($wide_lhs ~ 0 + pathway + (x:pathway) + $marker)
            long_formula = :(value ~ 0 + pathway + x & pathway + $marker)
            fw = gllvm(wide_formula, wide; options...)
            fl = gllvm(long_formula, long; options..., unit = :unit, response = :response)
            quantities, _ = table(joinpath(path, key * "-fit.csv"), Float64)
            covariance, _ = table(joinpath(path, key * "-basis-covariance.csv"), Float64)
            expected_design, names = table(joinpath(path, key * "-design.csv"), Float64)
            fitted_labels, frame, measured, wrapped = GLLVModels._response_kernel_frame(
                wide_lhs, wide, nothing, nothing, :response)
            order = sortperm(collect(zip(frame.response, frame.unit)))
            cols, metadata = GLLVModels._response_kernel_metadata(
                map(column -> column[order], frame), column_data, :response, fitted_labels)
            design, fixed_names = GLLVModels._response_kernel_design(
                [0, :pathway, :(x:pathway)], cols, metadata, :response, wrapped;
                contrasts = Dict{Symbol,Any}())
            @test design == expected_design
            @test fixed_names == String.(vec(names))
            @test coefnames(fw) == coefnames(fl) == fixed_names
            @test loglikelihood(fw) ≈ quantities[1] atol = 1e-6
            @test extract_Sigma(fw).rho ≈ quantities[2] atol = 2e-5
            @test extract_Sigma(fw).Sigma ≈ covariance atol = 2e-5
            @test nobs(fw) == length(frame[measured])
            @test fw.converged && fl.converged
            @test loglikelihood(fw) ≈ loglikelihood(fl) atol = 1e-10
            @test coef(fw) ≈ coef(fl) atol = 1e-10
            @test extract_Sigma(fw) == extract_Sigma(fl)
            println(layout, " ", key, " likelihood delta=", abs(loglikelihood(fw) - quantities[1]),
                    " rho=", extract_Sigma(fw).rho)
        end
    end
end
