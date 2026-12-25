using GLLVModels, Test, Random, Distributions

# A response matrix can hold ordinary numbers under an abstract element type (a `Matrix{Any}`
# from a table or file reader, a `Matrix{Real}`). The typed fitters (signature
# `AbstractMatrix{<:Real}` / `{<:Integer}`) and the Gaussian route gave a raw `MethodError`.
# They now narrow such a matrix to its concrete type; a cell that is not a number is an
# `ArgumentError` naming the cell. A concretely typed `Y` takes the same path as before.
ll(f) = f isa GLLVModels.GllvmFit ? f.logLik : f.loglik

@testset "loose response matrix types in the typed fitters (1215)" begin
    Random.seed!(1215)
    p, n = 5, 30
    z = randn(n)
    L0 = [0.6, -0.4, 0.5, 0.3, -0.5]
    eta = 0.5 .+ L0 * z'
    Ycnt = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
    Ypos = exp.(eta .+ 0.3 .* randn(p, n))
    Yreal = eta .+ 0.5 .* randn(p, n)
    Yord = [clamp(round(Int, 2.5 + 1.2 * eta[t, s] + 0.8 * randn()), 1, 4) for t in 1:p, s in 1:n]

    fitters = [
        ("fit_ordinal_gllvm", Y -> fit_ordinal_gllvm(Y; K = 1), Yord),
        ("fit_ordinal_gllvm_pertrait", Y -> fit_ordinal_gllvm_pertrait(Y; K = 1), Yord),
        ("fit_zip_gllvm", Y -> fit_zip_gllvm(Y; K = 1), Ycnt),
        ("fit_zinb_gllvm", Y -> fit_zinb_gllvm(Y; K = 1), Ycnt),
        ("fit_hurdle_poisson_gllvm", Y -> fit_hurdle_poisson_gllvm(Y; K = 1), Ycnt),
        ("fit_hurdle_nb_gllvm", Y -> fit_hurdle_nb_gllvm(Y; K = 1), Ycnt),
        ("fit_studentt_gllvm", Y -> fit_studentt_gllvm(Y; K = 1), Yreal),
        ("fit_lognormal_gllvm", Y -> fit_lognormal_gllvm(Y; K = 1), Ypos),
        ("fit_poisson_gllvm_va", Y -> fit_poisson_gllvm_va(Y; K = 1), Ycnt),
        ("fit_gllvm, Normal", Y -> fit_gllvm(Y; family = Normal(), K = 1), Yreal),
        ("fit_gaussian_gllvm", Y -> fit_gaussian_gllvm(Y; K = 1), Yreal),
    ]
    for (name, f, Y0) in fitters
        @testset "$name" begin
            ref = f(Y0)
            @test isfinite(ll(ref))
            for Ya in (Matrix{Any}(Y0), Matrix{Real}(Y0))
                @test ll(f(Ya)) ≈ ll(ref) rtol = 1e-8
            end
            Ys = Matrix{Any}(Y0)
            Ys[2, 3] = "x"
            err = try; f(Ys); nothing; catch e; e; end
            @test err isa ArgumentError
            @test occursin("Y[2, 3]", err.msg) && occursin("String", err.msg)
            Yn = Matrix{Union{Nothing, eltype(Y0)}}(Y0)
            Yn[1, 1] = nothing
            err = try; f(Yn); nothing; catch e; e; end
            @test err isa ArgumentError && occursin("Y[1, 1]", err.msg) && occursin("Nothing", err.msg)
        end
    end

    @testset "a concrete matrix with no typed method keeps its MethodError" begin
        @test_throws MethodError fit_poisson_gllvm_va(Float64.(Ycnt); K = 1)
    end
end
