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

    # A `missing` cell in a loose matrix: the message names `mask` only for fitters that
    # take one, and what it suggests has to work.
    @testset "missing in a loose matrix: advice fits the fitter" begin
        msg(f, Y) = try; f(Y); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end
        for (name, f, Y0) in fitters
            name in ("fit_gllvm, Normal", "fit_gaussian_gllvm") && continue
            Ym = Matrix{Any}(Y0); Ym[2, 3] = missing
            m = msg(f, Ym)
            @test occursin("Y[2, 3]", m)
            if startswith(name, "fit_ordinal") || name == "fit_poisson_gllvm_va"
                @test occursin("pass `mask`", m) && occursin("Union{Missing,Int}", m)
            else
                @test !occursin("mask", m) && occursin("does not take missing responses", m)
            end
        end
        M = trues(p, n); M[2, 3] = false
        for (f, Y0) in ((Y -> fit_ordinal_gllvm(Y; K = 1, mask = M), Yord),
                        (Y -> fit_ordinal_gllvm_pertrait(Y; K = 1, mask = M), Yord),
                        (Y -> fit_poisson_gllvm_va(Y; K = 1, mask = M), Ycnt))
            Yu = Matrix{Union{Missing, Int}}(Y0); Yu[2, 3] = missing
            ref = ll(f(Yu))
            @test isfinite(ref)
            @test ll(f(Matrix{Any}(Y0))) ≈ ref rtol = 1e-8     # a number in the masked cell
        end
    end

    @testset "a concrete matrix with no typed method keeps its MethodError" begin
        @test_throws MethodError fit_poisson_gllvm_va(Float64.(Ycnt); K = 1)
    end
end
