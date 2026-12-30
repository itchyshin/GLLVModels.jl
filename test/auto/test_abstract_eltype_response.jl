using GLLVModels, Test, Random, Distributions

# A response matrix can hold ordinary numbers under an abstract element type: a
# `Matrix{Any}` from a table or a file reader, a `Matrix{Real}`. With no mask,
# `_sanitize_unobserved` handed such a matrix back unchanged, although it promises a
# concrete element type, and the shared-dispersion Gamma, Exponential and Beta fitters
# then returned loglik = -Inf, converged = false, with no error.
@testset "response matrix with an abstract element type" begin
    @testset "_sanitize_unobserved returns a concrete element type" begin
        Yf = [1.5 2.0; 0.5 3.0]
        for Ya in (Matrix{Any}(Yf), Matrix{Real}(Yf), Matrix{Number}(Yf),
                   Matrix{Union{Nothing, Float64}}(Yf))
            out = GLLVModels._sanitize_unobserved(Ya, nothing, 1.0)
            @test eltype(out) === Float64
            @test out == Yf
            outm = GLLVModels._sanitize_unobserved(Ya, trues(2, 2), 1.0)
            @test eltype(outm) === Float64
        end
        Yi = Any[1 2; 0 3]
        @test eltype(GLLVModels._sanitize_unobserved(Yi, nothing, 0)) === Int
        # a concrete matrix is returned as it is (no copy)
        @test GLLVModels._sanitize_unobserved(Yf, nothing, 1.0) === Yf
    end

    Random.seed!(17)
    p, n = 6, 48
    L0 = [0.5, 0.0, -0.5, 0.5, 0.25, 0.3]
    b0 = [1.0, 0.5, 1.0, 1.5, 1.0, 0.8]
    z = randn(n)
    eta = b0 .+ L0 * z'
    Yp = round.([rand(Gamma(2.0, exp(eta[t, s]) / 2.0)) for t in 1:p, s in 1:n] .+ 0.01; digits = 2)
    Yu = clamp.(round.(1 ./ (1 .+ exp.(-eta .+ 1 .+ 0.5 .* randn(p, n))); digits = 3), 0.01, 0.99)

    fitters = [
        ("fit_gllvm, Gamma", Y -> fit_gllvm(Y; family = Gamma(), K = 1), Yp),
        ("fit_gamma_gllvm", Y -> fit_gamma_gllvm(Y; K = 1), Yp),
        ("fit_exponential_gllvm", Y -> fit_exponential_gllvm(Y; K = 1), Yp),
        ("fit_beta_gllvm", Y -> fit_beta_gllvm(Y; K = 1), Yu),
    ]
    for (name, f, Y0) in fitters
        @testset "$name" begin
            ref = f(Y0)
            @test ref.converged && isfinite(ref.loglik)
            for Ya in (Matrix{Any}(Y0), Matrix{Real}(Y0), Matrix{Union{Nothing, Float64}}(Y0))
                got = f(Ya)
                @test got.converged
                @test got.loglik ≈ ref.loglik rtol = 1e-10
            end
        end
    end
end
