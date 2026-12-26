using Test
using GLLVModels
using LinearAlgebra

# spatial_cov subtracted coordinate rows in the element type of `coords`, so unsigned
# integer coordinates (and Int8 once a difference passed 127) wrapped around and the
# covariance was wrong with no error. Converting to Float64 before the subtraction would lose
# the difference of Int64 coordinates above 2^53, so integers are subtracted first. relatedness_cov kept a Float32 element type and
# so rounded, or lost, the Float64 jitter.
@testset "structured covariance builders work in Float64" begin
@testset "spatial_cov: integer coordinates give the Float64 covariance" begin
    xy = [1 9; 5 3; 9 1; 2 2; 7 8; 4 6]
    for kernel in (:exponential, :gaussian, :matern)
        ref = Matrix(spatial_cov(Float64.(xy); kernel = kernel, range = 3.0))
        for T in (Int64, Int32, Int16, Int8, UInt8, UInt16, UInt32, UInt64, Float32, Rational{Int})
            C = spatial_cov(T.(xy); kernel = kernel, range = 3.0)
            @test Matrix(C) ≈ ref rtol = 1e-12
        end
    end
    @test eltype(spatial_cov(UInt8.(xy); range = 3.0)) == Float64
    @test spatial_cov(UInt8.(xy); range = 3.0)[1, 2] ≈ exp(-sqrt(52) / 3) rtol = 1e-12

    wide = [100 -100; -100 100; 0 0]          # differences of 200 do not fit in Int8
    ref = Matrix(spatial_cov(Float64.(wide); range = 100.0))
    @test Matrix(spatial_cov(Int8.(wide); range = 100.0)) ≈ ref rtol = 1e-12
end

@testset "spatial_cov: integer coordinates above 2^53 keep their differences" begin
    offset = 1_766_000_000_000_000_000         # nanoseconds since 1970, above 2^53
    near = [0 0; 50 0; 0 100; 100 30]
    for kernel in (:exponential, :gaussian, :matern)
        ref = Matrix(spatial_cov(Float64.(near); kernel = kernel, range = 100.0))
        for T in (Int64, UInt64, Int128, Rational{Int64})
            far = T.(near .+ offset)
            @test Matrix(spatial_cov(far; kernel = kernel, range = 100.0)) ≈ ref rtol = 1e-12
        end
    end
    @test spatial_cov([offset; offset + 100;;]; range = 100.0)[1, 2] ≈ exp(-1) rtol = 1e-12
    @test spatial_cov(big.([offset; offset + 100;;]); range = 100.0)[1, 2] ≈ exp(-1) rtol = 1e-12
    # a difference that does not fit in Int64
    ends = [typemin(Int64); typemax(Int64);;]
    @test spatial_cov(ends; range = 2.0^64)[1, 2] ≈ exp(-1) rtol = 1e-12
end

@testset "relatedness_cov: a Float32 matrix is returned in Float64 with the full jitter" begin
    M32 = Float32[64 64 0; 64 64 0; 0 0 64]   # singular block: positive definite only with the jitter
    R32 = relatedness_cov(M32)
    R64 = relatedness_cov(Float64.(M32))
    @test eltype(R32) == Float64
    @test Matrix(R32) == Matrix(R64)
    @test R32[1, 1] - 64 ≈ 1e-6 rtol = 1e-6
    @test isposdef(R32)
    A32 = Float32[1 0.5 0.25; 0.5 1 0.5; 0.25 0.5 1]
    @test Matrix(relatedness_cov(A32)) == Matrix(relatedness_cov(Float64.(A32)))
    @test relatedness_cov([2 1; 1 2]) isa Symmetric{Float64}
    # `A + A'` must not wrap around for narrow integers
    @test Matrix(relatedness_cov(Int8[100 1; 1 100])) == Matrix(relatedness_cov([100.0 1; 1 100]))
    @test Matrix(relatedness_cov(UInt8[200 1; 1 200])) == Matrix(relatedness_cov([200.0 1; 1 200]))
    @test eltype(relatedness_cov(big.([2.0 1.0; 1.0 2.0]))) == BigFloat
end
end
