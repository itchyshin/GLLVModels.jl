module TestW24AStructuredCovParity

using Test
using LinearAlgebra: Symmetric
using GLLVModels: spatial_cov, relatedness_cov

@testset "Spatial kernel names and values" begin
    coords = [0.0 0.0; 3.0 4.0]
    opts = (; range = 2.5, sill = 2.0, nugget = 0.25)
    # Distance / range = 2. Matérn at ν = 3/2 has a closed form.
    x = 2sqrt(3.0)
    for (key, name, corr) in ((:exponential, " ExPoNeNtIaL ", exp(-2.0)),
                              (:gaussian, "\tGAUSSIAN\n", exp(-4.0)),
                              (:matern, " MatErn ", (1 + x) * exp(-x)))
        C = spatial_cov(coords; kernel = key, opts...)
        @test C isa Symmetric
        @test C ≈ [2.25 (2 * corr); (2 * corr) 2.25]
        @test spatial_cov(coords; kernel = name, opts...) == C
        @test spatial_cov(coords; kernel = string(key), opts...) == C
    end
    @test spatial_cov(coords; opts...) ≈ spatial_cov(coords; kernel = "matern", smoothness = 0.5, opts...)
    @test spatial_cov(zeros(1, 1); range = 1, nugget = 0) == ones(1, 1)
    for key in ("", "  ", "exp", :unknown, true, nothing)
        @test_throws ArgumentError spatial_cov(coords; range = 1, kernel = key)
    end
end

@testset "Spatial input boundaries" begin
    coords = [0.0 0.0; 1.0 1.0]
    for bad in (NaN, Inf, -Inf)
        @test_throws ArgumentError spatial_cov([0.0 bad; 1.0 1.0]; range = 1)
    end
    for bad in (false, NaN, -Inf, -1.0, 0.0)
        @test_throws ArgumentError spatial_cov(coords; range = bad)
        @test_throws ArgumentError spatial_cov(coords; range = 1, sill = bad)
    end
    for bad in (false, NaN, Inf, -Inf, -1.0, 0.0), key in (:matern, " MATERN ")
        @test_throws ArgumentError spatial_cov(coords; range = 1, kernel = key, smoothness = bad)
    end
    for bad in (NaN, Inf, -Inf, -1.0)
        @test_throws ArgumentError spatial_cov(coords; range = 1, nugget = bad)
        @test_throws ArgumentError spatial_cov(coords; range = 1, sill = bad)
    end
    for key in (:exponential, "Gaussian")
        @test spatial_cov(coords; range = 1, kernel = key, smoothness = Inf) ==
              spatial_cov(coords; range = 1, kernel = key)
    end
    # Calls that worked before the guards still work.
    @test spatial_cov(coords; range = Inf) == [1.0 + 1e-6 1.0; 1.0 1.0 + 1e-6]
    @test spatial_cov(coords; range = true, sill = true) == spatial_cov(coords; range = 1)
    @test spatial_cov(coords; range = 1, nugget = false) == spatial_cov(coords; range = 1, nugget = 0)
    @test spatial_cov(Bool[0 0; 1 1]; range = 1) == spatial_cov(coords; range = 1)
end

@testset "Relatedness validation and diagonal jitter" begin
    A = [1.0 0.25; 0.5 2.0]
    C = relatedness_cov(A; jitter = 0.125)
    @test C isa Symmetric
    @test C == [1.125 0.375; 0.375 2.125]
    @test A == [1.0 0.25; 0.5 2.0]
    @test relatedness_cov(ones(1, 1))[1, 1] == 1.0 + 1e-6
    @test relatedness_cov(A; jitter = 0) == [1.0 0.375; 0.375 2.0]
    @test_throws ArgumentError relatedness_cov(zeros(1, 2))
    # A Bool identity such as `Matrix(I, n, n)` is a valid relatedness matrix.
    @test relatedness_cov(Bool[1 0; 0 1]) == relatedness_cov([1.0 0.0; 0.0 1.0])
    for bad in (NaN, Inf, -Inf)
        for i in eachindex(A)
            B = copy(A)
            B[i] = bad
            @test_throws ArgumentError relatedness_cov(B)
        end
    end
    for bad in (NaN, Inf, -Inf, -1.0)
        @test_throws ArgumentError relatedness_cov(A; jitter = bad)
    end
end

end
