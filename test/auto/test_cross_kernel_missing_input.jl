using Test, GLLVModels

# make_cross_kernel refuses a missing or non-finite entry in A_H, A_P or W with
# its own ArgumentError, not a bare MethodError from the Float64 conversion.
@testset "make_cross_kernel: missing / non-finite inputs give the ArgumentError" begin
    A_H = [1.0 0.3; 0.3 1.0]
    A_P = [1.0 0.2 0.1; 0.2 1.0 0.4; 0.1 0.4 1.0]
    W = [1.0 0.0 1.0; 0.0 1.0 0.0]
    @test size(make_cross_kernel(A_H, A_P, W; rho = 0.4)) == (5, 5)
    msg(arg) = "`$arg` must contain only finite, non-missing values."
    A_Hm = Union{Missing, Float64}[1.0 missing; missing 1.0]
    A_Pm = convert(Matrix{Union{Missing, Float64}}, A_P); A_Pm[1, 2] = missing
    Wm = Union{Missing, Float64}[1.0 0.0 1.0; 0.0 missing 0.0]
    for (args, arg) in (((A_Hm, A_P, W), "A_H"), ((A_H, A_Pm, W), "A_P"), ((A_H, A_P, Wm), "W"))
        err = try make_cross_kernel(args...; rho = 0.4); nothing catch e; e end
        @test err isa ArgumentError
        @test err isa ArgumentError && err.msg == msg(arg)
    end
    # NaN and Inf were already refused with the same message; still are.
    for bad in (NaN, Inf)
        A_Hb = copy(A_H); A_Hb[1, 2] = bad
        err = try make_cross_kernel(A_Hb, A_P, W; rho = 0.4); nothing catch e; e end
        @test err isa ArgumentError && err.msg == msg("A_H")
    end
end

@testset "make_cross_kernel: finite inputs that overflow Float64" begin
    A_H = [1.0 0.3; 0.3 1.0]
    A_P = [1.0 0.2; 0.2 1.0]
    W = [1.0 0.0; 0.0 1.0]
    huge = big"1e400"
    for (args, arg) in (((BigFloat[1 huge; huge 1], A_P, W), "A_H"),
                        ((A_H, BigFloat[1 huge; huge 1], W), "A_P"),
                        ((A_H, A_P, BigFloat[huge 0; 0 1]), "W"))
        err = try make_cross_kernel(args...; rho = 0.4); nothing catch e; e end
        @test err isa ArgumentError && err.msg == "`$arg` must contain only finite, non-missing values."
    end
    @test size(make_cross_kernel(BigFloat.(A_H), BigFloat.(A_P), BigFloat.(W); rho = 0.4)) == (4, 4)
end
