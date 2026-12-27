using GLLVModels, Test, LinearAlgebra, SparseArrays

# Pedigree labels were compared as printed. `string(1)` is "1" and `string(1.0)` is "1.0", so a
# pedigree whose id column is integer and whose parent columns are Float64 (the usual result
# when the parent columns hold missing values and passed through a numeric conversion) matched
# no parent at all: `pedigree_to_A` returned the identity matrix after one warning (the warning
# is `maxlog = 1`, so later calls were silent) and `pedigree_to_Ainv_sparse` refused the table.
# A Float64 parent coded 0.0 was the label "0.0", not an unknown parent. gllvmTMB compares
# `as.character()` labels, which are "1" for both 1L and 1, and returns the right matrix.

@testset "pedigree: numeric labels match across number types" begin
    # Two founders, two full sibs, two offspring of the sibs (inbreeding 0.25).
    ref = pedigree_to_A((id = 1:6, sire = [0, 0, 1, 1, 3, 3], dam = [0, 0, 2, 2, 4, 4]))
    @test diag(ref) == [1.0, 1.0, 1.0, 1.0, 1.25, 1.25]
    @test ref[5, 6] == 0.75

    s_f = [0.0, 0.0, 1.0, 1.0, 3.0, 3.0]; d_f = [0.0, 0.0, 2.0, 2.0, 4.0, 4.0]
    s_m = [missing, missing, 1.0, 1.0, 3.0, 3.0]; d_m = [missing, missing, 2.0, 2.0, 4.0, 4.0]
    tables = (
        "Int ids, Float64 parents, 0.0 unknown"      => (id = collect(1:6), sire = s_f, dam = d_f),
        "Int ids, Union{Missing,Float64} parents"    => (id = collect(1:6), sire = s_m, dam = d_m),
        "Float64 ids, Int parents"                   => (id = Float64.(1:6), sire = [0, 0, 1, 1, 3, 3], dam = [0, 0, 2, 2, 4, 4]),
        "Float64 ids and parents, 0.0 unknown"       => (id = Float64.(1:6), sire = s_f, dam = d_f),
        "Int32 ids, Float32 parents"                 => (id = Int32.(1:6), sire = Float32.(s_f), dam = Float32.(d_f)),
        "Rational parents"                           => (id = collect(1:6), sire = Rational{Int}.(s_f), dam = Rational{Int}.(d_f)),
        "String ids, Float64 parents"                => (id = string.(1:6), sire = s_f, dam = d_f),
    )
    for (name, tab) in tables
        @testset "$name" begin
            A = @test_logs min_level = Base.CoreLogging.Warn pedigree_to_A(tab)   # no "absent parent" warning
            @test A == ref
            Ainv = pedigree_to_Ainv_sparse(tab)        # rows already in generation order
            @test Matrix(Ainv) * ref ≈ I atol = 1e-12
        end
    end

    @testset "large whole numbers" begin
        big_ids = [1_000_000, 2_000_000, 3_000_000]
        A = pedigree_to_A((id = big_ids, sire = [0.0, 0.0, 1.0e6], dam = [0.0, 0.0, 2.0e6]))
        @test A[3, 1] == 0.5 && A[3, 2] == 0.5
    end

    @testset "labels that are not whole numbers, and strings, are not rewritten" begin
        A = pedigree_to_A((id = [1.5, 2.5, 3.5], sire = [0.0, 0.0, 1.5], dam = [0.0, 0.0, 2.5]))
        @test A[3, 1] == 0.5 && A[3, 2] == 0.5
        # "1.0" and "1" are different string labels
        B = pedigree_to_A((id = ["1", "1.0", "kid"], sire = ["0", "0", "1"], dam = ["0", "0", "1.0"]))
        @test B[3, 1] == 0.5 && B[3, 2] == 0.5 && B[1, 2] == 0.0
        @test GLLVModels._pedigree_label("1.0") == "1.0"
        @test GLLVModels._pedigree_label(1.0) == "1" == GLLVModels._pedigree_label(1)
        @test GLLVModels._pedigree_label(0.0) == "0" == GLLVModels._pedigree_label(-0.0)
        @test GLLVModels._pedigree_label(:a) == "a"
    end

    @testset "an empty untyped table is not a MethodError" begin
        @test size(pedigree_to_A((id = [], sire = [], dam = []))) == (0, 0)
    end
end
