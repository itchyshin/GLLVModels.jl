using Test, GLLVModels, LinearAlgebra

@testset "pedigree validation and row tables" begin
    columns = (id = ["a", "b", "c"], sire = [missing, missing, "a"], dam = [missing, missing, "b"])
    rows = [(id = columns.id[i], sire = columns.sire[i], dam = columns.dam[i]) for i in 1:3]
    @test pedigree_to_A(rows) == pedigree_to_A(columns)
    @test pedigree_to_Ainv_sparse(rows) == pedigree_to_Ainv_sparse(columns)
    # Selfing is valid: both parents may be the same earlier individual.
    selfing = (id = ["a", "b"], sire = [missing, "a"], dam = [missing, "a"])
    @test pedigree_to_A(selfing)[2, 2] == 1.5
    @test Matrix(pedigree_to_Ainv_sparse(selfing)) * pedigree_to_A(selfing) ≈ I
    # A literal string is a valid ID, distinct from the missing sentinel.
    named_missing = (id = ["missing", "b"], sire = [missing, "missing"], dam = [missing, missing])
    @test size(pedigree_to_Ainv_sparse(named_missing)) == (2, 2)
    for bad in ((id = ["a", "b"], sire = ["a", missing], dam = [missing, missing]),
                (id = ["a", "b"], sire = [missing, missing], dam = [missing, "b"]))
        @test_throws ArgumentError pedigree_to_A(bad)
    end
    for bad in ((id = [missing, "b"], sire = [missing, "missing"], dam = [missing, missing]),
                (id = ["", "b"], sire = [missing, missing], dam = [missing, missing]))
        @test_throws ArgumentError pedigree_to_Ainv_sparse(bad)
    end
end
