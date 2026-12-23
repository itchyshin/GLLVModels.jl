using GLLVModels, Test, LinearAlgebra

# `low_rank_chol` took T = promote_type(eltype(Λ), eltype(d)). With integer Λ and
# d that is Int, while the K × K capacitance Cholesky is Float64, so the
# constructor failed with a TypeError before any result was returned.
@testset "low_rank_chol accepts integer Λ and d" begin
    Λ = [1 0; 0 1; 1 1]
    d = [1, 2, 3]
    M = Λ * Λ' + Diagonal(d)                 # exact integer matrix
    F = GLLVModels.low_rank_chol(Λ, d)
    @test eltype(F) == Float64
    @test logdet(F) ≈ logdet(Matrix{Float64}(M)) rtol = 1e-12
    b = [1.0, -2.0, 0.5]
    @test F \ b ≈ M \ b rtol = 1e-12
    @test F * b ≈ M * b rtol = 1e-12
    # Mixed integer / floating inputs and the all-floating case are unchanged.
    Ff = GLLVModels.low_rank_chol(Float64.(Λ), Float64.(d))
    @test logdet(GLLVModels.low_rank_chol(Λ, Float64.(d))) == logdet(Ff)
    @test logdet(F) == logdet(Ff)
    @test F \ b == Ff \ b
end
