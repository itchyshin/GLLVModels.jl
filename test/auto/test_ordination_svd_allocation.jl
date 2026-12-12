using Test, GLLVModels, LinearAlgebra

struct OrdinationAllocationFixture
    scores::Matrix{Float64}
    loadings::Matrix{Float64}
end
GLLVModels.getLV(f::OrdinationAllocationFixture, Y; rotate = false) = f.scores
GLLVModels._loadings(f::OrdinationAllocationFixture) = f.loadings

@testset "ordination tall SVD workspace" begin
    n, K = 2000, 3
    S = [sin(i * j / 13) for i in 1:n, j in 1:K]
    L = [cos(i * j) for i in 1:5, j in 1:K]
    fit = OrdinationAllocationFixture(S, L)
    ordination(fit, nothing) # compile before measuring allocations
    bytes = @allocated ordination(fit, nothing)
    @info "ordination allocation" bytes
    # An n×n Float64 U alone occupies 32 MB; allow 16 MB for the thin path.
    @test bytes < 16_000_000
    o = ordination(fit, nothing)
    @test size(o.rotation) == (K, K)
    Sc = S .- sum(S; dims = 1) ./ n
    full_rotation = Matrix(svd(Sc; full = true).V)
    @test o.rotation ≈ full_rotation
    @test o.sites ≈ S * full_rotation
    @test o.species ≈ L * full_rotation
    @test o.rotation' * o.rotation ≈ I
    @test o.sites * o.species' ≈ S * L'
end
