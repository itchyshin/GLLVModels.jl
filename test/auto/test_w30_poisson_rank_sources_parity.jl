using GLLVModels
using LinearAlgebra
using Test

@testset "Structured Poisson coef returns only fixed effects" begin
    # INPUT-POISSON-DEFAULT in test/parity/fixtures/core070_fit_input.R
    # varies site fastest. Julia stores traits in rows and sites in columns.
    p, n = 3, 18
    Y = [mod(site + (trait - 1) * n, 4) for trait in 1:p, site in 1:n]
    sources = [SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n,
                                name=:site, rank=1, unique=true)]
    fit = GLLVModels._fit_laplace_rank_sources(Y; sources, iterations=0)
    @test length(fit.parameters) > p
    @test GLLVModels.coef(fit) == fit.beta == fit.parameters[1:p]
end
