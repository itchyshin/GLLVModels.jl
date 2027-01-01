# refs #739: from its own warm start `fit_zip_gllvm` could stop, with `converged = true`,
# far below a point of the same likelihood that the `zi_poisson()` twin route reaches.
using GLLVModels, Test

# 8 species x 100 sites of zero-inflated counts, from the second example in the thread of
# #739. Stored as numbers because the seeded stream differs between Julia versions.
const _ZIP_739_ROWS = [
    "6 1 0 2 0 0 1 0 0 0 0 0 15 3 1 0 0 4 1 0 1 16 4 0 0 3 0 6 0 2 11 3 1 0 0 0 0 0 2 51 0 1 0 0 0 0 0 3 4 1 5 12 0 4 6 0 1 0 2 0 0 1 0 2 19 5 0 3 0 1 2 2 0 0 7 3 2 5 10 0 1 10 3 2 5 0 1 0 2 2 0 3 0 0 13 0 0 5 0 0",
    "0 0 1 0 1 4 0 3 0 0 5 1 1 4 0 0 0 0 0 2 0 0 1 0 0 0 1 0 1 0 1 0 2 0 4 0 0 1 0 1 2 4 1 0 0 0 4 1 1 5 0 0 2 0 0 1 3 1 4 1 1 1 0 0 1 0 0 3 1 4 6 1 0 2 0 0 0 0 1 0 2 3 0 0 0 2 0 0 1 5 0 1 3 0 5 0 6 0 1 0",
    "0 0 0 1 1 6 2 0 6 4 0 3 0 0 3 0 0 0 0 9 1 0 0 0 1 0 1 0 0 1 0 0 5 8 0 5 1 1 1 0 3 3 3 0 1 0 0 1 0 10 4 1 0 0 0 0 0 2 5 3 0 0 6 1 0 5 9 0 2 0 3 0 2 0 1 3 0 1 0 1 0 1 1 1 1 2 0 2 4 1 0 2 0 4 0 0 6 1 4 2",
    "1 5 0 0 3 1 2 0 1 0 1 1 4 2 1 3 3 1 4 2 1 0 0 3 0 2 3 1 0 3 0 1 0 4 3 1 2 2 7 1 3 2 1 3 1 7 4 4 2 0 4 0 0 0 0 0 2 3 0 4 0 3 1 4 3 3 0 2 4 2 5 3 4 0 2 7 4 0 0 2 3 0 3 3 3 0 0 4 0 0 7 0 2 0 3 1 0 0 6 2",
    "2 0 3 4 3 0 4 0 4 1 4 2 2 0 1 0 3 0 0 4 4 2 1 2 6 3 0 0 0 0 3 0 0 4 0 3 2 0 0 0 0 4 1 4 9 4 0 1 3 0 3 0 2 0 0 7 3 0 0 0 1 2 1 3 0 0 6 0 2 1 0 0 5 3 2 2 3 0 0 0 3 1 3 1 0 2 2 2 3 0 4 2 0 1 1 4 0 1 4 7",
    "1 6 1 1 1 0 4 1 0 1 1 1 0 0 0 1 3 0 4 0 1 18 3 5 0 1 4 4 3 0 10 3 5 0 0 1 3 3 4 36 1 2 6 0 0 5 0 0 1 0 3 4 0 7 9 3 2 4 2 0 8 0 2 3 18 0 0 2 0 0 0 1 3 0 3 0 4 6 7 0 5 9 3 3 0 0 0 4 3 3 1 3 0 1 10 0 1 9 1 0",
    "2 3 1 2 3 2 2 5 0 1 3 2 2 0 0 0 0 0 0 1 1 2 0 2 3 0 0 0 3 1 2 4 0 0 2 1 1 0 2 5 0 1 4 0 3 3 0 0 0 0 1 3 0 0 2 1 1 1 3 3 2 1 0 5 0 1 5 2 0 0 3 2 4 0 0 7 6 3 3 1 3 4 4 0 0 0 0 1 2 2 0 0 0 0 3 1 2 2 0 0",
    "0 4 0 2 0 4 0 0 6 3 0 2 1 1 2 7 2 0 0 9 3 0 0 4 1 3 3 3 2 0 2 0 4 0 3 0 3 4 0 0 1 0 1 1 2 0 4 0 4 0 0 0 9 0 1 6 13 2 4 0 1 0 4 2 0 5 24 0 6 0 4 4 0 5 2 1 2 2 3 1 0 1 0 0 0 0 3 0 0 0 2 1 2 0 0 0 3 1 3 8",
]

@testset "fit_zip_gllvm is not below the zi_poisson() twin route (refs #739)" begin
    Y = permutedims(reduce(hcat, [parse.(Float64, split(r)) for r in _ZIP_739_ROWS]))
    @test size(Y) == (8, 100)
    a = fit_zip_gllvm(Y; K = 1)
    b = fit_zi_gllvm(Y; family = GLLVModels.ZiPoisson(), K = 1)
    @test b.converged
    @test a.converged
    @test a.loglik >= b.loglik - 1e-3
    @test a.loglik ≈ GLLVModels.zip_marginal_loglik_laplace(Y, a.Λc, a.βz, a.βc)

    # A zero or constant offset is the same model: βc absorbs it.
    for c in (0.0, 0.5, -1.0)
        o = fit_zip_gllvm(Y; K = 1, offset = fill(c, size(Y)))
        @test o.converged
        @test o.loglik ≈ a.loglik atol = 1e-3
        @test o.βc .+ c ≈ a.βc atol = 1e-2
    end
end
