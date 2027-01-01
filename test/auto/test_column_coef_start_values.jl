# The starting values of the covariance were written to a copy, so `fit_gaussian_column_coef` started
# from whatever the new vector held in memory. Some fits then stopped with "did not find a finite
# optimum" or `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, and not the same ones on each run.

using GLLVModels, Random, Test

# Leave freed vectors full of NaN behind, so that a value that is never set is likely to be NaN.
function _ccs_nan_memory(lens)
    keep = [fill(NaN, len) for len in lens for _ in 1:50_000]
    empty!(keep)
    GC.gc()
end

@testset "column_coef starts from set values" begin
    rng = MersenneTwister(43)
    x = randn(rng, 25)
    Y = 0.3 .+ 0.5 .* randn(rng, 4) .* x' .+ randn(rng, 4, 25)
    for (bar, nchol) in ((:(0 + x | trait), 1), (:(0 + x || trait), 1), (:(1 + x | trait), 3),
            (:(1 + x || trait), 2))
        term = column_coef(bar)
        logliks = map(1:10) do _
            _ccs_nan_memory((nchol + 1):(nchol + 3))
            try
                fit_gaussian_column_coef(Y, x, term).loglik
            catch err
                sprint(showerror, err)
            end
        end
        @test all(l -> l isa Float64 && isfinite(l), logliks)
        @test all(l -> l isa Float64 && isapprox(l, logliks[1]; atol = 1e-8), logliks)
    end
end
