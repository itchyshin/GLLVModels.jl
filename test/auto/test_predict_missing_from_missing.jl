# predict_missing(fit, Y) with `missing` cells in `Y` and no `mask` keyword returns those cells.
#
# It used to build its cell list from `mask` alone (`mask = nothing` -> every cell observed), so
# the call returned zero rows for a fit made from a `Y` with `missing`, although the fitters and
# `predict` both take `missing` as unobserved. gllvmTMB's predict_missing(fit) returns the NA cells.
using Test, Random, GLLVModels, Distributions

@testset "predict_missing reads the missing cells of Y" begin
    rng = MersenneTwister(3)
    p, n = 4, 30
    cells = [(2, 3), (1, 7), (4, 20)]
    Yg = 0.5 .+ [0.8, -0.5, 0.6, 0.3] * randn(rng, n)' .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, Poisson(exp(0.3 + 0.5 * z))) for z in randn(rng, p, n)]
    withmissing(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); for c in cells; Z[c...] = missing; end; Z)

    fits = [("Gaussian", withmissing(Yg), Y -> fit_gllvm(Y; family = Normal(), K = 1)),
            ("Poisson", withmissing(Yc), Y -> fit_poisson_gllvm(Y; K = 1))]
    @testset "$name" for (name, Ym, fitter) in fits
        fit = fitter(Ym)
        msk = observed_mask(Ym)
        ref = predict_missing(fit, Ym; mask = msk)             # the explicit-mask spelling
        @test collect(zip(ref.row, ref.col)) == sort(cells; by = c -> (c[2], c[1]))
        for type in (:link, :response)
            out = predict_missing(fit, Ym; type = type)
            exp = predict_missing(fit, Ym; mask = msk, type = type)
            @test out.row == exp.row && out.col == exp.col
            @test length(out.est) == length(cells)
            @test out.est ≈ exp.est rtol = 1e-12
            @test all(isfinite, out.est)
        end
        # A mask that calls a `missing` cell observed is refused, as in the fitters; that
        # cell used to be dropped from the result with no message.
        bad = copy(msk); bad[2, 3] = true
        @test_throws ArgumentError predict_missing(fit, Ym; mask = bad)
    end

    @testset "complete Y is unchanged" begin
        fit = fit_gllvm(Yg; family = Normal(), K = 1)
        out = predict_missing(fit, Yg)
        @test isempty(out.row) && isempty(out.col) && isempty(out.est)
        msk = trues(p, n); msk[2, 3] = false
        fm = fit_gllvm(Yg; family = Normal(), K = 1, mask = msk)
        om = predict_missing(fm, Yg; mask = msk)
        @test om.row == [2] && om.col == [3] && isfinite(only(om.est))
        @test_throws ArgumentError predict_missing(fit, Yg; mask = trues(p + 1, n))
    end
end
