using GLLVModels, Test, Random

# getLV / predict on a COMPoissonFit took no `mask` and read `missing` as a MethodError; a NaN
# placeholder in a masked cell broke that site's mode search and the score came back as 0 with
# no error. Both now drop unobserved cells from the mode search, as the fitter does.
@testset "COMPoissonFit getLV / predict: mask and missing (1215)" begin
    Random.seed!(1215)
    p, n = 4, 36
    β = [1.0, 0.6, 1.4, 0.9]
    Λ = reshape([0.8, -0.5, 0.6, 0.4], p, 1)
    z = randn(n)
    Y = [rand() < 0.5 ? round(Int, exp(β[t] + Λ[t, 1] * z[i]) + randn()) : round(Int, exp(β[t] + Λ[t, 1] * z[i]))
         for t in 1:p, i in 1:n]
    Y = max.(Y, 0)
    M = trues(p, n)
    for (t, i) in ((1, 2), (2, 5), (3, 9), (4, 9), (2, 17), (1, 30))
        M[t, i] = false
    end
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[.!M] .= missing

    fit = fit_compoisson_gllvm(Ym; K = 1)
    @test fit isa COMPoissonFit

    mk(v) = (Yp = float.(Y); Yp[.!M] .= v; Yp)
    Y0, Yb, Yn = mk(0.0), mk(37.0), mk(NaN)

    L0 = getLV(fit, Y0; mask = M)
    @test all(isfinite, L0)
    @test getLV(fit, Yb; mask = M) ≈ L0 atol = 1e-12
    @test getLV(fit, Yn; mask = M) ≈ L0 atol = 1e-12
    @test getLV(fit, Ym) ≈ L0 atol = 1e-12                       # missing, no mask
    @test getLV(fit, Ym; mask = M) ≈ L0 atol = 1e-12             # missing and mask agree
    @test getLV(fit, Y0; mask = M, rotate = false) ≈ getLV(fit, Ym; rotate = false) atol = 1e-12

    for ty in (:link, :rate)
        P0 = predict(fit, Y0; mask = M, type = ty)
        @test all(isfinite, P0)
        @test predict(fit, Yb; mask = M, type = ty) ≈ P0 atol = 1e-12
        @test predict(fit, Yn; mask = M, type = ty) ≈ P0 atol = 1e-12
        @test predict(fit, Ym; type = ty) ≈ P0 atol = 1e-12
    end

    # a masked cell really is dropped: the site with two masked cells differs from the unmasked score
    @test getLV(fit, Y0)[9, 1] != L0[9, 1]

    # complete Y, no mask: unchanged by the new keyword
    Yc = float.(Y)
    @test getLV(fit, Yc) == getLV(fit, Yc; mask = nothing)
    @test getLV(fit, Yc) == getLV(fit, Yc; mask = trues(p, n))

    # a mask that marks a missing cell observed, or of the wrong shape, is refused
    @test_throws ArgumentError getLV(fit, Ym; mask = trues(p, n))
    @test_throws DimensionMismatch getLV(fit, Y0; mask = trues(p, n - 1))
end
