# getLV / predict on the row-effect, random-row, species-covariate, fourth-corner,
# constrained-ordination and quadratic fits compute conditional modes GIVEN Y, with a
# mode search that has no error path. On main:
#   * a NaN cell made the first step non-finite and the whole site came back at z = 0,
#     with no error (a NaN placeholder at a masked cell is the usual way to get one);
#   * a Binomial count above the trial count, which is what omitting `N` gives after an
#     `N > 1` fit, returned a finite and wrong ordination.
# Both are now an ArgumentError that names the cell. Valid calls are unchanged.
using Test, Random, LinearAlgebra
using GLLVModels
using Distributions: Poisson, Binomial

@testset "post-fit modes refuse a response outside the family support (f8-12)" begin
    rng = MersenneTwister(20261214)
    p, n = 5, 40
    Xs = randn(rng, n, 2)
    X3 = zeros(p, n, 1)
    for t in 1:p
        X3[t, :, 1] .= Xs[:, 1]
    end
    TR = randn(rng, p, 1)
    Yc = float.(rand(rng, Poisson(3.0), p, n))
    N10 = fill(10, p, n)
    Yb = float.(rand(rng, Binomial(10, 0.4), p, n))
    kw = (; iterations = 8)

    # (name, Poisson fit, Binomial N = 10 fit, post-fit call f(fit, Y, N), takes N?)
    # A QuadraticFit stores its trial counts; the nine-argument form has none, so omitting `N`
    # on it still means one trial per cell.
    qb = fit_quadratic_gllvm(Yb; family = Binomial(), K = 1, N = N10, kw...)
    qb0 = QuadraticFit(qb.family, qb.β, qb.Λ, qb.D, qb.dispersion, qb.link, qb.loglik,
                       qb.converged, qb.iterations)
    @test all(isfinite, getLV(qb, Yb)) && all(isfinite, predict(qb, Yb))
    cases = (
        ("RowEffectFit",
         fit_roweffect_gllvm(Yc; family = Poisson(), K = 1, kw...),
         fit_roweffect_gllvm(Yb; family = Binomial(), K = 1, N = N10, kw...),
         (f, Y, N) -> N === nothing ? getLV(f, Y) : getLV(f, Y; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y) : predict(f, Y; N = N), true),
        ("RowRandomFit",
         fit_row_random_gllvm(Yc; family = Poisson(), K = 1, kw...),
         fit_row_random_gllvm(Yb; family = Binomial(), K = 1, N = N10, kw...),
         (f, Y, N) -> N === nothing ? getLV(f, Y) : getLV(f, Y; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y) : predict(f, Y; N = N), true),
        ("GllvmSpeciesCovFit",
         fit_gllvm_speciescov(Yc; family = Poisson(), X = X3, K = 1, kw...),
         fit_gllvm_speciescov(Yb; family = Binomial(), X = X3, K = 1, N = N10, kw...),
         (f, Y, N) -> N === nothing ? getLV(f, Y, X3) : getLV(f, Y, X3; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y, X3) : predict(f, Y, X3; N = N), true),
        ("FourthCornerFit",
         fit_fourthcorner_gllvm(Yc; family = Poisson(), Xenv = Xs, TR = TR, K = 1, kw...),
         fit_fourthcorner_gllvm(Yb; family = Binomial(), Xenv = Xs, TR = TR, K = 1, N = N10, kw...),
         (f, Y, N) -> N === nothing ? getLV(f, Y, Xs, TR) : getLV(f, Y, Xs, TR; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y, Xs, TR) : predict(f, Y, Xs, TR; N = N), true),
        ("ConstrainedOrdinationFit",
         fit_constrained_gllvm(Yc; family = Poisson(), X = Xs, K = 1, kw...),
         fit_constrained_gllvm(Yb; family = Binomial(), X = Xs, K = 1, N = N10, kw...),
         (f, Y, N) -> N === nothing ? getLV(f, Y, Xs) : getLV(f, Y, Xs; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y, Xs) : predict(f, Y, Xs; N = N), true),
        ("QuadraticFit",
         fit_quadratic_gllvm(Yc; family = Poisson(), K = 1, kw...),
         qb0,
         (f, Y, N) -> N === nothing ? getLV(f, Y) : getLV(f, Y; N = N),
         (f, Y, N) -> N === nothing ? predict(f, Y) : predict(f, Y; N = N), true),
    )

    for (name, fc, fb, lv, pr, takesN) in cases
        @testset "$name" begin
            # Valid data: unchanged, finite.
            Z = lv(fc, Yc, nothing)
            @test size(Z) == (n, 1)
            @test all(isfinite, Z)
            @test all(isfinite, pr(fc, Yc, nothing))

            # A NaN cell (and an Inf, a negative and a fractional count) is refused.
            for bad in (NaN, Inf, -1.0, 2.5)
                Yn = copy(Yc)
                Yn[2, 7] = bad
                @test_throws ArgumentError lv(fc, Yn, nothing)
                @test_throws ArgumentError pr(fc, Yn, nothing)
            end
            err = try
                Yn = copy(Yc); Yn[2, 7] = NaN
                lv(fc, Yn, nothing)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("Y[2, 7] = NaN", err.msg)
            # Methods with a `mask` keyword point to it; the others say to put a value there.
            advice = name in ("RowEffectFit", "GllvmSpeciesCovFit", "FourthCornerFit") ?
                     "pass the observation mask as `mask`" : "put a valid value there"
            @test occursin(advice, err.msg) && !occursin("`N`", err.msg)

            # Binomial N = 10 fit: omitting N (one trial assumed) is refused, not a
            # silent ordination against the wrong trial counts.
            @test_throws ArgumentError lv(fb, Yb, nothing)
            @test_throws ArgumentError pr(fb, Yb, nothing)
            # The advice to pass `N` is given only where the method takes it.
            err = try
                lv(fb, Yb, nothing)
                nothing
            catch e
                e
            end
            @test occursin("pass the trial counts", err.msg) == takesN
            @test occursin("Trial counts above 1 are not supported here", err.msg) == !takesN
            if takesN
                @test all(isfinite, lv(fb, Yb, N10))
                @test all(isfinite, pr(fb, Yb, N10))
                # Extra columns of N are ignored; a missing column or an extra row is refused.
                Nwide = hcat(N10, fill(3, p, 2))
                @test lv(fb, Yb, Nwide) == lv(fb, Yb, N10)
                @test pr(fb, Yb, Nwide) == pr(fb, Yb, N10)
                @test_throws DimensionMismatch lv(fb, Yb, fill(10, p, n - 1))
                @test_throws DimensionMismatch lv(fb, Yb, fill(10, p + 1, n))
            end
        end
    end

    @testset "row_effects(::RowRandomFit)" begin
        fc = fit_row_random_gllvm(Yc; family = Poisson(), K = 1, kw...)
        Yn = copy(Yc)
        Yn[1, 1] = NaN
        @test_throws ArgumentError row_effects(fc, Yn)
        @test all(isfinite, row_effects(fc, Yc))
    end
end
