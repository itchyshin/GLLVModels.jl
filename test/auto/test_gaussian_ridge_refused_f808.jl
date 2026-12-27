using GLLVModels, Test, Random, LinearAlgebra, Logging

# A finite `loading_ridge` reaches only the closed-form complete-data Gaussian fit. With a
# mask that hides at least one cell, `missing` responses, an offset, or an eligible `aghq`
# request the fitter maximises an unpenalised objective. The ridge was then dropped without
# an error: the loadings and logLik returned were those of the unpenalised fit.
@testset "fit_gaussian_gllvm refuses a finite loading_ridge it cannot apply" begin
    rng = Xoshiro(7); p, n = 5, 60
    Y = [1.0, -0.8, 0.6, 0.4, 0.9] * transpose(randn(rng, n)) .+ 0.6 .* randn(rng, p, n)
    quiet(f) = with_logger(f, NullLogger())
    refused(Yin; kw...) = try
        quiet(() -> fit_gaussian_gllvm(Yin; K = 1, loading_ridge = 0.3, kw...))
        nothing
    catch e
        e
    end
    plain = quiet(() -> fit_gaussian_gllvm(Y; K = 1))
    ridged = quiet(() -> fit_gaussian_gllvm(Y; K = 1, loading_ridge = 0.3))
    # The penalty is real on the closed-form route: it shrinks the loadings.
    @test norm(ridged.pars.Λ) < 0.9 * norm(plain.pars.Λ)

    m = trues(p, n); m[1, 1] = false
    Ymiss = Matrix{Union{Missing, Float64}}(Y); Ymiss[1, 1] = missing
    cases = ((Y, (mask = m,)), (Ymiss, (;)), (Y, (offset = zeros(p, n),)),
             (Y, (aghq = 3,)), (Y, (mask = m, aghq = 3)))
    for (Yin, kw) in cases
        err = refused(Yin; kw...)
        @test err isa ArgumentError
        # `ridge_path` rethrows on this phrase (a caller error, not a failed grid point).
        @test err isa ArgumentError && occursin("finite loading_ridge", err.msg)
    end

    # Routes that do apply the ridge are unchanged: nothing hidden by the mask, or aghq = 1.
    full = quiet(() -> fit_gaussian_gllvm(Y; K = 1, loading_ridge = 0.3, mask = trues(p, n)))
    @test full.pars.Λ ≈ ridged.pars.Λ
    lap = quiet(() -> fit_gaussian_gllvm(Y; K = 1, loading_ridge = 0.3, aghq = 1))
    @test lap.pars.Λ ≈ ridged.pars.Λ
    # No ridge (the default, or Inf): masked and AGHQ fits are untouched.
    @test quiet(() -> fit_gaussian_gllvm(Y; K = 1, mask = m, loading_ridge = Inf)).logLik ≈
          quiet(() -> fit_gaussian_gllvm(Y; K = 1, mask = m)).logLik
    @test quiet(() -> fit_gaussian_gllvm(Y; K = 1, aghq = 3)).integration.actual === :aghq
end
