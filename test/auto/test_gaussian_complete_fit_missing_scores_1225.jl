# A Gaussian fit made on complete data, scored on a `Y` with a gap. With one axis the site's score
# came back as `missing`; with two axes the call ended in a `MethodError`. Both are refused now.
using GLLVModels, Test, StableRNGs, Distributions

@testset "Gaussian fit made on complete data: missing cells in Y are refused" begin
    rng = StableRNG(1225)
    p, n = 5, 50
    y = [1.0 0.0; 0.8 0.5; -0.6 0.9; 0.4 -0.7; 0.9 0.2] * randn(rng, 2, n) .+ 0.5 .* randn(rng, p, n)
    X = [Float64(t == q) for t in 1:p, _ in 1:n, q in 1:p]
    ym = Matrix{Union{Missing, Float64}}(y); ym[2, 3] = missing; ym[4, 9] = missing
    keep = [!any(ismissing, c) for c in eachcol(ym)]
    fits = (("K = 1", fit_gaussian_gllvm(y; K = 1), (;)),
            ("K = 2", fit_gaussian_gllvm(y; K = 2), (;)),
            ("K = 1, has_diag", fit_gaussian_gllvm(y; K = 1, has_diag = true), (;)),
            ("K = 1, X", fit_gaussian_gllvm(y; K = 1, X = X), (; X = X)))
    for (label, fit, kw) in fits
        @testset "$label" begin
            for f in (getLV, predict, residuals, ordination, extract_latent_scores)
                e = try f(fit, ym; kw...); nothing catch err; err end
                @test e isa ArgumentError
                @test e isa ArgumentError && occursin("2 missing cell(s)", e.msg) &&
                      occursin("(row, column) = (2, 3)", e.msg)
            end
            # the advice in the message works, and gives the scores of the complete sites
            S = getLV(fit, y; kw...)
            Xk = isempty(kw) ? (;) : (; X = X[:, keep, :])
            @test getLV(fit, ym[:, keep]; Xk...) ≈ S[keep, :]
            # nothing missing in a Union eltype: as the plain matrix
            @test getLV(fit, Matrix{Union{Missing, Float64}}(y); kw...) == S
        end
    end
    # a fit made from data with gaps still scores the sites that have one
    masked = fit_gaussian_gllvm(ym; K = 1)
    @test all(isfinite, getLV(masked, ym))
end
