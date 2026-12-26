using GLLVModels, Test, Random, LinearAlgebra, Logging

# A fit made with `β_fixed` holds some coefficients at zero. The derived-quantity
# bootstraps refitted each replicate without the mask, so the held coefficients
# were estimated in every replicate and the interval was for a different model.
# `bootstrap_ci` has always forwarded the mask.
@testset "derived bootstraps keep the fit's fixed coefficients" begin
    rng = MersenneTwister(1214)
    p, n = 5, 120
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    X = zeros(p, n, 2); X[:, :, 1] .= 1.0; X[:, :, 2] .= randn(rng, 1, n)
    yx = y .+ 0.7 .* X[:, :, 2] .+ 2.0
    fit = fit_gaussian_gllvm(yx; K = 1, X = X, β_fixed = [false, true])
    @test fit.pars.β[2] == 0.0
    @test fit.pars.β_fixed == [false, true]
    quiet(f) = with_logger(f, NullLogger())

    @testset "bootstrap_ci_derived: a held coefficient stays held in every replicate" begin
        r = quiet(() -> GLLVModels.bootstrap_ci_derived(fit, f -> f.pars.β[2];
                                                        y = yx, X = X, n_boot = 20, seed = 1))
        @test r.n_used == 20
        @test all(==(0.0), r.replicates)
        @test r.lower == 0.0 && r.upper == 0.0
    end

    @testset "bootstrap_ci_derived: the refit receives the mask" begin
        seen = Any[]
        spy = (yb; kw...) -> (push!(seen, get(kw, :β_fixed, nothing)); fit_gaussian_gllvm(yb; kw...))
        r = quiet(() -> GLLVModels.bootstrap_ci_derived(fit, f -> GLLVModels.communality(f; denominator = :site)[1];
                                                        y = yx, X = X, n_boot = 12, seed = 2, _refit = spy))
        @test length(seen) == 12
        @test all(m -> m == [false, true], seen)
        @test r.lower < r.estimate < r.upper
    end

    @testset "bootstrap_Sigma_r: the refit receives the mask" begin
        seen = Any[]
        fixed_slopes = Float64[]
        spy = (yb; kw...) -> begin
            push!(seen, get(kw, :β_fixed, nothing))
            fb = fit_gaussian_gllvm(yb; kw...)
            push!(fixed_slopes, fb.pars.β[2])
            fb
        end
        quiet(() -> GLLVModels.bootstrap_Sigma_r(fit; y = yx, X = X, n_boot = 12, seed = 3,
                                                 progress = false, _refit = spy))
        @test length(seen) == 12
        @test all(m -> m == [false, true], seen)
        @test all(==(0.0), fixed_slopes)
    end

    @testset "a fit with no held coefficient: the refit call is unchanged" begin
        fit0 = fit_gaussian_gllvm(yx; K = 1, X = X)
        seen = Any[]
        spy = (yb; kw...) -> (push!(seen, haskey(kw, :β_fixed)); fit_gaussian_gllvm(yb; kw...))
        quiet(() -> GLLVModels.bootstrap_ci_derived(fit0, f -> GLLVModels.communality(f; denominator = :site)[1];
                                                    y = yx, X = X, n_boot = 10, seed = 4, _refit = spy))
        quiet(() -> GLLVModels.bootstrap_Sigma_r(fit0; y = yx, X = X, n_boot = 10, seed = 5,
                                                 progress = false, _refit = spy))
        @test length(seen) == 20
        @test !any(seen)
    end
end
