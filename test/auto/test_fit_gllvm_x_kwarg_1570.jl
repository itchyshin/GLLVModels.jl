using GLLVModels, Test, Random, Distributions

# #1570: `fit_gllvm(Y; family = Poisson(), K = 1, X = X)` forwarded `X` to a Laplace fitter
# with no `X` keyword and ended in an internal MethodError. Routes without a design now
# refuse `X` up front with an ArgumentError that points at the covariate entry points,
# while the routes that do take `X` (Gaussian, pervar, Multinomial, grouping) are untouched.
@testset "fit_gllvm refuses X on routes without a design (#1570)" begin
    rng = MersenneTwister(1570)
    p, n = 4, 40
    X = randn(rng, p, n, 2)
    Ycount = rand(rng, 0:5, p, n)
    Ybin = rand(rng, 0:1, p, n)
    Ypos = rand(rng, p, n) .+ 0.5
    Yunit = 0.05 .+ 0.9 .* rand(rng, p, n)
    Yord = rand(rng, 1:3, p, n)

    cases = (
        ("Poisson", Poisson(), Ycount),
        ("Binomial", Binomial(), Ybin),
        ("NegativeBinomial", NegativeBinomial(), Ycount),
        ("Beta", Beta(), Yunit),
        ("Gamma", Gamma(), Ypos),
        ("Ordinal", Ordinal(), Yord),
    )
    for (label, fam, Y) in cases
        @testset "$label" begin
            err = try
                fit_gllvm(Y; family = fam, K = 1, X = X)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            err isa ArgumentError && begin
                @test occursin("fit_gllvm", err.msg)
                @test occursin("X keyword", err.msg)
                @test occursin("fit_gllvm_cov", err.msg)
                @test occursin("@formula", err.msg)
            end
        end
    end

    @testset "X is refused before other routing (row_eff, disp_group, K omitted)" begin
        @test_throws ArgumentError fit_gllvm(Ycount; family = Poisson(), K = 1,
                                             row_eff = :random, X = X)
        @test_throws ArgumentError fit_gllvm(Ycount; family = NegativeBinomial(), K = 1,
                                             disp_group = :species, X = X)
        @test_throws ArgumentError fit_gllvm(Ycount; family = Poisson(), X = X)
    end

    @testset "valid routes still accept X" begin
        # `X = nothing` is a no-design request: dropped, not an error.
        fit = fit_gllvm(Ycount; family = Poisson(), K = 1, X = nothing, iterations = 30)
        @test fit isa GLLVModels.PoissonFit
        @test isfinite(fit.loglik)
        # Gaussian route with an explicit design is forwarded, not refused.
        Yg = randn(rng, p, n)
        X0 = zeros(p, n, 0)
        fg = fit_gllvm(Yg; family = Normal(), K = 1, X = X0, iterations = 30)
        @test fg isa GLLVModels.GllvmFit
        @test isfinite(fg.logLik)
        # Gaussian pervar keeps its design keyword.
        fpv = fit_gllvm(Yg; family = Normal(), K = 1, pervar = true, X = X0,
                        fixed_residual_sd = 0.2, iterations = 30)
        @test fpv isa GLLVModels.GaussianPerVarFit
        # The covariate entry point named in the message takes the same design.
        fc = fit_gllvm_cov(Ycount; family = Poisson(), X = X, K = 1, iterations = 30)
        @test fc isa GLLVModels.GllvmCovFit
    end
end
