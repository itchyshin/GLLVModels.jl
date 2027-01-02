using GLLVModels, Test, Random, LinearAlgebra, Logging

# profile_ci_derived is about the data the fit was made on. Every deviance is
# measured from fit.logLik, so a different y of the right shape gives an interval a
# few 1e-5 wide around the estimate (now with a warning), and data of the wrong shape
# or a phylogenetic fit without Σ_phy gave (NaN, NaN, :failed) with no message.
@testset "profile_ci_derived checks the data against the fit" begin
    rng = MersenneTwister(1214)
    p, n = 5, 120
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    spec = GLLVModels._derived_spec(fit)
    fc = GLLVModels._make_communality_closure(spec, 1)
    msg(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : "not an ArgumentError: $(typeof(err))" end

    @testset "the fit's own data are accepted and the interval is unchanged" begin
        ok = GLLVModels.profile_ci_derived(fit, fc; y = y, bounds = (0, 1))
        @test ok.method === :profile
        @test ok.lower < ok.estimate < ok.upper
        @test ok.upper - ok.lower > 0.05
        # The numbers main gives without this check. MersenneTwister(1214) gives
        # other data before Julia 1.11, hence the two pairs.
        lower, upper = VERSION >= v"1.11" ? (0.7887218183860936, 0.8789532978946215) :
                                            (0.7545195304246779, 0.8588920223612813)
        @test isapprox(ok.lower, lower; atol = 1e-6)
        @test isapprox(ok.upper, upper; atol = 1e-6)
        @test_logs min_level = Logging.Warn GLLVModels.profile_ci_derived(fit, fc; y = y, bounds = (0, 1))
    end

    quiet(f) = with_logger(f, NullLogger())

    @testset "right shape, other data warn" begin
        other = y[p:-1:1, :]   # the traits in the wrong order
        below = (:warn, r"below the .* the fit reports")
        for bad in (y .+ 1.0, y .* 3.0, other)
            @test_logs below match_mode = :any GLLVModels.profile_ci_derived(fit, fc; y = bad, bounds = (0, 1))
        end
        # the wrappers go through the same check
        @test_logs below match_mode = :any GLLVModels.profile_ci_total_variance(fit, 1; y = y .* 3.0)
        @test_logs below match_mode = :any GLLVModels.loading_profile_exploratory(fit, 2, 1; y = y .+ 1.0)
    end

    @testset "a copy rounded after the fit is accepted" begin
        exact = GLLVModels.profile_ci_derived(fit, fc; y = y, bounds = (0, 1))
        for digits in (3, 2)
            r = quiet(() -> GLLVModels.profile_ci_derived(fit, fc; y = round.(y; digits = digits), bounds = (0, 1)))
            @test r.method === :profile
            @test isapprox(r.lower, exact.lower; atol = 1e-2)
            @test isapprox(r.upper, exact.upper; atol = 1e-2)
        end
    end

    @testset "wrong shape" begin
        @test occursin("rows", msg(() -> GLLVModels.profile_ci_derived(fit, fc; y = y[1:4, :], bounds = (0, 1))))
        @test occursin("rows", msg(() -> GLLVModels.profile_ci_derived(fit, fc; y = collect(transpose(y)), bounds = (0, 1))))
    end

    @testset "a fit with no fixed effects ignores X" begin
        plain = GLLVModels.profile_ci_derived(fit, fc; y = y, bounds = (0, 1))
        for X in (randn(MersenneTwister(3), p, n, 4), zeros(2, 3, 1))
            r = @test_logs min_level = Logging.Warn GLLVModels.profile_ci_derived(
                fit, fc; y = y, X = X, bounds = (0, 1))
            @test (r.lower, r.upper, r.method) == (plain.lower, plain.upper, plain.method)
        end
    end

    @testset "data that score above the fit are left to the negative-deviance warning" begin
        @test_logs (:warn, r"profile_ci_derived: .*not the maximum") match_mode = :any begin
            GLLVModels.profile_ci_derived(fit, fc; y = y[:, 1:40], bounds = (0, 1))
        end
    end

    @testset "covariates" begin
        X = zeros(p, n, 2); X[:, :, 1] .= 1.0; X[:, :, 2] .= randn(rng, 1, n)
        yx = y .+ 0.7 .* X[:, :, 2] .+ 2.0
        fx = fit_gaussian_gllvm(yx; K = 1, X = X)
        fxc = GLLVModels._make_communality_closure(GLLVModels._derived_spec(fx), 1)
        okx = GLLVModels.profile_ci_derived(fx, fxc; y = yx, X = X, bounds = (0, 1))
        @test okx.method === :profile
        @test okx.lower < okx.estimate < okx.upper
        @test occursin("design matrix `X`", msg(() -> GLLVModels.profile_ci_derived(fx, fxc; y = yx, bounds = (0, 1))))
        @test occursin("`X` is", msg(() -> GLLVModels.profile_ci_derived(fx, fxc; y = yx, X = X[:, 1:50, :], bounds = (0, 1))))
        @test occursin("covariate slices", msg(() -> GLLVModels.profile_ci_derived(fx, fxc; y = yx, X = X[:, :, 1:1], bounds = (0, 1))))
        Xbad = copy(X); Xbad[:, :, 2] .= reverse(X[:, :, 2]; dims = 2)
        @test_logs (:warn, r"below the") match_mode = :any GLLVModels.profile_ci_derived(fx, fxc; y = yx, X = Xbad, bounds = (0, 1))
        # slices past the fit's are ignored, as `confint` does
        extra = cat(X, randn(MersenneTwister(2), p, n, 1); dims = 3)
        oke = @test_logs min_level = Logging.Warn GLLVModels.profile_ci_derived(
            fx, fxc; y = yx, X = extra, bounds = (0, 1))
        @test (oke.lower, oke.upper, oke.method) == (okx.lower, okx.upper, okx.method)
        # a fit with a coefficient held at zero profiles on its own data
        ff = fit_gaussian_gllvm(yx; K = 1, X = X, β_fixed = [false, true])
        ffc = GLLVModels._make_communality_closure(GLLVModels._derived_spec(ff), 1)
        okf = GLLVModels.profile_ci_derived(ff, ffc; y = yx, X = X, bounds = (0, 1))
        @test okf.method === :profile
        # with every coefficient held at zero the fit needs no X
        f0 = fit_gaussian_gllvm(y; K = 1, X = X, β_fixed = [true, true])
        f0c = GLLVModels._make_communality_closure(GLLVModels._derived_spec(f0), 1)
        ok0 = GLLVModels.profile_ci_derived(f0, f0c; y = y, bounds = (0, 1))
        @test ok0.method === :profile
    end

    @testset "phylogenetic fit" begin
        A = let M = randn(rng, p, p); S = M * M' + p * I
            D = Diagonal(1 ./ sqrt.(diag(S))); Matrix(Symmetric(D * S * D)) end
        phy = 0.9 .* (cholesky(Symmetric(A)).L * randn(rng, p))
        yp = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ phy
        fp = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = A)
        okp = GLLVModels.profile_ci_phylo_signal(fp, 1; y = yp, Σ_phy = A)
        @test okp.method in (:profile, :partial)
        @test occursin("phylogenetic block", msg(() -> GLLVModels.profile_ci_phylo_signal(fp, 1; y = yp)))
        @test occursin("must be $p × $p",
                       msg(() -> GLLVModels.profile_ci_total_variance(fp, 1; y = yp, Σ_phy = Matrix(1.0I, p + 1, p + 1))))
    end

    @testset "fits that need no check keep working" begin
        # a fit with a retained data record checks its data itself
        fo = fit_gaussian_gllvm(y; K = 1, offset = fill(1.5, p, n))
        foc = GLLVModels._make_communality_closure(GLLVModels._derived_spec(fo), 1)
        ro = GLLVModels.profile_ci_derived(fo, foc; y = y, bounds = (0, 1))
        @test ro.method === :profile
        @test_throws ArgumentError GLLVModels.profile_ci_derived(fo, foc; y = y .+ 1.0, bounds = (0, 1))
    end
end
