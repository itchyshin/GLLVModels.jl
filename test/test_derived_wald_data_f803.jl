using GLLVModels, Test, Random, LinearAlgebra, Logging

# The derived Wald intervals take the observed information on the y, X and Σ_phy
# they are handed, at the fitted parameters. Data that were not the fit's data gave
# a finite interval labelled :transformed_wald with pd_hessian = true, or a
# :failed row with pd_hessian = false as if the Hessian were at fault.
@testset "derived Wald intervals refuse data that are not the fit's data" begin
    rng = MersenneTwister(1214)
    p, n = 5, 120
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    msg(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : "not an ArgumentError: $(typeof(err))" end
    # refused with the data message, or (when the information is not PD) a failed row
    function no_interval(f)
        r = try
            f()
        catch err
            return err isa ArgumentError && occursin("not the data", err.msg)
        end
        return r.method === :failed && isnan(r.lower) && isnan(r.upper)
    end

    @testset "the fit's own data are accepted and the interval is unchanged" begin
        ok = GLLVModels.communality_wald_ci(fit, 1; y = y)
        @test ok.method === :transformed_wald
        @test ok.pd_hessian
        @test 0 < ok.lower < ok.estimate < ok.upper < 1
        rho = GLLVModels.correlation_wald_ci(fit, 1, 2; y = y)
        @test rho.method === :transformed_wald
        rows = GLLVModels.loading_ci(fit, y)
        @test length(rows) == p
        @test all(r -> isfinite(r.lower) && isfinite(r.upper), rows)
        tab = confint(fit; y = y, parm = "communality[1]")
        @test tab.lower[1] ≈ ok.lower
        @test tab.upper[1] ≈ ok.upper
    end

    @testset "right shape or fewer sites, other data" begin
        other = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
        for bad in (y .* 3.0, other, y[:, 1:40])
            @test occursin("not the data the fit was made on",
                           msg(() -> GLLVModels.communality_wald_ci(fit, 1; y = bad)))
        end
        # Data whose observed information at the fitted parameters is not positive
        # definite keep the failed row: no interval is returned from them.
        shifted = GLLVModels.communality_wald_ci(fit, 1; y = y .+ 1.0)
        @test shifted.method === :failed
        @test isnan(shifted.lower) && isnan(shifted.upper)
        bad = y .* 3.0
        @test occursin("not the data", msg(() -> GLLVModels.correlation_wald_ci(fit, 1, 2; y = bad)))
        @test occursin("not the data", msg(() -> GLLVModels.standardized_loading_wald_ci(fit, 2, 1; y = bad)))
        @test occursin("not the data", msg(() -> GLLVModels.raw_loading_wald_ci(fit, 2, 1; y = bad)))
        @test occursin("not the data", msg(() -> GLLVModels.raw_loading_wald_ci(fit, 1, 2; y = bad)))  # structural zero row
        @test occursin("not the data", msg(() -> GLLVModels.loading_ci(fit, bad)))
        @test occursin("not the data", msg(() -> confint(fit; y = bad, parm = "communality[1]")))
    end

    @testset "wrong shape" begin
        @test occursin("rows", msg(() -> GLLVModels.communality_wald_ci(fit, 1; y = y[1:4, :])))
        @test occursin("rows", msg(() -> GLLVModels.communality_wald_ci(fit, 1; y = collect(transpose(y)))))
    end

    @testset "covariates" begin
        X = zeros(p, n, 2); X[:, :, 1] .= 1.0; X[:, :, 2] .= randn(rng, 1, n)
        yx = y .+ 0.7 .* X[:, :, 2] .+ 2.0
        fx = fit_gaussian_gllvm(yx; K = 1, X = X)
        okx = GLLVModels.communality_wald_ci(fx, 1; y = yx, X = X)
        @test okx.method === :transformed_wald
        @test occursin("pass the `X`", msg(() -> GLLVModels.communality_wald_ci(fx, 1; y = yx)))
        @test occursin("covariate slices", msg(() -> GLLVModels.communality_wald_ci(fx, 1; y = yx, X = X[:, :, 1:1])))
        @test occursin("`X` is", msg(() -> GLLVModels.communality_wald_ci(fx, 1; y = yx, X = X[:, 1:50, :])))
        Xbad = copy(X); Xbad[:, :, 2] .= reverse(X[:, :, 2]; dims = 2)
        @test no_interval(() -> GLLVModels.communality_wald_ci(fx, 1; y = yx, X = Xbad))
        ff = fit_gaussian_gllvm(yx; K = 1, X = X, β_fixed = [false, true])
        @test GLLVModels.communality_wald_ci(ff, 1; y = yx, X = X).method === :transformed_wald
    end

    @testset "phylogenetic fit" begin
        A = let M = randn(rng, p, p); S = M * M' + p * I
            D = Diagonal(1 ./ sqrt.(diag(S))); Matrix(Symmetric(D * S * D)) end
        phy = 0.9 .* (cholesky(Symmetric(A)).L * randn(rng, p))
        yp = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ phy
        fp = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = A)
        @test GLLVModels.phylo_signal_wald_ci(fp, 1; y = yp, Σ_phy = A).method === :transformed_wald
        @test no_interval(() -> GLLVModels.phylo_signal_wald_ci(fp, 1; y = yp, Σ_phy = Matrix(1.0I, p, p)))
        @test occursin("must be $p × $p",
                       msg(() -> GLLVModels.communality_wald_ci(fp, 1; y = yp, Σ_phy = Matrix(1.0I, p + 1, p + 1))))
        # no Σ_phy at all on a phylogenetic fit is issue #1178 and is left as it was
        r = GLLVModels.communality_wald_ci(fp, 1; y = yp)
        @test r.method === :failed
    end

    @testset "fits that need no check keep working" begin
        fr = fit_gaussian_gllvm(y; K = 1, loading_ridge = 0.3)
        @test isfinite(GLLVModels.communality_wald_ci(fr, 1; y = y).estimate)
        fo = fit_gaussian_gllvm(y; K = 1, offset = fill(1.5, p, n))
        @test GLLVModels.communality_wald_ci(fo, 1; y = y).method === :transformed_wald
    end
end
