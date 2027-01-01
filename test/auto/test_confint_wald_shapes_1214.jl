using GLLVModels, Test, Random, LinearAlgebra, Distributions

# confint(fit, y) and vcov(fit, y) rebuild the likelihood from y, X and Σ_phy. A mis-shaped
# argument made the likelihood throw inside the Hessian `try`, and the caller got all-NaN
# bounds with pd_hessian = false (or a raw BoundsError), as if the Hessian were not PD.
@testset "Wald confint and vcov: mis-shaped y, X, Σ_phy are ArgumentErrors" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    y = reshape([1.0, 0.8, -0.6, 0.4], p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    argerr(f) = (e = try f() catch err; err end; e isa ArgumentError ? e.msg : e)

    @testset "y" begin
        for bad in (permutedims(y), vcat(y, y[1:1, :]), y[1:3, :])
            for f in (() -> confint(fit, bad), () -> confint(fit; y = bad),
                      () -> confint(fit, bad; parm = "sigma_eps"), () -> vcov(fit, bad))
                m = argerr(f)
                @test m isa String
                @test m isa String && occursin("rows", m) && occursin("p = $p", m)
            end
        end
    end

    @testset "Σ_phy" begin
        A = randn(rng, p, p); Σ = A * A' ./ p + I; d = sqrt.(diag(Σ)); Σ = Σ ./ (d * d')
        yp = y .+ 0.8 .* (cholesky(Symmetric(Σ)).L * randn(rng, p))
        fp = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = Σ)
        for bad in (Σ[1:3, 1:3], Matrix(1.0I, p + 1, p + 1), fill(NaN, p, p))
            for f in (() -> confint(fp, yp; Σ_phy = bad), () -> vcov(fp, yp; Σ_phy = bad))
                m = argerr(f)
                @test m isa String
                @test m isa String && occursin("Σ_phy", m)
            end
        end
        c = confint(fp, yp; Σ_phy = Σ)
        @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
        @test all(isfinite, vcov(fp, yp; Σ_phy = Σ))
        # a p × p Σ_phy handed to a fit without a phylogenetic block is still ignored;
        # a mis-sized one returned all-NaN bounds there too
        @test confint(fit, y; Σ_phy = Σ).lower == confint(fit, y).lower
        m = argerr(() -> confint(fit, y; Σ_phy = Σ[1:3, 1:3]))
        @test m isa String && occursin("Σ_phy", m)
    end

    @testset "X" begin
        X = zeros(p, n, 2); X[:, :, 1] .= 1; X[:, :, 2] .= randn(rng, 1, n)
        yx = y .+ 2 .+ X[:, :, 2]
        fx = fit_gaussian_gllvm(yx; K = 1, X = X)
        Xnan = copy(X); Xnan[2, 3, 2] = NaN
        for bad in (X[:, :, 1:1], X[:, 1:40, :], X[1:3, :, :], Xnan)
            for f in (() -> confint(fx, yx; X = bad), () -> vcov(fx, yx; X = bad))
                m = argerr(f)
                @test m isa String
                @test m isa String && occursin("`X`", m)
            end
        end
        c = confint(fx, yx; X = X)
        @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
        # extra trailing columns are not read by the likelihood and are still ignored
        cx = confint(fx, yx; X = cat(X, fill(NaN, p, n, 1); dims = 3))
        @test cx.lower == c.lower && cx.upper == c.upper
        # nor are the values in the column of a coefficient fixed at zero
        f0 = fit_gaussian_gllvm(yx; K = 1, X = Xnan, β_fixed = [false, true])
        c0 = confint(f0, yx; X = X)
        cn = confint(f0, yx; X = Xnan)
        @test cn.pd_hessian && any(isfinite, cn.lower)
        @test isequal(cn.lower, c0.lower) && isequal(cn.upper, c0.upper)
        @test isequal(vcov(f0, yx; X = Xnan), vcov(f0, yx; X = X))
        # a NaN in a free column is refused on the same fit
        Xfree = copy(X); Xfree[2, 3, 1] = NaN
        m = argerr(() -> confint(f0, yx; X = Xfree))
        @test m isa String && occursin("`X` holds a non-finite value", m)
        # an X handed to a fit without coefficients is still ignored
        @test confint(fit, y; X = X).lower == confint(fit, y).lower
    end

    @testset "well-formed calls are unchanged" begin
        c = confint(fit, y)
        @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
        @test size(vcov(fit, y)) == (p + 1, p + 1)
        yi = y .+ [10.0, -5.0, 0.0, 100.0]
        fi = fit_gllvm(yi; family = Normal(), K = 1)       # per-trait intercepts, no X passed
        ci = confint(fi, yi)
        @test ci.pd_hessian && all(isfinite, ci.lower)
        @test confint(fit, round.(Int, 10 .* y)).pd_hessian isa Bool   # an integer y still runs
    end
end
