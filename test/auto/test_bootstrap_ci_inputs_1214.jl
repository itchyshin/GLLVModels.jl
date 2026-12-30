using GLLVModels, Test, Random, LinearAlgebra

# bootstrap_ci simulates from the fitted model through X and a Cholesky factor of Σ_phy.
# A Σ_phy that is not positive definite raised a bare PosDefException; a non-finite Σ_phy
# or X ran every refit and returned all-NaN bounds.
@testset "bootstrap_ci: Σ_phy and X that cannot be simulated from" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    y = reshape([1.0, 0.8, -0.6, 0.4], p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    argerr(f) = (e = try f() catch err; err end; e isa ArgumentError ? e.msg : e)

    A = randn(rng, p, p); Σ = A * A' ./ p + I; d = sqrt.(diag(Σ)); Σ = Σ ./ (d * d')
    yp = y .+ 0.8 .* (cholesky(Symmetric(Σ)).L * randn(rng, p))
    fp = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = Σ)
    for (bad, word) in ((-Σ, "positive definite"), (ones(p, p), "positive definite"),
                        (fill(NaN, p, p), "non-finite"))
        for f in (() -> bootstrap_ci(fp; y = yp, Σ_phy = bad, n_boot = 12),
                  () -> confint(fp, yp; Σ_phy = bad, method = :bootstrap, n_boot = 12))
            m = argerr(f)
            @test m isa String
            @test m isa String && occursin("Σ_phy", m) && occursin(word, m)
        end
    end
    # the fitter accepts a singular Σ_phy (rank 1), so the message must not send the user back
    # to the matrix given to the fitter
    S1 = ones(p, p)
    # a shift shared by all species is a draw from this Σ_phy; without one σ_phy ends at zero,
    # and such a fit is not reported as converged (#1163)
    y1 = y .+ 1.0
    f1 = fit_gaussian_gllvm(y1; K = 1, has_phy_unique = true, Σ_phy = S1)
    @test f1.converged
    m1 = argerr(() -> bootstrap_ci(f1; y = y1, Σ_phy = S1, n_boot = 12))
    @test m1 isa String
    @test m1 isa String && occursin("singular or not positive definite", m1) &&
          occursin("even if the fitter accepted it", m1) && !occursin("Pass the matrix", m1)

    ok = bootstrap_ci(fp; y = yp, Σ_phy = Σ, n_boot = 12, seed = 1)
    @test ok.n_used == 12 && all(isfinite, ok.lower) && all(isfinite, ok.upper)

    X = zeros(p, n, 2); X[:, :, 1] .= 1; X[:, :, 2] .= randn(rng, 1, n)
    yx = y .+ 2 .+ X[:, :, 2]
    fx = fit_gaussian_gllvm(yx; K = 1, X = X)
    Xnan = copy(X); Xnan[2, 3, 2] = NaN
    Xinf = copy(X); Xinf[1, 1, 1] = Inf
    for bad in (Xnan, Xinf)
        m = argerr(() -> bootstrap_ci(fx; y = yx, X = bad, n_boot = 12))
        @test m isa String
        @test m isa String && occursin("X", m) && occursin("non-finite", m)
    end
    # the fitter accepts a NaN in the column of a coefficient fixed at zero, so the message must
    # not send the user back to the array given to the fitter
    fz = fit_gaussian_gllvm(yx; K = 1, X = Xnan, β_fixed = [false, true])
    @test fz.converged
    mz = argerr(() -> bootstrap_ci(fz; y = yx, X = Xnan, n_boot = 12))
    @test mz isa String && occursin("even if the fitter accepted it", mz)

    okx = bootstrap_ci(fx; y = yx, X = X, n_boot = 12, seed = 1)
    @test okx.n_used == 12 && all(isfinite, okx.lower)

    # a fit without a phylogenetic block ignores Σ_phy, as before
    f0 = fit_gaussian_gllvm(y; K = 1)
    r0 = bootstrap_ci(f0; y = y, n_boot = 12, seed = 2)
    @test bootstrap_ci(f0; y = y, n_boot = 12, seed = 2, Σ_phy = fill(NaN, p, p)).lower == r0.lower
end
