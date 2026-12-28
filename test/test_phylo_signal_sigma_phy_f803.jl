using GLLVModels, Test, Random, LinearAlgebra, Logging

# Σ_phy enters phylo_signal and its intervals through its diagonal, read by trait
# index. A matrix of the wrong size was read by its first p diagonal entries with
# no message (larger), was a raw BoundsError (smaller), or made the Wald route
# return :failed with pd_hessian = false although the Hessian was never formed.
@testset "phylo_signal and its intervals: Σ_phy must be p × p" begin
    rng = MersenneTwister(1214)
    p, n = 5, 120
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    A = let M = randn(rng, p, p); S = M * M' + p * I
        D = Diagonal(1 ./ sqrt.(diag(S))); Matrix(Symmetric(D * S * D)) end
    phy = 0.9 .* (cholesky(Symmetric(A)).L * randn(rng, p))
    yp = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ phy
    fit = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = A)
    msg(f) = try f(); "" catch err; err isa ArgumentError ? err.msg : "not an ArgumentError: $(typeof(err))" end
    big = Matrix(2.0I, p + 3, p + 3)
    small = Matrix(2.0I, 2, 2)
    wide = hcat(A, ones(p))

    @testset "the fit's own Σ_phy is unchanged" begin
        h2 = GLLVModels.phylo_signal(fit; Σ_phy = A)
        S = GLLVModels.sigma_y_site(fit)
        v = fit.pars.σ_phy .^ 2 .* diag(A)
        @test h2 ≈ v ./ (v .+ diag(S))
        @test GLLVModels.phylo_signal(fit) ≈ (fit.pars.σ_phy .^ 2) ./ (fit.pars.σ_phy .^ 2 .+ diag(S))
        w = GLLVModels.phylo_signal_wald_ci(fit, 1; y = yp, Σ_phy = A)
        @test w.method === :transformed_wald
        @test w.estimate ≈ h2[1]
        @test 0 < w.lower < w.estimate < w.upper < 1
    end

    @testset "wrong size is an ArgumentError naming the size" begin
        for bad in (big, small, wide)
            @test occursin("must be $p × $p", msg(() -> GLLVModels.phylo_signal(fit; Σ_phy = bad)))
            @test occursin("must be $p × $p", msg(() -> GLLVModels.phylo_signal_wald_ci(fit, 1; y = yp, Σ_phy = bad)))
            @test occursin("must be $p × $p", msg(() -> GLLVModels._phylo_signal_wald_ci_all(fit; y = yp, Σ_phy = bad)))
            @test occursin("must be $p × $p", msg(() -> GLLVModels.profile_ci_phylo_signal(fit, 1; y = yp, Σ_phy = bad)))
        end
    end

    @testset "a larger matrix: the message asks for the traits' subset" begin
        full = Matrix(2.0I, p + 3, p + 3)
        idx = [6, 2, 8, 1, 4]                  # where the five traits sit among the tips
        full[idx, idx] = A
        m = msg(() -> GLLVModels.phylo_signal(fit; Σ_phy = full))
        @test occursin("Σ_phy[idx, idx]", m)
        @test GLLVModels.phylo_signal(fit; Σ_phy = full[idx, idx]) == GLLVModels.phylo_signal(fit; Σ_phy = A)
    end

    @testset "a fit with no phylogenetic block still returns NaN" begin
        f0 = fit_gaussian_gllvm(yp; K = 1)
        @test all(isnan, GLLVModels.phylo_signal(f0))
        @test all(isnan, GLLVModels.phylo_signal(f0; Σ_phy = big))
    end
end
