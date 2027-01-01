using GLLVModels, Test, Distributions

# `marginal_loglik_laplace` loops over the columns of `Y` and takes column views of `N`,
# `mask`, `offset` and `weights` under `@inbounds`. None of their shapes was checked, so
# an argument with fewer columns than `Y` was read past its end. Measured on main
# a88b78d8f without `--check-bounds=yes` (3 x 6 `Y`): a 3 x 3 trial matrix gave -1.6e15
# where the value is -12.46, a 3 x 3 mask gave -15.82 where the value is -31.60, a 1 x 6
# mask gave -26.06, 3 x 3 weights gave NaN, a length-1 `β` gave -30.95 (stretched over
# the traits), a short `zs` gave -33.97 or a segmentation fault, and extra columns were
# ignored. Each is now a `DimensionMismatch`.
@testset "marginal_loglik_laplace: argument shapes" begin
    Yb = [1 0 1 1 0 1; 0 1 1 0 1 1; 1 1 0 1 0 0]
    Yc = [3 0 1 4 0 2; 0 1 5 0 1 1; 2 1 0 1 0 7]
    N  = ones(Int, 3, 6)
    Λ  = reshape([0.5, -0.3, 0.8], 3, 1)
    β  = [0.1, -0.2, 0.3]
    bml(Nx) = GLLVModels.binomial_marginal_loglik_laplace(Yb, Nx, Λ, β, LogitLink())
    pml(; kw...) = GLLVModels.poisson_marginal_loglik_laplace(Yc, Λ, β; kw...)
    gml(; Λx = Λ, βx = β, kw...) =
        GLLVModels.marginal_loglik_laplace(Poisson(), Yc, N, Λx, βx, LogLink(); kw...)

    @testset "trial counts N" begin
        for Nx in (ones(Int, 3, 3), ones(Int, 3, 9), ones(Int, 1, 6), ones(Int, 4, 6), ones(Int, 6, 3))
            @test_throws DimensionMismatch bml(Nx)
        end
        err = try bml(ones(Int, 3, 3)); nothing catch e; e end
        @test err isa DimensionMismatch
        @test occursin("N is (3, 3); Y is (3, 6)", sprint(showerror, err))
    end

    @testset "mask, offset, weights" begin
        for shp in ((3, 3), (3, 9), (1, 6), (4, 6), (6, 3))
            @test_throws DimensionMismatch pml(mask = trues(shp))
            @test_throws DimensionMismatch pml(offset = zeros(shp))
            @test_throws DimensionMismatch pml(weights = ones(shp))
        end
        @test_throws DimensionMismatch pml(mask = trues(18))
        @test_throws DimensionMismatch pml(offset = zeros(18))
        @test_throws DimensionMismatch pml(weights = ones(18))
        err = try pml(mask = trues(3, 3)); nothing catch e; e end
        @test occursin("mask is (3, 3); Y is (3, 6)", sprint(showerror, err))
    end

    @testset "Λ, β and zs" begin
        @test_throws DimensionMismatch gml(βx = [0.1])
        @test_throws DimensionMismatch gml(βx = [0.1, 0.2])
        @test_throws DimensionMismatch gml(βx = [0.1, 0.2, 0.3, 0.4])
        @test_throws DimensionMismatch gml(Λx = reshape([0.5], 1, 1))
        @test_throws DimensionMismatch gml(Λx = reshape([0.5, 0.1, 0.3, 0.2], 4, 1))
        @test_throws DimensionMismatch gml(zs = [zeros(1) for _ in 1:3])
        @test_throws DimensionMismatch gml(zs = [zeros(1) for _ in 1:7])
    end

    @testset "arguments of the right shape are unchanged" begin
        # Values measured on main a88b78d8f (Julia 1.12.6).
        @test bml(N) ≈ -12.464945948268369 rtol = 1e-12
        @test pml() ≈ -31.600847878992276 rtol = 1e-12
        @test pml(offset = ones(3, 6)) ≈ -37.1834663491275 rtol = 1e-12
        @test pml(mask = trues(3, 6)) == pml()
        @test pml(weights = ones(3, 6)) ≈ pml() rtol = 1e-12
        @test pml(mask = BitMatrix(Bool[1 0 1 1 1 1; 1 1 1 1 0 1; 1 1 1 1 1 1])) > pml()
        # A `zs` entry of the wrong length still falls back to a fresh mode solve (documented).
        @test gml(zs = [zeros(2) for _ in 1:6]) == gml()
        # K = 0 (no latent variable) and an empty set of sites are still accepted.
        @test isfinite(GLLVModels.marginal_loglik_laplace(Poisson(), Yc, N, zeros(3, 0), β, LogLink()))
        @test GLLVModels.marginal_loglik_laplace(Poisson(), zeros(Int, 3, 0), zeros(Int, 3, 0), Λ, β,
                                                 LogLink()) == 0.0
    end
end
