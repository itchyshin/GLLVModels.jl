using GLLVModels, Test, Random

# `fit_phylo_gaussian` passed `collect(float.(y))` to a worker that takes
# `Vector{Float64}`. `float` keeps Float32, Float16 and BigFloat, so those trait
# vectors ended in a raw MethodError naming an internal function.
@testset "fit_phylo_gaussian: trait vectors of any real element type" begin
    Random.seed!(4)
    tree = random_balanced_tree(8)
    y = round.(randn(8); digits = 3)
    newick_free_fit(phy, v) = fit_phylo_gaussian(phy, v)

    for T in (Float32, Float16, BigFloat)
        yt = T.(y)
        ref = fit_phylo_gaussian(tree, Float64.(yt))      # the same values as Float64
        @test ref.converged
        got = try
            newick_free_fit(tree, yt)
        catch err
            err
        end
        @test got isa GLLVModels.PhyloGaussianFit
        if got isa GLLVModels.PhyloGaussianFit
            @test got.negll == ref.negll
            @test got.μ == ref.μ
            @test got.σ²_phy == ref.σ²_phy
            @test got.σ²_eps == ref.σ²_eps
            @test got.converged == ref.converged
        end
    end

    # Element types that already worked give the same fit as before.
    ref = fit_phylo_gaussian(tree, y)
    @test fit_phylo_gaussian(tree, rationalize.(Int, y; tol = 1e-9)).negll == ref.negll
    @test fit_phylo_gaussian(tree, view(y, :)).negll == ref.negll
    yi = round.(Int, 10 .* y)
    @test fit_phylo_gaussian(tree, yi).negll == fit_phylo_gaussian(tree, Float64.(yi)).negll
end

# The `PrecisionPhy` method has the same conversion and needs its own check.
@testset "fit_phylo_gaussian(::PrecisionPhy, y): trait vectors of any real element type" begin
    Random.seed!(4)
    pp = PrecisionPhy(random_balanced_tree(8))
    y = round.(randn(8); digits = 3)
    for T in (Float32, Float16, BigFloat)
        yt = T.(y)
        ref = fit_phylo_gaussian(pp, Float64.(yt))
        @test ref.converged
        got = try
            fit_phylo_gaussian(pp, yt)
        catch err
            err
        end
        @test got isa GLLVModels.PhyloGaussianFit
        if got isa GLLVModels.PhyloGaussianFit
            @test got.negll == ref.negll
            @test got.μ == ref.μ
            @test got.σ²_phy == ref.σ²_phy
            @test got.σ²_eps == ref.σ²_eps
        end
    end
end
