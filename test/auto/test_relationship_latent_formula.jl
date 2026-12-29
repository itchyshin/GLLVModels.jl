using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Ordinary reduced-rank relationship formulas" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    raw, names = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    cols = NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(raw))))
    wide = merge(cols, (; x=Float64.(cols.x), cluster=string.(cols.cluster)))
    long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
            trait=repeat(["a", "b", "c", "d"]; outer=length(wide.unit)),
            x=repeat(wide.x; inner=4),
            value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
    tree = strip(read(joinpath(assets, "phylo-intercept-tree.newick"), String))
    options = (; unit=:unit, kernel_env=(; tree))
    default_formula = :(value ~ 0+trait+x+phylo_latent(0+trait|cluster,tree=tree))
    default_fit = gllvm(default_formula, long; options..., trait=:trait)
    @test default_fit.converged
    @test only(default_fit.sources).rank == 1
    @test !only(default_fit.sources).unique
    @test nobs(default_fit) == 256
    @test loglikelihood(default_fit) ≈ -243.03380310327842 atol=2e-6 rtol=0

    rank_formula = :(responses(a,b,c,d) ~ 1+shared(x)+phylo_latent(species=cluster,
                                                                  tree=tree,d=rank,rho=.55))
    rank_fit = gllvm(rank_formula, wide; unit=:unit, kernel_env=(; tree, rank=2.0))
    @test rank_fit.converged
    @test only(rank_fit.sources).rank == 2
    @test loglikelihood(rank_fit) ≈ -199.77359793072293 atol=2e-6 rtol=0
    @test_throws ArgumentError gllvm(rank_formula, wide; options...)
    for rank in (0, true, 1.5, Inf)
        @test_throws ArgumentError gllvm(rank_formula, wide; unit=:unit, kernel_env=(; tree, rank))
    end

    hurdle = :(responses(a,b,c,d) ~ 1 + phylo_latent(0+response|unit,vcv=K,unique=true) +
               latent(0+response|unit,unique=true))
    @test_throws r"supply rank_criterion with rank_candidates" gllvm(
        hurdle, wide; unit=:unit, family=hurdle_poisson(), rank_candidates=(phy=[0], tip=[0]))
end
