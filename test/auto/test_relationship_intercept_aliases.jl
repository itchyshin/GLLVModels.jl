using DelimitedFiles, GLLVModels, Test

@testset "Relationship alias admission through the ordinary fitter" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    rows, header = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
    wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
    tree = strip(read(joinpath(assets, "phylo-intercept-tree.newick"), String))
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + phylo_scalar(x|cluster,tree=tree)),
                                     wide; unit=:unit, kernel_env=(; tree))
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + phylo_unique(cluster,tree=tree,rho=.55)),
                                     wide; unit=:unit, kernel_env=(; tree))
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + animal_scalar(cluster)),
                                     wide; unit=:unit)
    fit = @test_logs (:warn, r"phylo_scalar.*common = true") gllvm(
        :(responses(a,b,c,d) ~ 1 + shared(x) + phylo_scalar(species=cluster,tree=tree)),
        wide; unit=:unit, kernel_env=(; tree))
    @test fit.converged
    @test only(fit.sources).common
    @test length(fitted(fit)) == nobs(fit) == 256
    bar_fit = @test_logs (:warn, r"phylo_scalar.*common = true") gllvm(
        :(responses(a,b,c,d) ~ 1 + shared(x) + phylo_scalar(1|cluster,tree=tree)),
        wide; unit=:unit, kernel_env=(; tree))
    @test loglikelihood(bar_fit) == loglikelihood(fit)
    @test fitted(bar_fit) == fitted(fit)
end
