using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Quoted phylogenetic intercepts with a supplied tree" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    data, headers = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(data))))
    wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
    tree = strip(read(joinpath(assets, "phylo-intercept-tree.newick"), String))
    formula = :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_dep(1 | cluster, tree=tree))
    fit = gllvm(formula, wide; unit=:unit, kernel_env=(; tree))
    src = only(fit.sources)
    @test fit.converged
    @test nobs(fit) == 256
    @test loglikelihood(fit) ≈ -102.8217009720853 atol=2e-6 rtol=0
    @test size(src.covariance) == (17, 17)
    @test diag(src.covariance) ≈ ones(17) atol=2e-14 rtol=0
    @test count(iszero, vec(sum(src.projection; dims=1))) == 1
    wrong_tree = replace(tree, "unmeasured:1.3" => "unmeasured:1.6")
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, kernel_env=(tree=wrong_tree,))
    wrong_labels = merge(wide, (; cluster=replace(wide.cluster, "g01"=>"absent")))
    @test_throws ArgumentError gllvm(formula, wrong_labels; unit=:unit, kernel_env=(; tree))
    @test_throws ArgumentError gllvm(formula, wide; unit=:unit, kernel_env=(; tree),
                                    kernel_labels=sort(unique(wide.cluster)))
end
