using DelimitedFiles, GLLVModels, StatsModels, Test

response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
raw, headers = readdlm(response_file, ',', Any; header=true)
columns = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(raw))))
wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a","b","c","d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a,wide.b,wide.c,wide.d))))
tree = strip(read(tree_file, String))
phy, tips = GLLVModels._phylo_latent_tree_precision(tree)
kernel_labels = sort(unique(wide.cluster))
indices = [findfirst(==(name),tips)::Int for name in kernel_labels]
A = GLLVModels._response_precision_covariance(phy.Q, phy.species_aug_id[indices])
env = (; tree, A)

@testset "Gaussian source training prediction SE" begin
    for marker in (:phylo_indep,:phylo_dep,:phylo_latent,:animal_dep), layout in (:wide,:long)
        bar = layout === :wide ? :(1 | cluster) : :(0 + response | cluster)
        provider = marker === :animal_dep ? :A : :tree
        term = marker === :phylo_latent ?
            :(phylo_latent(cluster, tree=tree, rho=.55, unique=true)) :
            Expr(:call,marker,bar,Expr(:kw,provider,provider),Expr(:kw,:rho,.55))
        formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                     :(value ~ 0+response+x+$term)
        order = layout === :wide ? collect(eachindex(long.unit)) : reverse(eachindex(long.unit))
        input = layout === :wide ? wide : map(col->col[order],long)
        fit = gllvm(formula,input;unit=:unit,kernel_env=env,
                    kernel_labels=provider === :A ? kernel_labels : nothing)
        @test fit.converged
        table = predict(fit; format=:table)
        r_report = predict(fit; format=:r_table, se_fit=true)
        population = fitted(fit; re_form=:zero, se_fit=true)
        @test r_report.unit == table.unit
        @test r_report.cluster == table.cluster
        @test r_report.trait == table.response
        @test r_report.est == table.est
        @test population.est == fitted(fit; re_form=:zero)
        @test population.se_fit == r_report.var"se.fit"
        @test_throws ArgumentError predict(fit, input; se_fit=true)
        @test_throws ArgumentError predict(fit; se_fit=true, var"se.fit"=true)
        for oracle in oracles
            report_path = joinpath(oracle, "$marker-$layout-prediction.csv")
            rows, _ = readdlm(report_path, ',', Any; header=true)
            @test r_report.unit == Int.(rows[order,1])
            @test r_report.trait == string.(rows[order,2])
            @test r_report.est ≈ Float64.(rows[order,3]) atol=2e-5 rtol=0
            @test population.est ≈ Float64.(rows[order,4]) atol=2e-5 rtol=0
            max_gap = maximum(abs, r_report.var"se.fit" - Float64.(rows[order,5]))
            println("$marker $layout max SE gap = $max_gap")
            @test max_gap < 5e-6
        end
    end
end
