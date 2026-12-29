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

@testset "Ordinary Gaussian source prediction" begin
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
        for oracle in oracles
            path(kind) = joinpath(oracle, "$marker-$layout-$kind.csv")
            frozen,_ = readdlm(path("training"),',',Any;header=true)
            fresh,_ = readdlm(path("fresh"),',',Any;header=true)
            grid = (unit=Int.(fresh[:,1]), cluster=string.(fresh[:,2]), x=Float64.(fresh[:,3]),
                    response=string.(fresh[:,4]))
            @test table.unit == Int.(frozen[order,1])
            @test table.cluster == string.(frozen[order,2])
            @test table.response == string.(frozen[order,4])
            @test table.est ≈ Float64.(frozen[order,6]) atol=2e-5 rtol=0
            @test fitted(fit) == table.est
            @test fitted(fit;re_form=:zero) ≈ Float64.(frozen[order,7]) atol=2e-5 rtol=0
            @test predict(fit,grid) ≈ Float64.(fresh[:,5]) atol=2e-5 rtol=0
            @test predict(fit;newdata=grid,re_form=:zero) ≈ Float64.(fresh[:,6]) atol=2e-5 rtol=0
            @test predict(fit;format=:r_table).trait == table.response
            @test fitted(fit; type=:link) == table.est
            @test predict(fit, grid; format=:table).unit == grid.unit
            @test predict(fit; newdata=grid, var"re.form"=:zero) ==
                  predict(fit; newdata=grid, re_form=:zero)
            if marker === :phylo_dep && layout === :long
                shuffled, _ = readdlm(joinpath(oracle, "shuffled-training.csv"), ',', Any; header=true)
                @test table.unit == Int.(shuffled[:, 1])
                @test table.cluster == string.(shuffled[:, 2])
                @test table.response == string.(shuffled[:, 3])
                @test table.est ≈ Float64.(shuffled[:, 4]) atol=2e-5 rtol=0
            end
        end
    end
end

@testset "Fresh factor contrasts match the fitted design" begin
    habitat = [("edge", "core", "open")[mod1(i, 3)] for i in eachindex(wide.unit)]
    contrasts = Dict(:habitat => DummyCoding(base="edge", levels=["edge", "open", "core"]))
    for layout in (:wide, :long)
        data, formula = if layout === :wide
            merge(wide, (; habitat)),
            :(responses(a,b,c,d) ~ 1 + shared(x) + shared(habitat) + phylo_dep(1|cluster,tree=tree,rho=.55))
        else
            merge(long, (; habitat=repeat(habitat; inner=4))),
            :(value ~ 0 + response + x + habitat + phylo_dep(0+response|cluster,tree=tree,rho=.55))
        end
        fit = gllvm(formula, data; unit=:unit, kernel_env=(; tree), contrasts)
        @test fit.converged
        for oracle in oracles
            rows, _ = readdlm(joinpath(oracle, "$layout-factor.csv"), ',', Any; header=true)
            grid = (unit=Int.(rows[:, 1]), cluster=string.(rows[:, 2]), x=Float64.(rows[:, 3]),
                    response=string.(rows[:, 4]), habitat=string.(rows[:, 5]))
            table = predict(fit, grid; format=:table)
            @test table.unit == grid.unit
            @test table.response == grid.response
            @test table.est ≈ Float64.(rows[:, 6]) atol=2e-5 rtol=0
            @test predict(fit, grid; re_form=:zero) ≈ Float64.(rows[:, 7]) atol=2e-5 rtol=0
            @test table.est[2:3] == predict(fit, grid; re_form=:zero)[2:3]
        end
    end
end
