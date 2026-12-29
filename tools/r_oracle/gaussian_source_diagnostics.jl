using DelimitedFiles, GLLVModels, Random, StatsModels, Test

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

@testset "Gaussian relationship residual and Q–Q reports" begin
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
        next_random = rand(copy(Random.default_rng()), UInt64)
        normal = diagnostic_table(residuals(fit; seed=200))
        @test rand(copy(Random.default_rng()), UInt64) == next_random
        selected = diagnostic_table(residuals(fit; type=:ran, scale=:uni, seed=200,
                                              response=["d","b","d"], condition_on_RE=false, nsim=7))
        @test all(==(200), selected.seed)
        @test selected.var".row" == findall(in(("b", "d")), normal.trait)
        @test selected.residual == normal.u[selected.var".row"]
        @test all(==("ok"), normal.status)
        @test diagnostic_table(residuals(fit; trait=["none","b"])).trait == fill("b",64)
        @test_throws ArgumentError residuals(fit; trait="unseen")
        @test_throws ArgumentError residuals(fit; trait="a", response="b")
        @test_throws ArgumentError residuals(fit; type=:pearson)
        @test_throws ArgumentError residuals(fit; type=:simulation_rank, nsim=1)
        @test_throws ArgumentError residuals(fit; scale=:link)
        plot = predictive_check(fit; trait=["d","b"], seed=200)
        @test getproperty.(plot.panels, :label) == ["b", "d"]
        @test diagnostic_table(plot).residual == normal.residual[selected.var".row"]
        @test diagnostic_table(plot; table=:row_status) == (status=["ok"], n=[128])
        @test occursin("Gaussian residual Q–Q plot", repr(MIME"image/svg+xml"(), plot))
        @test_throws ArgumentError predictive_check(fit; type=:rootogram)

        for oracle in oracles
            path(kind) = joinpath(oracle, "$marker-$layout-$kind.csv")
            reference, _ = readdlm(path("normal"), ',', Any; header=true)
            rows = reference[order,:]
            @test normal.var".row" == collect(axes(rows,1))
            @test normal.trait == string.(rows[:,2])
            @test normal.trait_id == Int.(rows[:,3])
            @test normal.family_id == Int.(rows[:,4])
            @test normal.family == string.(rows[:,5])
            @test normal.link_id == Int.(rows[:,6])
            @test normal.observed == Float64.(rows[:,7])
            @test normal.cdf_lower ≈ Float64.(rows[:,8]) atol=2e-5 rtol=0
            @test normal.cdf_upper == normal.cdf_lower
            @test normal.u ≈ Float64.(rows[:,10]) atol=2e-5 rtol=0
            max_gap = maximum(abs, normal.residual - Float64.(rows[:,11]))
            @test max_gap < 2e-5
            @test normal.method == string.(rows[:,14])
            @test normal.seed == Int.(rows[:,15])

            filtered, _ = readdlm(path("selected"), ',', Any; header=true)
            selected_order = layout === :wide ? axes(filtered,1) : reverse(axes(filtered,1))
            @test selected.trait == string.(filtered[selected_order,2])
            @test selected.residual ≈ Float64.(filtered[selected_order,11]) atol=2e-5 rtol=0
            qq, _ = readdlm(path("qq"), ',', Any; header=true)
            for panel in plot.panels
                points = qq[qq[:,1] .== panel.label,:]
                @test panel.theoretical ≈ Float64.(points[:,2]) atol=1e-13 rtol=0
                @test panel.sample ≈ Float64.(points[:,3]) atol=2e-5 rtol=0
            end
            println("$marker $layout maximum residual gap = $max_gap")
        end
    end
end
