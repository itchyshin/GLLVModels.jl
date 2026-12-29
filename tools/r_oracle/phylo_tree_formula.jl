using GLLVModels, DelimitedFiles, Test
response_file, covariance_file = ARGS[1:2]
oracles = ARGS[3:end]
data, headers = readdlm(response_file, ',', Any; header=true)
cols = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(data))))
wide = merge(cols, (; x=Float64.(cols.x), cluster=string.(cols.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a","b","c","d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a,wide.b,wide.c,wide.d))))
tree = strip(read(joinpath(first(oracles), "tree.newick"),String))
V, _ = readdlm(covariance_file, ',', Float64; header=true)
competing = zeros(size(V))
for i in axes(competing, 1)
    competing[i,i] = 1
end
kernel_labels = sort(unique(wide.cluster))
@testset "Ordinary tree intercepts against pinned R" begin
    for marker in (:phylo_indep, :phylo_dep),
        setting in ("full", "attenuated", "precedence", "common", "common_precedence"),
        layout in (:wide, :long)
        common = startswith(setting, "common")
        common && marker === :phylo_dep && continue
        @testset "$marker $setting $layout" begin
            group = layout === :wide ? :(1 | cluster) : :(0 + response | cluster)
            term = Expr(:call, marker, group, Expr(:kw, :tree, :tree))
            (setting == "attenuated" || common) && push!(term.args, Expr(:kw, :rho, .55))
            occursin("precedence", setting) && push!(term.args, Expr(:kw, :vcv, :competing))
            common && push!(term.args, Expr(:kw, :common, true))
            formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                         :(value ~ 0+response+x+$term)
            labels = setting == "common_precedence" ? kernel_labels : nothing
            fit = gllvm(formula, layout === :wide ? wide : long;
                        unit=:unit, kernel_env=(; tree, competing), kernel_labels=labels)
            src = only(fit.sources)
            @test fit.converged
            @test size(src.covariance, 1) == (setting == "common_precedence" ? 16 : 17)
            @test src.common == common
            @test src.mode === (marker === :phylo_dep ? :dep : :indep)
            groups = layout === :wide ? wide.cluster : wide.cluster[sortperm(wide.unit)]
            for oracle in oracles
                path(kind) = joinpath(oracle, "$marker-$setting-$layout-$kind.csv")
                stats,_ = readdlm(path("fit"), ',', Float64; header=true)
                beta,_ = readdlm(path("coef"), ',', Float64; header=true)
                reference, fitted_groups = readdlm(path("kernel"), ',', Float64; header=true)
                V_R, responses = readdlm(path("response-covariance"), ',', Float64; header=true)
                indices = [findfirst(==(label), groups)::Int for label in vec(fitted_groups)]
                row_map = src.projection[indices,:]
                effective = row_map * src.covariance * row_map'
                covariance = extract_Omega(fit; tiers=["phy"], response_names=string.(vec(responses)),
                                           link_residual=:none).Omega
                @test nobs(fit) == stats[1,2]
                @test maximum(abs, effective-reference) < 5e-13
                @test abs(loglikelihood(fit)-stats[1,1]) < 2e-6
                @test abs(fit.sigma_eps-stats[1,3]) < 3e-6
                @test maximum(abs,coef(fit)-vec(beta)) < 2e-5
                @test covariance.rownames == vec(responses)
                @test maximum(abs,Matrix(covariance)-V_R) < 3e-5
            end
        end
    end
end
