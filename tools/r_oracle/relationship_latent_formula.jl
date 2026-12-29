using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test
response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]

data, headers = readdlm(response_file, ',', Any; header=true)
cols = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(data))))
wide = merge(cols, (; x=Float64.(cols.x), cluster=string.(cols.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a","b","c","d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a,wide.b,wide.c,wide.d))))
tree = strip(read(tree_file,String))
phy, tips = GLLVModels._phylo_latent_tree_precision(tree)
kernel_labels = sort(unique(wide.cluster))
indices = [findfirst(==(name),tips)::Int for name in kernel_labels]
C = GLLVModels._response_precision_covariance(phy.Q, phy.species_aug_id[indices])
Q = inv(Symmetric(C))
Qs = sparse(Q)
parents = kernel_labels[1:length(kernel_labels)÷2]
ped = (id=kernel_labels, sire=[fill(missing, length(parents)); parents],
       dam=[fill(missing, length(parents)); reverse(parents)])
kernel_env = (; tree, C, Q, Qs, d_bound=2, ped)
@testset "Ordinary reduced-rank relationship formulas against pinned R" begin
    for marker in (:phylo_latent, :animal_latent)
        start = marker === :phylo_latent ? (:tree, :tree) : (:A, :C)
        inverse = marker === :phylo_latent ? :Q : :Qs
        cases = (
            ("default", 1, false, (start,)),
            ("rank_two", 2, false, (start, (:d, :d_bound), (:rho, .55))),
            ("unique", 1, true, (start, (:d, 1), (:unique, true), (:rho, .55))),
            ("inverse", 1, false, ((:Ainv, inverse), (:d, 1))),
            ("pedigree", 1, true, ((:pedigree, :ped), (:d, 1), (:unique, true), (:rho, .55))),
        )
        for (setting, d, unique, options) in cases, layout in (:wide, :long)
            setting == "pedigree" && marker !== :animal_latent && continue
            @testset "$marker $setting $layout" begin
                term = Expr(:call, marker, :cluster, [Expr(:kw, key, arg) for (key,arg) in options]...)
                formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                             :(value ~ 0+response+x+$term)
                labels = first(options)[1] in (:tree, :pedigree) ? nothing : kernel_labels
                fit = gllvm(formula, layout === :wide ? wide : long;
                            unit=:unit, kernel_env, kernel_labels=labels)
                @test fit.converged
                src = only(fit.sources)
                @test src.rank == d && src.unique == unique
                for oracle in oracles
                    path(kind) = joinpath(oracle, "$marker-$setting-$layout-$kind.csv")
                    fitted,_ = readdlm(path("fit"), ',', Float64; header=true)
                    coef_R,_ = readdlm(path("coef"), ',', Float64; header=true)
                    cov_R,response_names = readdlm(path("covariance"), ',', Float64; header=true)
                    fitted_cov = extract_Omega(fit; tiers=["phy"], response_names=string.(vec(response_names)),
                                                link_residual=:none).Omega
                    @test abs(loglikelihood(fit)-fitted[1,1]) < 2e-6
                    @test nobs(fit) == fitted[1,2]
                    @test abs(fit.sigma_eps-fitted[1,3]) < 3e-6
                    @test maximum(abs,coef(fit)-vec(coef_R)) < 2e-5
                    @test maximum(abs,Matrix(fitted_cov)-cov_R) < 3e-5
                end
            end
        end
    end
end
