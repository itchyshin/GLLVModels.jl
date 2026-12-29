# julia --project animal_matrix_formula.jl responses.csv covariance.csv r-output [r-output...]
using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test

function animal_inputs(responses, covariance)
    values, headers = readdlm(responses, ',', Any; header=true)
    raw = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(values))))
    wide = merge(raw, (x=Float64.(raw.x), cluster=string.(raw.cluster)))
    long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
            response=repeat(["a", "b", "c", "d"]; outer=length(wide.unit)),
            x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
    K, header = readdlm(covariance, ',', Float64; header=true)
    return wide, long, K, string.(vec(header))
end

function animal_matrix_oracle(wide, long, K, labels, outputs)
    order = reverse(axes(K, 1))
    kernel_labels = labels[order]
    C = K[order, order]
    Q = inv(Symmetric(C))
    Qs = sparse(Q)
    Z = Matrix{Float64}(I, size(K, 1), size(K, 2))
    founders = length(labels) ÷ 2
    parents = kernel_labels[1:founders]
    ped = (id=kernel_labels, sire=[fill(missing, founders); parents],
           dam=[fill(missing, founders); reverse(parents)])
    kernel_env = (; C, Q, Qs, Z, ped)
    options = (
        "dense" => (:(A=C), :(rho=0.55)),
        "dense_inverse" => (:(Ainv=Q),),
        "sparse_inverse" => (:(Ainv=Qs), :(rho=0.55)),
        "sparse_full" => (:(Ainv=Qs),),
        "pedigree" => (:(pedigree=ped), :(rho=0.55)),
        "covariance_first" => (:(A=C), :(Ainv=Z)),
        "pedigree_first" => (:(pedigree=ped), :(A=C), :(Ainv=Z)),
        "common" => (:(A=C), :(common=true), :(rho=0.55)),
        "common_sparse" => (:(Ainv=Qs), :(common=true), :(rho=0.55)),
        "common_pedigree" => (:(pedigree=ped), :(common=true), :(rho=0.55)),
        "sparse_A" => (:(A=Qs), :(rho=0.55)),
    )
    for marker in (:animal_indep, :animal_dep), (name, args) in options, layout in (:wide, :long)
        common = startswith(name, "common")
        common && marker === :animal_dep && continue
        @testset "$marker $name $layout" begin
            group = layout === :wide ? :(1 | cluster) : :(0 + response | cluster)
            term = Expr(:call, marker, group, [Expr(:kw, arg.args...) for arg in args]...)
            formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                         :(value ~ 0+response+x+$term)
            data = layout === :wide ? wide : long
            matrix_labels = occursin("pedigree", name) ? nothing : kernel_labels
            # Compare the ordinary public fit and its default stopping rule.
            fit = gllvm(formula, data; unit=:unit, kernel_env, kernel_labels=matrix_labels)
            source = only(fit.sources)
            @test fit.converged
            @test fit.gradient_norm <= 1e-6
            @test size(fit.mean_design, 2) == 5
            @test source.name === :phy
            @test source.mode === (marker === :animal_indep ? :indep : :dep)
            @test source.common == common
            projected = source.projection * source.covariance * source.projection'
            groups = layout === :wide ? wide.cluster : wide.cluster[sortperm(wide.unit)]
            for out in outputs
                file(report) = joinpath(out, "$marker-$name-$layout-$report.csv")
                stats, _ = readdlm(file("fit"), ',', Float64; header=true)
                coef_R, _ = readdlm(file("coef"), ',', Float64; header=true)
                cov_R, cov_labels = readdlm(file("response-covariance"), ',', Float64; header=true)
                K_R, K_labels = readdlm(file("kernel"), ',', Float64; header=true)
                indices = [findfirst(==(label), groups)::Int for label in vec(K_labels)]
                @test maximum(abs, projected[indices, indices] - K_R) < 5e-13
                @test abs(loglikelihood(fit) - stats[1,1]) < 2e-6
                @test nobs(fit) == stats[1,2]
                @test abs(fit.sigma_eps - stats[1,3]) < 3e-6
                @test maximum(abs, coef(fit) - vec(coef_R)) < 2e-5
                report = extract_Omega(fit; tiers=["phy"], response_names=string.(vec(cov_labels)),
                                       link_residual=:none)
                @test report.Omega.rownames == vec(cov_labels)
                @test maximum(abs, Matrix(report.Omega) - cov_R) < 3e-5
            end
        end
    end
end

wide, long, K, labels = animal_inputs(ARGS[1], ARGS[2])
@testset "Ordinary animal covariance and pedigree against pinned R" begin
    animal_matrix_oracle(wide, long, K, labels, ARGS[3:end])
end
