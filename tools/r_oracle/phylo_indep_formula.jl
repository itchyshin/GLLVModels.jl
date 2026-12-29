# julia --project phylo_indep_formula.jl responses.csv covariance.csv r-output [r-output...]
using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test

function read_phylo_indep_inputs(responses, covariance)
    values, headers = readdlm(responses, ',', Any; header=true)
    raw = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(values))))
    wide = merge(raw, (x=Float64.(raw.x), cluster=string.(raw.cluster)))
    long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
            x=repeat(wide.x; inner=4), response=repeat(["a","b","c","d"]; outer=length(wide.unit)),
            value=vec(permutedims(hcat(wide.a,wide.b,wide.c,wide.d))))
    K, header = readdlm(covariance, ',', Float64; header=true)
    return wide,long,K,string.(vec(header))
end

function phylo_indep_oracle(wide,long,K,labels,outputs)
    order = reverse(axes(K,1))
    C = K[order,order]
    Q = sparse(inv(Symmetric(C)))
    Ks = copy(K)
    Ks[2,:] = K[1,:]
    Ks[:,2] = Ks[:,1]
    options = [
        "vcv" => (:(vcv=C), :(rho=0.55)),
        "A" => (:(A=C), :(rho=0.55)),
        "Ainv" => (:(Ainv=Q), :(rho=0.55)),
        "default" => (:(vcv=C),),
        "common" => (:(vcv=C), :(common=true), :(rho=0.55)),
        "ridge" => (:(vcv=Ks), :(rho=0.55)),
    ]
    for (name, args) in options, layout in (:wide,:long)
        @testset "$name $layout" begin
            key = layout === :wide ? :(1 | cluster) : :(0 + response | cluster)
            term = Expr(:call, :phylo_indep, key, [Expr(:kw, pair.args...) for pair in args]...)
            formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                         :(value ~ 0+response+x+$term)
            data = layout === :wide ? wide : long
            kernel_labels = name == "ridge" ? labels : labels[order]
            fit = gllvm(formula, data; unit=:unit, kernel_env=(;C,Q,Ks), kernel_labels, g_tol=1e-8)
            @test fit.converged
            @test size(fit.mean_design,2) == 5
            @test only(fit.sources).name === :phy
            @test only(fit.sources).common == (name=="common")
            for out in outputs
                file(report) = joinpath(out, "$name-$layout-$report.csv")
                stats, _ = readdlm(file("fit"), ',', Float64; header=true)
                coef_R, _ = readdlm(file("coef"), ',', Float64; header=true)
                cov_R, cov_labels = readdlm(file("response-covariance"), ',', Float64; header=true)
                K_R, K_labels = readdlm(file("kernel"), ',', Float64; header=true)
                fit_order = [findfirst(==(label), kernel_labels)::Int for label in vec(K_labels)]
                fitted_kernel = only(fit.sources).covariance[fit_order,fit_order]
                @test maximum(abs,fitted_kernel-K_R) < 5e-13
                @test abs(loglikelihood(fit)-stats[1,1]) < 2e-6
                @test nobs(fit) == stats[1,2]
                @test abs(fit.sigma_eps-stats[1,3]) < 3e-6
                @test maximum(abs,coef(fit)-vec(coef_R)) < 2e-5
                report = extract_Omega(fit; tiers=["phy"],response_names=string.(vec(cov_labels)),
                                       link_residual=:none)
                @test report.Omega.rownames == vec(cov_labels)
                @test maximum(abs,Matrix(report.Omega)-cov_R) < 3e-5
            end
        end
    end
end

wide,long,K,labels = read_phylo_indep_inputs(ARGS[1],ARGS[2])
@testset "Ordinary supplied phylogenetic covariance against pinned R" begin
    phylo_indep_oracle(wide,long,K,labels,ARGS[3:end])
end
