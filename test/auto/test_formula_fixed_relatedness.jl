using GLLVModels, DelimitedFiles, LinearAlgebra, Test

@testset "Quoted fixed relatedness covariance" begin
    assets=joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    fixture(name)=joinpath(assets,"animal-fixed-a-"*name)
    labels=readlines(fixture("labels.txt"))
    A=readdlm(fixture("A-ordered.csv"),',',Float64)
    Y=permutedims(readdlm(fixture("Y-sites.csv"),',',Float64))
    data=(;site=labels)
    options=(;kernel_env=(;A),kernel_labels=labels,sigma_eps_fixed=0.38)
    ranks=(tip=0:1,)
    @testset "Fixed covariance beside an automatic latent term" begin
        for (kw,key,name,mode) in ((:animal_indep,:A,:animal,:indep),(:animal_dep,:A,:animal,:dep),
                                   (:phylo_indep,:vcv,:phy,:indep),(:phylo_dep,:vcv,:phy,:dep))
            model=:(y ~ 1 + $kw(0 + trait | site, $key=A) + latent(0 + trait | site,d="auto",unique=true))
            fit=gllvm(model,Y,data;options...,ranks,return_selection=true)
            fixed=SourceCovariance(A;groups=eachindex(labels),name,mode)
            tip=SourceCovariance(Matrix{Float64}(I,length(labels),length(labels));
                                 groups=eachindex(labels),name=:tip,mode=:indep)
            explicit=select_lv(Y,[fixed,auto_rank(tip)];ranks,criterion=:bic,sigma_eps_fixed=0.38)
            @test fit.selection.complete && explicit.complete
            @test [a.ranks for a in fit.selection.attempts] == [(tip=0,),(tip=1,)]
            @test [a.bic for a in fit.selection.attempts] == [a.bic for a in explicit.attempts]
            @test fit.fit.trait_covariances == explicit.best.fit.trait_covariances
            positional=gllvm(model,Y,data;options...,ranks=(0:1,),return_selection=true)
            @test [a.bic for a in positional.selection.attempts] == [a.bic for a in explicit.attempts]
            @test_throws r"ordinary latent term only" gllvm(model,Y,data;options...,
                ranks=merge(ranks,NamedTuple{(name,)}(([0],))))
            mask=trues(size(Y)); mask[:,end].=false
            @test_throws r"complete Gaussian responses" gllvm(model,Y,data;options...,ranks,mask)
            @test_throws ArgumentError gllvm(model,Y,data;options..., ranks=merge(ranks,NamedTuple{(name,)}((0:1,))))
            @test_throws ArgumentError gllvm(model,Y,data;options...,kernel_labels=replace(labels,labels[1]=>"absent"),ranks)
        end
        shared=:(y ~ 1 + animal_indep(0 + trait | site,A=A,common=true))
        common_fit=gllvm(shared,Matrix{Union{Missing,Float64}}(Y),data;options...,mask=nothing)
        @test common_fit.converged
        @test all(==(first(diag(only(common_fit.trait_covariances)))),diag(only(common_fit.trait_covariances)))
        @test_throws ArgumentError gllvm(:(y ~ 1 + animal_indep(0 + trait | site,A=A,d="auto")),Y,data;options...)
        @test_throws ArgumentError gllvm(:(y ~ 1 + animal_dep(0 + trait | site,A=A,pedigree=ped)),Y,data;options...)
    end

    identity_kernel = Matrix{Float64}(I, length(labels), length(labels))
    @testset "Fixed relatedness and ordinary covariance must be separable" begin
        for (kw,key) in ((:animal_indep,:A),(:animal_dep,:A),(:phylo_indep,:vcv),(:phylo_dep,:vcv))
            for (values,groups) in ((Y,labels),(repeat(Y;inner=(1,2)),repeat(labels;inner=2)))
                for d in (0,"auto")
                    model=:(y ~ 1 + $kw(0 + trait | site, $key=A) +
                             latent(0 + trait | site,d=$d,unique=true))
                    @test_throws r"must be distinct" gllvm(model,values,(;site=groups);
                                                            kernel_env=(A=identity_kernel,),kernel_labels=labels,sigma_eps_fixed=0.38)
                end
            end
        end
        model=:(y ~ 1 + animal_indep(0 + trait | site, A=A))
        fit=gllvm(model,Y,(;site=labels); kernel_env=(A=identity_kernel,),kernel_labels=labels,sigma_eps_fixed=0.38)
        @test fit.converged
    end
end
