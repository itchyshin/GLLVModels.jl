using GLLVModels, DelimitedFiles, Distributions, LinearAlgebra, Statistics, Test

dir = only(ARGS)
table(file) = readdlm(joinpath(dir,file * ".tsv"), '\t', Any; header=true)[1]
raw, longraw = table("input"), table("long")
wide = (; unit=Int.(raw[:,1]), a=Float64.(raw[:,2]), b=Float64.(raw[:,3]), c=Float64.(raw[:,4]))
long = (; unit=Int.(longraw[:,1]), label=String.(longraw[:,2]), value=Float64.(longraw[:,3]),
          w=Float64.(longraw[:,4]))
wide_formula = :(responses(c,a,b) ~ 1 + latent(1 | unit,d=1,unique=false))
long_formula = :(value ~ 0 + label + latent(0 + label | unit,d=1,unique=false))
grid = [2,.5,Inf,2]
controls = (; g_tol=1e-6, iterations=500, x_tol=1e-8)
wide_path = ridge_path(wide_formula,wide,Normal(); tau=grid,unit=:unit,controls...)
long_path = ridge_path(long_formula,long; tau=grid,unit="unit",response=:label,weights=:w,controls...)

@testset "Pinned Gaussian formula ridge path" begin
    for (path,name) in ((wide_path,"wide-path"),(long_path,"long-path"))
        oracle = table(name)
        @test path isa GLLVModels.GllvmRidgePath
        @test path.tau == Float64.(oracle[:,1])
        @test path.trait == String.(oracle[:,2])
        @test maximum(abs,path.max_loading - Float64.(oracle[:,3])) < 1e-6
        @test path.communality == Float64.(oracle[:,4])
        @test maximum(abs,path.logLik_at_map - Float64.(oracle[:,5])) < 1e-6
        @test path.convergence == Int.(oracle[:,6])
        @test all(ismissing,path.fit_error)
        @test path.max_loading[4:6] == path.max_loading[7:9]
    end

    data = permutedims(hcat(wide.c,wide.a,wide.b))
    Y = data .- mean(data; dims=2)
    native = ridge_path(Y; K=1, tau=grid, trait_names=["c","a","b"],controls...)
    @test wide_path.logLik_at_map == native.logLik_at_map
    @test wide_path.max_loading == native.max_loading
    for row in eachrow(readdlm(joinpath(dir,"coordinates.tsv"),'\t',Float64))
        tau, beta, loading, sigma, reported, objective = row[1], row[2:4], row[5:7], row[8], row[9:10]...
        covariance = Symmetric(loading * loading' + sigma^2 * I)
        factor = cholesky(covariance)
        residual = data .- beta
        expected = -(length(data)*log(2π) + size(data,2)*logdet(factor) +
                     sum(residual .* (factor \ residual)))/2
        @test expected ≈ reported atol=1e-9 rtol=0
        @test objective + reported ≈ sum(abs2,loading)/(2tau^2) atol=1e-9 rtol=0
    end
    @test ridge_path(wide_formula,wide; tau=Inf, controls...).max_loading ≈ native.max_loading[10:12]
    @test ridge_path(long_formula,long; tau=Inf, trait="label", controls...).trait == ["a","b","c"]

    for value in (true, [true], [], [-Inf], [0], [NaN])
        @test_throws ArgumentError ridge_path(wide_formula,wide; tau=value,unit=:unit)
    end
    @test_throws ArgumentError ridge_path(wide_formula,wide,Poisson(); tau=.5,unit=:unit)
    @test_throws ArgumentError ridge_path(wide_formula,wide; tau=.5,unit=:unit,
                                          weights=fill(2.0,length(wide.unit)))
    @test_throws ArgumentError ridge_path(wide_formula,wide; tau=.5,unit=:absent)
    @test_throws ArgumentError ridge_path(wide_formula,merge(wide,(a=fill(missing,length(wide.unit)),));
                                          tau=.5,unit=:unit)
    @test_throws ArgumentError ridge_path(long_formula,long; tau=.5,response=:label,trait=:unit)
    @test_throws ArgumentError ridge_path(long_formula,map(x -> x[2:end],long);
                                          response=:label,unit=:unit)
end
