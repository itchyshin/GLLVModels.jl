using GLLVModels, DelimitedFiles, LinearAlgebra, Statistics, Test
const GL = GLLVModels
out, runtime = ARGS

function fixture(file)
    return readdlm(joinpath(out,"pin",file * ".tsv"),'\t',Any; header=true)
end

@testset "Grouped Gaussian point ICC and Wald repeatability" begin
    x = readdlm(joinpath(out,"pin","repeated-input.tsv"),'\t',Any)
    y = reshape(Float64.(x[:,5]),3,:)
    unit = Int.(x[1:3:end,1])
    records = [(Int(x[i,1]),Int(x[i,2])) for i in 1:3:size(x,1)]
    terms = [GroupingTerm(:unit;mode=:indep),GroupingTerm(:unit_obs;mode=:indep)]
    fit = gllvm(@formula(value ~ 1),y,NamedTuple(); grouping=terms,unit,unit_obs=records)
    ref = vec(readdlm(joinpath(out,"pin","repeated-fit.txt"),Float64))
    points, cols = fixture("repeated-points")
    labels = String.(points[:,1])
    @test fit.converged && fit.hessian_positive_definite
    @test isapprox(loglikelihood(fit),ref[1]; atol=1e-7,rtol=0)
    @test isapprox(fit.sigma_eps,ref[2]; atol=1e-5,rtol=0)
    @test all(isapprox.(diag(fit.term_covariances[1]),Float64.(points[:,2]); atol=2e-5,rtol=0))
    @test all(isapprox.(diag(fit.term_covariances[2]),Float64.(points[:,3]); atol=2e-5,rtol=0))
    point = extract_ICC_site(fit; response_names=labels)
    @test point.names == labels
    @test all(isapprox.(point,Float64.(points[:,4]); atol=1e-5,rtol=0))
    @test extract_ICC_site(fit; link_residual="none") == point
    @test extract_communality(fit) === nothing
    @test extract_communality(fit; level="unit_obs") === nothing
    @test_throws ArgumentError extract_repeatability(fit; method=:profile)
    for level in (.95,.9)
        target, header = fixture("repeated-wald-$level")
        report = extract_repeatability(fit; level, response_names=labels)
        @test Tuple(Symbol.(vec(header))) == propertynames(first(report))
        @test getproperty.(report,:trait) == labels
        @test getproperty.(report,:R) == point
        @test all(==("wald"),getproperty.(report,:method))
        for (col,key) in ((2,:R),(3,:lower),(4,:upper))
            discrepancy = maximum(abs.(getproperty.(report,key).-Float64.(target[:,col])))
            println(level," ",key," maximum absolute difference: ",discrepancy)
            @test discrepancy < 2e-5
        end
    end
end

@testset "Native R point communalities" begin
    for tag in ("gaussian","gaussian-unique","beta")
        if tag == "beta"
            raw = readdlm(joinpath(runtime,"response-kernel-coefficients","bridge-beta","pin",
                                  "beta-masked-input.tsv"),'\t',Any)
            y = permutedims(map(x -> x == "NA" ? missing : Float64(x),raw[:,2:end]))
            data = (; unit=String.(raw[:,1]),r1=y[1,:],r2=y[2,:],r3=y[3,:],r4=y[4,:])
            fit = gllvm(:(responses(r1,r2,r3,r4) ~ 1 + latent(1|unit,d=1,unique=false)),
                        data; unit=:unit,family=GL.Beta(),missing=miss_control(response="include"))
            opts = (; y,response_names=["r1","r2","r3","r4"])
            full, _ = fixture("beta-full-grid-means")
            @test opts.response_names == full[:,1]
            predicted = vec(mean(predict(fit; y);dims=2))
            @test maximum(abs,predicted-Float64.(full[:,2])) < 1e-6
            observed = .!ismissing.(y)
            measured = GL._trait_mean_fitted(fit,coalesce.(y,.5);mask=observed)
            @test maximum(abs,measured-Float64.(full[:,2])) > 1e-3
            tol = 2e-5
        else
            separate = tag == "gaussian-unique"
            raw, header = readdlm(joinpath(runtime,separate ? "matched-vp.csv" : "matched-gaussian.csv"),
                                  ',',Float64; header=true)
            data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
            form = separate ?
                :(responses(a,b,c,d) ~ 1 + latent(1|id,d=1,unique=true)) :
                :(responses(a,b,c) ~ 1 + latent(1|id,d=1,unique=false))
            fit = gllvm(form,data; unit=:id)
            opts = (;)
            tol = 1e-5
        end
        for link in (:auto,:none)
            ref, _ = fixture("$tag-$link")
            values = extract_communality(fit; opts...,link_residual=link)
            @test values.names == String.(ref[:,1])
            error = maximum(abs.(values .- Float64.(ref[:,2])))
            println(tag," ",link," maximum absolute communality difference: ",error)
            @test error < tol
        end
        @test extract_communality(fit; opts...,level="unit_obs") === nothing
        @test_throws ArgumentError extract_communality(fit; opts...,ci=true)
    end
end
