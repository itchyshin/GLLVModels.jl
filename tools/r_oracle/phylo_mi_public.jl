using DelimitedFiles, GLLVModels, Test

input, reference = ARGS
rank = length(ARGS) == 3 ? parse(Int,ARGS[3]) : 1
y = readdlm(joinpath(input,"Y.csv"),',',Float64;skipstart=1)
xs = readdlm(joinpath(input,"x.csv"),',';skipstart=1)[:,1]
x = Union{Missing,Float64}[v == "NA" ? missing : Float64(v) for v in xs]
tips = readlines(joinpath(reference,"tips.txt"))
tree = read(joinpath(reference,"tree.newick"),String)
p, n = size(y)
data = (; unit=repeat(1:n;inner=p),response=repeat(tips;outer=n),value=vec(y),x=repeat(x;outer=n))
formula = :(value ~ 1 + mi(x) + latent(0 + response | unit, d=$rank, unique=false))
impute = (; x=:(x ~ phylo(1 | response,tree=tree)))
opts = (; unit=:unit,response=:response,cluster=:response,impute,kernel_env=(;tree),
          missing=miss_control(predictor="model"))
rtable(tag,name) = readdlm(joinpath(reference,"$tag-$name.tsv"),'\t',Any;header=true)

@testset "Ordinary phylogenetic missing-predictor formula" begin
    for se in (false,true)
        tag = se ? "se" : "no-se"
        fit = gllvm(formula,data;opts...,se)
        @test loglikelihood(fit) ≈ parse(Float64,strip(read(joinpath(reference,"$tag-loglik.txt"),String))) atol=1e-6 rtol=0
        signal = phylo_signal_mi(fit)
        expected, header = rtable(tag,"signal")
        @test keys(signal) == Tuple(Symbol.(vec(header)))
        @test signal.variable == expected[1,1]
        for (key,j) in ((:lambda,2),(:sd_x,3),(:sigma_x,4))
            @test getproperty(signal,key) ≈ Float64(expected[1,j]) atol=2e-6 rtol=0
        end
        @test signal.weak == (expected[1,5] == "TRUE")
        @test signal.threshold == expected[1,6]
        @test_logs (:warn,r"weak") phylo_signal_mi(fit;variable=:x,threshold=0.99,warn=true)
        @test_throws ArgumentError phylo_signal_mi(fit;variable="other")

        out = imputed(fit;rows="all")
        values, cols = rtable(tag,"imputed")
        @test keys(out) == Tuple(Symbol.(vec(cols)))
        @test out.level_id == values[:,3]
        for (key,j) in ((:variable,1),(:level,2),(:original_row,4),(:model_row,5),
                         (:source,9),(:uncertainty_status,10))
            @test getproperty(out,key) == values[:,j]
        end
        observed = values[:,6] .== "TRUE"
        @test out.observed == observed
        @test out.estimate ≈ Float64.(values[:,7]) atol=2e-6 rtol=0
        has_se = values[:,8] .!= "NA"
        @test .!isnan.(out.std_error) == has_se
        if any(has_se)
            gap = maximum(abs,out.std_error[has_se] .- Float64.(values[has_se,8]))
            println("Largest pinned R standard-error gap: ",gap)
            @test gap < 2e-6
        end
        @test imputed(fit).level_id == out.level_id[.!observed]
        @test all(isnan,imputed(fit;se=false).std_error)
    end

    shuffled = map(reverse,data)
    fit = gllvm(formula,shuffled;opts...,se=false)
    values, _ = rtable("no-se","imputed")
    @test imputed(fit;rows=:all).level_id == values[:,3]
    @test imputed(fit;rows=:all).estimate ≈ Float64.(values[:,7]) atol=2e-6 rtol=0

    reordered_tree = read(joinpath(reference,"tree-permuted.newick"),String)
    reordered = gllvm(formula,shuffled;opts...,kernel_env=(tree=reordered_tree,),se=false)
    reordered_rows = imputed(reordered;rows=:all)
    @test Set(reordered_rows.level_id) == Set(tips)
    @test reordered_rows.level_id != tips
    by_label = Dict(zip(reordered_rows.level_id,reordered_rows.estimate))
    @test [by_label[label] for label in values[:,3]] ≈ Float64.(values[:,7]) atol=2e-6 rtol=0
    @test loglikelihood(reordered) ≈ loglikelihood(fit) atol=1e-6 rtol=0

    varying = copy(data.x)
    varying[p+1] = 2.5
    @test_throws ArgumentError gllvm(formula,merge(data,(x=varying,));opts...,se=false)
    duplicate = map(v -> v[[1:end;1]],data)
    @test_throws ArgumentError gllvm(formula,duplicate;opts...,se=false)
    incomplete = map(v -> v[2:end],data)
    @test_throws ArgumentError gllvm(formula,incomplete;opts...,se=false)
    @test_throws ArgumentError gllvm(formula,data;opts...,cluster=:unit,se=false)
    @test_throws ArgumentError gllvm(formula,data;opts...,kernel_env=(;),se=false)
    @test_throws ArgumentError gllvm(:(value ~ 1 + mi(x) + latent(0 + response | unit)),
                                      data;opts...,se=false)
end
