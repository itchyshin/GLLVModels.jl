using DelimitedFiles, GLLVModels, LinearAlgebra, Random, Test

length(ARGS) == 2 || error("Usage: known_scale_gaussian_dep_simulation.jl INPUT ORACLE_DIR")
input, oracle = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
wide = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(wide.unit)
long = map(reverse, (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(wide.a,wide.b,wide.c,wide.d)))
wf = :(responses(a,b,c,d) ~ 1 + dep(1 | unit))
lf = :(value ~ 0 + response + dep(0 + response | unit))
read_tsv(key) = readdlm(joinpath(oracle,"$key.tsv"), '\t', Any)

function compare_draws(draws, key)
    expected = read_tsv(key)
    @test size(draws) == size(expected)
    masked = expected .== "NA"
    @test ismissing.(draws) == masked
    @test maximum(abs, Float64.(draws[.!masked]) - Float64.(expected[.!masked]); init=0.) < 1e-6
end

function compare_ranks(report, key)
    rows = diagnostic_table(report)
    data, header = readdlm(joinpath(oracle,"$key.tsv"), '\t', Any; header=true)
    @test keys(rows) == Tuple(Symbol.(vec(header)))
    @test length(rows.u) == size(data, 1)
    for (j,k) in enumerate(keys(rows))
        ref = data[:,j]
        if k in (:cdf_lower,:cdf_upper)
            @test all(ismissing,rows[k]) && all(==("NA"),ref)
        elseif k in (:u,:residual,:observed)
            @test maximum(abs, rows[k] - Float64.(ref)) < 1e-12
        elseif k === :condition_on_RE
            @test uppercase.(string.(rows[k])) == string.(ref)
        else
            @test rows[k] == ref
        end
    end
end

@testset "Known-SD Gaussian simulation and rank residuals" begin
    wide_fit = gllvm(wf, wide; known_sigma_eps=.3)
    long_fit = gllvm(lf, long; known_sigma_eps=.3)
    for (layout,fit) in (("wide",wide_fit),("long",long_fit))
        signs = Int.(vec(read_tsv("$layout-signs")))
        Random.seed!(33)
        expected = rand(UInt)
        Random.seed!(33)
        for condition_on_RE in (true,false)
            name = condition_on_RE ? "conditional" : "marginal"
            loading_signs = condition_on_RE ? nothing : signs
            suffix = "$layout-$name"
            draws = simulate(fit; nsim=7,seed=31,condition_on_RE,loading_signs)
            compare_draws(draws,"$suffix-draws")
            @test simulate(fit,1; seed=31,condition_on_RE,loading_signs) == draws[:,1:1]
            full = residuals(fit; type=:simulation_rank,nsim=7.0,seed=31,condition_on_RE,loading_signs)
            subset = residuals(fit; type="s",scale=:uniform,response="b",ndraws=7,
                               seed=31,condition_on_RE,loading_signs)
            compare_ranks(full,"$suffix-rank")
            compare_ranks(subset,"$suffix-selected")
            a,b = diagnostic_table(full), diagnostic_table(subset)
            @test b.var".row" == findall(==("b"),a.trait)
            @test maximum(abs,b.u - a.u[b.var".row"]) > .05
        end
        @test rand(UInt)==expected
        fresh = (unit=[wide.unit[4], maximum(wide.unit)+1, wide.unit[2]], response=["d","b","a"])
        compare_draws(simulate(fit; nsim=2,seed=31,newdata=fresh,condition_on_RE=false),"$layout-fresh")
        missing_response = merge(fresh,(response=["d",missing,"a"],))
        compare_draws(simulate(fit; nsim=2,seed=31,newdata=missing_response),"$layout-fresh-missing")
        compare_ranks(residuals(fit;type=:simulation_rank,nsim=4,seed=-.5,scale=:uniform),
                      "$layout-negative-seed")
        @test simulate(fit; nsim=3,rng=Xoshiro(50)) == simulate(fit; nsim=3,rng=Xoshiro(50))
        factor = GLLVModels._known_scale_dep_simulation_factor(fit.fit,nothing)
        @test factor * factor' ≈ Matrix(extract_Sigma(fit).Sigma) atol=1e-12 rtol=0
    end
    reordered = gllvm(wf,map(reverse,wide);known_sigma_eps=.3)
    signs = Int.(vec(read_tsv("wide-reversed-signs")))
    compare_draws(simulate(reordered;nsim=3,seed=31,loading_signs=signs),"wide-reversed-marginal")

    declared = Int.(vec(read_tsv("wide-declared-signs")))
    compare_draws(simulate(wide_fit;nsim=3,seed=31,loading_signs=declared,
                           unit_levels=reverse(wide.unit)),"wide-declared-marginal")
    @test_throws ArgumentError simulate(wide_fit;unit_levels=fill(1,n))
    @test_throws ArgumentError simulate(wide_fit;unit_levels=wide.unit,condition_on_RE=true)

    rank_zero = gllvm(wf,wide;known_sigma_eps=10.)
    @test all(isfinite,simulate(rank_zero;nsim=2,seed=31))
    underdetermined = gllvm(wf,map(x -> x[1:2],wide);known_sigma_eps=.3)
    L = GLLVModels._known_scale_dep_simulation_factor(underdetermined.fit,nothing)
    @test L * L' ≈ Matrix(extract_Sigma(underdetermined).Sigma) atol=1e-12 rtol=0
    @test size(simulate(underdetermined;seed=31)) == (8,1)

    @test_throws ArgumentError simulate(wide_fit;nsim=0)
    @test_throws ArgumentError simulate(wide_fit,2;nsim=3)
    @test_throws ArgumentError simulate(wide_fit;seed=1,rng=Xoshiro(1))
    @test_throws ArgumentError simulate(wide_fit;loading_signs=[1,1,0,1])
    @test_throws ArgumentError simulate(wide_fit;loading_signs=(1,1,1,1),condition_on_RE=true)
    @test_throws ArgumentError residuals(wide_fit;type=:simulation_rank,nsim=3,ndraws=4)
end
