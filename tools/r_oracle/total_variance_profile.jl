using DelimitedFiles, GLLVModels, StatsModels, Statistics, Test

directory = only(ARGS)
function read_report(tag,name)
    return readdlm(joinpath(directory,"$tag-$name.tsv"),'\t',Any;header=true)
end
function check_profile(tag,formula,indices,level; policy=nothing)
    raw, schema = read_report(tag,"input")
    keys = Tuple(Symbol.(vec(schema)))
    values = map(eachcol(raw)) do column
        all(v -> v isa Real,column) && return Float64.(column)
        return Union{Missing,Float64}[v == "NA" ? missing : Float64(v) for v in column]
    end
    data = NamedTuple{keys}(Tuple(values))
    fit = policy === nothing ? gllvm(formula,data;unit=:id) : gllvm(formula,data;unit=:id,missing=policy)
    @test loglikelihood(fit) ≈ parse(Float64,strip(read(joinpath(directory,"$tag-loglik.txt"),String))) atol=3e-6 rtol=0
    expected, header = read_report(tag,"profile")
    actual = profile_ci_total_variance(fit;trait_idx=indices,level)
    @test length(actual) == size(expected,1)
    @test propertynames(first(actual)) == Tuple(Symbol.(vec(header)))
    for (i,row) in enumerate(actual)
        @test row.trait == expected[i,1]
        @test row.tier == expected[i,2]
        @test row.estimate ≈ Float64(expected[i,3]) atol=3e-6 rtol=0
        for (key,j) in ((:lower,4),(:upper,5))
            endpoint = getproperty(row,key)
            pinned = expected[i,j]
            @test ismissing(endpoint) == (pinned == "NA")
            if !ismissing(endpoint)
                gap = abs(log(endpoint/Float64(pinned)))
                println(tag, " ", row.trait, " ", key, " log endpoint gap ",gap)
                # The pinned profile uses a 0.005 root tolerance on log variance.
                # Its optimizer can return a usable finite refit without a success flag.
                @test gap < 0.005
            end
        end
        @test row.method == expected[i,6]
        @test row.interval_status == expected[i,7]
    end
    return fit, data, actual
end

@testset "Ordinary unit total-variance profiles" begin
    rank1, data, profile = check_profile("rank1", :(responses(a,b,c) ~ 1 + latent(1 | id,d=1,unique=true)), [3,1,3], .9)
    @test profile[1] == profile[3]
    labels = ["a","b","c"]
    long = (unit=repeat(data.id,3),response=repeat(labels;inner=length(data.id)),
            value=vcat(data.a,data.b,data.c))
    long_fit = gllvm(@formula(value ~ 1),long; unit=:unit,response=:response,K=1,pervar=true,
                      keep_data=true,fixed_residual_sd=rank1.fit.fixed_residual_sd)
    @test loglikelihood(long_fit) ≈ loglikelihood(rank1) atol=3e-6 rtol=0
    long_report = profile_ci_total_variance(long_fit;trait_idx=[3,1,3],level=.90)
    @test [row.trait for row in long_report] == [row.trait for row in profile]
    @test [row.estimate for row in long_report] ≈ [row.estimate for row in profile] atol=3e-6 rtol=0
    @test [row.lower for row in long_report] ≈ [row.lower for row in profile] atol=1e-5 rtol=0
    @test [row.upper for row in long_report] ≈ [row.upper for row in profile] atol=1e-5 rtol=0
    @test profile_ci_total_variance(rank1;trait_idx=Int[]) === nothing
    legacy = @test_logs (:warn,r"deprecated") profile_ci_total_variance(rank1;tier="B",trait_idx=3,level=.9)
    @test only(legacy) == profile[1]
    @test_throws ArgumentError profile_ci_total_variance(rank1;tier=:unit_obs)
    @test_throws ArgumentError profile_ci_total_variance(rank1;tier=:phy)
    @test_throws ArgumentError profile_ci_total_variance(rank1;trait_idx=0)
    @test_throws ArgumentError profile_ci_total_variance(rank1;level=1)
    bare = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | id,d=1,unique=false)),data;unit=:id)
    @test_throws ArgumentError profile_ci_total_variance(bare)
    check_profile("common", :(responses(a,b,c) ~ 1 + indep(1 | id,common=true)), [2,1], .95)
    masked, _, _ = check_profile("masked",
        :(responses(a,b,c,d,e) ~ 1 + latent(1 | id,d=2,unique=true)), [4,1], .90;
        policy=miss_control(response="include"))
    observed = .!ismissing.(masked.responses)
    @test nobs(masked) == count(observed)
    y = Float64.(coalesce.(masked.responses, 0))
    groups = GLLVModels._total_profile_groups(y, observed)
    for (loading, variances) in ((masked.fit.Λ,masked.fit.φ²),
                                 (1.1 .* masked.fit.Λ,0.9 .* masked.fit.φ²))
        aggregate = GLLVModels._total_profile_group_nll(groups,loading,variances,masked.fit.β)
        direct = -gaussian_pervar_marginal_loglik(y .- masked.fit.β,loading,variances;mask=observed)
        @test aggregate ≈ direct atol=2e-9 rtol=0
    end
end
