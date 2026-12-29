include("twolevel_ordination.jl")

out = only(ARGS)

function run_fit(data, rank, layout, sd)
    labels = collect(filter(k -> k ∉ (:unit,:unit_obs),keys(data)))
    term(x,key) = Expr(:call,:latent,Expr(:parameters,Expr(:kw,:d,rank),
                      Expr(:kw,:unique,true)),Expr(:call,:|,x,key))
    args = (; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=sd)
    if layout == "wide"
        lhs = Expr(:call,:responses,labels...)
        rhs = Expr(:call,:+,1,term(1,:unit),term(1,:unit_obs))
        return gllvm(Expr(:call,:~,lhs,rhs), data; args...)
    end
    x = :(0+response)
    rhs = Expr(:call,:+,0,:response,term(x,:unit),term(x,:unit_obs))
    n = length(data.unit)
    long = (; unit=repeat(data.unit,length(labels)),unit_obs=repeat(data.unit_obs,length(labels)),
             response=repeat(string.(labels);inner=n),value=vcat((data[k] for k in labels)...))
    return gllvm(Expr(:call,:~,:value,rhs), long; args...,response=:response)
end

function check_tier(fit, tier, rank, tag)
    name = "$tag-$tier"
    reference = read_table(joinpath(out,"$name-covariance.tsv"))
    ref_scores = read_table(joinpath(out,"$name-scores.tsv"))
    ref_loadings = read_scores(read_table(joinpath(out,"$name-loadings.tsv")),rank)
    r_text = read(joinpath(out,"$name-text.txt"),String)
    level_order = reverse(ref_scores.key)
    loading_signs = sign.(diag(ref_loadings))
    options = (; level=tier,level_order,loading_signs)
    marginal = ordination_uncertainty(fit; options...)
    conditional = ordination_uncertainty(fit; options...,parm_uncertainty=false)
    @test keys(marginal) == (:scores,:se,:cov,:level)
    @test ordination_uncertainty(fit; options...,format=:native) == marginal
    n = length(level_order)
    @test marginal.level == string(tier)
    @test marginal.scores.rownames == conditional.scores.rownames == level_order
    @test size(marginal.scores) == size(conditional.scores) == (n,rank)
    @test size(marginal.se) == size(conditional.se) == (n,rank)
    @test size(marginal.cov) == size(conditional.cov) == (rank,rank,n)
    @test marginal.scores == conditional.scores
    @test marginal.scores.colnames == Tuple("LV$j" for j in 1:rank)
    blocks = Dict((i,j,k)=>(m,c) for (i,j,k,m,c) in
                  zip(reference.i,reference.j,reference.key,reference.joint,reference.conditional))
    expected_m = [blocks[(i,j,k)][1] for i in 1:rank,j in 1:rank,k in level_order]
    expected_c = [blocks[(i,j,k)][2] for i in 1:rank,j in 1:rank,k in level_order]
    @test maximum(abs,marginal.cov-expected_m) < 3e-4
    @test maximum(abs,conditional.cov-expected_c) < 3e-4
    expected_scores = reverse(read_scores(ref_scores,rank);dims=1)
    @test maximum(abs,Matrix(marginal.scores)-expected_scores) < 3e-4
    @test marginal.se == getLV(fit; options...,se=true).se
    @test all(i -> all(diag(marginal.cov[:,:,i]-conditional.cov[:,:,i]) .> -1e-12),1:n)
    @test maximum(abs,marginal.cov-conditional.cov) > 1e-4
    @test all(marginal.cov[:,:,i] ≈ marginal.cov[:,:,i]' for i in 1:n)
    @test occursin("level = \"$tier\", $n units, $rank axes",r_text)
    @test occursin(r"conditional \(posterior\) covariance of each unit's latent\s+score given the data and the fitted parameters",r_text)
    @test occursin("cov: K x K x n array.",r_text)
    for include_parameters in (true,false)
        text = ordination_uncertainty(fit; options...,format=:text,parm_uncertainty=include_parameters)
        kind = tier == :unit ? "units" : "observation records"
        axes = rank == 1 ? "axis" : "axes"
        @test occursin("Level $tier, $n $kind, $rank latent $axes",text)
        @test occursin("scores and se are $n × $rank matrices.",text)
        @test occursin("cov is a $rank × $rank × $n array.",text)
        @test occursin("Unrotated latent axes",text)
        @test !occursin("unavailable",text)
        wanted = include_parameters ? "includes fitted-parameter uncertainty" : "holds the fitted parameters fixed"
        @test occursin(wanted,text)
    end
    return nothing
end

@testset "Ordinary ordination uncertainty display against pinned R" begin
    first_fit = nothing
    for (rank,layout) in ((1,"wide"),(1,"long"),(2,"wide"))
        tag = "$rank-$layout"
        config = read_table(joinpath(out,"$tag-fit.tsv"))
        @test only(config.pd) == "TRUE"
        data = read_table(joinpath(out,"$rank-data.tsv"))
        fit = Base.invokelatest(run_fit,data,rank,layout,only(config.sd))
        @test abs(loglikelihood(fit)-only(config.ll)) < 1e-6
        for tier in (:unit,:unit_obs)
            Base.invokelatest(check_tier,fit,tier,rank,tag)
        end
        first_fit === nothing && (first_fit = fit)
    end
    @test_throws ArgumentError ordination_uncertainty(first_fit;format=:invented)
    boundary = deepcopy(first_fit)
    boundary.fit.σ²_B[1] = 0.0
    report = @test_logs (:warn,r"unique-variance boundary") ordination_uncertainty(boundary)
    @test all(isnan,report.cov)
    @test all(isnan,report.se)
    @test all(isfinite,report.scores)
    text = @test_logs (:warn,r"unique-variance boundary") ordination_uncertainty(boundary;format=:text)
    @test occursin("Nonfinite covariance entries are unavailable.",text)
    available = ordination_uncertainty(boundary;format=:text,parm_uncertainty=false)
    @test occursin("holds the fitted parameters fixed",available)
    @test !occursin("unavailable",available)
    @test occursin("requires the fit's TMB",read(joinpath(out,"no-curvature-refusal.txt"),String))
end
