using DelimitedFiles, GLLVModels, Test, LinearAlgebra

pin, candidate = ARGS
table(path, name) = begin
    rows, header = readdlm(joinpath(path,"$name.tsv"), '\t', Any; header=true)
    NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(rows)))
end
raw = table(pin,"data")
long = (unit=String.(raw.unit),response=String.(raw.response),value=Float64.(raw.value))
units = unique(long.unit)
labels = unique(long.response)
N = length(units)
V = readdlm(joinpath(pin,"V.tsv"),Float64)
K1 = readdlm(joinpath(pin,"K_phy.tsv"),Float64)
K2 = readdlm(joinpath(pin,"K_tip.tsv"),Float64)
Vorder = sortperm(collect(zip(long.unit,long.response)))
wide = (unit=units,t1=long.value[1:N],t2=long.value[N+1:2N],t3=long.value[2N+1:3N])
kernel_env = (K_phy=reverse(reverse(K1; dims=1); dims=2),K_tip=K2)
kernel_labels = (phy=reverse(units),tip=units)
controls = (; known_sigma_eps=0, kernel_env, kernel_labels)
wf = :(responses(t1,t2,t3) ~ 1 +
       kernel_latent(unit,K=K_phy,d=1,name="phy",unique=true) +
       kernel_latent(unit,K=K_tip,d=1,name="tip",unique=true) + meta_V(V))
lf = :(value ~ 0 + response +
       kernel_latent(unit,K=K_phy,d=1,name="phy",unique=true) +
       kernel_latent(unit,K=K_tip,d=1,name="tip",unique=true) + meta_V(V))
wf2 = :(responses(t1,t2,t3) ~ 1 +
       kernel_latent(unit,K=K_phy,d=2,name="phy",unique=true) +
       kernel_latent(unit,K=K_tip,d=1,name="tip",unique=true) + meta_V(V))
lf2 = :(value ~ 0 + response +
       kernel_latent(unit,K=K_phy,d=2,name="phy",unique=true) +
       kernel_latent(unit,K=K_tip,d=1,name="tip",unique=true) + meta_V(V))
l0 = :(value ~ 0 + response +
       kernel_latent(unit,K=K_phy,d=1,name="phy",unique=true) +
       kernel_latent(unit,K=K_tip,d=1,name="tip",unique=true))

function compare(fit,key)
    max_beta = max_sigma = 0.0
    for path in (pin,candidate)
        r = table(path,"$key-fit")
        @test loglikelihood(fit) ≈ only(r.loglik) atol=2e-7 rtol=0
        @test nobs(fit) == only(r.nobs)
        @test dof(fit) == only(r.dof)
        @test fit.convergence_status == Symbol(only(r.status))
        @test fit.optimizer_converged == (only(r.solver)==0)
        reported_ranks = table(path,"$key-ranks")
        @test fit.ranks == Tuple(Int.(reported_ranks.rank))
        est = table(path,"$key-coefficients")
        @test GLLVModels.coefnames(fit) == replace.(String.(est.name),r"^trait"=>"response")
        beta_gap = maximum(abs,collect(coef(fit))-Float64.(est.estimate))
        max_beta = max(beta_gap,max_beta)
        @test beta_gap < 8e-5
        r_vcov = readdlm(joinpath(path, "$key-vcov.tsv"), Any)
        if startswith(key, "mixed-")
            # R's raw sdreport and public vcov give different availability
            # on this boundary. Keep the Julia SEs tied to the observed vcov.
            @test all(isfinite, est.se)
            @test all(==("NA"), r_vcov)
            @test all(isnan, Matrix(vcov(fit)))
            @test all(isnan, collect(stderror(fit)))
        else
            @test collect(stderror(fit)) ≈ Float64.(est.se) atol=8e-5 rtol=0
            @test Matrix(vcov(fit)) ≈ Float64.(r_vcov) atol=8e-5 rtol=0
        end
        @test GLLVModels.modelmatrix(fit) == readdlm(joinpath(path,"$key-design.tsv"),Float64)
        for tier in ("phy","tip"), part in ("total","shared","unique")
            a = extract_Sigma(fit; level=tier,part)
            @test a.level == tier
            @test a.part == part
            expected = readdlm(joinpath(path,"$key-$tier-$part.tsv"),Float64)
            values = if part == "unique"
                @test keys(a) == (:s,:level,:part,:note)
                @test a.s.names == labels
                reshape(collect(a.s),:,1)
            else
                @test a.Sigma.rownames == labels
                if part == "total"
                    @test keys(a) == (:Sigma,:R,:level,:part,:note)
                    expected_R = readdlm(joinpath(path,"$key-$tier-correlation.tsv"),Float64)
                    @test Matrix(a.R) ≈ expected_R atol=8e-5 rtol=0
                else
                    @test keys(a) == (:Sigma,:level,:part,:note)
                end
                Matrix(a.Sigma)
            end
            gap = maximum(abs,values-expected)
            max_sigma = max(gap,max_sigma)
            @test gap < 2e-4
        end
        pred = table(path,"$key-prediction")
        out = predict(fit; format=:table)
        @test out.unit == pred.unit
        @test out.response == pred.response
        @test maximum(abs, out.est - Float64.(pred.estimate)) < 8e-5
        @test fitted(fit) == out.est == predict(fit;re_form=:zero)
        fresh = table(path,"$key-fresh")
        newdata = (unit=String.(fresh.unit),response=String.(fresh.response))
        @test_throws ArgumentError predict(fit;newdata)
        @test predict(fit,newdata;re_form=:zero) ≈ Float64.(fresh.estimate) atol=8e-5 rtol=0
    end
    println(key, " maximum coefficient gap ",max_beta," and covariance gap ",max_sigma)
end

@testset "Public exact Gaussian kernel pair" begin
    a = gllvm(lf,long; known_V=V,controls...)
    b = gllvm(wf,wide; known_V=V[Vorder,Vorder],controls...)
    c = gllvm(l0,long;controls...)
    compare(a,"long"); compare(b,"wide"); compare(c,"no-v")
    q = gllvm(lf2,long; known_V=V, weights=ones(length(long.unit)), controls...)
    z = gllvm(wf2,wide; known_V=V[Vorder,Vorder], weights=ones(length(units)), controls...)
    compare(q,"mixed-long"); compare(z,"mixed-wide")
    @test q.ranks == z.ranks == (2,1)
    @test dof(q) == dof(z) == 17
    @test count(iszero, Iterators.flatten(q.unique_variances)) == 5
    @test loglikelihood(q) ≈ loglikelihood(z) atol=1e-9 rtol=0
    @test loglikelihood(q) > loglikelihood(a)
    removed = 4
    retained = setdiff(eachindex(long.value),[removed])
    y = convert(Vector{Union{Missing,Float64}},long.value)
    y[removed] = missing
    d = merge(long,(; value=y))
    w = ones(length(long.value))
    w[removed] = 0
    m = gllvm(lf,d; known_V=V[retained,retained], weights=w, controls...)
    compare(m,"dropped")
    @test GLLVModels.modelframe(m).unit == long.unit[retained]
    @test GLLVModels.modelframe(m).response == long.response[retained]
    @test_throws ArgumentError gllvm(lf,d;known_V=V,weights=w,controls...)
    @test_throws ArgumentError gllvm(lf,d;known_V=V[retained,retained],weights=ones(length(retained)),controls...)
    @test_throws ArgumentError gllvm(wf2,wide;known_V=V[Vorder,Vorder],weights=ones(length(long.value)),controls...)
    @test_throws ArgumentError gllvm(wf2,wide;known_V=V[Vorder,Vorder],weights=ones(length(units),3),controls...)
    @test_throws ArgumentError gllvm(wf2,wide;known_V=V[Vorder,Vorder],weights=[1.01; ones(length(units)-1)],controls...)
    @test_throws ArgumentError gllvm(lf,d;known_V=V[retained,retained],weights=trues(length(w)),controls...)
    @test_throws ArgumentError gllvm(lf,d;known_V=V[retained,retained],weights=[Inf;w[2:end]],controls...)
    w[removed] = -Inf
    masked = gllvm(lf,d; known_V=V[retained,retained], weights=w, controls...)
    @test loglikelihood(masked) == loglikelihood(m)
    @test predict(masked; format=:table) == predict(m; format=:table)
    @test loglikelihood(a) ≈ loglikelihood(b) atol=1e-8 rtol=0
    @test collect(coef(a)) ≈ collect(coef(b)) atol=1e-7 rtol=0
    @test count(iszero, Iterators.flatten(a.unique_variances)) == 4
    @test extract_Sigma(a) === nothing
    @test_throws ArgumentError extract_Sigma(a;level=:unfitted)
    @test_throws ArgumentError gllvm(lf,long;controls...)
    @test_throws ArgumentError gllvm(l0,long;known_V=V,controls...)
    @test_throws ArgumentError gllvm(lf,long;known_V=V,REML=true,controls...)
    same = (K_phy=K1, K_tip=K1)
    @test_throws ArgumentError gllvm(l0,long;known_sigma_eps=0,kernel_env=same)
    @test_throws ArgumentError gllvm(:(value ~ 0+response+
      kernel_latent(unit,K=K_phy,name="phy",unique=true)),long;controls...)
end
