using GLLVModels, DelimitedFiles, LinearAlgebra, Distributions, Test
const GL = GLLVModels
out, gaussian, binomial, poisson = ARGS
const rule = :gllvmtmb
read_table(name) = readdlm(joinpath(out,name * ".tsv"), '\t', Any; header=true)
gap(a,b) = maximum(abs, a - b)

function check_split(split,name; tolerance=1e-8)
    r, names = read_table(name)
    @test collect(keys(split)) == Symbol.(vec(names))
    @test split.trait == r[:,1]
    for col in 2:4
        @test gap(split[col],Float64.(r[:,col])) < tolerance
    end
end

@testset "Pinned R standalone residual split and two-level covariance" begin
    tbl,_ = readdlm(joinpath(out,"data-1.csv"),',',Any;header=true)
    y = reshape(Float64.(tbl[:,5]),3,:)
    units = Int.(tbl[1:3:end,1])
    response_names = ["c","a","b"]
    fit = fit_twolevel_gaussian(y, units; K_B=1, K_W=1)
    @test fit.converged
    r,_ = read_table("1-likelihood")
    @test abs(fit.loglik - r[1,1]) < 1e-5
    split = extract_residual_split(fit; rule,response_names)
    check_split(split,"1-split";tolerance=2e-5)
    native = extract_residual_split(fit)
    @test native.trait == [1,2,3]
    @test native.sigma2_e == split.sigma2_e
    @test native.sigma2_d == split.sigma2_d
    for (key,tiers,expected) in (
        ("auto",nothing,["B","W"]),("B","B",["B"]),("W","W",["W"]),
        ("both",["W","B"],["W","B"]),("duplicates",["W","B","W"],["W","B","W"]),
    )
        got = extract_Omega(fit; rule,response_names,tiers)
        r,_ = read_table("1-"*key)
        @test got.tiers_used == expected
        @test got.Omega.rownames == response_names == String.(r[1:3,1])
        @test collect(got.Omega.colnames) == response_names == String.(r[1:3:end,2])
        @test gap(vec(Matrix(got.Omega)),Float64.(r[:,3])) < 2e-5
        @test gap(vec(Matrix(got.R_Omega)),Float64.(r[:,4])) < 2e-5
        @test got.residual_split == split
    end
    @test !hasproperty(extract_Omega(fit; rule,link_residual="none",response_names),:residual_split)
    @test_throws ArgumentError extract_Omega(fit; rule,tiers=String[])
    # R fits an extra observation residual on replicated cells. Its diagonal
    # at the occasion tier is then distinct from the reported OLRE component.
    # Do not treat those data as a matching TwoLevelFit.
    repeated,_ = read_table("2-split")
    @test all(iszero,Float64.(repeated[:,3]))
    @test all(>(0),split.sigma2_e)

    z,header = readdlm(gaussian,',',Float64;header=true)
    data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(z)))
    for (name,formula) in (
        ("fixed",:(responses(c,a,b) ~ 1)),
        ("shared",:(responses(c,a,b) ~ 1+latent(1|id,d=1,unique=false))),
        ("unique",:(responses(c,a,b) ~ 1+latent(1|id,d=1,unique=true))),
    )
        wide = gllvm(formula,data;unit=:id)
        @test wide.fit.converged
        actual = extract_residual_split(wide;rule)
        check_split(actual,name)
        if wide.fit isa GllvmFit
            @test extract_residual_split(wide.fit;rule,response_names) == actual
        end
        if name != "fixed"
            @test extract_Omega(wide;rule).residual_split == actual
        end
    end

    b,_ = readdlm(binomial,',',Any;header=true)
    successes = reshape(Int.(b[:,3]),3,:)
    trials = reshape(Int.(b[:,5]),3,:)
    for (name,link) in (("logit",GL.LogitLink()),("probit",GL.ProbitLink()),("cloglog",GL.CLogLogLink()))
        f = fit_binomial_gllvm(successes; K=1,N=trials,link)
        labels = ["a","b","c"]
        @test f.converged
        actual = extract_residual_split(f;rule,response_names=labels)
        check_split(actual,name)
        @test extract_Omega(f;rule,response_names=labels).residual_split == actual
    end
    c,_ = readdlm(poisson,',',Any;header=true)
    counts = reshape(Int.(c[:,3]),4,:)
    f = gllvm(@formula(value ~ 1), counts, (;); family=Poisson(), K=1)
    labels = ["a","b","c","d"]
    @test f.converged
    actual = extract_residual_split(f;rule,response_names=labels,y=counts)
    check_split(actual,"poisson";tolerance=1e-5)
    @test extract_Omega(f;rule,response_names=labels,y=counts).residual_split == actual
    @test_throws ArgumentError extract_residual_split(f;rule)
end
