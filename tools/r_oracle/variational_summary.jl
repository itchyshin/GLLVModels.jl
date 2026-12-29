using GLLVModels, DelimitedFiles, LinearAlgebra, Test
using Distributions: Normal, Poisson, Binomial

const OUT = only(ARGS)
const SINGLE = :(responses(a,b,c,d,e) ~ 1 + latent(1 | unit,d=1,unique=false))
const TWO = :(responses(r1,r2,r3,r4,r5,r6,r7) ~ 1 + latent(1 | unit,d=2,unique=false))
const GROUPED = :(responses(r1=cbind(s1,f1), r2=cbind(s2,f2), r3=cbind(s3,f3),
                             r4=cbind(s4,f4), r5=cbind(s5,f5)) ~
                  1 + latent(1 | unit,d=1,unique=false))

function table(name, tag)
    values, cols = readdlm(joinpath(OUT, "$name-$tag.csv"), ',', Any; header=true)
    columns = map(eachcol(values)) do col
        [v == "missing" ? missing : v for v in col]
    end
    return NamedTuple{Tuple(Symbol.(vec(cols)))}(Tuple(columns))
end

field(x, name, value) = typeof(x)((key === name ? value : getfield(x,key)
                                  for key in fieldnames(typeof(x)))...)
model_rows(text) = [(m[1], parse(Float64,m[2])) for m in
                    eachmatch(r"(?m)^\s*(beta|theta_rr)\s+([-+0-9.eE]+)\s*$", text)]

function check_text(fit, name)
    table_fit = summary(fit; format=:table)
    h, estimates = table_fit.header, table_fit.estimates
    header_r = map(only,table(name,"header"))
    params_r = table(name,"estimate")
    for key in (:integration,:eval_method,:family,:link,:objective_type,:q,:p,:n)
        @test h[key] == header_r[key]
    end
    @test h.measured == fit.measured
    @test h.converged && header_r.status == "healthy"
    @test !h.calibrated && header_r.calibrated == "FALSE"
    @test isapprox(h.elbo,header_r.elbo; atol=1e-6,rtol=0)
    @test estimates.parameter == params_r.parameter
    idx = findall(p -> p in ("beta","theta_rr"), estimates.parameter)
    n_beta = count(==("beta"), estimates.parameter)
    L = GLLVModels.unpack_lambda(estimates.estimate[idx[n_beta+1:end]], h.p, h.q)
    Lr = GLLVModels.unpack_lambda(Float64.(params_r.estimate[idx[n_beta+1:end]]), h.p, h.q)
    @test isapprox(L*L',Lr*Lr'; atol=1e-4,rtol=0)
    @test isapprox(estimates.estimate[1:n_beta],Float64.(params_r.estimate[1:n_beta]); atol=1e-4,rtol=0)
    @test summary(fit) == summary(fit;format=:native)
    @test occursin("ELBO",sprint(show,MIME"text/plain"(),fit))
    @test_throws ArgumentError summary(fit;format=:invented)
    hidden = length(estimates.parameter)-length(idx)
    for digits in (3,1)
        text = summary(fit; format=:text,digits)
        reference = read(joinpath(OUT,"$name-$digits.txt"),String)
        tail = model_rows(text)
        rtail = model_rows(reference)
        @test first.(tail) == first.(rtail) == estimates.parameter[idx]
        @test last.(tail) == round.(estimates.estimate[idx]; digits)
        @test last.(rtail) == round.(Float64.(params_r.estimate[idx]); digits)
        @test length(tail) == length(idx)
        @test occursin("$(h.objective_type) = ",text) && occursin("[evidence lower bound]",text)
        value = match(Regex(h.objective_type*" = ([^ ]+)"),text)
        @test parse(Float64,value[1]) ≈ round(h.elbo;digits=4)
        @test occursin("Julia optimizer: converged",text)
        @test occursin("calibrated = false",text)
        @test occursin("Likelihood-based logLik, AIC and BIC are unavailable",text)
        @test occursin("... $hidden additional estimates",text)
        @test occursin("... $hidden variational parameters",reference)
        if h.measured < h.p*h.n
            @test occursin("Measured responses = $(h.measured) of $(h.p*h.n)",text)
        else
            @test !occursin("Measured responses",text)
        end
        @test !occursin(r"(?m)^\s+(m|log_L_diag|L_off|log_sigma)\s",text)
        if digits == 3
            open(io -> print(io,text), joinpath(OUT,"$name-julia.txt"),"w")
        end
    end
    return fit
end

@testset "Ordinary variational summary display against pinned R" begin
    cases = [("gaussian",SINGLE,Normal(),false),("poisson",SINGLE,Poisson(),false),
             ("poisson-two",TWO,Poisson(),true),("grouped-binomial",GROUPED,Binomial(),true)]
    checked = Any[]
    for (name, formula, family, retained) in cases
        @info "Checking variational summary" fixture=name
        data = table(name,"data")
        miss = retained ? miss_control(response="include") : miss_control()
        evaluation = family isa Binomial ? :jj : :auto
        fit = Base.invokelatest(gllvm,formula,data; unit=:unit,family,integration=:va,
                               missing=miss,va_eval_method=evaluation)
        Base.invokelatest(check_text,fit,name)
        push!(checked,fit)
    end
    fit = first(checked)
    controlled = field(fit,:fit,field(fit.fit,:converged,false))
    @test !summary(controlled;format=:table).header.converged
    rendered = summary(controlled;format=:text)
    @test occursin("Julia optimizer: unconverged",rendered)
    @test occursin("calibrated = false",rendered)
    @test model_rows(rendered) == model_rows(summary(fit;format=:text))
end
