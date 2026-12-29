# Uses CategoricalArrays to preserve the pinned fixtures' factor order.
using CategoricalArrays, DelimitedFiles, GLLVModels, StatsModels, Test

read_rows(file) = readdlm(file, '\t'; skipstart = 1)

@testset "Multinomial expanded weights" begin
    raw = read_rows(ARGS[1])
    order = [5:120; 1:4]
    unit = Int.(raw[order,1])
    bill = Float64.(raw[order,4])
    value = categorical(Union{Missing,String}[u == 29 ? missing : String(v)
                                               for (u,v) in zip(unit,raw[order,3])];
                        levels = ["frugivore","insectivore","granivore","unused"])
    data = (unit=unit, response=String.(raw[order,2]), value=value, bill=bill)
    n = length(unit)
    ones_rows = ones(2n)
    masked_only = copy(ones_rows)
    missing_position = findfirst(==(29),unit)
    masked_only[2missing_position-1:2missing_position] .= (3,0)
    weights = Dict("ones"=>ones_rows, "nonanchor"=>repeat([1.,3.], n),
                   "mixed"=>repeat([0.,2.,0.5,3.], n÷2), "masked_only"=>masked_only,
                   "nearunit"=>fill(1+1e-9,2n))
    design = @formula(value ~ 1 + bill)
    formula = :(value ~ 0 + response + ((0 + response):bill))
    for policy in ("drop","include"), (case,w) in weights
        fit = gllvm(design, data; unit=:unit, response=:response,
                    family=multinomial(baseline="granivore"),
                    missing=miss_control(response=policy), weights=w)
        quoted = gllvm(formula,data; family=multinomial(baseline="granivore"),
                       missing=miss_control(response=policy),weights=w)
        shape = predict(fit; type=:response)
        @test shape == predict(quoted;type=:response)
        map_prob = Dict((u,c)=>p for (u,c,p) in zip(shape.unit, shape.category, shape.est))
        measured = findall(!ismissing, value)
        direct = -sum(w[2i-1]*log(map_prob[(unit[i],String(value[i]))]) for i in measured)
        for directory in ARGS[2:end]
            label = join((policy,case),"-")
            expected = read_rows(joinpath(directory,label*"-response.tsv"))
            metrics = read_rows(joinpath(directory,label*"-metrics.tsv"))
            ref_coef = read_rows(joinpath(directory,label*"-coef.tsv"))
            @test shape.unit == expected[:,1] && shape.category == expected[:,3]
            @test maximum(abs, shape.est - Float64.(expected[:,4])) < 5e-6
            @test direct ≈ metrics[3] atol=1e-6 rtol=0
            @test nobs(fit) == metrics[2]
            @test coefnames(fit) == ref_coef[:,1]
            @test maximum(abs, collect(coef(fit)) - Float64.(ref_coef[:,2])) < 1e-5
            if case ∉ ("mixed","nonanchor")
                criteria = read_rows(joinpath(directory,label*"-criteria.tsv"))
                @test [aic(fit), bic(fit), aic(fit; k=3)] ≈ vec(Float64.(criteria)) atol=1e-6 rtol=0
            end
        end
        if case in ("mixed","nonanchor")
            @test_throws ArgumentError loglikelihood(fit)
            @test_throws ArgumentError vcov(fit)
            @test_throws ArgumentError standard_errors(fit)
            @test_throws ArgumentError aic(fit)
            @test_throws ArgumentError bic(fit)
        else
            @test isfinite(loglikelihood(fit))
            @test all(isfinite, vcov(fit))
        end
    end
    family = multinomial(baseline="granivore")
    @test_throws ArgumentError gllvm(design,data; family,weights=ones(n))
    @test_throws ArgumentError gllvm(design,data; family,weights=trues(2n))
    @test_throws ArgumentError gllvm(design,data; family,weights=fill(-1.0,2n))
    @test_throws ArgumentError gllvm(design,data; family,weights=fill(Inf,2n))
    @test_throws ArgumentError gllvm(design,data; family,weights=zeros(2n))
end
