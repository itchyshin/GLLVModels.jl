using GLLVModels, DelimitedFiles, Test

input, oracle = ARGS
raw, header = readdlm(input, ',', Any; header=true)
data = NamedTuple{Tuple(Symbol.(vec(header)))}((
    Int.(raw[:,1]), String.(raw[:,2]), (Float64.(raw[:,j]) for j in 3:size(raw,2))...,
))
fit = gllvm(:(responses(d,b,a,c) ~ 1+latent(1|unit,d=2,unique=false)),data;unit=:unit)
methods = ["none","pin_top_one","lower_triangular","varimax_threshold","wald_retention"]
read_table(name) = readdlm(joinpath(oracle,name*".tsv"),'\t',Any;header=true)

function check_suggestion(observed, name)
    ref, columns = read_table(name)
    expected = map(x -> x == "NA" ? NaN : Float64(x),ref[:,2:end])
    meta = first(read_table(name*"-meta"))
    @test isequal(Matrix(observed.constraint),expected)
    @test observed.constraint.rownames == ref[:,1]
    @test collect(observed.constraint.colnames) == vec(columns)[2:end]
    @test observed.convention == meta[1,1]
    @test observed.d == meta[1,2]
    @test observed.n_pins == meta[1,3]
    @test observed.note == meta[1,4]
end

@testset "Pinned loading constraints on an ordinary wide Gaussian fit" begin
    @test fit.fit.converged
    target_ll = parse(Float64,only(readlines(joinpath(oracle,"loglik.txt"))))
    @test loglikelihood(fit) ≈ target_ll atol=1e-6 rtol=0
    for method in methods
        check_suggestion(suggest_lambda_constraint(fit;convention=method),method)
    end
    default = suggest_lambda_constraint(fit)
    check_suggestion(default,"default")
    check_suggestion(suggest_lambda_constraint(fit;convention="wald_retention",threshold=.42,
                                                retention_prob=.85),"custom")
    for (name, compared) in (
        "default"=>suggest_lambda_constraints(fit),
        "all"=>suggest_lambda_constraints(fit;methods=[methods;"none"]),
    )
        table, headings = read_table("summary-"*name)
        @test collect(keys(first(compared.summary))) == Symbol.(vec(headings))
        @test length(compared.summary) == size(table,1)
        for i in eachindex(compared.summary), j in 1:size(table,2)
            @test compared.summary[i][j] == table[i,j]
        end
        recommended = only(readlines(joinpath(oracle,"recommended-"*name*".txt")))
        @test compared.recommended_method == recommended
        @test compared.recommended === compared.suggestions[recommended]
    end
    @test_throws ArgumentError suggest_lambda_constraint(fit;level="unit_obs")
    @test_throws ArgumentError suggest_lambda_constraint(fit;convention="profile_retention")
    @test_throws ArgumentError suggest_lambda_constraints(fit;methods=["unknown"])
    Y = fit.responses .- GLLVModels._fitted_mean(fit.fit,fit.responses,fit.design)
    refit = gllvm(@formula(value ~ 0),Y,(;);K=default.d,lambda_constraint=default.constraint)
    @test refit.converged
    @test loglikelihood(refit) ≈ target_ll atol=1e-6 rtol=0
end
