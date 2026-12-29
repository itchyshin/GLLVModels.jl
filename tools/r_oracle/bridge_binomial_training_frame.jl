using GLLVModels, DelimitedFiles, LinearAlgebra, Test
using GLLVModels.StatsModels: coefnames, termvars, omitsintercept


fixture, pin, naming = ARGS[1:3]
@assert realpath(pkgdir(GLLVModels)) == realpath(pwd())
@assert BLAS.get_num_threads() == 1

@testset "Grouped Binomial bridge versus native retained training design" begin
    for name in ("accessors.tsv", "fit.tsv", "probs.tsv")
        @test read(joinpath(pin,name)) == read(joinpath(naming,name))
    end
    errors,_ = readdlm(joinpath(pin,"accessors.tsv"), '\t', String; header=true)
    @test errors[:,1] == ["model.frame", "model.matrix", "terms"]
    @test all(==("gllvmTMB_training_frame_unavailable"), errors[:,2])
    @test all(==("Cannot rebuild the fixed-effect model frame from this fit."), errors[:,3])
    reference, headings = readdlm(joinpath(pin,"fit.tsv"), '\t', Any; header=true)
    @test vec(headings) == ["nobs", "df", "residual_df", "loglik", "formula_is_null", "data_is_null"]
    @test uppercase.(string.(reference[1,5:6])) == ["TRUE", "TRUE"]

    input = readdlm(joinpath(fixture,"input.tsv"), '\t', Any)
    unit = String.(input[:,1])
    s1,f1,s2,s3,s4 = eachcol(Int.(input[:,2:end]))
    labels = ["r1", "r2", "r3", "r4"]
    Y = permutedims(hcat(s1,s2,s3,s4))
    N = ones(Int, size(Y))
    N[1,:] .= s1 .+ f1
    formula = :(responses(r1=cbind(s1,f1),r2=s2,r3=s3,r4=s4) ~
                1 + latent(1 | unit,d=1,unique=false))
    data = (;unit,s1,f1,s2,s3,s4)
    native = gllvm(formula,data; unit=:unit, family=GLLVModels.Binomial(), keep_data=true,
                   missing=miss_control(response="include"))
    raw = gllvm(formula,data; unit=:unit, family=GLLVModels.Binomial())
    @test nobs(native) == nobs(raw,Y) == reference[1,1] == 400
    @test dof(native) == dof(raw) == reference[1,2]
    @test dof_residual(native) == dof_residual(raw,Y) == reference[1,3]
    @test loglikelihood(native) ≈ reference[1,4] atol=1e-8 rtol=0
    @test loglikelihood(native) ≈ loglikelihood(raw) atol=1e-10 rtol=0
    @test predict(raw,Y; N) ≈ readdlm(joinpath(pin,"probs.tsv"), '\t', Float64) atol=1e-9 rtol=0

    frame = modelframe(native)
    r_frame = modelframe(native; format=:r_table)
    matrix = modelmatrix(native)
    trained = terms(native)
    @test keys(frame) == (:successes,:failures,:response)
    @test frame.successes == vec(Y)
    @test frame.failures == vec(N-Y)
    @test frame.response == repeat(Symbol.(labels),length(unit))
    @test first(r_frame) == hcat(vec(Y),vec(N-Y))
    @test last(r_frame) == frame.response
    @test size(matrix) == (length(Y),length(labels))
    @test matrix == repeat(Matrix{Float64}(I,4,4),length(unit),1)
    @test coefnames(native) == labels
    @test Tuple(termvars(trained)) == keys(frame)
    @test omitsintercept(trained)
    for accessor in (modelframe, modelmatrix, terms)
        @test_throws MethodError accessor(raw)
    end
    @test modelframe(native; rule = :native) == frame
    @test modelmatrix(native; rule = :native) == matrix
    @test sprint(show, terms(native; rule = :native)) == sprint(show, trained)

    for fit in (raw,native), (i, accessor) in enumerate((modelframe,modelmatrix,terms))
        err = try
            accessor(fit; rule=:gllvmtmb_julia)
        catch error
            error
        end
        available = err isa ArgumentError && startswith(err.msg, errors[i,3]) &&
                    occursin("stores no formula or training data",err.msg)
        @test available
    end
end
