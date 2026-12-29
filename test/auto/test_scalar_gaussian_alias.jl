using DelimitedFiles, GLLVModels, Test

@testset "Quoted long scalar reuses independent Gaussian variances" begin
    fixture = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "gaussian-unit-effect-sd.csv")
    rows, _ = readdlm(fixture, ',', Float64; header=true)
    n = size(rows,1)
    wide = (unit=Int.(rows[:,1]), a=rows[:,2], b=rows[:,3], c=rows[:,4], d=rows[:,5])
    long = (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"]; inner=n),
            value=vcat(wide.a,wide.b,wide.c,wide.d))
    warning_state = GLLVModels._SCALAR_DEPRECATION_WARNED[]
    try
        GLLVModels._SCALAR_DEPRECATION_WARNED[] = false
        fit = @test_logs (:warn, r"scalar.*common = true") gllvm(
            :(value ~ 0 + response + scalar(0 + response | unit)), long; unit=:unit, response=:response)
        ordinary = gllvm(:(value ~ 0 + response + indep(0 + response | unit, common=true)), long;
                         unit=:unit, response=:response)
        @test loglikelihood(fit) == loglikelihood(ordinary)
        @test dof(fit) == dof(ordinary) == 5
        @test nobs(fit) == nobs(ordinary) == 256
        @test coef(fit) == coef(ordinary)
        @test_throws ArgumentError gllvm(:(value ~ 0 + response + scalar(0 + response | unit, common=false)),
                                         long; unit=:unit, response=:response)
        @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + scalar(1 | unit)), wide; unit=:unit)
    finally
        GLLVModels._SCALAR_DEPRECATION_WARNED[] = warning_state
    end
end
