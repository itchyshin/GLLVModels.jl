using DelimitedFiles, GLLVModels, Test

raw, _ = readdlm(ARGS[1], ',', Float64; header=true)
columns = (id=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(columns.id)
data = map(reverse, (id=repeat(columns.id,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(columns.a,columns.b,columns.c,columns.d)))

@testset "Ordinary scalar compatibility in the fitted long workflow" begin
    fit = @test_logs (:warn, r"scalar.*deprecated.*common = true") gllvm(
        :(value ~ 0 + response + scalar(0 + response | id)), data; response=:response, unit=:id)
    common = gllvm(:(value ~ 0 + response + indep(0 + response | id, common=true)),
                   data; response=:response, unit=:id)
    @test loglikelihood(fit) == loglikelihood(common)
    @test coef(fit) == coef(common)
    @test Matrix(GLLVModels.VP(fit)) == Matrix(GLLVModels.VP(common))
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + scalar(1|id)), columns; unit=:id)
    for fixture in ARGS[2:end]
        reference = vec(readdlm(joinpath(fixture, "legacy-long-fit.tsv"), '\t', Float64))
        @test loglikelihood(fit) ≈ reference[1] atol=2e-7 rtol=0
        @test dof(fit) == Int(reference[2])
        @test nobs(fit) == Int(reference[3])
        @test dof_residual(fit) == Int(reference[4])
        @test coef(fit) ≈ vec(readdlm(joinpath(fixture, "legacy-long-coef.tsv"), '\t', Float64)) atol=2e-6 rtol=0
        @test fit.fit.fixed_residual_sd ≈ reference[5] atol=1e-14 rtol=0
        expected_vp, _ = readdlm(joinpath(fixture, "legacy-long-vp.tsv"), '\t', Float64; header=true)
        @test Matrix(GLLVModels.VP(fit)) ≈ expected_vp atol=1e-9 rtol=0
        @test Matrix(extract_Sigma(fit; part=:total).Sigma) ≈
              readdlm(joinpath(fixture, "legacy-long-sigma.tsv"), '\t', Float64) atol=2e-6 rtol=0
    end
end
