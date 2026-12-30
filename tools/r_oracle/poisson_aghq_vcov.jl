# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, LinearAlgebra, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
base = permutedims(data[:, 1:3])
@testset "Saved Poisson quadrature covariance" begin
    for scenario in ("complete", "masked")
        Y = Matrix{Union{Missing,Int}}(base)
        if scenario == "complete"
            labels = ["t3", "t1", "t2"]
            wide = (; unit=data[:,4], t1=Y[1,:], t2=Y[2,:], t3=Y[3,:])
            fit = gllvm(:(responses(t3,t1,t2) ~ 1 + latent(1 | unit,d=1,unique=false)),
                        wide; unit=:unit, family=GLLVModels.Poisson(), aghq=15)
            Y = Y[[3,1,2],:]
        else
            labels = ["t1", "t2", "t3"]
            Y[2,3] = Y[1,6] = missing
            Y[:,end] .= missing
            long = (; unit=repeat(data[:,4], 3), response=repeat(labels, inner=size(Y,2)),
                    value=vec(permutedims(Y)))
            fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
                        K=1, family=GLLVModels.Poisson(), aghq=15)
        end
        @test fit.converged && fit.integration.actual === :aghq
        coords = copy(fit.theta_packed)
        covariance = vcov(fit)
        joint = vcov(fit; parm=nothing)
        @test size(joint) == (6,6)
        @test covariance == joint[1:3,1:3] == vcov(fit, Y; parm="beta")
        @test diag(covariance) == standard_errors(fit).se[1:3].^2
        @test maximum(abs, inv(inv(joint)[1:3,1:3]) - covariance) > 1e-4
        @test vcov(fit; parm=["beta[1]","beta[3]"]) == covariance[[1,3],[1,3]]
        for (kind, corr) in (("covariance", false), ("correlation", true))
            data, _ = readdlm(joinpath(ARGS[2], "$scenario-$kind.tsv"), '\t', Any; header=true)
            oracle = Dict((String(row[1]),String(row[2])) => Float64(row[3]) for row in eachrow(data))
            expected = [oracle[(name,other)] for name in labels, other in labels]
            values = vcov(fit; corr, format=:matrix, response_names=labels)
            @test values.rownames == labels && values.colnames == Tuple(labels)
            @test Matrix(values) == vcov(fit; corr)
            gap = maximum(abs, Matrix(values) - expected)
            @test gap < (corr ? 3e-5 : 2e-6)
            println(scenario, " ",kind," gap: ",gap)
            corr && @test diag(values) == ones(3)
        end
        @test vcov(fit; format=:matrix).rownames == ["beta[1]","beta[2]","beta[3]"]
        @test_throws ArgumentError vcov(fit; response_names=labels)
        @test_throws ArgumentError vcov(fit; format=:matrix, parm=nothing)
        @test_throws ArgumentError vcov(fit; format=:matrix, response_names=["t1","t1","t3"])
        @test fit.theta_packed == coords
    end
    laplace = gllvm(@formula(value ~ 1), base, (;unit=data[:,4]);
                    K=1, family=GLLVModels.Poisson())
    @test_throws ArgumentError vcov(laplace)
    @test size(vcov(laplace, base; parm="beta")) == (3,3)
end
