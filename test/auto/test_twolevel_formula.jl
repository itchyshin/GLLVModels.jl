using DelimitedFiles, GLLVModels, LinearAlgebra, Test
const _FormulaTwoLevel = GLLVModels

@testset "Ordinary replicated Gaussian formula" begin
    path = joinpath(@__DIR__,"..","..","docs","src","assets","replicated-gaussian.csv")
    raw, head = readdlm(path,',',Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(head)))}(Tuple(eachcol(raw)))
    formula = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
                 latent(1|unit_obs,d=1,unique=true))
    fit = gllvm(formula,wide; unit=:unit,unit_obs=:unit_obs)
    p = 3
    Y = permutedims(Float64.(raw[:,3:5]))
    @test nobs(fit) == length(Y)
    @test fitted(fit) ≈ vec(Y) atol=1e-11 rtol=0
    @test extract_Sigma_W(fit).Sigma_W == extract_Sigma_W(fit;include_observation=true).Sigma_W
    @test size(_FormulaTwoLevel.modelmatrix(fit)) == (length(Y),p)
    @test loglikelihood(fit) ≈ fit_twolevel_gaussian(Y,wide.unit;K_B=1,K_W=1).loglik atol=1e-8 rtol=0
    @test_throws ArgumentError gllvm(formula,wide;unit=:unit,unit_obs=:unit,known_sigma_eps=.01)
    @test_throws "complete" gllvm(formula,merge(wide,(a=[missing;wide.a[2:end]],));
        unit=:unit,unit_obs=:unit_obs)
end
