using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Replicated variance and score covariance controls" begin
    raw, head = readdlm(joinpath(@__DIR__,"..","..","docs","src","assets",
                                "replicated-gaussian.csv"),',',Any;header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(head)))}(Tuple(eachcol(raw)))
    formula = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
                 latent(1|unit_obs,d=1,unique=true))
    fit = gllvm(formula,columns;unit=:unit,unit_obs=:unit_obs,known_sigma_eps=.6)
    shares = GLLVModels.VP(fit)
    grid = extract_proportions(fit;format=:wide)
    @test shares.colnames == ("rr_B","diag_B","rr_W","diag_W","residual")
    @test all(iszero,shares[:,4])
    @test !haskey(grid,:unique_unit_obs)
    @test vec(sum(shares;dims=2)) ≈ ones(3)
    @test grid.residual .* grid.total_variance ≈ fill(.6^2,3)
    @test extract_Omega(fit).residual_split == extract_residual_split(fit)
    @test diag(extract_Omega(fit).Omega) .+ .6^2 ≈ grid.total_variance
    @test all(x -> isapprox(x,1;atol=1e-10),extract_communality(fit;level=:unit_obs))
    @test_throws "unavailable" extract_repeatability(fit)
    @test_throws ArgumentError extract_repeatability(fit;method=:profile)
    conditional = ordination_uncertainty(fit;level=:unit_obs,parm_uncertainty=false)
    @test size(conditional.cov) == (1,1,144)
    @test all(isfinite,conditional.se)
    marginal = @test_logs (:warn,r"unique-variance boundary") ordination_uncertainty(fit;level=:unit_obs)
    @test marginal.scores == conditional.scores
    @test all(isnan,marginal.se)
    @test all(isnan,marginal.cov)
end
