using GLLVModels, LinearAlgebra, Statistics, Test

@testset "Legacy covariance reports keep native defaults" begin
    t = collect(range(-2, 2; length=48))
    y = [t'; (0.5t .+ 0.3cos.(5t))'; (-0.7t .+ 0.4sin.(7t))']
    data = (unit=eachindex(t), a=y[1,:], b=y[2,:], c=y[3,:])
    fixed = gllvm(:(responses(a,b,c) ~ 1), data; unit=:unit)
    fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=false)),
                data; unit=:unit)
    @test all(iszero, extract_Sigma_B(fixed).Sigma_B)
    @test extract_Sigma_B(fixed; rule="gllvmtmb") === nothing
    @test extract_Sigma_W(fixed) === nothing
    @test extract_Sigma_B(fit).Sigma_B == extract_Sigma(fit; level=:unit).Sigma
    @test extract_Sigma_W(fit; rule=:gllvmtmb) === nothing
    bare = fit.fit
    @test extract_Sigma_W(bare).Sigma_W == extract_Sigma(bare; level=:unit_obs).Sigma
    @test extract_Sigma_W(bare; rule=:gllvmtmb) === nothing
    @test_throws ArgumentError extract_Sigma_B(fit; level=:unit_obs)
    @test_throws ArgumentError extract_Sigma_W(fit; part=:shared)
    @test_throws ArgumentError extract_Sigma_W(fit; rule=:unknown)
    long = (unit=repeat(collect(data.unit),3),
            response=repeat(["a","b","c"]; inner=length(t)), value=vcat(data.a,data.b,data.c))
    @test long.value[findfirst(i -> long.unit[i] == 7 && long.response[i] == "b",
                              eachindex(long.value))] == data.b[7]
    residual_sd = max(1e-3 * std(long.value), 1e-6)
    long_fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
        K=1, pervar=true, fixed_residual_sd=residual_sd, keep_data=true)
    wide_unique = gllvm(:(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true)),
                       data; unit=:unit)
    @test extract_Sigma_B(long_fit).Sigma_B ≈ extract_Sigma_B(wide_unique).Sigma_B
    @test extract_Sigma_B(long_fit).Sigma_B.rownames == ["a","b","c"]
    @test extract_Sigma_W(long_fit) === nothing

end
