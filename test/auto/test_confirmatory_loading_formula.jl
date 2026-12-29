using GLLVModels, StatsModels, Test

@testset "Confirmatory formula loadings and display" begin
    t = collect(-4.0:4.0)
    data = (unit=1:9,a=t,b=.8 .* t .+ cos.(t),c=-.4 .* t .+ sin.(t))
    form = :(responses(a,b,c) ~ 0 + latent(1 | unit,d=1,unique=false))
    pins = reshape(Union{Missing,Float64}[.65,missing,missing],3,1)
    object = gllvm(form,data;lambda_constraint=(unit=pins,))
    @test object.units == collect(data.unit)
    @test object.fit.pars.Λ[1,1] == .65
    @test size(GLLVModels.modelmatrix(object)) == (27,0)
    @test string(GLLVModels.terms(object)) == string(@formula(value ~ 0))
    invalid = [.65 .5; NaN NaN; NaN NaN]
    wrong = :(responses(a,b,c) ~ 0 + latent(1 | unit,d=2,unique=false))
    @test_throws ArgumentError gllvm(wrong,data;lambda_constraint=invalid)
    @test_throws ArgumentError gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false)),
                                    data;lambda_constraint=pins)
    direct = loading_profile(object.fit;y=object.responses,entries=reshape([2,1],1,2),
                             n_grid=3,grid_extent=1.)
    report = loading_profile(object;entries=reshape([2,1],1,2),
                              n_grid=3,grid_extent=2.,interval=false)
    @test [row.profile_value for row in direct.table] ≈ [row.profile_value for row in report.table] atol=1e-9
    @test GLLVModels._loading_profile_reference(10.,[11.,NaN,12.])==10.
    @test GLLVModels._loading_profile_reference(10.,[9.,NaN,12.])==9.
    @test !occursin("class=\"profile-lower\"",repr(MIME"image/svg+xml"(),report.plot))
    rows = copy(report.table)
    rows[2] = merge(rows[2],(; objective=NaN,delta_deviance=NaN,converged=false))
    broken = GLLVModels._ConfirmatoryLoadingPlot(rows,.95,true)
    svg = repr(MIME"image/svg+xml"(),broken)
    @test count("class=\"profile-curve\"",svg)==2
    @test count("class=\"sampled-point\"",svg)==2
end
