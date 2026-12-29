using GLLVModels, Test

@testset "Known-SD Gaussian inspection window and display" begin
    data = (unit=1:8,a=[-2.,-1.,0.,1.,2.,0.,2.,-2.],b=[-1.,1.,-2.,2.,1.,-1.,-2.,2.])
    fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | unit)),data;known_sigma_eps=.3)
    result = confint_inspect(fit,"b_fix[1]";level=.9,se=false)
    @test issorted(result.curve.parm_value_natural)
    @test count(iszero,result.curve.deviance_drop)==2
    @test result.diagnostics==["no_heuristic_warning"]
    @test ismissing(only(result.bounds.wald_upper_natural))
    svg = repr(MIME"image/svg+xml"(),result.plot)
    @test occursin("<polyline class=\"profile-curve\"",svg)
    @test !occursin("class=\"wald-upper\"",svg)
    short = confint_inspect(fit,"b_fix[1]";parm_range=(-1e-6,1e-6))
    @test short.diagnostics==["profile_failed"]
    @test short.plot===nothing
    form = :(responses(a,b) ~ 1 + dep(1 | unit))
    large_offset = (unit=data.unit, a=fill(1e16,8), b=data.b)
    shifted = confint_inspect(gllvm(form,large_offset;known_sigma_eps=.01),"b_fix[1]")
    x = shifted.curve.parm_value_natural
    @test count(==(1e16),x)==2
    @test allunique(filter(!=(1e16),x))
    @test ismissing(only(shifted.bounds.lower_natural))
    @test ismissing(only(shifted.bounds.upper_natural))
    @test shifted.curve.deviance_drop[x .== 1e16] == [0.,0.]

    small_scale = (unit=data.unit, a=data.a .* 1e-160, b=data.b .* 1e-160)
    tiny = confint_inspect(gllvm(form,small_scale;known_sigma_eps=1e-161),"b_fix[1]")
    @test all(isfinite,tiny.curve.deviance_drop)
    @test tiny.plot !== nothing
    svg_tiny = repr(MIME"image/svg+xml"(),tiny.plot)
    @test !occursin(r"NaN|Inf",svg_tiny)
    @test ismissing(only(tiny.bounds.lower_natural))

    widely_scaled = (unit=data.unit,a=data.a .* 1e150,b=zeros(8))
    extreme_fit = gllvm(form,widely_scaled;known_sigma_eps=1e-100)
    failed = @test_logs (:warn,r"Could not evaluate the fixed-mean profile") confint_inspect(extreme_fit,"b_fix[1]")
    @test failed.diagnostics==["profile_failed"]
    @test isempty(failed.curve.parm)
    @test failed.plot===nothing

end
