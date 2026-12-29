using Distributions, GLLVModels, Test

@testset "Known-SD Gaussian profile numerical controls" begin
    level = .9
    cutoff = quantile(Chisq(1),level)
    constant = (unit=1:8,a=fill(2.,8),b=fill(-1.,8))
    constant_fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | unit)),constant;known_sigma_eps=.3)
    interval = confint(constant_fit,"b_fix[1]";level)
    @test only(interval.upper) ≈ 2 + .3*sqrt(cutoff/8) atol=2e-10 rtol=0
    x = collect(-4.0:4.0)
    z = [1.,-1.,1.,-1.,0.,-1.,1.,-1.,1.]
    small_sd = 2.0^-34
    thin = (unit=1:9, a=x, b=x .+ 2.0^-30 .* z, c=zeros(9))
    thin_fit = gllvm(:(responses(a,b,c) ~ 1 + dep(1 | unit)),thin;known_sigma_eps=small_sd)
    tiny = confint(thin_fit,"b_fix[3]";level)
    @test only(tiny.upper) ≈ small_sd*sqrt(cutoff/9) rtol=1e-8
    two = (unit=1:2, a=[-1.,1.], b=[-2.,2.])
    two_fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | unit)),two;known_sigma_eps=.3)
    high_level = .9999
    high = confint(two_fit,"b_fix[1]";level=high_level)
    high_radius = only(high.upper)
    @test only(high.lower) ≈ -high_radius
    @test high_radius > 10
    factor = reshape([1.,2.],2,1)
    deviance(d) = GLLVModels._known_scale_dep_profile_deviance(factor,.3^2,1,d)
    @test 2*(deviance(high_radius)-deviance(0.)) ≈ quantile(Chisq(1),high_level) atol=2e-9 rtol=0

end
