using GLLVModels, Test

@testset "Gaussian keyword likelihood profile" begin
    data = (unit=1:8, a=[2.0, 1.0, 4.0, 5.0, 2.0, 4.0, 3.0, 3.0],
            b=[6.0, 5.0, 7.0, 5.0, 7.0, 4.0, 7.0, 7.0])
    fit = gllvm(:(responses(a,b) ~ 1), data; unit=:unit)
    interval = tmbprofile_wrapper(fit; name="b_fix", level=.9)
    @test keys(interval) == (:estimate,:lower,:upper)
    @test interval.estimate ≈ 3.0
    @test interval.lower < interval.estimate < interval.upper
    @test interval == tmbprofile_wrapper(fit; name=1, level=.9)
    restricted = tmbprofile_wrapper(fit; name=1, level=.9, parm_range=(-Inf,3.05))
    @test restricted.lower ≈ interval.lower
    @test ismissing(restricted.upper)
end
