using DelimitedFiles, GLLVModels, Test

@testset "Replicated Gaussian ordiplot rendering and controls" begin
    path = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "replicated-gaussian.csv")
    raw, header = readdlm(path, ',', Any; header=true)
    data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
    form = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
             latent(1|unit_obs,d=1,unique=true))
    fit = gllvm(form, data; unit=:unit, unit_obs=:unit_obs, known_sigma_eps=.6)
    ord = ordiplot(fit)
    @test ord.points[:, 1] == getLV(fit)[:, 1]
    @test all(iszero, ord.points[:, 2])
    @test ord.labels == ["a", "b", "c"]
    @test ord.xlabel == "LV1"
    @test isempty(ord.ylabel)
    @test isempty(ord.ellipses)
    @test ordiplot(fit; axes=1).points == ord.points
    @test ordiplot(fit; axes=[1]).points == ord.points
    records = ordiplot(fit; level="W", biplot=false, main="R & Julia", xlab="Score < 1")
    @test size(records.points) == (length(data.unit_obs), 2)
    @test isempty(records.arrows)
    @test isempty(records.labels)
    svg = repr(MIME"image/svg+xml"(), records)
    @test occursin("R &amp; Julia", svg)
    @test occursin("Score &lt; 1", svg)
    @test !occursin("class=\"loading-arrow\"", svg)
    for axes in (true, (), (1,1), (0,), (2,), [Inf], (:LV1,))
        @test_throws ArgumentError ordiplot(fit; axes)
    end
    @test_throws "require two axes" ordiplot(fit; ellipse=true)
    @test_throws "rotate = :none" ordiplot(fit; ellipse=true, rotate=:varimax)
end
