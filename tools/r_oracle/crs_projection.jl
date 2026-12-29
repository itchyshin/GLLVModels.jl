using DelimitedFiles, GLLVModels, Logging, Test

path = only(ARGS)
function recorded(call, expected)
    logger = Test.TestLogger()
    value = with_logger(call, logger)
    messages = [string(entry.level, '\t', entry.message) for entry in logger.logs]
    @test messages == readlines(expected)
    return value
end

@testset "Pinned WGS84 UTM coordinate helpers" begin
    targets = Dict("antimeridian"=>"EPSG:32660", "remote"=>"EPSG:32631",
                   "poles"=>"EPSG:32631", "cross_world"=>"EPSG:32609",
                   "swapped"=>"EPSG:32632")
    for tag in ("north","south","ties","antimeridian","remote","poles","cross_world","swapped")
        @testset "$tag" begin
            rows, keys = readdlm(joinpath(path,"$tag-projected.tsv"),'\t',Any; header=true)
            keys = Symbol.(vec(keys))
            input = NamedTuple{Tuple(keys[1:3])}((Int.(rows[:,1]),Float64.(rows[:,2]),Float64.(rows[:,3])))
            coord_names = Tuple(keys[2:3])
            opts = (; rule=:gllvmtmb, units=tag == "south" ? "km" : "m", utm_names=("east","north"))
            result = recorded(joinpath(path,"$tag-log.tsv")) do
                if haskey(targets,tag)
                    add_utm_columns(input,coord_names; opts...,ll_crs="EPSG:4326",utm_crs=targets[tag])
                else
                    add_utm_columns(input,coord_names; opts...)
                end
            end
            @test propertynames(result) == Tuple(keys)
            @test result.unit === input.unit
            @test getproperty(result,keys[2]) === getproperty(input,keys[2])
            @test getproperty(result,keys[3]) === getproperty(input,keys[3])
            for (j, column) in enumerate((:east,:north))
                values = getproperty(result,column)
                reference = [v == "NA" || v == "NaN" ? NaN : Float64(v) for v in rows[:,j+3]]
                ok = isfinite.(reference)
                @test isnan.(values) == isnan.(reference)
                discrepancy = maximum(abs, values[ok] .- reference[ok]; init=0.0)
                @test discrepancy < (tag == "south" ? 1e-8 : 1e-5)
                println(tag, " ", column, " maximum error ", discrepancy)
            end
            if !haskey(targets,tag)
                observed = recorded(joinpath(path,"$tag-epsg-log.tsv")) do
                    get_crs(input,coord_names; rule=:gllvmtmb)
                end
                expected = readdlm(joinpath(path,"$tag-epsg.tsv"),'\t',Float64; header=true)[1][1]
                @test observed == expected
                @test (@test_logs get_crs(input,coord_names)) == expected
            end
        end
    end
    d = (longitude=[1.0],latitude=[0.0])
    rule = :gllvmtmb
    refusals = Dict(
        "empty"=>() -> get_crs((longitude=Float64[],latitude=Float64[]); rule),
        "nonfinite"=>() -> get_crs((longitude=[Inf],latitude=[0.0]); rule),
        "bad_latitude"=>() -> get_crs((longitude=[1.0],latitude=[92.0]); rule),
        "repeated"=>() -> get_crs(d,("longitude","longitude"); rule),
        "no_column"=>() -> get_crs(d,("longitude","lat"); rule),
        "boolean"=>() -> get_crs((longitude=[true],latitude=[0.0]); rule),
        "duplicate_output"=>() -> add_utm_columns(d; utm_names=("X","X"),rule),
        "collision"=>() -> add_utm_columns(d; utm_names=("latitude","X"),rule),
        "bad_units"=>() -> add_utm_columns(d; units="feet",rule),
    )
    expected = vec(readdlm(joinpath(path,"refusals.tsv"),'\t',String; header=true)[1])
    @test Set(expected) == Set(keys(refusals))
    for key in expected
        @test_throws ArgumentError refusals[key]()
    end
    @test_throws ArgumentError add_utm_columns(d; utm_crs=4269,rule)
    native = @test_logs add_utm_columns(d)
    metre = @test_logs add_utm_columns(d; units=:m)
    @test native.X ≈ metre.X ./ 1000
    @test native.Y ≈ metre.Y ./ 1000
end
